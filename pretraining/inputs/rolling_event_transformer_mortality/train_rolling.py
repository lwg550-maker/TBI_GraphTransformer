"""Train the 600-hour rolling ICU event Transformer from a seeded random initialization."""
import argparse
from collections import Counter
from contextlib import redirect_stdout
from copy import deepcopy
from dataclasses import asdict
import hashlib
from importlib.util import module_from_spec, spec_from_file_location
import io
from itertools import islice
import json
import math
from pathlib import Path
import random
import subprocess
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from dataset import CAP_H, DEFAULT_PREPARED, EXTRACTION_H, HORIZON_H, LANDMARKS, LANDMARK_DIVISOR, LOOKBACK_H, SECONDS


HERE = Path(__file__).resolve().parent
REFERENCE = HERE / "reference"
GROUPS = ("occurrence", "numeric", "ratio", "mortality")
HEAD_GROUPS = (*GROUPS, "pupil")
FAMILY = {"occurrence": "occurrence", "physiology": "numeric", "treatment": "numeric",
          "duration": "numeric", "ratio": "ratio", "mortality": "mortality", "categorical": "pupil"}
NETWORK = {"width": 128, "heads": 4, "blocks": 4}
ENCODER_FORMAT = "rolling_icu_event_encoder"
MODEL_FORMAT = "rolling_icu_event_model"
TARGET_COUNT = 109
SELECTION = {"event_loss": "validation_event_loss", "joint_loss": "validation_joint_loss",
             "mortality_ap": "validation_mortality_ap"}


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def load_reference():
    source = json.loads((REFERENCE / "source.json").read_bytes())
    for name, expected in source["files_sha256"].items():
        if digest(REFERENCE / name) != expected:
            raise ValueError(f"Attached reference differs: {name}")

    # The attached modules use unqualified imports. Resolve them locally while
    # executing the verified source and restore any caller's module aliases.
    loaded = {}
    absent = object()
    previous = {name: sys.modules.get(name, absent) for name in ("data", "model", "train")}
    try:
        for name in ("data", "model", "train"):
            spec = spec_from_file_location(f"_rolling_reference_{name}", REFERENCE / (name + ".py"))
            module = module_from_spec(spec)
            spec.loader.exec_module(module)
            sys.modules[name] = loaded[name] = module
    finally:
        for name, module in previous.items():
            if module is absent:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = module
    return source, loaded["data"], loaded["model"], loaded["train"]


SOURCE, reference_data, reference_model, core = load_reference()


def pack_windows(windows, device):
    if any(type(hour) is not int or hour not in LANDMARKS for _, _, hour in windows):
        raise ValueError("Each landmark must equal six hours or a multiple of 12 up to 600 hours")
    return reference_model.pack_windows(windows, device)


def make_contract(data):
    vocabulary, index, edges = reference_model.load_ontology()
    if list(data.vocabulary) != vocabulary or reference_model.CAP_H != LANDMARK_DIVISOR:
        raise ValueError("Vocabulary or landmark phase differs from the attached pure event model")
    contract = core.make_contract(data, "baseline", index, edges)
    schedule = {"training_landmarks_h": list(LANDMARKS), "last_landmark_h": CAP_H,
                "prediction_horizon_h": HORIZON_H, "lookback_h": LOOKBACK_H, "extraction_cap_h": EXTRACTION_H}
    if any(contract[key] != value for key, value in schedule.items()):
        raise ValueError("The attached backbone uses a different rolling window schedule")
    return contract


class RollingTransformer(reference_model.GraphTransformer):
    def __init__(self, contract, targets=()):
        vocab, index, edges = reference_model.load_ontology()
        if (contract["arm"] != "baseline" or contract["vocabulary"] != vocab
                or contract["config"] != NETWORK or contract["embedding_width"] != NETWORK["width"]
                or contract["training_landmarks_h"] != list(LANDMARKS)
                or contract["prediction_horizon_h"] != HORIZON_H or contract["lookback_h"] != LOOKBACK_H
                or contract["last_landmark_h"] != CAP_H or contract["extraction_cap_h"] != EXTRACTION_H
                or contract["landmark_input"] != core.LANDMARK_INPUT):
            raise ValueError("Incompatible 600-hour pure event Transformer contract")
        super().__init__("baseline", index, edges, **NETWORK)
        for prefix in core.HEADS:
            delattr(self, prefix.rstrip("."))
        self.columns = {group: tuple(i for i, target in enumerate(targets) if FAMILY[target["family"]] == group)
                        for group in HEAD_GROUPS}
        if targets and (len(targets) != TARGET_COUNT or not all(self.columns[g] for g in GROUPS)
                        or len(self.columns["mortality"]) != 1 or len(self.columns["pupil"]) != 1):
            raise ValueError("Expected all 109 rolling targets, including one mortality and one pupil target")
        self.heads = nn.ModuleDict({group: nn.Linear(NETWORK["width"], 3 if group == "pupil" else len(indices))
                                    for group, indices in self.columns.items() if indices})

    def forward(self, ids, fields, allow, landmark_h):
        z = self.encode(ids, fields, allow, landmark_h)
        return {group: head(z) for group, head in self.heads.items()}


def load_model(path, device="cpu"):
    saved = torch.load(path, map_location="cpu", weights_only=True)
    model_format = saved.get("format")
    if model_format not in (ENCODER_FORMAT, MODEL_FORMAT):
        raise ValueError("File is not an exported 600-hour rolling ICU Transformer")
    contract = saved["contract"]
    with torch.random.fork_rng(devices=[]):
        model = RollingTransformer(contract, saved.get("targets", ()))
    model.load_state_dict(saved["state"], strict=True)
    return model.to(device).eval(), contract


def batch_terms(model, batch, device, validation=False):
    inputs = pack_windows([row[:3] for row in batch], device)
    labels = np.stack([row[3] for row in batch])
    with torch.autocast(device_type=device.type, dtype=torch.bfloat16,
                        enabled=device.type == "cuda" and torch.cuda.is_bf16_supported()):
        scores = model(*inputs)
    dtype = torch.float64 if validation else torch.float32
    numerators, counts = {}, {}
    for group, logits in scores.items():
        target = labels[:, model.columns[group]]
        if group == "pupil":
            target = target.ravel()
        usable = np.isfinite(target)
        counts[group] = int(usable.sum())
        if not counts[group]:
            continue
        mask = torch.as_tensor(usable, device=device)
        pred = logits.float()[mask]
        values = target[usable]
        if group == "pupil":
            if not np.isin(values, (0, 1, 2)).all():
                raise ValueError("Pupil classes must be 0, 1, 2 or masked")
            y = torch.as_tensor(values, dtype=torch.long, device=device)
            loss = F.cross_entropy(pred, y, reduction="none")
        elif group in ("occurrence", "mortality"):
            y = torch.as_tensor(values, dtype=torch.float32, device=device)
            loss = F.binary_cross_entropy_with_logits(pred, y, reduction="none")
        else:
            y = torch.as_tensor(values, dtype=torch.float32, device=device)
            if group == "ratio":
                pred = pred.sigmoid()
            loss = F.smooth_l1_loss(pred, y, reduction="none")
        numerators[group] = loss.sum(dtype=dtype)
    mortality = labels[:, model.columns["mortality"]].ravel()
    valid = np.isfinite(mortality)
    if validation:
        death = scores["mortality"].float().ravel()[torch.as_tensor(valid, device=device)]
        return numerators, counts, (death.detach().cpu().numpy(), mortality[valid])
    return numerators, counts, None


def grouped_means(numerators, counts):
    """Pool binary and categorical event losses under the existing occurrence weight."""
    sums, support = dict(numerators), dict(counts)
    if support.get("pupil", 0):
        sums["occurrence"] = sums.get("occurrence", 0) + sums["pupil"]
        support["occurrence"] = support.get("occurrence", 0) + support["pupil"]
    return {group: sums[group] / support[group] for group in GROUPS if support.get(group, 0)}


def objective(terms, binding):
    means = grouped_means(*terms[:2])
    weights = {**binding["event_loss_weights"], "mortality": binding["mortality_weight"]}
    losses = [weights[group] * value for group, value in means.items() if weights[group] > 0]
    return sum(losses) if losses else None


def discrimination(scores, labels):
    order = np.argsort(-scores, kind="stable")
    labels, scores = labels[order], scores[order]
    positives = int(labels.sum())
    if not 0 < positives < len(labels):
        return None, None
    ends = np.r_[np.flatnonzero(scores[:-1] != scores[1:]) + 1, len(scores)]
    tp = np.cumsum(labels, dtype=np.float64)[ends - 1]
    recall = np.r_[0.0, tp / positives]
    fpr = np.r_[0.0, (ends - tp) / (len(labels) - positives)]
    return float(np.trapezoid(recall, fpr)), float(np.sum(np.diff(recall) * (tp / ends)))


@torch.inference_mode()
def validate(model, data, device, binding):
    model.eval()
    sums = {name: torch.zeros((), dtype=torch.float64, device=device) for name in HEAD_GROUPS}
    labels = Counter()
    risks, outcomes = [], []
    target_counts = np.zeros(len(binding["targets"]), dtype=np.int64)
    pupil_counts = np.zeros(3, dtype=np.int64)
    windows = 0
    validation_seed = binding.get("validation_seed", binding["seed"])
    for batch in data.iter_batches("validation", 0, validation_seed, **binding["batch"]):
        values, counts, (score, outcome) = batch_terms(model, batch, device, validation=True)
        observed = np.stack([row[3] for row in batch])
        target_counts += np.isfinite(observed).sum(axis=0)
        if model.columns["pupil"]:
            selected = observed[:, model.columns["pupil"][0]]
            pupil_counts += np.bincount(selected[np.isfinite(selected)].astype(np.int64), minlength=3)
        windows += len(batch)
        labels.update(counts)
        for group, value in values.items():
            sums[group] += value
        risks.append(score)
        outcomes.append(outcome)
    if not windows or not all(labels[group] for group in GROUPS):
        raise ValueError("Fixed validation requires labels in all four task groups")
    totals = {group: total.item() for group, total in sums.items()}
    means = grouped_means(totals, labels)
    losses = {group: totals[group] / labels[group] for group in HEAD_GROUPS if labels[group]}
    if not all(math.isfinite(value) for value in losses.values()):
        raise FloatingPointError("Nonfinite fixed validation loss")
    event_loss = sum(weight * means[g] for g, weight in binding["event_loss_weights"].items())
    death_labels = np.concatenate(outcomes)
    auc, ap = discrimination(np.concatenate(risks), death_labels)
    return {"validation_windows": windows, "validation_event_loss": event_loss,
            "validation_joint_loss": event_loss + binding["mortality_weight"] * means["mortality"],
            **{f"validation_{group}_loss": losses.get(group) for group in HEAD_GROUPS},
            **{f"validation_{group}_labels": int(labels[group]) for group in HEAD_GROUPS},
            "validation_classification_loss": means["occurrence"],
            "validation_classification_labels": int(labels["occurrence"] + labels["pupil"]),
            "validation_pupil_class_counts": pupil_counts.tolist(),
            "validation_target_labels": {spec["key"]: int(n) for spec, n in
                                         zip(binding["targets"], target_counts, strict=True)},
            "validation_mortality_positive": int(death_labels.sum()),
            "validation_mortality_auroc": auc, "validation_mortality_ap": ap}


def read_config(path):
    conf = json.loads(path.read_bytes())
    batch_keys = {"max_batch_size", "max_padded_tokens", "singleton_above"}
    now = {k: conf[k] for k in ("seed", "epochs", "batch", "event_loss_weights", "mortality_weight",
                               "learning_rate", "weight_decay", "clip_norm", "selection")}
    if (type(now["seed"]) is not int or not 0 <= now["seed"] < 2**63
            or type(now["epochs"]) is not int or now["epochs"] < 1
            or now["selection"] not in SELECTION or now["batch"].keys() != batch_keys
            or any(type(v) is not int or v < 1 for v in now["batch"].values())
            or set(now["event_loss_weights"]) != set(GROUPS[:-1])):
        raise ValueError("Invalid training settings or loss selection")
    nonnegative = [now["weight_decay"], *now["event_loss_weights"].values()]
    positive = [now[k] for k in ("mortality_weight", "learning_rate", "clip_norm")]
    if (not all(math.isfinite(v) and v >= 0 for v in nonnegative)
            or not any(now["event_loss_weights"].values())
            or not all(math.isfinite(v) and v > 0 for v in positive)):
        raise ValueError("Invalid optimizer values or loss weights")
    return now


def rng_state(device):
    name, values, i, cache, cached = np.random.get_state()
    return {"python": random.getstate(), "numpy": (name, values.tolist(), i, cache, cached),
            "torch_cpu": torch.get_rng_state(),
            "torch_cuda": torch.cuda.get_rng_state(device) if device.type == "cuda" else None}


def restore_rng(state, device):
    random.setstate(state["python"])
    name, values, i, cache, cached = state["numpy"]
    np.random.set_state((name, np.asarray(values, dtype=np.uint32), i, cache, cached))
    torch.set_rng_state(state["torch_cpu"])
    if device.type == "cuda":
        torch.cuda.set_rng_state(state["torch_cuda"], device)


def publish(run, history, best, binding):
    if best:
        common = {"contract": binding["contract"], "selected_epoch": best["epoch"],
                  "selection": binding["selection"]}
        full = {**common, "format": MODEL_FORMAT, "targets": binding["targets"], "state": best["state"]}
        enc = {**common, "format": ENCODER_FORMAT,
               "state": {k: v for k, v in best["state"].items() if not k.startswith("heads.")}}
        core.atomic(run / "best.pt", lambda stream: torch.save(full, stream))
        core.atomic(run / "encoder.pt", lambda stream: torch.save(enc, stream))
    core.save_json(run / "history.json", history)


def fit(model, data, device, run, binding, resume=False, checkpoint_interval=512):
    optimizer = torch.optim.AdamW(model.parameters(), lr=binding["learning_rate"], weight_decay=binding["weight_decay"])
    checkpoint = run / "latest.pt"
    start = skip = steps = 0
    history, best = [], None

    def save_cursor(epoch, skip_batches):
        payload = {"binding": binding, "epoch": epoch, "skip": skip_batches, "steps": steps,
                   "state": model.state_dict(), "optimizer": optimizer.state_dict(), "rng": rng_state(device),
                   "history": history, "best": best}
        core.atomic(checkpoint, lambda stream: torch.save(payload, stream))

    if resume and checkpoint.exists():
        saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if saved["binding"] != binding:
            raise ValueError("Checkpoint data, software or configuration differs")
        start, skip, steps = saved["epoch"], saved["skip"], saved["steps"]
        history, best = saved["history"], saved["best"]
        if not 0 <= start <= binding["epochs"] or start != len(history) or min(skip, steps) < 0 or (
                start == binding["epochs"] and skip):
            raise ValueError("Invalid saved training cursor")
        model.load_state_dict(saved["state"], strict=True)
        optimizer.load_state_dict(saved["optimizer"])
        restore_rng(saved["rng"], device)
        del saved
        publish(run, history, best, binding)
    else:
        allowed = {"run.lock", "run.json", "run.json.pending", "latest.pt.pending"} if resume else {"run.lock"}
        if any(path.name not in allowed for path in run.iterdir()):
            raise ValueError("Run directory contains results without a matching checkpoint")
        info = run / "run.json"
        if info.exists() and json.loads(info.read_bytes()) != binding:
            raise ValueError("Incomplete run uses different settings")
        core.save_json(info, binding)
        save_cursor(0, 0)

    for index in range(start, binding["epochs"]):
        model.train()
        batches = 0
        for batches, batch in enumerate(data.iter_batches("train", index, binding["seed"], **binding["batch"]), 1):
            if batches <= skip:
                continue
            optimizer.zero_grad(set_to_none=True)
            loss = objective(batch_terms(model, batch, device), binding)
            if loss is None:
                continue
            if not torch.isfinite(loss).item():
                raise FloatingPointError("Nonfinite training objective")
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), binding["clip_norm"], error_if_nonfinite=True)
            optimizer.step()
            steps += 1
            if steps % checkpoint_interval == 0:
                save_cursor(index, batches)
                print(json.dumps({"epoch": index + 1, "steps": steps, "batch_loss": loss.item()}), flush=True)
        if not batches or skip > batches:
            raise ValueError("Invalid frozen sampling replay")
        skip = 0
        result = {"epoch": index + 1, "steps": steps, **validate(model, data, device, binding)}
        value = result[SELECTION[binding["selection"]]]
        if value is None:
            raise ValueError("The selected validation metric is undefined")
        rank = -value if binding["selection"] == "mortality_ap" else value
        history.append(result)
        improved = best is None or rank < best["rank"]
        if improved:
            best = {"epoch": index + 1, "rank": rank, "state": core.cpu_state(model.state_dict())}
        save_cursor(index + 1, 0)
        publish(run, history, best if improved else None, binding)
        print(json.dumps(result, allow_nan=False), flush=True)


def verify_target_definition(data, definition):
    from targets import load_targets

    current = digest(definition)
    if current != data.manifest.get("target_definition_sha256"):
        raise ValueError("targets.json SHA-256 differs from the prepared label definition. "
                         "Rebuild the prepared data or restore the matching targets.json.")
    columns = []
    for spec in load_targets(definition, data.vocabulary):
        row = asdict(spec)
        row["concepts"] = list(spec.concepts)
        columns.append(row)
    if digest(definition) != current:
        raise ValueError("targets.json changed during the startup check.")
    if len(columns) != TARGET_COUNT or columns != data.target_specs:
        raise ValueError("Prepared label columns differ from targets.json in definition or order. "
                         "Rebuild the prepared data.")
    return current


def prepare(prepared, config, device=None):
    from dataset import RollingData

    data = RollingData(prepared)
    target_sha = verify_target_definition(data, HERE / "targets.json")
    binding = read_config(config)
    if device is None or device.type == "cuda":
        device = core.configure(binding["seed"])
    else:
        torch.manual_seed(binding["seed"])
        torch.set_num_threads(2)
    contract = make_contract(data)
    binding.update(contract=contract, targets=data.target_specs, target_scaling=data.target_scaling,
                   validation_seed=data.manifest["fixed_validation_seed"],
                   initialization="seeded_from_scratch",
                   source_archive_sha256=SOURCE["archive_sha256"],
                   source_files_sha256={"targets.json": target_sha, **{
                       name: digest(HERE / name) for name in
                       ("train_rolling.py", "dataset.py", "targets.py", "reference/source.json")}},
                   environment={"torch": str(torch.__version__), "numpy": np.__version__,
                                "cuda": torch.version.cuda,
                                "device": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
                                "bf16": device.type == "cuda" and torch.cuda.is_bf16_supported()})
    return RollingTransformer(contract, binding["targets"]).to(device), data, device, binding


def same_state(left, right):
    if isinstance(left, torch.Tensor):
        return isinstance(right, torch.Tensor) and left.dtype == right.dtype and torch.equal(left, right)
    if isinstance(left, dict):
        return isinstance(right, dict) and left.keys() == right.keys() and all(
            same_state(value, right[key]) for key, value in left.items())
    if isinstance(left, (list, tuple)):
        return type(left) is type(right) and len(left) == len(right) and all(
            same_state(x, y) for x, y in zip(left, right))
    return left == right


class MockInterruption(RuntimeError):
    pass


class SmokeWindows:
    def __init__(self, records, death_only, interrupt=False):
        self.records = records
        self.death_only = death_only
        self.interrupt = interrupt

    def iter_batches(self, split, epoch, seed, **limits):
        yield self.records
        if split == "train":
            if self.interrupt:
                raise MockInterruption
            yield self.death_only


def smoke_resume(model, records, death_only, device, binding):
    windows = SmokeWindows(records, death_only)
    rng = rng_state(device)
    settings = {**binding, "epochs": 1, "selection": "event_loss", "purpose": "temporary_smoke"}
    with TemporaryDirectory(dir=HERE, prefix="rolling_check_") as scratch, redirect_stdout(io.StringIO()):
        continuous, interrupted = (Path(scratch) / name for name in ("continuous", "interrupted"))
        continuous.mkdir()
        interrupted.mkdir()
        fit(deepcopy(model), windows, device, continuous, settings, checkpoint_interval=1)
        restore_rng(rng, device)
        try:
            fit(deepcopy(model), SmokeWindows(records, death_only, interrupt=True), device, interrupted,
                settings, checkpoint_interval=1)
        except MockInterruption:
            pass
        else:
            raise RuntimeError("Temporary interruption did not run")
        old = torch.load(interrupted / "latest.pt", weights_only=True, map_location="cpu")
        if (old["epoch"], old["skip"], old["steps"]) != (0, 1, 1):
            raise ValueError("Wrong intermediate saved cursor")
        fit(deepcopy(model), windows, device, interrupted, settings, resume=True, checkpoint_interval=1)
        expected = torch.load(continuous / "latest.pt", weights_only=True, map_location="cpu")
        actual = torch.load(interrupted / "latest.pt", weights_only=True, map_location="cpu")
        if (actual["epoch"], actual["skip"], actual["steps"]) != (1, 0, 2) or not same_state(expected, actual):
            raise ValueError("Temporary resumed training differs from continuous training")

        from dataset import fields_at
        from inference import encode_events, encode_prepared, make_window

        full, contract = load_model(interrupted / "best.pt")
        packed_encoder, _ = load_model(interrupted / "encoder.pt")
        code = contract["vocabulary"][0]
        events = [{"concept": code, "occurred_s": 1, "recorded_s": 2, "value": None},
                  {"concept": code, "occurred_s": 3, "recorded_s": 6 * SECONDS + 1, "value": None}]
        record = {"window_id": "synthetic-first", "landmark_h": 6, "events": events}
        clock = CAP_H * SECONDS
        left = clock - LOOKBACK_H * SECONDS
        late_times = [(left - 1, left), (left, left), (clock - 1, clock + 1),
                      (clock, clock), (clock + 1, clock + 1)]
        late = {"window_id": "synthetic-last", "landmark_h": CAP_H, "events": [
            {"concept": code, "occurred_s": occurred, "recorded_s": recorded, "value": None}
            for occurred, recorded in late_times]}
        samples = [record, late, {"window_id": "synthetic-empty", "landmark_h": CAP_H, "events": []}]
        windows = [make_window(row["events"], row["landmark_h"], contract) for row in samples]
        occurred, recorded = np.asarray(late_times, dtype=np.int64).T
        expected_ids, expected_fields = fields_at(occurred, recorded, np.zeros(len(late_times), dtype=np.int64),
                                                   np.full(len(late_times), np.nan), clock,
                                                   np.zeros(1), np.full(1, np.nan))
        np.testing.assert_array_equal(windows[1][0], expected_ids)
        np.testing.assert_array_equal(windows[1][1], expected_fields)
        outputs = encode_prepared(packed_encoder, windows)
        original = encode_events(full, contract, events, 6, predict_mortality=True)
        if ([len(row["embedding"]) for row in outputs] != [128, 128, 128]
                or [row["visible_events"] for row in outputs] != [1, 2, 0]
                or not 0 <= original["hospital_mortality_score"] <= 1):
            raise ValueError("CPU encoder or full-model inference mismatch")
        np.testing.assert_allclose(outputs[0]["embedding"], original["embedding"], rtol=2e-5, atol=2e-5)
        json_path = Path(scratch) / "single.json"
        lines_path = Path(scratch) / "batch.jsonl"
        json_path.write_text(json.dumps(record), encoding="utf-8")
        lines_path.write_text("".join(json.dumps(row) + "\n" for row in samples), encoding="utf-8")
        runner = [sys.executable, "-B", str(HERE / "inference.py"), "--device", "cpu"]
        single = json.loads(subprocess.check_output(runner + [
            "--encoder", str(interrupted / "best.pt"), "--input", str(json_path), "--mortality"]))
        batch = [json.loads(line) for line in subprocess.check_output(runner + [
            "--encoder", str(interrupted / "encoder.pt"), "--input", str(lines_path), "--batch"]).splitlines()]
        np.testing.assert_allclose(single["embedding"], original["embedding"], rtol=2e-5, atol=2e-5)
        if [row["window_id"] for row in batch] != [row["window_id"] for row in samples]:
            raise ValueError("Batch inference did not preserve input IDs")
        for actual, expected in zip(batch, outputs, strict=True):
            np.testing.assert_allclose(actual["embedding"], expected["embedding"], rtol=2e-5, atol=2e-5)
    return {"optimizer_and_rng_replayed_exactly": True, "synthetic_inference_widths": [128, 128, 128],
            "synthetic_dual_clock_visibility": [1, 2, 0], "checked_inference_landmarks_h": [6, CAP_H, CAP_H],
            "late_window_matches_training_fields": True, "single_and_padded_batch_cli": True}


def smoke(prepared, config):
    from targets import load_targets

    binding = read_config(config)
    device = core.configure(binding["seed"])
    vocab, index, edges = reference_model.load_ontology()
    specs = [asdict(target) for target in load_targets(HERE / "targets.json", vocab)]
    data = SimpleNamespace(vocabulary=vocab, scaling={}, manifest_digest="synthetic")
    contract = make_contract(data)
    binding.update(contract=contract, targets=specs)
    with torch.random.fork_rng(devices=[]):
        expected = reference_model.GraphTransformer("baseline", index, edges, **NETWORK).state_dict()
    model = RollingTransformer(contract, specs).to(device)
    encoder_state = {key: tensor.cpu() for key, tensor in model.state_dict().items() if not key.startswith("heads.")}
    expected_encoder = {key: value for key, value in expected.items() if not key.startswith(core.HEADS)}
    if not same_state(encoder_state, expected_encoder):
        raise ValueError("Random initialization differs in the shared attached backbone")

    rows = []
    for j, hour in enumerate((6, CAP_H)):
        labels = np.full(len(specs), float(j), dtype=np.float32)
        tokens = np.arange(2, j + 4)
        fields = np.zeros((len(tokens), 4), dtype=np.float32)
        rows.append((tokens, fields, hour, labels))
    only_mortality = np.full(len(specs), np.nan, dtype=np.float32)
    only_mortality[model.columns["mortality"][0]] = 1
    death_only = [(*rows[0][:3], only_mortality)]
    loss = objective(batch_terms(model, death_only, device), binding)
    loss.backward()
    if (model.heads["mortality"].weight.grad is None or not model.heads["mortality"].weight.grad.abs().sum().item()
            or any(head.weight.grad is not None for g, head in model.heads.items() if g != "mortality")
            or model.blocks[0].qkv.weight.grad is None):
        raise ValueError("Death-only supervision did not update the intended paths")
    model.zero_grad(set_to_none=True)

    pupil_col = model.columns["pupil"][0]
    unmeasured = np.full(len(specs), np.nan, dtype=np.float32)
    unmeasured[pupil_col] = 2
    pupil_only = (*rows[1][:3], unmeasured)
    dedicated = [pupil_only, *death_only]
    terms = batch_terms(model, dedicated, device)
    if terms[1]["pupil"] != 1 or terms[1]["occurrence"] != 0 or terms[1]["mortality"] != 1:
        raise ValueError("Pupil class 2 or the masked short window is counted incorrectly")
    means = grouped_means(*terms[:2])
    if not torch.equal(means["occurrence"], terms[0]["pupil"]):
        raise ValueError("Pupil-only cross entropy was not included in event classification")
    with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.bfloat16,
                                        enabled=torch.cuda.is_bf16_supported()):
        pupil_logits = model(*pack_windows([row[:3] for row in dedicated], device))["pupil"]
    expected_ce = F.cross_entropy(pupil_logits[:1].float(), torch.tensor([2], device=device))
    torch.testing.assert_close(terms[0]["pupil"], expected_ce)
    objective(terms, binding).backward()
    if (model.heads["pupil"].weight.grad is None or not model.heads["pupil"].weight.grad.abs().sum().item()
            or model.heads["occurrence"].weight.grad is not None):
        raise ValueError("Pupil-only loss must reach the three-class head separately")
    model.zero_grad(set_to_none=True)
    validation_rows = [*rows, *dedicated]
    trial = validate(model, SmokeWindows(validation_rows, death_only), device, binding)
    if trial["validation_pupil_class_counts"] != [1, 1, 1] or trial["validation_pupil_labels"] != 3:
        raise ValueError("Validation counts must distinguish all three classes and exclude the masked pupil")
    model.train()

    manifest_path = prepared / "manifest.json" if prepared is not None else None
    required_length = 2048
    if manifest_path is not None:
        manifest = json.loads(manifest_path.read_bytes())
        required_length = max(required_length, *manifest["max_input_events"].values())
    long_record = (np.full(required_length, 2, dtype=np.int64),
                   np.zeros((required_length, 4), dtype=np.float32), CAP_H, rows[1][3])
    stress = objective(batch_terms(model, [long_record], device), binding)
    if not torch.isfinite(stress).item():
        raise FloatingPointError("Long CPU/GPU window produced nonfinite loss")
    stress.backward()
    model.zero_grad(set_to_none=True)
    summary = {"status": "passed", "device": torch.cuda.get_device_name(device),
               "training_epochs": binding["epochs"], "landmark_count": len(LANDMARKS),
               "latest_landmark_h": CAP_H, "lookback_h": LOOKBACK_H,
               "prediction_horizon_h": HORIZON_H, "extraction_cap_h": EXTRACTION_H,
               "synthetic_only": prepared is None,
               "started_formal_training": False, "backbone_init_exact": True,
               "death_only_backward": True, "longest_synthetic_input_tokens": required_length,
               "pupil_head_logits": model.heads["pupil"].out_features,
               "pupil_class2_cross_entropy_checked": True,
               "synthetic_pupil_class_counts": trial["validation_pupil_class_counts"],
               "masked_pupil_row_excluded": True,
               **smoke_resume(model, validation_rows, death_only, device, binding)}
    if manifest_path is not None:
        actual_model, actual_data, _, actual_binding = prepare(prepared, config, device)
        lengths, counts = {}, {}
        for split in ("train", "validation"):
            seed = actual_binding["validation_seed"] if split == "validation" else actual_binding["seed"]
            batches = list(islice(actual_data.iter_batches(split, 0, seed, **actual_binding["batch"]), 2))
            if not batches:
                raise ValueError(f"Prepared split contains no {split} windows")
            lengths[split] = [len(batch) for batch in batches]
            with torch.no_grad():
                counts[split] = dict(sum((Counter(batch_terms(actual_model, batch, device, True)[1])
                                          for batch in batches), Counter()))
        summary.update(prepared_manifest_sha256=actual_data.manifest_digest,
                       verified_target_definition_sha256=actual_binding["source_files_sha256"]["targets.json"],
                       verified_target_columns=len(actual_binding["targets"]),
                       training_entry_sha256=actual_binding["source_files_sha256"]["train_rolling.py"],
                       checked_prepared_batch_sizes=lengths, checked_prepared_label_counts=counts)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepared", type=Path, default=DEFAULT_PREPARED)
    parser.add_argument("--run-dir", type=Path, default=HERE / "runs/rolling_event_transformer")
    parser.add_argument("--config", type=Path, default=HERE / "training.json")
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--start", action="store_true", help="Explicitly start the formal training run")
    action.add_argument("--smoke", action="store_true", help="Check the prepared data and run temporary GPU checks")
    parser.add_argument("--synthetic-only", action="store_true", help="Skip prepared data checks in smoke mode")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if args.synthetic_only and not args.smoke:
        parser.error("--synthetic-only requires --smoke")
    if args.smoke:
        if args.resume:
            parser.error("--resume requires --start")
        prepared = None if args.synthetic_only else args.prepared
        if prepared is not None and not (prepared / "manifest.json").is_file():
            parser.error(f"Prepared data manifest not found: {prepared / 'manifest.json'}")
        print(json.dumps(smoke(prepared, args.config), allow_nan=False, indent=2))
        return
    run = args.run_dir.resolve()
    if args.resume and not run.is_dir():
        raise FileNotFoundError("The requested continuation run does not exist")
    model, data, device, binding = prepare(args.prepared, args.config)
    if not args.resume:
        run.mkdir(parents=True, exist_ok=False)
    with core.exclusive_run(run):
        fit(model, data, device, run, binding, resume=args.resume)


if __name__ == "__main__":
    main()
