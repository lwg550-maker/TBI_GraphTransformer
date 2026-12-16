"""Joint upstream training and portable encoder loading."""

import argparse
from contextlib import contextmanager
import hashlib
import json
import math
import os
from pathlib import Path
import random
import re

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from data import CAP_H, EXTRACTION_H, HORIZON_H, LANDMARKS, LOOKBACK_H
from model import GraphTransformer, load_ontology, pack_windows


ROOT = Path(__file__).resolve().parent
NETWORK = {"width": 128, "heads": 4, "blocks": 4}
HEADS = ("occurrence.", "numeric.", "abnormal_proportion.")
LOSS_WEIGHTS = (1.0, 0.25, 0.25)
TASKS = ("occurrence", "last_value", "abnormal_proportion")
ENCODER_FORMAT = "rolling_landmark_event_encoder"
LANDMARK_INPUT = {"unit": "hours_since_icu_entry", "divisor": CAP_H,
                  "transform": "linear_with_bias", "destination": "cls_before_first_attention",
                  "applications_per_window": 1}


def make_contract(data, arm, organ_index, adjacency):
    registry = ROOT / "assets" / "ontology.json"
    return {
        "arm": arm, "config": dict(NETWORK), "vocabulary": list(data.vocabulary),
        "scaling": data.scaling, "data_sha256": data.manifest_digest,
        "organ_index": organ_index.tolist(), "adjacency": adjacency.tolist(),
        "organ_names": json.loads(registry.read_bytes())["organs"], "ontology_sha256": digest(registry),
        "lookback_h": LOOKBACK_H, "training_landmarks_h": list(LANDMARKS), "prediction_horizon_h": HORIZON_H,
        "last_landmark_h": CAP_H, "extraction_cap_h": EXTRACTION_H, "landmark_input": dict(LANDMARK_INPUT),
        "field_order": ["event_age_over_72h", "available_age_over_72h", "scaled_value", "value_valid"],
        "availability": "max(occurred, recorded)", "scaled_value_clip": [-20, 20],
        "padding_id": 0, "summary_id": 1, "concept_offset": 2,
        "embedding": "final layer-normalized pooled state", "embedding_width": NETWORK["width"],
    }


def cpu_state(state):
    return {k: v.detach().to("cpu", copy=True) for k, v in state.items()}


def encoder_payload(model, contract):
    return {"format": ENCODER_FORMAT, "contract": contract,
            "state": cpu_state({k: v for k, v in model.state_dict().items() if not k.startswith(HEADS)})}


class Encoder(nn.Module):
    """Both forward and encode return one representation per window."""

    def __init__(self, network):
        super().__init__()
        self.network = network
        for head in HEADS:
            delattr(self.network, head.rstrip("."))

    def encode(self, ids, fields, allow, landmark_h):
        return self.network.encode(ids, fields, allow, landmark_h)

    forward = encode


def load_encoder(path, device="cpu"):
    payload = torch.load(path, weights_only=True, map_location="cpu")
    if payload.get("format") != ENCODER_FORMAT:
        raise ValueError("Expected an exported rolling-landmark encoder")
    contract = payload["contract"]
    if (contract.get("landmark_input") != LANDMARK_INPUT or contract.get("training_landmarks_h") != list(LANDMARKS)
            or contract.get("lookback_h") != LOOKBACK_H or contract.get("prediction_horizon_h") != HORIZON_H
            or contract.get("last_landmark_h") != CAP_H or contract.get("extraction_cap_h") != EXTRACTION_H):
        raise ValueError("Incompatible rolling landmark contract")
    index = torch.tensor(contract["organ_index"], dtype=torch.long)
    edges = torch.tensor(contract["adjacency"], dtype=torch.bool)
    if len(contract["vocabulary"]) + 2 != len(index):
        raise ValueError("Encoder vocabulary length differs from the embedding table")
    # Loading a frozen representation should preserve the caller's CPU random stream.
    with torch.random.fork_rng(devices=[]):
        network = GraphTransformer(contract["arm"], index, edges, **contract["config"])
    network.load_encoder_state(payload["state"])
    if network.organs is not None and (not torch.equal(network.organs.organ_index, index)
            or not torch.equal(network.organs.prior[1:, 1:], edges)):
        raise ValueError("Encoder weights and organ metadata differ")
    return Encoder(network).to(device).eval(), contract


def batch_terms(model, batch, device, validation=False):
    inputs = pack_windows([(row[0], row[1], row[6]) for row in batch], device)
    occ, mask, values, ratios = [torch.as_tensor(np.stack([r[i] for r in batch]), device=device)
                                 for i in (2, 3, 4, 5)]
    with torch.autocast(device_type=device.type, dtype=torch.bfloat16,
                        enabled=device.type == "cuda" and torch.cuda.is_bf16_supported()):
        logits, predictions, proportions = model(*inputs)
    dtype = torch.float64 if validation else torch.float32
    measured, observed = torch.isfinite(values), torch.isfinite(ratios)
    mask = mask.bool()
    occurrence_loss = F.binary_cross_entropy_with_logits(
        logits.float()[mask], occ.float()[mask], reduction="none")
    value_loss = F.smooth_l1_loss(predictions.float()[measured], values.float()[measured], reduction="none")
    ratio_loss = F.smooth_l1_loss(proportions.float()[observed].sigmoid(), ratios.float()[observed], reduction="none")
    return (occurrence_loss.sum(dtype=dtype), mask.sum(), value_loss.sum(dtype=dtype), measured.sum(),
            ratio_loss.sum(dtype=dtype), observed.sum())


def objective(terms):
    return sum(w * terms[2*i] / terms[2*i+1].clamp_min(1) for i, w in enumerate(LOSS_WEIGHTS))


@torch.inference_mode()
def validate(model, data, device, seed, batch_config):
    model.eval()
    n = 0
    totals = torch.zeros(6, dtype=torch.float64, device=device)
    for batch in data.iter_batches("validation", 0, seed, **batch_config):
        n += len(batch)
        totals += torch.stack(batch_terms(model, batch, device, validation=True))
    raw = totals.tolist()
    if not n or not all(math.isfinite(v) for v in raw) or min(raw[1::2]) <= 0:
        raise ValueError("Validation requires finite loss and observed labels for each task")
    metrics = {"validation_windows": n}
    means = []
    for name, total, count in zip(TASKS, raw[::2], raw[1::2], strict=True):
        means.append(total / count)
        metrics["validation_" + name + "_loss"] = means[-1]
        metrics["validation_" + name + "_labels"] = int(count)
    metrics["validation_loss"] = sum(w * loss for w, loss in zip(LOSS_WEIGHTS, means, strict=True))
    return metrics


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def atomic(path, writer):
    temp = path.with_suffix(path.suffix + ".pending")
    with temp.open("wb") as stream:
        writer(stream)
        stream.flush()
        os.fsync(stream.fileno())
    temp.replace(path)


def save_json(path, obj):
    atomic(path, lambda stream: stream.write(json.dumps(obj, indent=2, allow_nan=False).encode("utf-8")))


@contextmanager
def exclusive_run(directory):
    # Kernel-owned file locks are released even if a training process crashes.
    lock = (directory / "run.lock").open("a+b")
    try:
        if os.name == "nt":
            import msvcrt
            if lock.tell() == 0:
                lock.write(b"0")
                lock.flush()
            lock.seek(0)
            msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield
    finally:
        lock.close()


def publish(run, history, best, contract):
    if best:
        full = {"contract": contract, "state": best["state"], "selected_epoch": best["epoch"]}
        atomic(run / "best.pt", lambda f: torch.save(full, f))
        encoder = {"format": ENCODER_FORMAT, "contract": contract, "selected_epoch": best["epoch"],
                   "state": {k: v for k, v in best["state"].items() if not k.startswith(HEADS)}}
        atomic(run / "encoder.pt", lambda f: torch.save(encoder, f))
    save_json(run / "history.json", history)


def configure(seed):
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for formal training")
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    random.seed(seed)
    np.random.seed(seed % 2**32)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    return torch.device("cuda")


def fit(args, data, device, model, contract, run, binding):
    optimizer = torch.optim.AdamW(model.parameters(), lr=binding["learning_rate"], weight_decay=binding["weight_decay"])
    checkpoint = run / "latest.pt"
    history, best = [], None
    epoch = skip = steps = 0
    def save_cursor(epoch_index, skip_batches):
        payload = {"binding": binding, "epoch": epoch_index, "skip": skip_batches, "steps": steps,
                   "state": model.state_dict(), "optimizer": optimizer.state_dict(),
                   "rng_cpu": torch.get_rng_state(), "rng_cuda": torch.cuda.get_rng_state(device),
                   "history": history, "best": best}
        atomic(checkpoint, lambda f: torch.save(payload, f))

    if args.resume and checkpoint.is_file():
        ck = torch.load(checkpoint, weights_only=True, map_location="cpu")
        if ck["binding"] != binding:
            raise ValueError("Prepared data, code, settings or execution environment changed since checkpoint")
        epoch, skip, steps = ck["epoch"], ck["skip"], ck["steps"]
        model.load_state_dict(ck["state"], strict=True)
        optimizer.load_state_dict(ck["optimizer"])
        torch.set_rng_state(ck["rng_cpu"])
        torch.cuda.set_rng_state(ck["rng_cuda"], device)
        history, best = ck["history"], ck["best"]
        del ck
        publish(run, history, best, contract)
    else:
        if args.resume:
            # Interrupted before the initial checkpoint was published.
            allowed = {"run.lock", "run.json", "run.json.pending", "latest.pt.pending"}
            if any(f.name not in allowed for f in run.iterdir()):
                raise ValueError("A run with existing results is missing its resume checkpoint")
            if (run / "run.json").exists() and json.loads((run / "run.json").read_bytes()) != binding:
                raise ValueError("Initial run settings do not match the incomplete run")
        save_json(run / "run.json", binding)
        save_cursor(0, 0)

    for index in range(epoch, args.epochs):
        model.train()
        batches = 0
        for batches, batch in enumerate(data.iter_batches("train", index, args.seed, **binding["batch"]), 1):
            if batches <= skip:
                continue
            optimizer.zero_grad(set_to_none=True)
            loss = objective(batch_terms(model, batch, device))
            if not torch.isfinite(loss).item():
                raise FloatingPointError("Nonfinite training loss")
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
            steps += 1
            if steps % 512 == 0:
                save_cursor(index, batches)
                print(json.dumps({"epoch": index + 1, "steps": steps, "batch_loss": loss.detach().item()}), flush=True)
        if not batches or skip > batches:
            raise ValueError("Prepared training split or replay cursor is invalid")
        skip = 0
        metrics = validate(model, data, device, args.seed, binding["batch"])
        record = {"epoch": index + 1, "steps": steps, **metrics}
        history.append(record)
        improved = best is None or metrics["validation_loss"] < best["loss"]
        if improved:
            best = {"epoch": index + 1, "loss": metrics["validation_loss"], "state": cpu_state(model.state_dict())}
        save_cursor(index + 1, 0)
        publish(run, history, best if improved else None, contract)
        print(json.dumps(record), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepared", type=Path, required=True)
    parser.add_argument("--expected-data-sha", "--data-sha", required=True, help="SHA-256 of the reviewed prepared manifest")
    parser.add_argument("--arm", choices=("baseline", "organ", "graph"), required=True)
    parser.add_argument("--comparison", default="rolling_landmarks", help="Name shared by the three comparison arms")
    parser.add_argument("--epochs", type=int, required=True)
    parser.add_argument("--seed", type=int, default=20260926)
    parser.add_argument("--max-batch-size", type=int, default=16)
    parser.add_argument("--max-padded-tokens", type=int, default=2048)
    parser.add_argument("--singleton-above", type=int, default=768)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--authorize-training", action="store_true")
    args = parser.parse_args()
    if not args.authorize_training:
        parser.error("Formal training requires --authorize-training after code review")
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,60}", args.comparison):
        parser.error("Comparison name must use plain letters, digits, hyphens or underscores")
    if not 0 <= args.seed < 2**63 or min(args.epochs, args.max_batch_size, args.max_padded_tokens, args.singleton_above) < 1:
        parser.error("Epochs and batching limits must be positive, and seed must fit a nonnegative signed integer")

    from data import PreparedData
    data = PreparedData(args.prepared)
    if data.manifest_digest != args.expected_data_sha.lower():
        raise ValueError("Prepared manifest differs from the reviewed digest")
    vocabulary, organ_index, adjacency = load_ontology()
    if vocabulary != list(data.vocabulary):
        raise ValueError("Prepared concept indices differ from the model dictionary")
    device = configure(args.seed)
    model = GraphTransformer(args.arm, organ_index, adjacency, **NETWORK).to(device)
    contract = make_contract(data, args.arm, organ_index, adjacency)
    binding = {"arm": args.arm, "epochs": args.epochs, "seed": args.seed, "contract": contract,
               "learning_rate": 3e-4, "weight_decay": 0.01, "clip_norm": 1.0,
               "optimizer": "AdamW", "loss_weights": dict(zip(TASKS, LOSS_WEIGHTS)),
               "selection": "minimum validation_loss; earliest epoch on tie",
               "initialization": "random, shared seed",
               "batch": {"max_batch_size": args.max_batch_size, "max_padded_tokens": args.max_padded_tokens,
                         "singleton_above": args.singleton_above},
               "environment": {"torch": str(torch.__version__), "cuda": torch.version.cuda,
                               "device": torch.cuda.get_device_name(device), "bf16": torch.cuda.is_bf16_supported()},
               "source_sha256": {name: digest(ROOT / name) for name in
                                 ("train.py", "model.py", "data.py", "assets/ontology.json")}}
    comparison = ROOT / "runs" / f"{args.comparison}_seed{args.seed}"
    comparison.mkdir(parents=True, exist_ok=True)
    shared = {k: v for k, v in binding.items() if k not in ("arm", "contract")}
    shared["contract"] = {k: v for k, v in contract.items() if k != "arm"}
    with exclusive_run(comparison):
        protocol = comparison / "comparison.json"
        if protocol.exists():
            if json.loads(protocol.read_bytes()) != shared:
                raise ValueError("Comparison arms must share prepared data, code and training settings")
        else:
            save_json(protocol, shared)
    run = comparison / args.arm
    if not args.resume:
        run.mkdir(parents=True, exist_ok=False)
    with exclusive_run(run):
        fit(args, data, device, model, contract, run, binding)


if __name__ == "__main__":
    main()
