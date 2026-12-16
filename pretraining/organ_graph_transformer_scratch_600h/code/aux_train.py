"""Joint fine-tuning of the frozen-data organ GNN and its hospital mortality head."""

import json
import math
import random

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from gnn import ARM, EVENT_ENCODER, LANDMARK_INPUT, OrganAttentionGNN
from model import load_ontology
import reference_train as core


class MortalityGNN(OrganAttentionGNN):
    def forward(self, ids, fields, allow, landmark_h):
        z = self.encode(ids, fields, allow, landmark_h)
        return self.occurrence(z), self.numeric(z), self.abnormal_proportion(z), self.mortality(z).squeeze(-1)


def warm_start(best_path, data, device):
    """Strictly restore the original network first, then initialize one new head."""
    source = torch.load(best_path, map_location="cpu", weights_only=True)
    vocab, index, edges = load_ontology()
    contract = core.make_contract(data, ARM, index, edges)
    contract.update(landmark_input=dict(LANDMARK_INPUT), event_encoder=dict(EVENT_ENCODER))
    if source["selected_epoch"] != 50 or source["contract"] != contract or list(data.vocabulary) != vocab:
        raise ValueError("Warm-start checkpoint and frozen organ GNN protocol differ")
    model = MortalityGNN(index, edges, **contract["config"])
    model.load_state_dict(source["state"], strict=True)
    if not torch.equal(model.organs.organ_index, index) or not torch.equal(model.organs.prior[1:, 1:], edges):
        raise ValueError("Warm-start checkpoint and frozen organ graph differ")
    model.mortality = nn.Linear(contract["embedding_width"], 1)
    return model.to(device), contract


def batch_terms(model, batch, device, validation=False):
    """Reuse the three event losses and compute mortality from the same forward pass."""
    death_logits = None

    def forward_events(*inputs):
        nonlocal death_logits
        occurrence, values, proportions, death_logits = model(*inputs)
        return occurrence, values, proportions

    event_terms = core.batch_terms(forward_events, batch, device, validation=validation)
    mask = torch.as_tensor([row[8] for row in batch], dtype=torch.bool, device=device)
    target = torch.as_tensor([row[7] for row in batch], dtype=torch.float32, device=device)[mask]
    scores = death_logits.float()[mask]
    dtype = torch.float64 if validation else torch.float32
    death_total = (F.binary_cross_entropy_with_logits(scores, target, reduction="none").sum(dtype=dtype)
                   if target.numel() else scores.new_zeros((), dtype=dtype))
    return (*event_terms, death_total, mask.sum()), scores.detach(), target.detach()


def objective(terms, mortality_weight):
    loss = core.objective(terms[:6])
    if mortality_weight:
        loss = loss + mortality_weight * terms[6] / terms[7].clamp_min(1)
    return loss


def discrimination(scores, labels):
    """Tied logits share one threshold. AP is the stepwise precision-recall integral."""
    order = np.argsort(-scores, kind="stable")
    labels = labels[order]
    positives = int(labels.sum())
    if not 0 < positives < len(labels):
        return None, None
    ranked = scores[order]
    ends = np.r_[np.flatnonzero(ranked[:-1] != ranked[1:]) + 1, len(ranked)]
    tp = np.cumsum(labels, dtype=np.float64)[ends - 1]
    recall = np.r_[0.0, tp / positives]
    fpr = np.r_[0.0, (ends - tp) / (len(labels) - positives)]
    auc = np.trapezoid(recall, fpr)
    ap = np.sum(np.diff(recall) * (tp / ends))
    return float(auc), float(ap)


@torch.inference_mode()
def validate(model, data, device, seed, batch_config, mortality_weight):
    model.eval()
    totals = torch.zeros(8, dtype=torch.float64, device=device)
    labels, scores = [], []
    windows = 0
    for batch in data.iter_batches("validation", 0, seed, **batch_config):
        terms, scored, actual = batch_terms(model, batch, device, validation=True)
        totals += torch.stack(terms)
        labels.append(actual)
        scores.append(scored)
        windows += len(batch)
    raw = totals.tolist()
    if not windows or not all(math.isfinite(v) for v in raw) or min(raw[1::2]) <= 0:
        raise ValueError("Fixed validation requires finite losses and observed labels for all tasks")

    metrics = {"validation_windows": windows}
    for i, name in enumerate(core.TASKS):
        metrics[f"validation_{name}_loss"] = raw[2 * i] / raw[2 * i + 1]
        metrics[f"validation_{name}_labels"] = int(raw[2 * i + 1])
    event_loss = sum(w * metrics[f"validation_{name}_loss"]
                     for name, w in zip(core.TASKS, core.LOSS_WEIGHTS, strict=True))
    y = torch.cat(labels).cpu().numpy()
    train_mortality = mortality_weight > 0
    death_loss = raw[6] / raw[7] if train_mortality else None
    auc, ap = discrimination(torch.cat(scores).cpu().numpy(), y) if train_mortality else (None, None)
    metrics.update(validation_loss=event_loss, validation_event_loss=event_loss,
                   validation_joint_loss=event_loss + mortality_weight * (death_loss or 0.0),
                   validation_mortality_labels=int(raw[7]), validation_mortality_positive=int(y.sum()),
                   validation_mortality_loss=death_loss, validation_mortality_auroc=auc,
                   validation_mortality_ap=ap, mortality_objective_enabled=train_mortality)
    return metrics


def get_rng(device):
    kind, keys, position, has_gauss, cached = np.random.get_state()
    return {"python": random.getstate(), "numpy": [kind, keys.tolist(), position, has_gauss, cached],
            "torch_cpu": torch.get_rng_state(),
            "torch_device": torch.cuda.get_rng_state(device) if device.type == "cuda" else None}


def set_rng(state, device):
    random.setstate(state["python"])
    kind, keys, position, has_gauss, cached = state["numpy"]
    np.random.set_state((kind, np.asarray(keys, dtype=np.uint32), position, has_gauss, cached))
    torch.set_rng_state(state["torch_cpu"])
    if device.type == "cuda":
        torch.cuda.set_rng_state(state["torch_device"], device)


def publish(run, history, best, contract, binding):
    if best is not None:
        provenance = {"source_epoch": binding["offset_epoch"], "additional_epoch": best["additional_epoch"],
                      "mortality_weight": binding["mortality_weight"], "selection": "validation_event_loss"}
        header = {"contract": contract, "selected_epoch": best["epoch"], "provenance": provenance}
        core.atomic(run / "best.pt", lambda stream: torch.save({**header, "state": best["state"]}, stream))
        heads = (*core.HEADS, "mortality.")
        features = {k: v for k, v in best["state"].items() if not k.startswith(heads)}
        payload = {**header, "format": core.ENCODER_FORMAT, "state": features}
        core.atomic(run / "encoder.pt", lambda stream: torch.save(payload, stream))
    core.save_json(run / "history.json", history)


def fit(model, data, device, contract, run, binding, resume=False):
    """Run within an exclusively locked, fresh or explicitly resumed output directory."""
    epochs = binding["epochs"]
    offset = binding["offset_epoch"]
    weight = binding["mortality_weight"]
    interval = binding.get("checkpoint_interval", 512)
    if (epochs < 1 or interval < 1 or offset != 50 or not math.isfinite(weight) or weight < 0
            or not math.isfinite(binding["learning_rate"]) or binding["learning_rate"] <= 0):
        raise ValueError("Invalid continuation schedule, learning rate or mortality weight")
    optimizer = torch.optim.AdamW(model.parameters(), lr=binding["learning_rate"], weight_decay=binding["weight_decay"])
    checkpoint = run / "latest.pt"
    schedule = run / "run.json"
    history, best = [], None
    start = skip = steps = 0

    def save_cursor(epoch_index, skip_batches):
        state = {"binding": binding, "contract": contract, "epoch": epoch_index, "skip": skip_batches,
                 "steps": steps, "state": model.state_dict(), "optimizer": optimizer.state_dict(),
                 "rng": get_rng(device), "history": history, "best": best}
        core.atomic(checkpoint, lambda stream: torch.save(state, stream))

    if resume and checkpoint.is_file():
        ck = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if ck["binding"] != binding or ck["contract"] != contract:
            raise ValueError("Stored source, code, environment or training protocol changed")
        model.load_state_dict(ck["state"], strict=True)
        optimizer.load_state_dict(ck["optimizer"])
        set_rng(ck["rng"], device)
        start, skip, steps = ck["epoch"], ck["skip"], ck["steps"]
        history, best = ck["history"], ck["best"]
        if not 0 <= start <= epochs or start != len(history) or skip < 0 or steps < 0 or (start == epochs and skip):
            raise ValueError("Inconsistent continuation cursor")
        del ck
        core.save_json(schedule, binding)
        publish(run, history, best, contract, binding)
    else:
        allowed = {"run.lock"}
        if resume:
            allowed.update({"run.json", "run.json.pending", "latest.pt.pending"})
        if any(path.name not in allowed for path in run.iterdir()):
            raise ValueError("Existing files without a matching resume checkpoint")
        if schedule.exists() and json.loads(schedule.read_bytes()) != binding:
            raise ValueError("Incomplete run used a different protocol")
        core.save_json(schedule, binding)
        save_cursor(0, 0)

    for index in range(start, epochs):
        model.train()
        batches = 0
        stream = data.iter_batches("train", offset + index, binding["seed"], **binding["batch"])
        for batches, batch in enumerate(stream, 1):
            if batches <= skip:
                continue
            optimizer.zero_grad(set_to_none=True)
            terms, _, _ = batch_terms(model, batch, device)
            loss = objective(terms, weight)
            if not torch.isfinite(loss).item():
                raise FloatingPointError("Nonfinite training loss")
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), binding["clip_norm"], error_if_nonfinite=True)
            optimizer.step()
            steps += 1
            if steps % interval == 0:
                save_cursor(index, batches)
                print(json.dumps({"epoch": offset + index + 1, "steps": steps,
                                  "batch_loss": loss.detach().item()}), flush=True)
        if not batches or skip > batches:
            raise ValueError("Invalid training split or replay cursor")
        skip = 0
        metrics = validate(model, data, device, binding["seed"], binding["batch"], weight)
        record = {"epoch": offset + index + 1, "additional_epoch": index + 1, "steps": steps, **metrics}
        history.append(record)
        improved = best is None or metrics["validation_event_loss"] < best["loss"]
        if improved:
            best = {"epoch": record["epoch"], "additional_epoch": index + 1, "loss": metrics["validation_event_loss"],
                    "state": core.cpu_state(model.state_dict())}
        save_cursor(index + 1, 0)
        publish(run, history, best if improved else None, contract, binding)
        print(json.dumps(record, allow_nan=False), flush=True)
