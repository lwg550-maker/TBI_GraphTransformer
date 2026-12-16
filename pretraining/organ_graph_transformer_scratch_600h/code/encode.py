"""Encode one ICU stay at a trained landmark from unit-normalized, dual-clock events."""

import argparse
import json
from math import isfinite
from pathlib import Path

import numpy as np
import torch

from data import LOOKBACK_H, input_fields, normalization, normalize_input
from model import pack_windows
from train import load_encoder


def make_window(events, landmark_h, contract):
    """Return IDs, fields and one landmark using events visible at that ICU time.

    Both clocks are seconds since ICU entry. A null timestamp excludes the event.
    The value is a number in the concept's canonical unit, or null.
    """
    if landmark_h not in contract["training_landmarks_h"]:
        raise ValueError("Landmark lies outside the trained set")
    if contract["lookback_h"] != LOOKBACK_H or contract["concept_offset"] != 2:
        raise ValueError("Unsupported encoder input convention")
    vocabulary = {token: i for i, token in enumerate(contract["vocabulary"])}
    clock = landmark_h * 3600
    left = max(0, clock - LOOKBACK_H * 3600)
    chosen = set()
    for e in events:
        token = e["concept"]
        t, rec = e["occurred_s"], e["recorded_s"]
        if token not in vocabulary or t is None or rec is None:
            continue
        if not isfinite(t) or not isfinite(rec) or not left <= t <= clock or rec > clock:
            continue
        value = e.get("value")
        if value is not None and (not isfinite(value) or abs(value) > np.finfo(np.float32).max):
            raise ValueError("Numeric values must be finite, representable measurements or null")
        chosen.add((t, rec, token, value))
    ordered = sorted(chosen, key=lambda e: (e[0], e[1], e[2], e[3] is not None, e[3] or 0.))
    t = np.asarray([e[0] for e in ordered], dtype=np.float64)
    rec = np.asarray([e[1] for e in ordered], dtype=np.float64)
    ids = np.asarray([vocabulary[e[2]] for e in ordered], dtype=np.int64)
    values = np.asarray([e[3] for e in ordered], dtype=np.float32)
    x, fields = input_fields(t, rec, ids, values, clock)
    normalize_input(x, fields, *normalization(vocabulary, contract["scaling"]))
    return x, fields, landmark_h


@torch.inference_mode()
def encode_events(encoder, contract, events, landmark_h):
    if encoder.training:
        raise ValueError("Encoding requires an encoder in evaluation mode")
    device = next(encoder.parameters()).device
    window = make_window(events, landmark_h, contract)
    vector = encoder.encode(*pack_windows([window], device))[0]
    if not torch.isfinite(vector).all():
        raise FloatingPointError("Nonfinite representation")
    return {"embedding": vector.cpu().tolist(), "visible_events": len(window[0]), "landmark_h": landmark_h}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--encoder", type=Path, required=True)
    parser.add_argument("--input", type=Path, required=True, help="JSON with landmark_h and events")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = parser.parse_args()
    encoder, contract = load_encoder(args.encoder, args.device)
    packet = json.loads(args.input.read_text(encoding="utf-8"))
    result = encode_events(encoder, contract, packet["events"], packet["landmark_h"])
    print(json.dumps(result, allow_nan=False))


if __name__ == "__main__":
    main()
