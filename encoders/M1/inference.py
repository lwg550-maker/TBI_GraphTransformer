"""Encode rolling ICU windows, with an optional in-hospital mortality score."""
import argparse
import json
from pathlib import Path
import sys

import torch


REFERENCE = Path(__file__).resolve().parent / "references/source"
sys.path.insert(0, str(REFERENCE))
from encode import make_window
from model import GraphTransformer, pack_windows
from train import LANDMARK_INPUT, NETWORK, atomic, load_encoder
from thin_window import thin_events


def load_inference_model(path, device="cpu", mortality=False):
    if not mortality:
        model, contract = load_encoder(path, device)
        if contract["arm"] != "baseline":
            raise ValueError("Expected a pure event Transformer encoder")
        return model, contract
    payload = torch.load(path, map_location="cpu", weights_only=True)
    contract = payload["contract"]
    state = payload["state"]
    if "mortality.weight" not in state:
        raise ValueError("Use run/best.pt from the continuation archive to calculate a mortality score")
    if (contract["arm"] != "baseline" or contract["config"] != NETWORK
            or contract["landmark_input"] != LANDMARK_INPUT or contract["embedding_width"] != 128):
        raise ValueError("Invalid pure event Transformer contract")
    index = torch.tensor(contract["organ_index"], dtype=torch.long)
    adjacency = torch.tensor(contract["adjacency"], dtype=torch.bool)
    with torch.random.fork_rng(devices=[]):
        model = GraphTransformer("baseline", index, adjacency, **contract["config"])
        model.mortality = torch.nn.Linear(contract["embedding_width"], 1)
    model.load_state_dict(state, strict=True)
    return model.to(device).eval(), contract


def prepare_window(packet, contract, require_id=False, thin_concepts=None):
    if not isinstance(packet, dict):
        raise ValueError("Expected a JSON object for each window")
    identifier = packet.get("window_id")
    if require_id or "window_id" in packet:
        if type(identifier) not in (str, int) or identifier == "":
            raise ValueError("window_id must be a nonempty string or an integer")
    events, landmark = packet["events"], packet["landmark_h"]
    if not isinstance(events, list) or type(landmark) is not int:
        raise ValueError("Expected an events array and an integer landmark_h")
    if thin_concepts is not None:
        events = thin_events(events, landmark, thin_concepts)
    return identifier, make_window(events, landmark, contract)


@torch.inference_mode()
def predict(model, packets, mortality):
    ids, windows = zip(*packets, strict=True)
    device = next(model.parameters()).device
    vectors = model.encode(*pack_windows(windows, device))
    if not torch.isfinite(vectors).all().item():
        raise FloatingPointError("A window produced a nonfinite representation")
    rows = []
    for identifier, window, vector in zip(ids, windows, vectors.cpu().tolist(), strict=True):
        row = {"embedding": vector, "visible_events": len(window[0]), "landmark_h": window[2]}
        if identifier is not None:
            row["window_id"] = identifier
        rows.append(row)
    if mortality:
        probabilities = model.mortality(vectors).sigmoid().flatten()
        if not torch.isfinite(probabilities).all().item():
            raise FloatingPointError("A window produced a nonfinite mortality score")
        for row, value in zip(rows, probabilities.cpu().tolist(), strict=True):
            row["hospital_mortality_score"] = value
    return rows


def predict_file(model, contract, path, mortality, thin_concepts=None):
    """Keep a bounded number of padded tokens while streaming a JSON Lines file."""
    pending, largest = [], 0
    with path.open(encoding="utf-8-sig") as lines:
        for line_number, line in enumerate(lines, start=1):
            if not line.strip():
                continue
            try:
                item = prepare_window(json.loads(line), contract, require_id=True, thin_concepts=thin_concepts)
            except (KeyError, TypeError, ValueError, OverflowError) as exc:
                raise ValueError(f"Invalid input at line {line_number}: {exc}") from exc
            length = len(item[1][0]) + 1
            if pending and (len(pending) == 16 or max(largest, length) * (len(pending) + 1) > 2048):
                yield from predict(model, pending, mortality)
                pending, largest = [], 0
            pending.append(item)
            largest = max(largest, length)
    if not pending:
        raise ValueError("Input contains no windows")
    yield from predict(model, pending, mortality)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--encoder", "--checkpoint", type=Path, required=True)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--batch", action="store_true", help="Read and write UTF-8 JSON Lines")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--mortality", action="store_true", help="Return the mortality score from best.pt")
    parser.add_argument("--thin-periodic", action="store_true", help="Thin mapped inputs with explicit event sources per window")
    args = parser.parse_args()
    if args.output and args.output.resolve() in (args.input.resolve(), args.encoder.resolve()):
        parser.error("--output must differ from the input and checkpoint")
    model, contract = load_inference_model(args.encoder, args.device, args.mortality)
    thin = None
    if args.thin_periodic:
        manifest = json.loads((Path(__file__).resolve().parent / "references/periodic/manifest.json").read_bytes())
        if manifest.get("interval_seconds") != 3600 or manifest.get("lookback_hours") != 72:
            raise ValueError("Unexpected periodic-vital input interval")
        thin = set(manifest["sampled_concepts"])
    if args.batch:
        rows = predict_file(model, contract, args.input, args.mortality, thin_concepts=thin)
    else:
        packet = json.loads(args.input.read_text(encoding="utf-8-sig"))
        rows = predict(model, [prepare_window(packet, contract, thin_concepts=thin)], args.mortality)

    def write(stream):
        for row in rows:
            line = json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n"
            stream.write(line.encode("utf-8"))

    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        atomic(args.output, write)
    else:
        write(sys.stdout.buffer)


if __name__ == "__main__":
    main()
