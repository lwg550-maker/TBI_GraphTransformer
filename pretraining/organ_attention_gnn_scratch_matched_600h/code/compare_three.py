"""Verify and compare the completed three-arm eICU experiment."""
from hashlib import sha256
import json
from pathlib import Path

import compare_runs as paired
from gnn import ARM, EVENT_ENCODER, LANDMARK_INPUT


EVENT = (Path(__file__).resolve().parents[2] / 'event_transformer_scratch_matched_600h/run')
EVENT_HASHES = {
    "run.json": "86e565b2a3a6cd2a7e0cb7d47a32779ff3def286faf7cd639fdd136eb0603bb4",
    "history.json": "6841e84b9a1fe1ce93f725fdbf53d56e9a6274eba0ffeff1411adc850e7236da",
    "verification.json": "ac746797851e79af768d7aae5aedbfc8aa61b3304b033fd3d34a53233a846050",
}


def event_reference(name):
    raw = (EVENT / name).read_bytes()
    if sha256(raw).hexdigest() != EVENT_HASHES[name]:
        raise ValueError(f"Event Transformer reference changed: {name}")
    return json.loads(raw)


def verify_protocol(gnn):
    graph = paired.verify_protocol(event_reference("run.json"))
    model_fields = {"arm", "initialization", "initial_weights_sha256", "trainable_parameters",
                    "contract", "source_code_sha256"}
    if ({k: v for k, v in gnn.items() if k not in model_fields}
            != {k: v for k, v in graph.items() if k not in model_fields}):
        raise ValueError("The GNN uses a different training or validation schedule")
    expected = {**graph["contract"], "arm": ARM, "event_encoder": EVENT_ENCODER, "landmark_input": LANDMARK_INPUT}
    if gnn["arm"] != ARM or gnn["contract"] != expected:
        raise ValueError("The GNN uses a different input or organ graph contract")
    shared = {k: v for k, v in graph["source_code_sha256"].items() if k != "train_scratch.py"}
    if any(gnn["source_code_sha256"][k] != v for k, v in shared.items()):
        raise ValueError("The shared data or model implementation differs")


def compare_rows(rows):
    counts = {tuple(row[key] for key in paired.COUNTS) for row in rows.values()}
    if len(counts) != 1:
        raise ValueError("Fixed validation label counts differ")
    return {arm: {key: row[key] for key in ("epoch", *paired.METRICS)} for arm, row in rows.items()}


def compare_completed(run):
    def gnn_file(name):
        return json.loads((run / name).read_bytes())

    config = gnn_file("run.json")
    verify_protocol(config)
    readers = {"organ_graph_transformer": paired.reference, "event_transformer": event_reference,
               "organ_attention_gnn": gnn_file}
    histories = {arm: read("history.json") for arm, read in readers.items()}
    selected = {arm: paired.compare_verified(histories[arm], read("verification.json"))
                for arm, read in readers.items()}
    steps = {tuple(row["steps"] for row in history) for history in histories.values()}
    if len(steps) != 1:
        raise ValueError("The number of optimizer updates differs")
    last = {arm: history[-1] for arm, history in histories.items()}
    baseline = event_reference("run.json")
    return {
        "status": "passed", "seed": config["seed"], "selection": config["selection"],
        "validation_counts": {key: selected["organ_attention_gnn"][key] for key in paired.COUNTS},
        "matched_optimizer_steps": last["organ_attention_gnn"]["steps"],
        "source_runs": {"organ_graph_transformer": str(paired.GRAPH), "event_transformer": str(EVENT),
                        "organ_attention_gnn": str(run.resolve())},
        "reference_sha256": {"organ_graph_transformer": paired.REFERENCE_HASHES, "event_transformer": EVENT_HASHES},
        "trainable_parameters": {"organ_graph_transformer": baseline["graph_parameters"],
                                 "event_transformer": baseline["trainable_parameters"],
                                 "organ_attention_gnn": config["trainable_parameters"]},
        "selected": compare_rows(selected), "epoch10": compare_rows(last),
        "by_epoch": [compare_rows({arm: history[i] for arm, history in histories.items()}) for i in range(10)],
    }
