"""Compare the paired random-initialization runs on their shared validation set."""
from hashlib import sha256
import json
from pathlib import Path


GRAPH = (Path(__file__).resolve().parents[2] / 'organ_graph_transformer_scratch_600h/through10/run')
REFERENCE_HASHES = {
    "run.json": "3fd38c37d96727a88238c8e871d307c1b8bf7f4622c4320b3f62ed5e61a3c847",
    "history.json": "c09a1777ef70267d9d1b95d4269fb25cbabcaa82c1c611a4be93a676cbfc1e54",
    "verification.json": "662f742e66a9af53bfab5df63568b6821f6b575732574ef14dcc9ac1b5d5f057",
}
METRICS = (
    "validation_event_loss", "validation_occurrence_loss", "validation_last_value_loss",
    "validation_abnormal_proportion_loss", "validation_joint_loss", "validation_mortality_loss",
    "validation_mortality_auroc", "validation_mortality_ap",
)
COUNTS = (
    "validation_windows", "validation_occurrence_labels", "validation_last_value_labels",
    "validation_abnormal_proportion_labels", "validation_mortality_labels", "validation_mortality_positive",
)


def reference(name):
    raw = (GRAPH / name).read_bytes()
    if sha256(raw).hexdigest() != REFERENCE_HASHES[name]:
        raise ValueError(f"Graph reference changed: {name}")
    return json.loads(raw)


def verify_protocol(baseline):
    graph = reference("run.json")
    arm_specific = {"arm", "initialization", "initial_weights_sha256", "trainable_parameters",
                    "graph_parameters", "contract", "source_code_sha256"}
    if ({k: v for k, v in baseline.items() if k not in arm_specific}
            != {k: v for k, v in graph.items() if k not in arm_specific}):
        raise ValueError("Training or validation settings differ between arms")
    if baseline["arm"] != "baseline" or graph["arm"] != "graph" or baseline["epochs"] != 10:
        raise ValueError("Expected paired baseline and graph runs at ten epochs")
    if baseline["contract"] != {**graph["contract"], "arm": "baseline",
                                 "embedding": "final layer-normalized event CLS state"}:
        raise ValueError("Model input contracts differ")
    if ({k: v for k, v in baseline["source_code_sha256"].items() if k != "compare_runs.py" and k != "train_scratch.py"}
            != {k: v for k, v in graph["source_code_sha256"].items() if k != "train_scratch.py"}):
        raise ValueError("Shared code differs")
    return graph


def compare_verified(history, verification):
    if verification["status"] != "passed" or not verification["fixed_validation_exact"]:
        raise ValueError("Fixed validation was not independently replayed")
    if [row["epoch"] for row in history] != list(range(1, 11)):
        raise ValueError("Expected ten completed epochs for both arms")
    best = min(history, key=lambda row: (row["validation_event_loss"], row["epoch"]))
    if verification["selected"] != best or verification["final"] != history[-1]:
        raise ValueError("Selection does not match the verified run")
    return best


def compare_metrics(graph, baseline):
    if any(graph[key] != baseline[key] for key in COUNTS):
        raise ValueError("Fixed validation label counts differ between arms")
    return {
        "graph_epoch": graph["epoch"], "baseline_epoch": baseline["epoch"],
        "graph": {key: graph[key] for key in METRICS},
        "baseline": {key: baseline[key] for key in METRICS},
        "baseline_minus_graph": {key: baseline[key] - graph[key] for key in METRICS},
    }


def compare_completed(run):
    graph_verification = reference("verification.json")
    graph_history = reference("history.json")
    baseline_config = json.loads((run / "run.json").read_bytes())
    verify_protocol(baseline_config)
    baseline_verification = json.loads((run / "verification.json").read_bytes())
    baseline_history = json.loads((run / "history.json").read_bytes())
    best_graph = compare_verified(graph_history, graph_verification)
    best_baseline = compare_verified(baseline_history, baseline_verification)
    if [row["steps"] for row in graph_history] != [row["steps"] for row in baseline_history]:
        raise ValueError("The number of training batches differs")
    return {
        "status": "passed", "selection": baseline_config["selection"],
        "graph_reference": str(GRAPH), "graph_reference_sha256": REFERENCE_HASHES,
        "baseline_run": str(run.resolve()), "seed": baseline_config["seed"],
        "single_seed_fixed_validation": True,
        "validation_counts": {key: best_graph[key] for key in COUNTS},
        "matched_optimizer_steps": graph_history[-1]["steps"],
        "trainable_parameters": {"graph": baseline_config["graph_parameters"],
                                 "baseline": baseline_config["trainable_parameters"]},
        "selected": compare_metrics(best_graph, best_baseline),
        "by_epoch": [compare_metrics(graph, baseline) for graph, baseline in
                     zip(graph_history, baseline_history, strict=True)],
    }
