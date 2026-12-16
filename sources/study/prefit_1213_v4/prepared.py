"""Publish/check a fitting-input index and load verified feature matrices without fitting."""
from __future__ import annotations

import argparse
import platform
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).absolute().parent))
from common import digest, json_bytes, local, output, publish_bytes, read_json, require, setup

setup()

import numpy as np
import scipy
import sklearn

from model_input import PreparedInput, input_stamp, model_parts


ENTRY = "prefit_1213_v4/prefit_manifest.json"
ENTRY_SHA = "prefit_1213_v4/checks/prefit_manifest.sha256"
POLICY = "prefit_1213_v4/policy.json"
DATA_RECEIPT = "prefit_1213_v4/checks/data_receipt.json"
SYNTHETIC_RECEIPT = "prefit_1213_v4/checks/synthetic_acceptance.json"
CODE = ("common.py", "check_events.py", "check_tables.py", "split_layout.py", "prepare.py", "risk_core.py",
        "evaluation.py", "calibration_eval.py", "selection.py", "decision_curve.py", "model_input.py",
        "model_lock.py", "conditional_inputs.py", "frozen_inputs.py", "fit_entry.py", "synthetic_checks.py",
        "synthetic_protocol.py", "regression_checks.py", "prepared.py")


def code_hashes():
    paths = [*(f"prefit_1213_v4/{name}" for name in CODE), POLICY]
    return {path: digest(local(path)) for path in paths}


def checked_policy():
    policy = read_json(local(POLICY))
    runtime = {"python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__,
               "scikit_learn": sklearn.__version__}
    require(runtime == policy["runtime"], "Fitting runtime does not match the acceptance environment")
    for role in ("plan", "source"):
        item = policy[role]
        require(digest(local(item["path"])) == item["sha256"], f"Unexpected {role} version")
    return policy


def evidence():
    policy = checked_policy()
    d = read_json(local(DATA_RECEIPT))
    s = read_json(local(SYNTHETIC_RECEIPT))
    policy_sha = digest(local(POLICY))
    require(d["status"] == s["status"] == "PASS" and s["data_scope"] == "generated samples only"
            and s["real_feature_matrices_loaded"] is False and s["real_outcomes_loaded"] is False
            and s["real_model_lock_created"] is False, "Incomplete pre-fit evidence")
    require(policy["plan"] == d["plan"] == s["plan"] and policy["source"] == d["source"] == s["source"]
            and policy_sha == d["policy_sha256"] == s["policy_sha256"]
            and digest(local(DATA_RECEIPT)) == s["data_receipt_sha256"], "Acceptance evidence version differs")
    code = code_hashes()
    require(s["code_sha256"] == code and s["n_checks"] == len(set(s["tests"])) == len(s["tests"]),
            "Acceptance does not certify current code or contains invalid case evidence")
    verify_files(d["sha256"])
    return policy, d, s, code


def package_name(h, database):
    require(h in (12, 24) and database in {"eicu", "mimic"}, "Unknown scope")
    return f"{database}_{h}h"


def verify_files(mapping):
    for key, expected in mapping.items():
        require(digest(local(key)) == expected, f"Hash mismatch: {key}")


def compare_index(manifest, expected):
    require(isinstance(manifest, dict) and manifest.keys() == expected.keys(), "Wrong manifest fields")
    for key, value in expected.items():
        require(json_bytes(manifest[key]) == json_bytes(value), f"Manifest disagrees with evidence: {key}")


def verify_index():
    # Never trust the index to specify its own expected files or routing.
    path = local(ENTRY)
    pinned = local(ENTRY_SHA).read_text(encoding="ascii").strip()
    require(digest(path) == pinned, "Published manifest SHA-256 differs")
    manifest = read_json(path)
    compare_index(manifest, expected_index())
    return manifest


def input_links(release):
    events = {"eicu": {}, "mimic": {}}
    model_ids = ("M1", "M2", "M3")
    links = {v for k, v in release["frozen"].items() if k not in model_ids}
    for cohort_files in release["dataset"].values():
        links.update(cohort_files.values())
    for h in ("12", "24"):
        for db in ("eicu", "mimic"):
            inputs = {v: release[db][v][h] for v in ("formal", "nursing_only")} if db == "eicu" else {
                "formal": release[db][h]}
            details = {}
            for v, spec in inputs.items():
                details[v] = {k: spec[k] for k in ("shared", "expanded_candidate") if k in spec}
                links.update(details[v].values())
                if db == "eicu":
                    links.add(spec["folds"])
                    links.update(spec["embeddings"].values())
            events[db][h] = details
    links.update(("gcs_1213/expanded_mapping.json", "gcs_1213/frozen.py", "gcs_1213/encode.py", "workspace.py"))
    links.add("encoders/verification.json")
    links.add("gcs_1213/contracts/M3/event_dictionary.corrected.json")
    linked = {p: release["sha256"][p] for p in sorted(links) if p != "workspace.py"}
    linked["workspace.py"] = digest(local("workspace.py"))
    freeze = read_json(local("encoders/verification.json"))
    essential = {"encoder.pt", "release.json", "run/run.json",
                 "references/periodic/manifest.json", "references/scaling.json"}
    for model in model_ids:
        declaration = freeze[model]
        require(declaration["zip"] == release["frozen"][model], "Frozen ZIP has changed")
        linked[declaration["zip"]] = declaration["sha256"]
        for name, value in declaration["files"].items():
            if name in essential or name.endswith(".py"):
                linked[f"encoders/{model}/{name}"] = value
    return events, dict(sorted(linked.items()))


def expected_index():
    policy, d, s, code = evidence()
    release = read_json(local(d["source"]["path"]))
    events, linked = input_links(release)
    verify_files(linked)
    files = {**d["sha256"], **code}
    for k in (DATA_RECEIPT, SYNTHETIC_RECEIPT):
        files[k] = digest(local(k))
    manifest = {"state": "PREFIT_CHECKS_PASSED", "plan": d["plan"], "source": d["source"],
                "scope": "verified inputs and synthetic-only acceptance",
                "policy_sha256": d["policy_sha256"], "revalidated_reuse": d["revalidated_reuse"],
                "fit_performed": False, "mimic_performance_computed": False, "model_lock_created": False,
                "packs": d["packs"], "feature_order": d["feature_order"],
                "missing_indicator_names": d["missing_indicators"], "clinical_baseline": d["baseline_columns"],
                "eicu_matrix_name": d["eicu_matrix_name"], "eicu_default_variant": "formal",
                "mimic_embedded_versions": "generate for the locked roster only",
                "mimic_outcomes_for_post_lock_validation": {
                    "path": release["dataset"]["mimic"]["outcomes"],
                    "sha256": release["sha256"][release["dataset"]["mimic"]["outcomes"]]},
                "events_by_landmark": events, "source_linked_sha256": linked,
                "conditional_12h_expansion": "prepare both sequences only if the inherited primary is expanded",
                "first_round_command": "python -I -B -X utf8 prefit_1213_v4/fit_entry.py round1 --start-confirmed --run-id RUN",
                "frozen": release["frozen"], "synthetic_check_count": s["n_checks"],
                "sha256": dict(sorted(files.items()))}
    return manifest


def publish_index():
    import hashlib
    payload = json_bytes(expected_index())
    publish_bytes(output("prefit_manifest.json"), payload)
    publish_bytes(output("checks/prefit_manifest.sha256"), (hashlib.sha256(payload).hexdigest()+"\n").encode("ascii"))
    return verify_index()


def load_matrix(database, hour, model, variant="formal"):
    """Read accepted shared columns and bind their event/encoder/vector identity."""
    m = verify_index()
    key = package_name(hour, database)
    name_model, version = model_parts(model)
    require(version == "shared", "Expanded input requires a qualified event and embedding receipt")
    require(variant in ("formal", "nursing_only") and (database == "eicu" or variant == "formal"),
            "Unknown input variant")
    if database == "mimic":
        require(name_model == "M0", "MIMIC embeddings are generated after the joint lock")
    name = f"{variant}_{name_model}" if database == "eicu" else name_model
    columns = tuple(m["feature_order"][name_model])
    raw = tuple(c for c in columns if c == "sex" or c in m["missing_indicator_names"])
    info = m["packs"][key]
    with np.load(local(info["features"]), allow_pickle=False) as pack:
        windows = pack["window_id"]
        x = pack[name]
    with np.load(local(info["index"]), allow_pickle=False) as pack:
        index = {key: pack[key] for key in pack.files if key != "window_id"}
        np.testing.assert_array_equal(windows, pack["window_id"])
    release = read_json(local(m["source"]["path"]))
    hashes = m["source_linked_sha256"]
    vectors = encoder = None
    if name_model != "M0":
        vectors = hashes[release["eicu"][variant][str(hour)]["embeddings"][name_model]]
        encoder = hashes[m["frozen"][name_model]]
    event = hashes[m["events_by_landmark"][database][str(hour)][variant]["shared"]]
    stamp = input_stamp(database, hour, model, variant, windows, m["source"]["sha256"],
                        event, m["sha256"][info["features"]], encoder, vectors)
    for array in (windows, x, *index.values()):
        array.flags.writeable = False
    role = "development" if database == "eicu" else "external_validation"
    return PreparedInput(windows, x, columns, raw, index, role, stamp).checked(database, hour, model, variant)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Verify the published input index")
    args = parser.parse_args()
    result = verify_index() if args.check else publish_index()
    print(f"PASS {len(result['sha256'])} files; sha256={digest(local(ENTRY))}")


if __name__ == "__main__":
    main()
