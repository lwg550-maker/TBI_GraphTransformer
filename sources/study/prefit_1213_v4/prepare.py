"""Compare audited matrices and splits to a read-only reconstruction."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).absolute().parent))

from common import (digest, json_bytes, local, output, publish_bytes, read_json,
                    require, setup, table)
setup()

import numpy as np
from check_events import shared_packets, audit_thinning, audit_gcs_contrast, checked_expansion
from check_tables import (BASE, MODELS, audit_train_features, cohort_data, eicu_folds,
                          numeric_matrix, saved_fold_audit, schemas, source_release,
                          validate_baseline, validate_m0)


def validate_vectors(spec, bound, views, windows, features, baseline, hour):
    visible = np.asarray([len(views[w]) for w in windows])
    for model in MODELS[1:]:
        feature = features[model]
        np.testing.assert_array_equal(feature[:, :len(BASE)], baseline)
        require(np.isfinite(feature[:, len(BASE):]).all(), "Incomplete frozen embedding")
        with np.load(bound(spec["embeddings"][model]), allow_pickle=False) as npz:
            old_windows = [str(k) for k in npz["window_id"]]
            require(len(old_windows) == len(set(old_windows)) == len(windows)
                    and set(old_windows) == set(windows) and npz["landmark_h"].item() == hour
                    and npz["embedding"].shape == (len(windows), 128)
                    and npz["visible_events"].shape == (len(windows),), "Frozen archive mismatch")
            positions = {k: i for i, k in enumerate(old_windows)}
            ix = [positions[k] for k in windows]
            np.testing.assert_array_equal(feature[:, len(BASE):].astype(np.float32), npz["embedding"][ix])
            np.testing.assert_array_equal(visible, npz["visible_events"][ix])


def base_coverage(baseline):
    return {"recent_motor_observed": int(np.isfinite(baseline[:, 2]).sum()),
            "recent_eye_observed": int(np.isfinite(baseline[:, 5]).sum())}


def eicu_views(h, sample, release, bound, order, flags, tokens, assignments, policy):
    rows, windows, y, hospitals = sample
    wset = set(windows)
    x = {"window_id": np.asarray(windows)}
    views, report, expand_rows = {}, {}, []
    for variant in policy["variants"]:
        spec = release["eicu"][variant][str(h)]
        baseline = numeric_matrix(bound(spec["baseline"]), windows, list(BASE))
        validate_baseline(baseline, rows, h)
        features = {m: numeric_matrix(bound(spec["models"][m]), windows, order[m]) for m in MODELS}
        validate_m0(features["M0"], baseline, order["M0"], flags, h)
        exclude_exam = variant == "nursing_only"
        views[variant], counts = shared_packets(bound(spec["shared"]), wset, h, tokens, exclude_exam)
        thin = audit_thinning(bound(spec["raw"]), views[variant], h, exclude_exam, tokens)
        validate_vectors(spec, bound, views[variant], windows, features, baseline, h)
        x.update({f"{variant}_{m}": a for m, a in features.items()})
        report[variant] = {"shared": counts, "thinning": thin,
                           "feature_widths": {m: len(order[m]) for m in MODELS}, **base_coverage(baseline)}
        if h == 24:
            stats, marks, mask, identities = checked_expansion(
                bound(spec["expanded_candidate"]), views[variant], set(policy["expanded_markers"]),
                windows, y, hospitals, assignments["outer_fold"])
            require(stats == policy["expected_expansion"]["eicu"], "eICU expanded coverage differs")
            if variant == "formal":
                extended = mask
                formal_extra = identities
            else:
                np.testing.assert_array_equal(mask, extended)
                require(formal_extra == identities, "GCS variant changes expansion events")
            report[variant]["expanded"] = stats
            expand_rows.extend({"database": "eicu", "variant": variant, **r} for r in marks)
    report["gcs_sensitivity"] = audit_gcs_contrast(views["formal"], views["nursing_only"])
    metadata = {"window_id": np.asarray(windows), "patient_key": np.asarray([r["patient_key"] for r in rows]),
                "hospital_id": hospitals, "y": y, **assignments}
    if h == 24:
        metadata["has_qualified_expanded_record"] = extended
    return x, metadata, report, expand_rows


def mimic_views(h, sample, release, bound, order, flags, tokens, policy):
    rows, windows, audited_y, hospitals = sample
    spec = release["mimic"][str(h)]
    baseline = numeric_matrix(bound(spec["baseline"]), windows, list(BASE))
    validate_baseline(baseline, rows, h)
    m0 = numeric_matrix(bound(spec["m0"]), windows, order["M0"])
    validate_m0(m0, baseline, order["M0"], flags, h)
    view, counts = shared_packets(bound(spec["shared"]), set(windows), h, tokens, exclude_exam=True)
    _, idx = table(bound(spec["cohort_index"]))
    require(idx.keys() == set(windows), "MIMIC external key registry mismatch")
    for r, target in zip(rows, audited_y, strict=True):
        row = idx[r["window_id"]]
        tips = {"patient_key": r["patient_key"], "study_role": "external_validation",
                "source_partition": r["partition"], "landmark_h": str(h),
                "outcome_known": str(int(np.isfinite(target)))}
        require(all(row[k] == v for k, v in tips.items()), "MIMIC external registry mismatch")
        require(int(row["shared_visible"]) == len(view[r["window_id"]]), "MIMIC shared count mismatch")
    x = {"window_id": np.asarray(windows), "M0": m0, "baseline": baseline}
    meta = {"window_id": np.asarray(windows), "patient_key": np.asarray([r["patient_key"] for r in rows]),
            "source_partition": np.asarray([r["partition"] for r in rows]), "era": np.asarray([r["era"] for r in rows]),
            "landmark_unit": np.asarray([r["landmark_unit"] for r in rows])}
    report = {"shared": counts, "M0_width": len(order["M0"]), "embeddings_deferred": True,
              **base_coverage(baseline)}
    expanded_rows = []
    if h == 24:
        stats, marks, mask, _ = checked_expansion(bound(spec["expanded_candidate"]), view,
                                                 set(policy["expanded_markers"]), windows,
                                                 audited_y, hospitals, None)
        require(stats == policy["expected_expansion"]["mimic"], "MIMIC expanded coverage differs")
        meta["has_qualified_expanded_record"] = mask
        report["expanded"] = stats
        expanded_rows = [{"database": "mimic", "variant": "formal", **r} for r in marks]
    return x, meta, report, expanded_rows


def verify_pack(path, data):
    with np.load(path, allow_pickle=False) as accepted:
        require(set(accepted.files) == set(data), f"Input fields differ: {path.name}")
        for name, values in data.items():
            np.testing.assert_array_equal(accepted[name], values)


def prepare():
    policy = read_json(local("prefit_1213_v4/policy.json"))
    release, bound, versions = source_release(policy)
    reference = policy["reuse_data"]
    require(digest(local(reference["path"])) == reference["sha256"], "Reusable data receipt differs")
    old = read_json(local(reference["path"]))
    require(old["status"] == "PASS" and old["source"] == policy["source"]
            and old["fit_performed"] is False and old["mimic_performance_computed"] is False,
            "Unexpected reusable input release")
    for path, expected in old["sha256"].items():
        require(digest(local(path)) == expected, f"Reusable file differs: {path}")
    order, flags, tokens = schemas(release, bound)
    require(set(read_json(bound("gcs_1213/expanded_mapping.json"))) == set(policy["expanded_markers"]),
            "Unexpected expanded marker mapping")
    fold_audit = saved_fold_audit(bound)
    cohorts = {}
    qa = {"source_file_count": len(release["sha256"]), "runtime": versions, "counts": {},
          "eicu": {}, "mimic": {}, "fit_performed": False, "external_performance_computed": False}
    for db in ("eicu", "mimic"):
        cohorts[db], qa["counts"][db] = cohort_data(db, release, bound, policy)
    packs, registry = {}, {}
    exposure, audited, measured = [], [], []
    for h in (24, 12):
        for db in ("eicu", "mimic"):
            sample = cohorts[db][h]
            if db == "eicu":
                assignments, splits, evidence = eicu_folds(
                    h, sample, qa["counts"][db][str(h)], release, bound, policy, fold_audit)
                x, meta, report, marks = eicu_views(
                    h, sample, release, bound, order, flags, tokens, assignments, policy)
                audit, detail = audit_train_features(h, x, splits, order, flags)
                report["train_availability"] = audit
                audited.extend(evidence)
                measured.extend(detail)
            else:
                x, meta, report, marks = mimic_views(h, sample, release, bound, order, flags, tokens, policy)
                require("y" not in meta and "outcome_known" not in meta, "External scoring registry has outcomes")
            packs[f"{db}_{h}h"] = (x, meta)
            qa[db][str(h)] = report
            exposure.extend(marks)
        print(f"{h}h validated; {len(audited)} hospital-level splits checked", flush=True)
    require(len(audited) == 218 and len(measured) == 1744, "Incomplete fit readiness checks")
    require(order == old["feature_order"] and sorted(flags) == old["missing_indicators"]
            and list(BASE) == old["baseline_columns"], "Reusable feature schema differs")
    require(packs.keys() == old["packs"].keys(), "Input pack roster mismatch")
    for name, (inputs, meta) in packs.items():
        verify_pack(local(old["packs"][name]["features"]), inputs)
        verify_pack(local(old["packs"][name]["index"]), meta)
    qa["reused_matrix_files"] = 2*len(packs)
    qa["checked_hospital_splits"] = len(audited)
    qa["checked_train_matrix_scopes"] = len(measured)
    qa_path = output("checks/data_readiness.json")
    publish_bytes(qa_path, json_bytes(qa))
    checks = {**old["sha256"], reference["path"]: reference["sha256"],
              "prefit_1213_v4/checks/data_readiness.json": digest(qa_path)}
    receipt = {"status": "PASS", "plan": policy["plan"], "source": policy["source"],
               "policy_sha256": digest(local("prefit_1213_v4/policy.json")),
               "sha256": checks, "packs": old["packs"], "feature_order": order,
               "baseline_columns": list(BASE), "missing_indicators": sorted(flags),
               "revalidated_reuse": reference, "eicu_matrix_name": "{variant}_{model}",
               "fit_performed": False, "mimic_performance_computed": False}
    publish_bytes(output("checks/data_receipt.json"), json_bytes(receipt))
    print(f"PASS {2*len(packs)} accepted input files reused, {len(audited)} hospital splits rechecked",
          flush=True)


if __name__ == "__main__":
    prepare()
