"""Check cohort labels, predictor schema and published group splits."""
import csv
import math
import platform

import numpy as np
import scipy
import sklearn

from common import digest, keys_digest, local, read_json, require, table
from split_layout import generate_folds, validate_layout

MODELS = ("M0", "M1", "M2", "M3")
BASE = ("age", "sex", "gcs_motor_recent_last", "gcs_motor_recent_hours_ago",
        "gcs_motor_recent_missing", "gcs_eye_recent_last", "gcs_eye_recent_missing")


def source_release(policy):
    versions = {"python": platform.python_version(), "numpy": np.__version__,
                "scipy": scipy.__version__, "scikit_learn": sklearn.__version__}
    require(versions == policy["runtime"], "Runtime differs from pinned pre-fit environment")
    for role in ("plan", "source"):
        entry = policy[role]
        require(digest(local(entry["path"])) == entry["sha256"], f"Unexpected {role} version")
    manifest = read_json(local(policy["source"]["path"]))
    require(manifest["status"] == "PASS" and manifest["version"] == "gcs_1213" and
            manifest["window_key"] == "window_id" and not manifest["fit_performed"] and
            not manifest["mimic_performance_computed"], "Expected a data-only release")
    for path, expected in manifest["sha256"].items():
        require(digest(local(path)) == expected, f"Release digest mismatch: {path}")

    def bound(path):
        require(path in manifest["sha256"], f"Unbound release path: {path}")
        return local(path)

    return manifest, bound, versions


def schemas(data, bound):
    order = read_json(bound(data["feature_order"]))
    require(tuple(order) == MODELS, "Unexpected model list")
    for model, cols in order.items():
        expected = 129 if model == "M0" else 135
        require(len(cols) == len(set(cols)) == expected and set(BASE) <= set(cols), "Feature dimensions differ")
        if model != "M0":
            require(cols == [*BASE, *(f"{model}_emb_{i:03d}" for i in range(1, 129))],
                    "Embedding feature order differs")
    schema = read_json(bound(data["dataset"]["eicu"]["feature_schema"]))
    require(schema == read_json(bound(data["dataset"]["mimic"]["feature_schema"])),
            "Cohort feature dictionaries differ")
    require([r["name"] for r in schema] == order["M0"], "M0 schema/header mismatch")
    flags = {r["name"]: r["indicates_missing"] for r in schema if r["missing_indicator"]}
    tokens = {r["concept"] for r in schema if "concept" in r}
    require(len(flags) == 43 and len(tokens) == 40 and set(flags.values()) <= set(order["M0"]),
            "Unexpected missing indicators or shared vocabulary")
    return order, flags, tokens


def cohort_data(db, data, bound, policy):
    files = data["dataset"][db]
    _, cohort = table(bound(files["cohort"]))
    _, outcomes = table(bound(files["outcomes"]))
    require(cohort.keys() == outcomes.keys(), f"{db} cohort/outcome key mismatch")
    partitions = {"external"} if db == "eicu" else {"development", "temporal_holdout"}
    by_hour, metadata = {}, {}
    for h in (12, 24):
        rows = sorted((r for r in cohort.values() if r["landmark_h"] == str(h)),
                      key=lambda r: r["patient_key"])
        ids = [r["window_id"] for r in rows]
        people = [r["patient_key"] for r in rows]
        require(len(set(people)) == len(people) and all(people), f"{db}/{h} repeated or empty patient")
        site = np.asarray([r["hospital_id"] for r in rows], dtype=int if db == "eicu" else str)
        require(all(r["hospital_id"] and r["partition"] in partitions and r["admission_key"] for r in rows),
                f"{db}/{h} missing cohort metadata")
        labels = [outcomes[k]["hospital_death"] for k in ids]
        require(set(labels) <= {"", "0", "1"}, f"{db}/{h} invalid outcome")
        if db == "eicu":
            states = {"0": {"alive"}, "1": {"expired"}, "": {"unknown", "conflict"}}
            require(all(outcomes[k]["hospital_outcome_status"] in states[y]
                        for k, y in zip(ids, labels, strict=True)), "Inconsistent eICU outcome status")
        y = np.asarray([float(v) if v else np.nan for v in labels], dtype=np.float64)
        known = np.isfinite(y)
        summary = {"n": len(ids), "known": int(known.sum()), "death": int(np.nansum(y))}
        if db == "eicu":
            summary["hospitals"] = len(set(site))
            summary["known_hospitals"] = len(set(site[known]))
        require(summary == policy["expected"][db][str(h)], f"{db}/{h} count mismatch")
        by_hour[h] = (rows, ids, y, site)
        metadata[str(h)] = {**summary, "unknown": len(ids)-summary["known"],
                            "alive": summary["known"]-summary["death"],
                            "source_partition": {p: sum(r["partition"] == p for r in rows)
                                                 for p in sorted(partitions)},
                            "known_window_id_sha256": keys_digest(np.asarray(ids)[known]),
                            "all_window_id_sha256": keys_digest(ids)}
    require(sum(len(x[1]) for x in by_hour.values()) == len(cohort), "Unexpected cohort landmark")
    a, b = ({r["patient_key"]: r for r in by_hour[h][0]} for h in (12, 24))
    for k in a.keys() & b.keys():
        fields = ("admission_key", "index_stay_key", "hospital_id", "partition")
        require(all(a[k][c] == b[k][c] for c in fields) and
                outcomes[a[k]["window_id"]]["hospital_death"] == outcomes[b[k]["window_id"]]["hospital_death"],
                f"{db}: mismatched admission or outcome between landmarks")
    metadata["cross_landmark"] = {"both": len(a.keys() & b.keys()), "only_12": len(a.keys()-b.keys()),
                                  "only_24": len(b.keys()-a.keys())}
    return by_hour, metadata


def numeric_matrix(path, windows, columns):
    header, rows = table(path)
    require(header == ["window_id", *columns] and rows.keys() == set(windows),
            f"Feature table shape/keys: {path.name}")
    parsed = []
    for key in windows:
        line = []
        for name in columns:
            val = rows[key][name]
            if val == "":
                line.append(np.nan)
            else:
                number = float(val)
                require(math.isfinite(number), f"Nonfinite serialized feature: {name}")
                line.append(number)
        parsed.append(line)
    return np.asarray(parsed, dtype=np.float64)


def validate_baseline(x, rows, h):
    sex = {"male": 1, "female": -1, "unknown": 0}
    np.testing.assert_array_equal(x[:, 0], [float(r["age"]) for r in rows])
    np.testing.assert_array_equal(x[:, 1], [sex[r["sex_status"]] for r in rows])
    np.testing.assert_array_equal(x[:, 1], [int(r["sex"]) for r in rows])
    require((x[:, 0] >= 18).all(), "Cohort age mismatch")
    for c, flag, max_score in ((2, 4, 6), (5, 6, 4)):
        score = x[:, c]
        missing = np.isnan(score)
        require(np.isin(score[~missing], range(1, max_score+1)).all(), "Invalid GCS score")
        np.testing.assert_array_equal(x[:, flag], missing.astype(float))
    lag = x[:, 3]
    np.testing.assert_array_equal(np.isnan(lag), np.isnan(x[:, 2]))
    require(((lag[np.isfinite(lag)] >= 0) & (lag[np.isfinite(lag)] <= min(12, h))).all(),
            "Invalid recent GCS timing")


def validate_m0(m0, baseline, order, flags, hour):
    idx = {n: i for i, n in enumerate(order)}
    np.testing.assert_array_equal(m0[:, [idx[n] for n in BASE]], baseline)
    for flag, val in flags.items():
        np.testing.assert_array_equal(m0[:, idx[flag]], np.isnan(m0[:, idx[val]]).astype(float))
    early = m0[:, idx["gcs_motor_first_0_6h_hours_ago"]]
    np.testing.assert_array_equal(np.isnan(early), m0[:, idx["gcs_motor_missing"]].astype(bool))
    known = np.isfinite(early)
    require(((early[known] >= hour-6) & (early[known] <= hour)).all(), "Invalid early GCS timing")
    for g, max_score in (("eye", 4), ("verbal", 5), ("motor", 6)):
        for field in ("minimum", "first_0_6h", "recent_last"):
            raw = m0[:, idx[f"gcs_{g}_{field}"]]
            require(np.isin(raw[np.isfinite(raw)], range(1, max_score+1)).all(), "M0 GCS out of range")


def saved_fold_audit(bound):
    parsed = {}
    with bound("folds/split_audit.csv").open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            k = (int(row["landmark_h"]), row["fold_column"], int(row["validation_fold"]))
            require(k not in parsed, "Duplicate published fold entry")
            parsed[k] = row
    require(len(parsed) == 218, "Wrong published split count")
    return parsed


def eicu_folds(h, hdata, meta, data, bound, policy, saved):
    rows, windows, y, hospitals = hdata
    declared = data["eicu"]["formal"][str(h)]["folds"]
    require(declared == data["eicu"]["nursing_only"][str(h)]["folds"], "Sensitivity folds differ")
    cols, foldrows = table(bound(declared))
    prefix = ["window_id", "patient_key", "hospital_id", "landmark_h", "study_role", "outcome_known"]
    require(cols[:6] == prefix and list(foldrows) == windows, "Fold key/order mismatch")
    for r, group, target in zip(rows, hospitals, y, strict=True):
        saved_row = foldrows[r["window_id"]]
        require(saved_row["patient_key"] == r["patient_key"] and int(saved_row["hospital_id"]) == group
                and saved_row["landmark_h"] == str(h) and saved_row["study_role"] == "development"
                and int(saved_row["outcome_known"]) == int(np.isfinite(target)),
                "Fold metadata does not match analytic cohort")
    assignments = {c: np.asarray([int(row[c]) if row[c] else 0 for row in foldrows.values()], dtype=np.int16)
                   for c in cols[6:]}
    splits = validate_layout(y, hospitals, assignments)
    expected = generate_folds(y, hospitals, policy["folds"]["seed"])
    require(assignments.keys() == expected.keys(), "Fold schema changed")
    for c in assignments:
        np.testing.assert_array_equal(assignments[c], expected[c], err_msg=f"Fold replay differs {h}h {c}")
    checked, outer = [], []
    for (col, j), s in splits.items():
        record = {"landmark_h": h, "fold_column": col, "validation_fold": j}
        for role, idx in (("train", s.train), ("valid", s.valid)):
            record[role+"_n"] = len(idx)
            record[role+"_deaths"] = int(y[idx].sum())
            record[role+"_hospitals"] = len(np.unique(hospitals[idx]))
            record[role+"_window_id_sha256"] = keys_digest(np.asarray(windows)[idx])
        require({k: str(v) for k, v in record.items()} == saved[h, col, j], "Published fold audit differs")
        checked.append(record)
        if col == "outer_fold":
            outer.append({"fold": j, "n": record["valid_n"], "deaths": record["valid_deaths"],
                          "hospitals": record["valid_hospitals"]})
    meta["outer_folds"] = outer
    meta["n_nested_split_checks"] = len(checked)
    return assignments, splits, checked


def audit_train_features(h, x, splits, order, flags):
    """Count missing and constant predictors without estimating any preprocessing parameters."""
    aggregate, detail = {}, []
    for name, matrix in x.items():
        if name == "window_id":
            continue
        model = name.rsplit("_", 1)[1]
        columns = order[model]
        continuous = [i for i, c in enumerate(columns) if c != "sex" and c not in flags]
        minimum = len(matrix)
        constant_cols = set()
        for s in splits.values():
            selected = matrix[s.train]
            present = np.isfinite(selected)
            counts = present.sum(axis=0)
            minimum = min(minimum, int(counts[continuous].min()))
            empty = [columns[i] for i in np.flatnonzero(counts == 0)]
            if empty:
                raise ValueError(f"No training-fold median: {h}/{name} {s.column}.{s.fold} {empty}")
            highest = np.where(present, selected, -np.inf).max(axis=0)
            lowest = np.where(present, selected, np.inf).min(axis=0)
            fixed = [columns[i] for i in np.flatnonzero(highest == lowest)]
            constant_cols.update(fixed)
            detail.append({"landmark_h": h, "variant_model": name, "fold_column": s.column,
                           "validation_fold": s.fold, "train_n": len(s.train),
                           "min_present_continuous": int(counts[continuous].min()),
                           "all_missing_columns": "", "constant_columns": "|".join(fixed)})
        aggregate[name] = {"n_training_subsets": len(splits), "min_nonmissing_count_in_continuous_column":
                           minimum, "constant_column_types": sorted(constant_cols), "all_missing_column_types": []}
    return aggregate, detail
