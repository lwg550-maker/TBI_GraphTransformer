"""Reproduce grouped eICU development splits without fitting any risk model.

Run in the designated workspace with python -I -B folds.py [--verify-only].
For any fold column and fold number k, use rows with that number as validation,
other nonblank entries in the same column as training, and exclude blank rows.
All columns are metadata, never risk-model features. Keep the key CSVs private.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import os
from pathlib import Path
import platform
import tempfile

ROOT = Path(__file__).absolute().parent
OUT = ROOT / "folds"
BASE = ROOT.parent / "eicu_cohort"
SEED = 20261206
MANIFEST = "05b679bc96e7a6fffbe2791c52298ee7d4ac12a0315956ada18673489f1e4a69"
EXPECTED = {
    # n, known, deaths, hospitals in all patients, hospitals in known patients
    24: (3023, 2990, 358, 118, 117),
    12: (3828, 3786, 442, 130, 129),
}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def safe(path):
    for item in [*reversed(path.parents), path]:
        require(not item.is_symlink() and not item.is_junction(), "Links not allowed")
    return path


def sha(data):
    return hashlib.sha256(data).hexdigest()


def setup():
    require(Path.cwd() == ROOT and Path(__file__).absolute() == ROOT / "folds.py",
            "Run from the designated workspace")
    safe(ROOT)
    for name in ("TMP", "TEMP", "TMPDIR", "XDG_CACHE_HOME", "MPLCONFIGDIR", "JOBLIB_TEMP_FOLDER"):
        os.environ[name] = str(ROOT)
    tempfile.tempdir = str(ROOT)


setup()
import numpy as np
import sklearn
from sklearn.model_selection import StratifiedGroupKFold


def inputs():
    raw = safe(BASE / "analysis_manifest.json").read_bytes()
    require(sha(raw) == MANIFEST, "Different source manifest")
    manifest = json.loads(raw)
    tables, hashes = {}, {"analysis_manifest.json": MANIFEST}
    for role in ("cohort", "outcomes"):
        rel = manifest["analysis_inputs"]["eicu"][role]
        require(rel == f"eicu_shared_refresh_run_01/private/{role}.csv", "Unexpected source path")
        data = safe(BASE / rel).read_bytes()
        require(sha(data) == manifest["sha256"][rel], f"Source hash mismatch: {role}")
        hashes[rel] = sha(data)
        rows = list(csv.DictReader(io.StringIO(data.decode("utf-8-sig"))))
        table = {r["window_id"]: r for r in rows}
        require(len(rows) == len(table) == 6851 and "" not in table, "Duplicate or missing key")
        tables[role] = table
    cohort = tables["cohort"]
    require(cohort.keys() == tables["outcomes"].keys(), "Cohort/outcome key mismatch")
    for wid, r in cohort.items():
        require(r["patient_key"] and r["hospital_id"] and r["partition"] == "external",
                "Missing key or unexpected partition")
        r["y"] = tables["outcomes"][wid]["hospital_death"]
        require(r["y"] in ("0", "1", "") and int(r["landmark_h"]) in EXPECTED,
                "Unexpected outcome or landmark")
    return list(cohort.values()), hashes


def csv_bytes(rows):
    buf = io.StringIO(newline="")
    writer = csv.DictWriter(buf, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return buf.getvalue().encode("utf-8")


def keyed_digest(keys):
    return sha("".join(f"{k}\n" for k in sorted(keys)).encode("utf-8"))


def split_one(hour, cohort):
    rows = sorted((r for r in cohort if int(r["landmark_h"]) == hour),
                  key=lambda r: r["patient_key"])
    require(len({r["patient_key"] for r in rows}) == len(rows), "Repeat patient")
    group = np.array([int(r["hospital_id"]) for r in rows], dtype=np.int64)
    y = np.array([int(r["y"]) if r["y"] else -1 for r in rows], dtype=np.int64)
    known = np.flatnonzero(y >= 0)
    totals = len(rows), len(known), int(y[known].sum()), len(set(group)), len(set(group[known]))
    require(totals == EXPECTED[hour], "Source counts changed")
    ids = [r["window_id"] for r in rows]
    table = [dict(window_id=r["window_id"], patient_key=r["patient_key"],
                  hospital_id=r["hospital_id"], landmark_h=hour, study_role="development",
                  outcome_known=int(r["y"] != "")) for r in rows]
    scopes = {}

    def assign(col, indices, k):
        # np.flatnonzero and the ascending local indices preserve patient_key order.
        require(np.all(np.diff(indices) > 0) and np.all(y[indices] >= 0), "Unsorted or unknown")
        scopes[col] = (indices, k)
        folds = StratifiedGroupKFold(n_splits=k, random_state=SEED, shuffle=True)
        for row in table:
            row[col] = ""
        parts = []
        for i, (tr, va) in enumerate(folds.split(indices, y[indices], group[indices]), 1):
            train, valid = indices[tr], indices[va]
            for idx in valid:
                require(table[idx][col] == "", "Validation row repeated")
                table[idx][col] = i
            parts.append((i, train))
        return parts

    for j, outer_train in assign("outer_fold", known, 5):
        # Identical scoping and seed for calibration and outer-training C search.
        inner = assign(f"o{j}_calibration_and_c", outer_train, 4)
        for k, calibration_train in inner:
            assign(f"o{j}_cal{k}_c", calibration_train, 4)
    assign("deployment_c", known, 4)

    # Reconstruct every pair of sets from the serialized table, not the iterator.
    payload = csv_bytes(table)
    stored = list(csv.DictReader(io.StringIO(payload.decode("utf-8"))))
    require([r["window_id"] for r in stored] == ids, "Serialized key mismatch")
    audit, outer = [], []
    for col, (expected, k) in scopes.items():
        values = np.array([int(r[col]) if r[col] else 0 for r in stored])
        active = np.flatnonzero(values)
        require(np.array_equal(active, expected), "Validation row missing or scope mismatch")
        require(set(values[active]) == set(range(1, k + 1)), "Bad fold number")
        require(np.all(y[active] >= 0), "Unknown outcome in supervised partition")
        for fold in range(1, k + 1):
            va = active[values[active] == fold]
            tr = active[values[active] != fold]
            require(not set(group[tr]).intersection(group[va]), "Shared hospital")
            require(not set(tr).intersection(va) and len(tr) + len(va) == len(expected),
                    "Train/validation overlap or omitted windows")
            entry = dict(landmark_h=hour, fold_column=col, validation_fold=fold)
            for side, idx in (("train", tr), ("valid", va)):
                require(set(y[idx]) == {0, 1}, "Missing outcome class")
                entry[side + "_n"] = len(idx)
                entry[side + "_deaths"] = int(y[idx].sum())
                entry[side + "_hospitals"] = len(set(group[idx]))
                entry[side + "_window_id_sha256"] = keyed_digest(ids[i] for i in idx)
            audit.append(entry)
            if col == "outer_fold":
                outer.append({"fold": fold, "n": len(va), "deaths": int(y[va].sum()),
                              "hospitals": len(set(group[va]))})
    require(len(scopes) == 27 and len(audit) == 109, "Incomplete fold coverage")
    summary = dict(eligible=totals[0], known=totals[1], unknown=totals[0]-totals[1],
                   deaths=totals[2], hospitals=totals[3], hospitals_with_known_outcome=totals[4],
                   outer=outer, fold_columns=len(scopes), audited_splits=len(audit),
                   min_valid_deaths=min(r["valid_deaths"] for r in audit),
                   known_window_id_sha256=keyed_digest(ids[i] for i in known),
                   all_window_id_sha256=keyed_digest(ids))
    return payload, audit, summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify-only", action="store_true", help="Recompute and compare all bytes")
    args = parser.parse_args()
    require(sklearn.__version__ == "1.9.0", "Require scikit-learn 1.9.0")
    rows, source_hashes = inputs()
    report = {
        "status": "PASS", "study_role": "eicu_development",
        "command": "python -I -B folds.py", "script_sha256": sha(safe(ROOT / "folds.py").read_bytes()),
        "input_sha256": source_hashes, "splitter": "StratifiedGroupKFold",
        "versions": {"python": platform.python_version(), "sklearn": sklearn.__version__,
                     "numpy": np.__version__},
        "random_state": SEED, "shuffle": True, "groups": "int(hospital_id)",
        "stratify": "hospital_death", "row_order": "patient_key ascending at each landmark",
        "key": "window_id", "features": "No columns in these files may be used as features",
        "scope": "All eligible patients. Unknown outcomes have blank fold assignments.",
        "decoding": "For a specified column and k, validate if == k, train if nonblank and != k, exclude blanks.",
        "columns": {
            "outer_fold": "5 folds for out-of-fold predictions, all known outcomes",
            "o{j}_calibration_and_c": "4 folds within outer training j for calibration and outer-training C selection",
            "o{j}_cal{k}_c": "4 folds for C search in the training complement of calibration fold k within outer training j",
            "deployment_c": "4 folds for final C search on all known outcomes. Fit the deployment calibrator using outer OOF raw logits."
        },
        "id_hash": "Sorted window_id strings, UTF-8, each followed by one LF, including the last",
        "checks": ["unique patient per landmark", "cohort and outcomes aligned",
                   "unknown outcomes excluded from all splits", "no shared hospital within any split",
                   "both outcome classes on each side", "complete validation coverage within each scope",
                   "nested participants restricted to parent training subset"],
        "landmarks": {}
    }
    files, audit = {}, []
    for h in (24, 12):
        data, stats, summary = split_one(h, rows)
        files[f"eicu_{h}h.csv"] = data
        audit.extend(stats)
        report["landmarks"][str(h)] = summary
    files["split_audit.csv"] = csv_bytes(audit)
    report["output_sha256"] = {filename: sha(data) for filename, data in files.items()}
    files["verification.json"] = (json.dumps(report, indent=2, ensure_ascii=False) + "\n").encode()
    safe(OUT)
    if not args.verify_only:
        OUT.mkdir(exist_ok=True)
    for name, data in files.items():
        path = safe(OUT / name)
        if not args.verify_only and not path.exists():
            with path.open("xb") as fp:
                fp.write(data)
        require(path.read_bytes() == data, f"Reproduction mismatch: {name}")
    print("PASS", len(audit), "eICU splits", report["output_sha256"])
    print(json.dumps(report["landmarks"]))


if __name__ == "__main__":
    main()
