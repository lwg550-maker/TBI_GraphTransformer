r"""Validate the seven shared clinical features and split M0 into db/landmark files.

Run from sources/study with python -I -B baseline.py.
The inputs are manifest-bound. No outcome, fitted statistics, or model weights are read.
"""
import csv
import hashlib
import json
import math
import os
import stat
import tempfile
from pathlib import Path

ROOT = Path(__file__).absolute().parent
OUT = ROOT / "baseline"
BASE = [
    "age", "sex", "gcs_motor_recent_last", "gcs_motor_recent_hours_ago",
    "gcs_motor_recent_missing", "gcs_eye_recent_last", "gcs_eye_recent_missing",
]
KEY = "window_id"
MOTOR = "obs:gcs_motor:score"
EYE = "obs:gcs_eye:score"
PINNED = {
    "eicu": "05b679bc96e7a6fffbe2791c52298ee7d4ac12a0315956ada18673489f1e4a69",
    "mimic": "1ac113941e4af9118538e0bbdc850dbc6feef973991d4fc701ca0c7357e71402",
}
COUNTS = {"eicu": {12: 3828, 24: 3023}, "mimic": {12: 2881, 24: 2290}}


def check(ok, label):
    if not ok:
        raise ValueError(label)


def safe(path):
    """Reject symlinks, junctions and other NTFS reparse points before use."""
    for part in (*reversed(path.parents), path):
        try:
            st = part.lstat()
        except FileNotFoundError:
            continue
        check(not stat.S_ISLNK(st.st_mode) and
              not getattr(st, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT,
              "Reparse points are not valid inputs or outputs")
    return path


def digest(path):
    with safe(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read_paths(db):
    root = ROOT.parent / (db + "_cohort")
    manifest = root / "analysis_manifest.json"
    check(digest(manifest) == PINNED[db], "Manifest changed")
    m = json.loads(manifest.read_bytes())
    files, hashes = {}, {}
    for key in ("cohort", "m0", "shared_events", "feature_schema"):
        rel = m["analysis_inputs"][db][key]
        sub = Path(rel)
        check(not sub.anchor and ".." not in sub.parts and ":" not in rel,
              "Input path outside selected cohort")
        files[key] = root / sub
        hashes[key] = digest(files[key])
        check(hashes[key] == m["sha256"][rel], "Input hash mismatch: " + key)
    return files, hashes


def load_csv(path):
    with safe(path).open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        header = reader.fieldnames
        check(len(header) == len(set(header)) and KEY in header, "CSV header")
        rows = {}
        for row in reader:
            key = row[KEY]
            check(key and key not in rows and None not in row and None not in row.values(),
                  "Missing/duplicate key or inconsistent CSV width")
            rows[key] = row
    return header, rows


def write_file(name, writer):
    dest = safe(OUT / name)
    check(dest.parent == OUT, "Invalid output path")
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=OUT,
                                     delete=False, newline="") as f:
        writer(f)
    Path(f.name).replace(dest)
    return dest


def write_matrix(name, cols, rows, keys):
    fields = [KEY, *cols]

    def emit(f):
        w = csv.writer(f, lineterminator="\n")
        w.writerow(fields)
        w.writerows([rows[key][k] for k in fields] for key in keys)

    path = write_file(name, emit)
    header, saved = load_csv(path)
    check(header == fields and list(saved) == keys, "Saved matrix alignment")
    check(all(saved[key][col] == rows[key][col] for key in keys for col in fields),
          "Saved matrix values changed")
    return {"path": "baseline/" + name, "sha256": digest(path),
            "predictors": len(cols), "rows": len(keys)}


def recent(events, hour):
    # Scores are independently assessable. Never use one component to impute another.
    end = hour * 3600
    start = end - 12 * 3600
    values = {MOTOR: {}, EYE: {}}
    for event in events:
        token = event["concept"]
        if token not in values:
            continue
        t, a = event["occurred_s"], event["recorded_s"]
        if not (start <= t <= a <= end):
            continue
        score = float(event["value"])
        check(score.is_integer() and 1 <= score <= (6 if token == MOTOR else 4),
              "GCS component outside assessable range")
        clock = (t, a)
        check(values[token].setdefault(clock, score) == score, "Conflicting GCS versions")
    result = []
    for token in (MOTOR, EYE):
        clock = max(values[token], default=None)
        score = None if clock is None else values[token][clock]
        result.append(score)
        if token == MOTOR:
            result.append(None if clock is None else (end - clock[0]) / 3600)
        result.append(int(clock is None))
    return result


def check_recent(row, expected):
    for name, target in zip(BASE[2:], expected, strict=True):
        observed = row[name]
        if target is None:
            check(observed == "", "Expected missing feature " + name)
        elif name == "gcs_motor_recent_hours_ago":
            check(0 <= float(observed) <= 12 and
                  math.isclose(float(observed), target, rel_tol=0, abs_tol=1e-12),
                  "Inconsistent motor assessment age")
        else:
            check(float(observed) == target, "Failed event reconstruction: " + name)


def validate_db(db):
    paths, hashes = read_paths(db)
    _, cohort = load_csv(paths["cohort"])
    header, m0 = load_csv(paths["m0"])
    schema = json.loads(paths["feature_schema"].read_bytes())
    cols = [x["name"] for x in schema]
    flags = {x["name"] for x in schema if x["missing_indicator"]}
    check(len(cols) == 129 and header == [KEY, *cols] and set(BASE) <= set(cols), "M0 columns")
    check(len(flags) == 43 and flags & set(BASE) == {BASE[4], BASE[6]}, "M0 flags")
    check(set(m0) == set(cohort), "Cohort/M0 keys")
    seen = set()
    groups = {}
    for h, n in COUNTS[db].items():
        keys = [k for k in cohort if int(cohort[k]["landmark_h"]) == h]
        check(len(keys) == n == len({cohort[k]["patient_key"] for k in keys}),
              "Patient count by landmark")
        groups[h] = keys

    with paths["shared_events"].open("r", encoding="utf-8-sig") as f:
        for line in f:
            packet = json.loads(line)
            key = packet[KEY]
            check(key in cohort and key not in seen, "Duplicate or unexpected event window")
            seen.add(key)
            patient, row = cohort[key], m0[key]
            h = int(patient["landmark_h"])
            check(h in groups and packet["landmark_h"] == h, "Wrong landmark")
            check(float(patient["age"]) == float(row["age"]) >= 18 and math.isfinite(float(row["age"])),
                  "Age alignment")
            check(int(patient["sex"]) == int(row["sex"]) ==
                  {"male": 1, "female": -1, "unknown": 0}[patient["sex_status"]], "Sex encoding")
            check(all(row[name] in ("0", "1") for name in flags), "Non-binary missingness flag")
            check(all(not x or math.isfinite(float(x)) for name, x in row.items() if name != KEY),
                  "Nonfinite M0 value")
            check_recent(row, recent(packet["events"], h))
    check(seen == set(cohort), "Incomplete event window coverage")

    stats = {}
    for h, keys in groups.items():
        motor = {k for k in keys if m0[k][BASE[4]] == "0"}
        eye = {k for k in keys if m0[k][BASE[6]] == "0"}
        prefix = f"{db}_{h}h"
        stats[h] = {
            "eligible": len(keys), "motor_available": len(motor), "eye_available": len(eye),
            "both_available": len(motor & eye), "motor_only": len(motor - eye),
            "eye_only": len(eye - motor), "neither": len(keys) - len(motor | eye),
            "independently_recomputed": len(keys), "discrepancies": 0,
            "baseline": write_matrix(prefix + ".csv", BASE, m0, keys),
            "m0": write_matrix(prefix + "_m0.csv", cols, m0, keys),
        }
    return cols, {"manifest_sha256": PINNED[db], "input_sha256": hashes, "landmarks": stats}


def main():
    check(Path.cwd() == ROOT and safe(Path(__file__).absolute()) == ROOT / "baseline.py",
          "Run from the 12.12 workspace")
    safe(OUT).mkdir(exist_ok=True)
    for k in ("TEMP", "TMP", "TMPDIR", "XDG_CACHE_HOME", "PYTHONPYCACHEPREFIX"):
        os.environ[k] = str(OUT)
    tempfile.tempdir = str(OUT)
    report = {"key": KEY, "baseline_features": BASE, "m0_count": 129, "baseline_count": 7,
              "m0_extra_count": 122, "m0_missing_flags": 43, "baseline_missing_flags": 2,
              "missing_value": "", "source_order": "cohort within landmark",
              "lag_absolute_tolerance_h": 1e-12,
              "script_sha256": digest(ROOT / "baseline.py"), "datasets": {}}
    for db in COUNTS:
        cols, report["datasets"][db] = validate_db(db)
        check(report.setdefault("m0_features", cols) == cols, "Inconsistent M0 feature order")
    report["status"] = "PASS"
    write_file("verification.json", lambda f: f.write(json.dumps(report, indent=2) + "\n"))
    print("PASS: M0 = 7 + 122 = 129 features")
    for db, rec in report["datasets"].items():
        for h, stats in rec["landmarks"].items():
            print(db, h, {k: v for k, v in stats.items() if isinstance(v, int)})


if __name__ == "__main__":
    main()
