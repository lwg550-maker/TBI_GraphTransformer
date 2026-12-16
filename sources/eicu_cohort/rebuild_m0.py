"""Regenerate M0 from the verified extraction packages without querying either database."""

import argparse
import csv
import hashlib
import json
import math
import re
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

from m0_122 import columns, group_concepts, summarize
from summary import GCS, SECOND


HERE = Path(__file__).resolve().parent
SOURCE_FILES = ("feature_schema.json", "private/cohort.csv", "private/outcomes.csv", "private/encoder_windows.jsonl")
COUNT_FIELDS = ("n", "known", "death", "unknown", "empty", "shared_events")


def sha256(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def write_json(path, content):
    path.write_text(json.dumps(content, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def read_source(source, database):
    manifest = json.loads((source / "manifest.json").read_text(encoding="utf-8"))
    if manifest["database"] != database:
        raise ValueError(f"Wrong extraction manifest for {database}")
    hashes = {name: manifest["sha256"][name] for name in SOURCE_FILES}
    if database == "eicu" and "outcome_revision" in manifest:
        revision = manifest["outcome_revision"]
        if hashes["private/outcomes.csv"] != revision["updated_outcomes_sha256"]:
            raise ValueError("eICU manifest does not point to the revised outcomes")
    hashes["manifest.json"] = sha256(source / "manifest.json")
    verify_hashes(source, hashes)
    extracted_schema = json.loads((source / "feature_schema.json").read_text(encoding="utf-8"))
    tokens = {c["concept"] for c in extracted_schema if "concept" in c}
    return manifest, hashes, tokens


def verify_hashes(folder, expected):
    for name, digest in expected.items():
        if sha256(folder / name) != digest:
            raise ValueError(f"Checksum mismatch: {folder.name}/{name}")


def validate_events(events, hour, concepts):
    clocks = set()
    for event in events:
        token = event["concept"]
        occurred, recorded = event["occurred_s"], event["recorded_s"]
        key = token, occurred, recorded
        if (token not in concepts or not 0 <= occurred <= recorded <= hour * SECOND
                or not math.isfinite(event["value"]) or key in clocks):
            raise ValueError("Invalid concept, value, dual clock, or duplicate in a cleaned window")
        clocks.add(key)


def rebuild_database(source, target, schema, groups, tokens, expected, include_recent_gcs):
    private = target / "private"
    private.mkdir(parents=True)
    names = [col["name"] for col in schema]
    indicators = [col for col in schema if col["missing_indicator"]]
    missing = Counter()
    counts = Counter()
    seen = set()
    with ((source / "private/cohort.csv").open(encoding="utf-8", newline="") as cohort,
          (source / "private/outcomes.csv").open(encoding="utf-8", newline="") as outcomes,
          (source / "private/encoder_windows.jsonl").open(encoding="utf-8") as windows,
          (private / "m0.csv").open("w", encoding="utf-8", newline="") as matrix):
        out = csv.writer(matrix, lineterminator="\n")
        out.writerow(("window_id", *names))
        for patient, label, line in zip(csv.DictReader(cohort), csv.DictReader(outcomes), windows, strict=True):
            packet = json.loads(line)
            key, hour = patient["window_id"], int(patient["landmark_h"])
            outcome = label["hospital_death"]
            events = packet["events"]
            if (key in seen or not key == label["window_id"] == packet["window_id"]
                    or hour not in (12, 24) or hour != packet["landmark_h"]
                    or len(events) != int(patient["visible_events"]) or outcome not in {"", "0", "1"}):
                raise ValueError("Patient-window identities, landmarks, event counts, or outcome labels disagree")
            seen.add(key)
            validate_events(events, hour, tokens)
            age, sex = int(patient["age"]), int(patient["sex"])
            if age < 18 or sex not in {-1, 0, 1}:
                raise ValueError("Invalid age or sex in the cohort input")
            values = summarize(events, groups, age, sex, hour, include_recent_gcs)
            for col in indicators:
                if values[col["name"]] != int(values[col["indicates_missing"]] is None):
                    raise ValueError("M0 missingness disagrees with its associated feature")
            if values["gcs_motor_missing"] != int(values["gcs_motor_first_0_6h_hours_ago"] is None):
                raise ValueError("Early motor score and assessment time disagree")

            out.writerow((key, *(values[name] for name in names)))
            group = hour, patient["partition"]
            counts[group + ("n",)] += 1
            counts[group + ("known",)] += int(bool(outcome))
            counts[group + ("death",)] += int(outcome == "1")
            counts[group + ("unknown",)] += int(not outcome)
            counts[group + ("empty",)] += int(not events)
            counts[group + ("shared_events",)] += len(events)
            for name, value in values.items():
                missing[group + (name,)] += int(value is None)

    if len(seen) != expected["verified_windows"]:
        raise ValueError("M0 does not cover the verified patient windows")
    totals = []
    with (target / "feature_missingness.csv").open("w", encoding="utf-8", newline="") as handle:
        out = csv.writer(handle, lineterminator="\n")
        out.writerow(("landmark_h", "partition", "feature", "total", "missing"))
        for group in expected["groups"]:
            key = group["landmark_h"], group["partition"]
            actual = {field: counts[key + (field,)] for field in COUNT_FIELDS}
            if any(actual[field] != group[field] for field in COUNT_FIELDS):
                raise ValueError("Rebuilt M0 counts differ from the verified cohort")
            totals.append(dict(landmark_h=key[0], partition=key[1], **actual,
                               early_gcs_motor_available=actual["n"] - missing[key + ("gcs_motor_first_0_6h_hours_ago",)]))
            if include_recent_gcs:
                totals[-1]["recent_gcs_available"] = {
                    name: actual["n"] - missing[key + (f"{name}_recent_last",)] for name in sorted(GCS)
                }
            out.writerows((*key, name, actual["n"], missing[key + (name,)]) for name in names)
    return totals


def build(source, output, feature_columns=122):
    metadata = dict(source_run=source.name, definition="M0 122 columns with recent state and early GCS",
                    recent_window_h={"12": [0, 12], "24": [12, 24]}, early_gcs_window_h=[0, 6], databases={})
    include_recent_gcs = feature_columns == 128
    if include_recent_gcs:
        metadata.update(definition="M0 128 columns with recent state, early GCS and recent GCS",
                        recent_gcs_window_h=metadata["recent_window_h"])
    schema = None
    for database in ("mimic", "eicu"):
        folder = source / database
        expected, hashes, concepts = read_source(folder, database)
        groups = group_concepts(concepts)
        candidate = columns(groups, include_recent_gcs)
        expected_indicators = 43 if include_recent_gcs else 40
        if len(candidate) != feature_columns or sum(c["missing_indicator"] for c in candidate) != expected_indicators:
            raise ValueError("Unexpected M0 feature schema")
        if schema is not None and schema != candidate:
            raise ValueError("Database event concept schemas disagree")
        schema = candidate
        totals = rebuild_database(folder, output / database, schema, groups, concepts, expected, include_recent_gcs)
        verify_hashes(folder, hashes)
        metadata["databases"][database] = dict(source_sha256=hashes, groups=totals)

    write_json(output / "feature_schema.json", schema)
    metadata["feature_columns"] = len(schema)
    metadata["missing_indicators"] = sum(c["missing_indicator"] for c in schema)
    metadata["output_sha256"] = {p.relative_to(output).as_posix(): sha256(p)
                                for p in sorted(output.rglob("*")) if p.is_file()}
    write_json(output / "manifest.json", metadata)
    return metadata


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-run", default="run_01", help="directory containing verified extraction packages")
    parser.add_argument("--columns", type=int, choices=(122, 128), default=128, help="active or archived M0 definition")
    parser.add_argument("--output", help="directory for the regenerated M0 matrices")
    parser.add_argument("--verify", action="store_true", help="rebuild and compare checksums with the saved output")
    args = parser.parse_args()
    if args.output is None:
        args.output = "m0_128_run_01" if args.columns == 128 else "m0_122_run_02"
    for name in (args.source_run, args.output):
        if not re.fullmatch(r"[a-zA-Z0-9_-]+", name) or (HERE / name).resolve().parent != HERE:
            parser.error("Source and output must be named directories under the cohort package")
    source, output = HERE / args.source_run, HERE / args.output
    if source == output or (output.exists() and not args.verify):
        parser.error("Choose a new output directory or use --verify with the saved output")

    with TemporaryDirectory(prefix=".m0-", dir=HERE) as tmp:
        stage = Path(tmp) / "payload"
        stage.mkdir()
        metadata = build(source, stage, args.columns)
        if args.verify:
            saved = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
            if saved != metadata:
                raise ValueError("Saved M0 manifest differs from the rebuild")
            verify_hashes(output, metadata["output_sha256"])
        else:
            stage.rename(output)

    for database, result in metadata["databases"].items():
        print(database, json.dumps(result["groups"], ensure_ascii=False))
    print(f"Verified {metadata['feature_columns']} features including {metadata['missing_indicators']} missing indicators: {output}")


if __name__ == "__main__":
    main()
