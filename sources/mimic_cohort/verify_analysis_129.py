"""Verify a cohort release and recompute M0 from its packaged cleaned events."""

import argparse
import csv
import hashlib
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
import subprocess
import sys
import tempfile
from zipfile import ZipFile

from m0_122 import columns, group_concepts, summarize


ROOT = Path(__file__).resolve().parent


def sha256(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def check_event(event, hour, vocabulary):
    value = event["value"]
    if (event["concept"] not in vocabulary
            or not 0 <= event["occurred_s"] <= event["recorded_s"] <= 3600 * hour
            or (value is not None and not math.isfinite(value))):
        raise ValueError("Event violates the released vocabulary, value, or landmark clock")


def packets(handle):
    return (json.loads(line) for line in handle)


def verify_expansion_tables(paths, manifest, event_counts, patient_counts, hospitals):
    eligible = {g["partition"]: g["n"] for g in manifest["groups"] if g["landmark_h"] == 24}
    with paths["expansion_crosswalk"].open(encoding="utf-8-sig", newline="") as handle:
        crosswalk = {row["concept"]: row for row in csv.DictReader(handle)}
    permitted = {token for token, row in crosswalk.items() if row["status"] != "excluded_from_model_input"}
    if any(token not in permitted for _, token in event_counts):
        raise ValueError("Expanded sequence contains a marker excluded by the crosswalk")
    with paths["expansion_coverage"].open(encoding="utf-8-sig", newline="") as handle:
        coverage = {(row["partition"], row["concept"]): row for row in csv.DictReader(handle)}
    if coverage.keys() != {(partition, token) for partition in eligible for token in permitted}:
        raise ValueError("Expanded coverage table does not span the released partitions and markers")
    for key, row in coverage.items():
        expected = (eligible[key[0]], patient_counts[key], event_counts[key])
        if tuple(int(row[name]) for name in ("eligible", "observed", "events")) != expected:
            raise ValueError(f"Expanded coverage does not match the released sequence for {key}")
    for token, row in crosswalk.items():
        expected = (sum(patient_counts[p, token] for p in eligible), len(hospitals[token]),
                    sum(event_counts[p, token] for p in eligible))
        supported = "included_observed" if expected[2] else "supported_not_observed"
        if (tuple(int(row[name]) for name in ("patients", "hospitals", "events")) != expected
                or (token in permitted and row["status"] != supported)):
            raise ValueError(f"Expanded crosswalk does not match the released sequence for {token}")


def verify_data(paths, schema, vocabulary, manifest):
    names = [row["name"] for row in schema]
    shared = {row["concept"] for row in schema if "concept" in row}
    groups = group_concepts(shared)
    width = manifest["feature_columns"]
    use_lag = width == 129
    if width not in (128, 129) or len(names) != width or schema != columns(
            groups, include_recent_gcs=True, include_recent_motor_lag=use_lag):
        raise ValueError("M0 feature schema differs from the released column definition")
    seen = set()
    totals = Counter()
    additions = Counter()
    expanded_event_counts, expanded_patient_counts = Counter(), Counter()
    expanded_hospitals = defaultdict(set)
    samples = {}
    with (paths["cohort"].open(encoding="utf-8", newline="") as cohort,
          paths["outcomes"].open(encoding="utf-8", newline="") as outcomes,
          paths["m0"].open(encoding="utf-8", newline="") as m0,
          paths["shared_events"].open(encoding="utf-8") as events,
          paths["expanded_events"].open(encoding="utf-8") as expanded):
        matrix, extras = csv.DictReader(m0), packets(expanded)
        if matrix.fieldnames != ["window_id", *names]:
            raise ValueError("M0 CSV columns and feature schema differ")
        for case, label, values, event_packet in zip(csv.DictReader(cohort), csv.DictReader(outcomes),
                                                     matrix, packets(events), strict=True):
            key, hour = case["window_id"], int(case["landmark_h"])
            events_here = event_packet["events"]
            outcome = label["hospital_death"]
            if (key in seen or not key == label["window_id"] == values["window_id"] == event_packet["window_id"]
                    or hour != event_packet["landmark_h"] or hour not in (12, 24)
                    or outcome not in ("", "0", "1") or len(events_here) != int(case["visible_events"])):
                raise ValueError("Cohort, outcomes, M0 and event packet alignment failed")
            seen.add(key)
            for event in events_here:
                check_event(event, hour, shared)
            expected = summarize(events_here, groups, int(case["age"]), int(case["sex"]), hour,
                                 include_recent_gcs=True, include_recent_motor_lag=use_lag)
            if any(values[n] != ("" if expected[n] is None else str(expected[n])) for n in names):
                raise ValueError("Published M0 row differs from recomputation")
            totals[hour, case["partition"], outcome or "unknown"] += 1
            samples.setdefault(("shared", hour), event_packet)
            if hour in manifest["expanded_landmarks_h"]:
                full = next(extras)
                if (full["window_id"], full["landmark_h"]) != (key, hour):
                    raise ValueError("Expanded event packet alignment failed")
                if [e for e in full["events"] if e["concept"] in shared] != events_here:
                    raise ValueError("Expanded input differs from its shared events")
                new_events = [e for e in full["events"] if e["concept"] not in shared]
                for e in new_events:
                    check_event(e, hour, vocabulary)
                for concept, count in Counter(e["concept"] for e in new_events).items():
                    expanded_event_counts[case["partition"], concept] += count
                    expanded_patient_counts[case["partition"], concept] += 1
                    expanded_hospitals[concept].add(case["hospital_id"])
                additions[hour, "windows"] += bool(new_events)
                additions[hour, "events"] += len(new_events)
                if new_events:
                    samples.setdefault(("expanded", hour), full)
        if next(extras, None) is not None:
            raise ValueError("Unexpected expanded event packet")

    if len(seen) != manifest["windows"]:
        raise ValueError("Wrong number of verified patient windows")
    for group in manifest["groups"]:
        prefix = (group["landmark_h"], group["partition"])
        observed = {field: totals[prefix + (code,)] for field, code in (("alive", "0"), ("death", "1"), ("unknown", "unknown"))}
        if observed != {k: group[k] for k in observed} or sum(observed.values()) != group["n"]:
            raise ValueError("Outcome totals differ from the release")
    for h, group in manifest["expansion_counts"].items():
        if any(additions[int(h), k] != n for k, n in group.items()):
            raise ValueError("Expansion counts differ from the release")
    verify_expansion_tables(paths, manifest, expanded_event_counts, expanded_patient_counts, expanded_hospitals)
    return samples


def smoke_encoders(encoders, samples):
    with tempfile.TemporaryDirectory(prefix=".encoder-smoke-", dir=ROOT) as temporary:
        temp = Path(temporary).resolve()
        if temp.parent != ROOT:
            raise ValueError("Invalid smoke-test directory")
        windows = list(samples.values())
        for label in ("shared", "expanded"):
            sample = [record for (kind, _), record in samples.items() if kind == label]
            if not sample:
                continue
            source = temp / f"{label}.jsonl"
            source.write_text("".join(json.dumps(row) + "\n" for row in sample), encoding="utf-8")
            for i, package in enumerate(encoders):
                folder = temp / f"encoder_{i}"
                if not folder.exists():
                    with ZipFile(package) as bundle:
                        bundle.extractall(folder)
                dest = temp / f"{label}_{i}.jsonl"
                subprocess.run([sys.executable, "-B", str(folder / "encode_cohort.py"), "--encoder",
                                str(folder / "encoder.pt"), "--input", str(source), "--output", str(dest),
                                "--device", "cpu"], cwd=folder, check=True, capture_output=True)
                with dest.open(encoding="utf-8") as handle:
                    for supplied, result in zip(sample, packets(handle), strict=True):
                        vector = result["embedding"]
                        if (supplied["window_id"] != result["window_id"] or supplied["landmark_h"] != result["landmark_h"]
                                or result["visible_events"] != len(supplied["events"]) or len(vector) != 128
                                or not all(math.isfinite(value) for value in vector)):
                            raise ValueError("Frozen encoder smoke test failed")
        print(f"Three frozen encoders verified on {len(windows)} shared/expanded windows each")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke-encoders", action="store_true", help="Also encode sample released windows on CPU")
    args = parser.parse_args()
    manifest = json.loads((ROOT / "analysis_manifest.json").read_text(encoding="utf-8"))
    for name, expected in manifest["sha256"].items():
        if sha256(ROOT / name) != expected:
            raise ValueError(f"Release checksum mismatch: {name}")
    paths = {key: ROOT / file for key, file in manifest["analysis_inputs"][manifest["database"]].items()}
    schema = json.loads(paths["feature_schema"].read_text(encoding="utf-8"))
    encoders = [ROOT / file for file in manifest["encoders"].values()]
    vocabulary = None
    for encoder in encoders:
        with ZipFile(encoder) as bundle:
            tokens = {row["concept"] for row in csv.DictReader(
                bundle.read("assets/event_dictionary.csv").decode("utf-8-sig").splitlines())}
        if vocabulary is not None and tokens != vocabulary:
            raise ValueError("The frozen encoders do not share an event vocabulary")
        vocabulary = tokens
    samples = verify_data(paths, schema, vocabulary, manifest)
    print(f"{manifest['database']}: {manifest['windows']} aligned windows, "
          f"{manifest['feature_columns']} recomputed features, "
          "outcomes and expanded coverage verified")
    if args.smoke_encoders:
        smoke_encoders(encoders, samples)


if __name__ == "__main__":
    main()
