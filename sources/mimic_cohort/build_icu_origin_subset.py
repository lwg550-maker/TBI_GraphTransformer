"""Materialize the entity-ICU-at-T0 subset from verified Strict inputs."""

import argparse
import csv
import hashlib
import json
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory

from rebuild_m0 import sha256, verify_hashes, write_json


ROOT = Path(__file__).resolve().parent
LANDMARKS = ROOT / "private/reference/Statics/Others"
BASE = ROOT / "run_01"
M0 = ROOT / "m0_128_run_01"
EXPANSION = ROOT / "expansion_24h_run_02"
MEDICATION = ROOT / "m0_122_run_02" / "mimic_medication"
TARGET = ROOT / "strict_icu_run_01"
PACKET = "private/encoder_windows.jsonl"


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def read_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def dump_rows(path, columns, rows):
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(columns)
        writer.writerows(rows)


def identity(namespace, key):
    return hashlib.sha256(f"GNNT24h:{namespace}:{int(key)}".encode()).hexdigest()[:24]


def screen_mimic(cohort, outcomes, reference_hashes):
    qc = read_json(LANDMARKS / "TBI_mimic_24h" / "extraction_qc.json")
    physical = {name.casefold() for name in qc["eligible_physical_icu_units"]}
    step_down = {name.casefold() for name in qc["eligible_intermediate_stepdown_units"]}
    all_keys, keep = set(), set()
    for hour in (12, 24):
        source = LANDMARKS / f"TBI_mimic_{hour}h" / f"mimiciv31_tbi_landmark_{hour}h_continuous_care.csv"
        verify_hashes(source.parent, {source.name: reference_hashes[str(hour)]})
        for row in read_rows(source):
            key = f"mimic:{identity('mimic', row['subject_id'])}:{hour}h"
            admission = identity("mimic-admission", row["hadm_id"])
            stay = identity("mimic-stay", row["stay_id"])
            saved = cohort[key]
            if (key in all_keys or saved["admission_key"] != admission or saved["index_stay_key"] != stay
                    or outcomes[key]["hospital_death"] != row["hospital_death"]):
                raise ValueError("Landmark source disagrees with the accepted index")
            all_keys.add(key)
            t0 = datetime.fromisoformat(row["icu_intime"])
            units = set()
            for transfer in json.loads(row["transfers_json"]):
                if ((transfer["eventtype"] or "").strip().casefold() == "discharge"
                        or not transfer["intime"] or not transfer["outtime"]):
                    continue
                start, end = (datetime.fromisoformat(transfer[k]) for k in ("intime", "outtime"))
                if start <= t0 < end:
                    units.add((transfer["careunit"] or "").strip().casefold())
            if not units & (physical | step_down):
                raise ValueError("An accepted MIMIC window lacks a verified starting ward")
            if units & physical:
                keep.add(key)
    if all_keys != set(cohort) or not keep:
        raise ValueError("The MIMIC screening source does not cover the accepted cohort")
    return keep, step_down


def verify_eicu_origin():
    # First monitored unit is selected from the released SQL's eligible unit types.
    # The inventory has no records under the SQL's four identifiable step-down types.
    folder = BASE / "eicu"
    inventory = read_rows(folder / "unit_type_inventory.csv")
    sql = (folder / "eicu_candidate_query.sql").read_text(encoding="utf-8")
    cohort_code = (ROOT / "cohorts.py").read_text(encoding="utf-8")
    types = {"sdu/step down", "step-down unit (sdu)", "step down unit", "intermediate care"}
    if (any(row["unit_type"] in types for row in inventory)
            or "FROM candidate_units u WHERE u.is_icu" not in sql
            or not all(f'"{name}"' in cohort_code for name in types)):
        raise ValueError("Cannot certify reuse of the eICU source population")


def rows_by_key(rows):
    result = {row["window_id"]: row for row in rows}
    if len(result) != len(rows):
        raise ValueError("Duplicate window keys")
    return result


def subset_table(source, target, all_keys, keep):
    rows = read_rows(source)
    keyed = rows_by_key(rows)
    if set(keyed) != all_keys:
        raise ValueError(f"Window keys disagree in {source.name}")
    result = [row for row in rows if row["window_id"] in keep]
    dump_rows(target, tuple(rows[0]), (row.values() for row in result))
    if read_rows(target) != result:
        raise ValueError(f"Retained values failed to round trip in {target.name}")
    return result


def subset_packets(source, target, all_keys, keep):
    seen = set()
    with source.open("rb") as inp, target.open("wb") as out:
        for line in inp:
            packet = json.loads(line)
            key = packet["window_id"]
            if key in seen or key not in all_keys:
                raise ValueError(f"Unexpected packet in {source}")
            seen.add(key)
            if key in keep:
                out.write(line)
                yield packet
    if seen != all_keys:
        raise ValueError(f"Source packet coverage differs in {source}")


def write_mimic(output, base_manifest, m0_manifest, expansion_manifest):
    folder = output / "mimic"
    private = folder / "private"
    private.mkdir(parents=True)
    base = BASE / "mimic" / "private"
    cohort = rows_by_key(read_rows(base / "cohort.csv"))
    labels = rows_by_key(read_rows(base / "outcomes.csv"))
    keep, step_down = screen_mimic(cohort, labels, base_manifest["reference_csv_sha256"])
    totals = defaultdict(Counter)
    expected = ("n", "known", "death", "unknown", "empty", "shared_events", "retained_at_step_down")
    for row in cohort.values():
        key = row["window_id"]
        group = (int(row["landmark_h"]), row["partition"])
        dead = labels[key]["hospital_death"]
        totals[group]["source_n"] += 1
        if key not in keep:
            totals[group]["excluded_n"] += 1
            totals[group]["excluded_deaths"] += dead == "1"
            continue
        totals[group]["n"] += 1
        totals[group]["known"] += bool(dead)
        totals[group]["death"] += dead == "1"
        totals[group]["unknown"] += not dead
        units = {unit.strip().casefold() for unit in row["landmark_unit"].split("|")}
        totals[group]["retained_at_step_down"] += bool(units & step_down)

    all_keys = set(cohort)
    retained = subset_table(base / "cohort.csv", private / "cohort.csv", all_keys, keep)
    outcomes = subset_table(base / "outcomes.csv", private / "outcomes.csv", all_keys, keep)
    features = subset_table(M0 / "mimic/private/m0.csv", private / "m0.csv", all_keys, keep)
    medication = subset_table(MEDICATION / "private/medication_sensitivity.csv",
                              private / "medication_sensitivity.csv", all_keys, keep)
    schema = read_json(M0 / "feature_schema.json")
    columns = [spec["name"] for spec in schema]
    if len(columns) != m0_manifest["feature_columns"] or list(features[0]) != ["window_id", *columns]:
        raise ValueError("Strict M0 schema differs from the accepted 128-column schema")
    copyfile(M0 / "feature_schema.json", output / "feature_schema.json")
    tokens = {spec["concept"] for spec in schema if "concept" in spec}
    vitals = {spec["concept"] for spec in schema if spec["group"] == "vital"}
    missing, coverage, metric_counts, wards = Counter(), Counter(), Counter(), Counter()

    packets = subset_packets(base / "encoder_windows.jsonl", output / "mimic" / PACKET, all_keys, keep)
    for row, label, feature, med, packet in zip(retained, outcomes, features, medication, packets, strict=True):
        key, hour, part = row["window_id"], int(row["landmark_h"]), row["partition"]
        if ({key, label["window_id"], feature["window_id"], med["window_id"], packet["window_id"]} != {key}
                or packet["landmark_h"] != hour or len(packet["events"]) != int(row["visible_events"])):
            raise ValueError("Retained common inputs are misaligned")
        group = hour, part
        events = packet["events"]
        totals[group]["empty"] += not events
        totals[group]["shared_events"] += len(events)
        wards[(*group, row["landmark_unit"])] += 1
        for name in columns:
            missing[(*group, name)] += not feature[name]
        for name, value in med.items():
            if name not in ("window_id", "gcs_motor_assessment_s"):
                metric_counts[(*group, name, value or "unknown")] += 1
        seen_hours = defaultdict(set)
        token_counts = Counter()
        for event in events:
            token = event["concept"]
            if token not in tokens or not 0 <= event["occurred_s"] <= event["recorded_s"] <= hour * 3600:
                raise ValueError("Shared packet is outside the approved input contract")
            token_counts[token] += 1
            if token in vitals:
                seen_hours[token].add(min(int(event["occurred_s"] // 3600), hour - 1))
        for token, count in token_counts.items():
            coverage[(*group, token, "observed")] += 1
            coverage[(*group, token, "events")] += count
            coverage[(*group, token, "hours")] += len(seen_hours[token])

    dump_rows(folder / "feature_missingness.csv", ("landmark_h", "partition", "feature", "total", "missing"),
              ((*g, name, counts["n"], missing[(*g, name)])
               for g, counts in sorted(totals.items()) for name in columns))
    dump_rows(folder / "landmark_unit_counts.csv", ("landmark_h", "partition", "landmark_unit", "patients"),
              ((*key, n) for key, n in sorted(wards.items())))
    dump_rows(folder / "medication_coverage.csv", ("landmark_h", "partition", "variable", "status", "patients"),
              ((*key, n) for key, n in sorted(metric_counts.items())))
    dump_rows(folder / "event_coverage.csv",
              ("landmark_h", "partition", "hospital_id", "concept", "eligible", "observed", "absent",
               "events", "observed_vital_hours"),
              ((*g, "all", token, counts["n"], coverage[(*g, token, "observed")],
                counts["n"] - coverage[(*g, token, "observed")], coverage[(*g, token, "events")],
                coverage[(*g, token, "hours")])
               for g, counts in sorted(totals.items()) for token in sorted(tokens)))

    groups = [dict(landmark_h=g[0], partition=g[1], source_n=c["source_n"], excluded_n=c["excluded_n"],
                   excluded_deaths=c["excluded_deaths"], **{field:c[field] for field in expected},
                   early_gcs_motor_available=c["n"] - missing[(*g, "gcs_motor_first_0_6h_hours_ago")],
                   recent_gcs_motor_available=c["n"] - missing[(*g, "gcs_motor_recent_last")])
              for g, c in sorted(totals.items())]
    expanded = write_expanded(output, retained, cohort, tokens, expansion_manifest)
    return groups, expanded


def write_expanded(output, retained, source_rows, common, manifest):
    database = manifest["databases"]["mimic"]
    allowed = set(database["permitted_tokens"])
    rows = {r["window_id"]: r for r in retained if r["landmark_h"] == "24"}
    all_24 = {key for key, r in source_rows.items() if r["landmark_h"] == "24"}
    file = output / "mimic/private/encoder_windows_expanded_24h.jsonl"
    packets = subset_packets(EXPANSION / "mimic" / PACKET, file, all_24, set(rows))
    totals, eligible, observed, events_by_token = Counter(), Counter(), Counter(), Counter()
    with (output / "mimic" / PACKET).open("rb") as handle:
        shared = (packet for line in handle if (packet := json.loads(line))["landmark_h"] == 24)
        for base, expanded in zip(shared, packets, strict=True):
            if base["window_id"] != expanded["window_id"] or expanded["landmark_h"] != 24:
                raise ValueError("Retained expansion is misaligned")
            split = rows[base["window_id"]]["partition"], rows[base["window_id"]]["hospital_id"]
            extra = [e for e in expanded["events"] if e["concept"] not in common]
            kept_common = [e for e in expanded["events"] if e["concept"] in common]
            if kept_common != base["events"]:
                raise ValueError("Expansion altered a shared event")
            if any(e["concept"] not in allowed or not 0 <= e["occurred_s"] <= e["recorded_s"] <= 86400 for e in extra):
                raise ValueError("Expanded packet is outside the approved input contract")
            eligible[split] += 1
            part = split[0]
            for name, val in (("windows", 1), ("windows_with_additions", bool(extra)),
                              ("base_empty", not kept_common), ("expanded_empty", not expanded["events"]),
                              ("base_events", len(kept_common)), ("extra_events", len(extra))):
                totals[part, name] += val
            counts = Counter(e["concept"] for e in extra)
            events_by_token.update(counts)
            for token in counts:
                observed[(*split, token)] += 1
    table = output / "mimic/expanded_event_coverage_24h.csv"
    dump_rows(table, ("partition", "hospital_id", "concept", "eligible", "patients_with_token"),
              ((*split, token, n, observed[(*split, token)])
               for split, n in sorted(eligible.items()) for token in sorted(allowed)))
    crosswalk = read_rows(EXPANSION / "expanded_event_crosswalk.csv")
    for row in crosswalk:
        if row["database"] == "mimic":
            token = row["concept"]
            hospitals = {split[1] for split in eligible if observed[(*split, token)]}
            row.update(patients=sum(observed[(*split, token)] for split in eligible),
                       hospitals=len(hospitals), events=events_by_token[token])
            if token in allowed:
                row["status"] = "included_observed" if row["events"] else "supported_not_observed"
    dump_rows(output / "expanded_event_crosswalk_24h.csv", tuple(crosswalk[0]), (row.values() for row in crosswalk))
    return [dict(partition=p, **{metric: n for (part, metric), n in totals.items() if part == p})
            for p in sorted({split[0] for split in eligible})]


def build(output):
    base = read_json(BASE / "mimic/manifest.json")
    m0 = read_json(M0 / "manifest.json")
    expansion = read_json(EXPANSION / "manifest.json")
    medication = read_json(MEDICATION / "manifest.json")
    expected = m0["databases"]["mimic"]["source_sha256"]
    if expected != expansion["databases"]["mimic"]["source_hashes"]:
        raise ValueError("M0 and expanded data do not reference the same common windows")
    verify_hashes(BASE / "mimic", expected)
    verify_hashes(M0, m0["output_sha256"])
    verify_hashes(EXPANSION, expansion["sha256"])
    verify_hashes(MEDICATION, {"private/medication_sensitivity.csv": medication["matrix_sha256"]})
    groups, expanded = write_mimic(output, base, m0, expansion)
    filenames = dict(cohort="cohort.csv", outcomes="outcomes.csv", shared_events="encoder_windows.jsonl", m0="m0.csv",
                     expanded_events_24h="encoder_windows_expanded_24h.jsonl",
                     medication="medication_sensitivity.csv")
    info = dict(
        rule="A verified physical ICU transfer interval must cover the index time T0. Contiguous monitored intermediate or step-down intervals count toward monitoring.",
        path_base=".",
        analysis_inputs={"mimic": {k: f"{TARGET.name}/mimic/private/{v}" for k, v in filenames.items()}},
        source_manifests={
            f"{path.relative_to(ROOT).as_posix()}/manifest.json": sha256(path / "manifest.json")
            for path in (BASE / "mimic", M0, EXPANSION, MEDICATION)},
        m0_feature_columns=m0["feature_columns"], m0_missing_indicators=m0["missing_indicators"],
        cohort={"mimic": groups}, expansion_24h={"mimic": expanded},
        output_sha256={p.relative_to(output).as_posix():sha256(p)
                       for p in sorted(output.rglob("*")) if p.is_file()},
    )
    write_json(output / "manifest.json", info)
    return info


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true", help="Verify the archived subset files against its original receipt")
    args = parser.parse_args()
    if args.verify:
        info = read_json(TARGET / "manifest.json")
        verify_hashes(TARGET, info["output_sha256"])
        print(json.dumps({key: info[key] for key in ("cohort", "expansion_24h")}, ensure_ascii=False, indent=2))
        return
    if TARGET.exists():
        parser.error("Use --verify for an existing output directory")
    with TemporaryDirectory(prefix=".strict-icu-", dir=ROOT) as temporary:
        stage = Path(temporary) / "payload"
        info = build(stage)
        stage.rename(TARGET)
    print(json.dumps({key: info[key] for key in ("cohort", "expansion_24h")}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
