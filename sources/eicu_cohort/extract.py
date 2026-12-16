"""Extract both continuous-care cohorts to separately verified, private data packages."""

import argparse
import csv
import hashlib
import json
import math
import re
import sys
import tempfile
from collections import Counter
from contextlib import ExitStack
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROJECT = HERE
AUDIT = PROJECT / "audit"
sys.path[:0] = [str(AUDIT), str(PROJECT / "data-prep")]

from cohorts import (HOURS, attach_mimic_demographics, build_eicu_landmarks, check_source_membership,
                     eicu_cohort_query, identity, load_mimic_landmarks)
from events import fetch_eicu, fetch_mimic, input_contract, medications
from features import Event
from run_audit import DB_HELPER, SQL_HEADER, make_connector
from summary import SECOND, cleaned_events, feature_schema, summarize
from treatment import assess


COHORT_FIELDS = ("window_id", "patient_key", "admission_key", "index_stay_key", "landmark_h",
                 "partition", "era", "hospital_id", "age", "sex", "sex_status", "landmark_unit", "visible_events")
PACKAGE_KEYS = {"concept", "occurred_s", "recorded_s", "value"}


def write_json(path, body):
    path.write_text(json.dumps(body, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def sha256(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def csv_table(path):
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def writer(handle, fields):
    out = csv.writer(handle, lineterminator="\n")
    out.writerow(fields)
    return out


def dump_rows(path, fields, rows):
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer(handle, fields).writerows(rows)


def verified_snapshot(connection):
    connection.rollback()
    connection.execute("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ, READ ONLY")
    state = connection.execute("SELECT current_setting('transaction_read_only'), current_setting('transaction_isolation')").fetchone()
    if state != ("on", "repeatable read"):
        raise RuntimeError("Source transaction was not opened on a read-only snapshot")


def audit_totals(denominators, grouped):
    return [dict(landmark_h=hour, partition=part, n=n, known=n - grouped[hour, part, "unknown"],
                 death=grouped[hour, part, "death"], unknown=grouped[hour, part, "unknown"],
                 empty=grouped[hour, part, "empty"], lab_only=grouped[hour, part, "lab_only"],
                 shared_events=grouped[hour, part, "events"],
                 clock_conflict_events=grouped[hour, part, "conflicts"],
                 gcs_explicitly_unassessable=grouped[hour, part, "gcs_unassessable"])
            for (hour, part, hospital), n in sorted(denominators.items()) if hospital == "all"]


def export(stage, database, patients, events, notes, schema, shared, med):
    private = stage / "private"
    private.mkdir()
    cols = [c["name"] for c in schema]
    laboratories = {c["concept"] for c in schema if c["group"] == "lab"}
    denominators, observed, measure_counts, hour_counts = Counter(), Counter(), Counter(), Counter()
    empty_features, totals, medication_counts = Counter(), Counter(), Counter()
    units = Counter()
    instances = sorted(((hour, p["partition"], identity(database, p["patient_id"]), p)
                        for p in patients for hour in p["_eligible_hours"]), key=lambda x: x[:3])

    with ExitStack() as stack:
        def open_file(name):
            return stack.enter_context((private / name).open("w", encoding="utf-8", newline="\n"))

        cohort = writer(open_file("cohort.csv"), COHORT_FIELDS)
        outcomes = writer(open_file("outcomes.csv"), ("window_id", "hospital_death"))
        matrix = writer(open_file("m0.csv"), ("window_id", *cols))
        windows = open_file("encoder_windows.jsonl")
        sensitivity = (writer(open_file("medication_sensitivity.csv"),
                       ("window_id", "gcs_motor_assessment_s", "sedation_at_assessment", "paralytic_last_12h",
                        "paralytic_at_assessment")) if database == "mimic" else None)
        for hour, part, key, person in instances:
            window_id = f"{database}:{key}:{hour}h"
            person_id = person["patient_id"]
            note_rows = notes.get((person_id, hour), ())
            cleaned, discarded = cleaned_events(events.get((person_id, hour), ()), note_rows, hour)
            values, hourly = summarize(cleaned, schema, person["age"], person["sex"], hour)
            counts = Counter(event.concept for event in cleaned)
            hospital = person["hospital_id"]
            for place in ("all", hospital) if database == "eicu" else ("all",):
                denominators[hour, part, place] += 1
                for concept, count in counts.items():
                    observed[hour, part, place, concept] += 1
                    measure_counts[hour, part, place, concept] += count
                    hour_counts[hour, part, place, concept] += hourly.get(concept, 0)
            for name, value in values.items():
                empty_features[hour, part, name] += int(value is None)
            units[hour, part, person["landmark_unit"][hour] or "unknown"] += 1
            label = person["outcome"]
            totals[hour, part, "death"] += int(label == 1)
            totals[hour, part, "unknown"] += int(label is None)
            totals[hour, part, "empty"] += int(not cleaned)
            totals[hour, part, "lab_only"] += int(bool(counts) and counts.keys() <= laboratories)
            totals[hour, part, "events"] += len(cleaned)
            totals[hour, part, "conflicts"] += discarded
            totals[hour, part, "gcs_unassessable"] += int(any(n.reason == "gcs_unassessable" or
                                                            n.reason == "gcs_explicitly_untestable" for n in note_rows))
            cohort.writerow((window_id, key, identity(database + "-admission", person["admission_id"]),
                             identity(database + "-stay", person["index_stay_id"]), hour, part, person["era"],
                             hospital, person["age"], person["sex"], {-1: "female", 1: "male", 0: "unknown"}[person["sex"]],
                             person["landmark_unit"][hour], len(cleaned)))
            outcomes.writerow((window_id, label))
            matrix.writerow((window_id, *(values[name] for name in cols)))
            packet = dict(window_id=window_id, landmark_h=hour,
                          events=[dict(concept=e.concept, occurred_s=e.occurred_s, recorded_s=e.available_s, value=e.value)
                                  for e in cleaned])
            windows.write(json.dumps(packet, ensure_ascii=False, allow_nan=False, separators=(",", ":")) + "\n")
            if sensitivity is not None:
                last = next((e.occurred_s for e in reversed(cleaned) if e.concept == "obs:gcs_motor:score"), None)
                cutoff = hour * SECOND
                evidence = med.get(person_id, ())
                sed = None if last is None else assess(evidence, "sedative", last, last, available_by=cutoff)[0]
                paralysis = assess(evidence, "paralytic", cutoff - 12 * SECOND, cutoff)[0]
                par_now = None if last is None else assess(evidence, "paralytic", last, last, available_by=cutoff)[0]
                sensitivity.writerow((window_id, last, sed, paralysis, par_now))
                for field, value in (("sedation_at_assessment", sed), ("paralytic_last_12h", paralysis),
                                     ("paralytic_at_assessment", par_now)):
                    medication_counts[hour, part, field, "missing" if value is None else str(value)] += 1

    coverage_rows = []
    for (hour, part, hospital), n in sorted(denominators.items()):
        for token in sorted(shared):
            key = (hour, part, hospital, token)
            coverage_rows.append((*key, n, observed[key], n - observed[key], measure_counts[key], hour_counts[key]))
    dump_rows(stage / "event_coverage.csv", ("landmark_h", "partition", "hospital_id", "concept", "eligible", "observed",
             "absent", "events", "observed_vital_hours"), coverage_rows)
    dump_rows(stage / "feature_missingness.csv", ("landmark_h", "partition", "feature", "total", "missing"),
              ((h, p, name, denominators[h, p, "all"], n) for (h, p, name), n in sorted(empty_features.items())))
    dump_rows(stage / "landmark_unit_counts.csv", ("landmark_h", "partition", "landmark_unit", "patients"),
              ((*k, n) for k, n in sorted(units.items())))
    if medication_counts:
        dump_rows(stage / "medication_sensitivity_counts.csv", ("landmark_h", "partition", "variable", "status", "patients"),
                  ((*k, n) for k, n in sorted(medication_counts.items())))
    write_json(stage / "feature_schema.json", schema)
    return audit_totals(denominators, totals)


def verify_payload(stage, schema, shared, expected):
    private = stage / "private"
    columns = [c["name"] for c in schema]
    cohort, outcome, matrix = (csv_table(private / name) for name in ("cohort.csv", "outcomes.csv", "m0.csv"))
    expected_n = sum(r["n"] for r in expected)
    if not len(cohort) == len(outcome) == len(matrix) == expected_n or not expected_n:
        raise ValueError("Cohort, outcomes, and M0 row counts disagree")
    checked = Counter()
    identities = set()
    with (private / "encoder_windows.jsonl").open(encoding="utf-8") as handle:
        packets = (json.loads(line) for line in handle)
        for person, label, features, packet in zip(cohort, outcome, matrix, packets, strict=True):
            key, horizon = person["window_id"], int(person["landmark_h"])
            part = person["partition"]
            if (key in identities or not key == label["window_id"] == features["window_id"] == packet["window_id"]
                    or packet["landmark_h"] != horizon or horizon not in HOURS
                    or label["hospital_death"] not in {"", "0", "1"}
                    or list(features) != ["window_id", *columns]):
                raise ValueError("Invalid patient-window alignment or M0 schema")
            identities.add(key)
            events = []
            for e in packet["events"]:
                if (set(e) != PACKAGE_KEYS or e["concept"] not in shared or not math.isfinite(e["value"])
                        or not 0 <= e["occurred_s"] <= e["recorded_s"] <= horizon * SECOND):
                    raise ValueError("Invalid shared event in the exported window")
                events.append(Event(e["concept"], e["occurred_s"], e["recorded_s"], e["value"]))
            if len(set(events)) != int(person["visible_events"]) or len(set(events)) != len(events):
                raise ValueError("Encoder event count or duplicate check failed")
            recalculated, _ = summarize(events, schema, int(person["age"]), int(person["sex"]), horizon)
            if any(features[c] != ("" if recalculated[c] is None else str(recalculated[c])) for c in columns):
                raise ValueError("M0 values do not round-trip with the cleaned event window")
            checked[horizon, part, "n"] += 1
            checked[horizon, part, "known"] += int(bool(label["hospital_death"]))
            checked[horizon, part, "death"] += int(label["hospital_death"] == "1")
            checked[horizon, part, "unknown"] += int(not label["hospital_death"])
            checked[horizon, part, "empty"] += int(not events)
            checked[horizon, part, "shared_events"] += len(events)
    for row in expected:
        for field in ("n", "known", "death", "unknown", "empty", "shared_events"):
            if checked[row["landmark_h"], row["partition"], field] != row[field]:
                raise ValueError("Audit counts do not match the exported data")
    med_path = private / "medication_sensitivity.csv"
    if med_path.exists():
        med = csv_table(med_path)
        if [r["window_id"] for r in med] != [r["window_id"] for r in cohort]:
            raise ValueError("MIMIC medication sensitivity rows are misaligned")
    return expected_n


def extract_database(connect, database, run, contract):
    shared, config, membership_hash, models, mapping_hash = contract
    schema = feature_schema(shared)
    final = run / database
    if final.exists():
        raise FileExistsError(f"Verified payload directory already exists: {final}")
    stage = Path(tempfile.mkdtemp(prefix=f".{database}-", dir=run))
    metadata = dict(database=database, event_mapping_sha256=mapping_hash, encoders=models,
                    source_membership_sha256=membership_hash)
    med = {}
    with connect(database) as connection:
        verified_snapshot(connection)
        if database == "mimic":
            patients, snapshots = load_mimic_landmarks()
            source = HERE / "private/source_membership/stays.npz"
            metadata.update(reference_csv_sha256=snapshots,
                            source_intersections=check_source_membership(patients, source, membership_hash))
            attach_mimic_demographics(connection, patients)
            events, notes, dictionary, diagnoses = fetch_mimic(connection, patients, shared)
            dump_rows(stage / "live_mimic_event_dictionary.csv", tuple(dictionary[0]),
                      (tuple(row.values()) for row in dictionary))
            dump_rows(stage / "event_mapping_qc.csv", ("landmark_h", "concept", "itemid", "raw_unit", "decision", "rows"),
                      ((*key, n) for key, n in sorted(diagnoses.items())))
            med, med_dictionary, med_counts = medications(connection, patients)
            dump_rows(stage / "live_mimic_medication_dictionary.csv", tuple(med_dictionary[0]),
                      (tuple(row.values()) for row in med_dictionary))
            dump_rows(stage / "medication_source_counts.csv", ("source", "agent", "records"),
                      ((*key, n) for key, n in sorted(med_counts.items())))
        else:
            source_sql = (AUDIT / "eicu_cohort.sql").read_text(encoding="utf-8-sig")
            if tuple(source_sql.splitlines()[:2]) != SQL_HEADER:
                raise ValueError("eICU audit SQL lost its read-only header")
            sql = eicu_cohort_query(source_sql)
            (stage / "eicu_candidate_query.sql").write_text(sql, encoding="utf-8")
            metadata["existing_eicu_audit_sql_sha256"] = sha256(AUDIT / "eicu_cohort.sql")
            inventory = connection.execute("""
              SELECT coalesce(lower(trim(unittype)),''),coalesce(lower(trim(unitstaytype)),''),count(*)
              FROM public.patient GROUP BY 1,2 ORDER BY 1,2
            """).fetchall()
            dump_rows(stage / "unit_type_inventory.csv", ("unit_type", "unit_stay_type", "stays"), inventory)
            patients, flow = build_eicu_landmarks(connection, "\n".join(sql.splitlines()[2:]))
            write_json(stage / "cohort_flow.json", flow)
            print("eICU verified landmark patients", {h: sum(h in p["_eligible_hours"] for p in patients) for h in HOURS}, flush=True)
            events, notes, sources, diagnostics = fetch_eicu(connection, patients, shared, config)
            dump_rows(stage / "event_mapping_qc.csv", ("landmark_h", "concept", "source", "source_label",
                      "lab_type", "system_unit", "interface_unit", "decision", "rows"),
                      ((*key, n) for key, n in sorted(sources.items())))
            metadata["source_deduplication"] = diagnostics
    summary = export(stage, database, patients, events, notes, schema, shared, med)
    count = verify_payload(stage, schema, shared, summary)
    metadata.update(verified_windows=count, groups=summary, input_columns=len(schema),
                    verified_source_transaction="read only / repeatable read")
    metadata["sha256"] = {p.relative_to(stage).as_posix(): sha256(p) for p in sorted(stage.rglob("*")) if p.is_file()}
    write_json(stage / "manifest.json", metadata)
    if stage.resolve().parent != run.resolve() or final.resolve().parent != run.resolve():
        raise ValueError("Invalid publication paths")
    stage.rename(final)
    print(json.dumps(dict(database=database, verified_windows=count, groups=summary), ensure_ascii=False), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--database", choices=("mimic", "eicu", "both"), default="both")
    parser.add_argument("--run", default="run_01")
    args = parser.parse_args()
    if not re.fullmatch(r"run_[0-9]+", args.run):
        parser.error("--run must be of the form run_01")
    run = HERE / args.run
    if run.resolve().parent != HERE:
        raise ValueError("Output must stay in the continuous-care preparation directory")
    run.mkdir(exist_ok=True)
    contract = input_contract(PROJECT)
    connect = make_connector(DB_HELPER)
    for database in ("mimic", "eicu") if args.database == "both" else (args.database,):
        extract_database(connect, database, run, contract)


if __name__ == "__main__":
    main()
