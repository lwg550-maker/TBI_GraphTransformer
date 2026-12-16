"""Refresh eICU common inputs with nursing aliases and bedside-monitor fallback."""

import argparse
import csv
import json
from collections import Counter, defaultdict
from contextlib import ExitStack
from itertools import groupby
from pathlib import Path
from tempfile import TemporaryDirectory

from psycopg.rows import dict_row

from prepare_eicu_physical_landmarks import (
    DB_HELPER, HERE, HOURS, PROJECT, attach_source, episodes, load_reference, make_connector,
    stable_window, verified_snapshot, verify_tables, write_qc,
)
from events import input_contract
from eicu_events import EXTRA_NURSE_GCS, EXTRA_NURSE_VITALS, Mapping, OLD_MAPPING, QUERIES
from extract_expansion import as_packet, order
from features import Event, Rejection
from m0_122 import group_concepts, summarize
from rebuild_m0 import sha256, verify_hashes, write_json
from run_audit import SOURCE_ROOT
from shared_eicu_verify import FROZEN_CATALOG, SCOPE, iter_events, scope
from summary import cleaned_events


BASELINE = "analysis_manifest_before_shared_refresh.json"
OUTPUT = "eicu_shared_refresh_run_01"
REFRESH_CROSSWALK = "audit/eicu_shared_refresh_crosswalk.csv"
MONITOR_NAMES = ("heart_rate", "spo2", "temperature_c", "sbp", "dbp", "map")
NURSE_NAMES = (*EXTRA_NURSE_VITALS.values(), *(spec[0] for spec in EXTRA_NURSE_GCS.values()))


def packet_events(handle):
    return (json.loads(line) for line in handle)


def inputs():
    baseline = json.loads((HERE / BASELINE).read_text(encoding="utf-8"))
    verify_hashes(HERE, baseline["sha256"])
    return baseline, {key: HERE / path for key, path in baseline["analysis_inputs"]["eicu"].items()}


def nursing(connection, patients, mapping, concepts, extended):
    observed, notes = defaultdict(list), defaultdict(list)
    source_counts, diagnostics = Counter(), defaultdict(Counter)
    time_ok = Counter()
    time_labels = Counter()

    def note(person, hour, token, occurred, available, reason):
        notes[person, hour].append(Rejection(token, occurred, available, reason))

    def count_alias(person, offset, hours, raw):
        if raw["available"] is None:
            return
        obs, entry = offset + 60 * raw["obs"], offset + 60 * raw["available"]
        for hour in hours:
            if 0 <= obs <= entry <= hour * 3600:
                key = patients[person]["patient_id"], hour
                time_ok[key] += 1
                time_labels[hour, raw["category"], raw["label"], raw["name"]] += 1

    for person, hour, event in iter_events(
            patients, connection, mapping, concepts, source_counts, diagnostics, note,
            nurse_extended=extended, selected_sources={"ventilation", "nurse"},
            on_nurse_row=count_alias if extended else None):
        observed[patients[person]["patient_id"], hour].append(
            Event(event.concept, event.occurrence, event.available, event.value))

    windows = {}
    for patient in patients:
        for hour in patient["_eligible_hours"]:
            key = patient["patient_id"], hour
            cleaned, _ = cleaned_events(observed.get(key, ()), notes.get(key, ()), hour)
            windows[stable_window(patient, hour)] = as_packet(cleaned)
    return windows, time_ok, time_labels, source_counts


def needed_monitors(path, before_nurse, after_nurse, nurse_tokens, monitor_tokens):
    missing = {}
    with path.open(encoding="utf-8") as handle:
        for packet in packet_events(handle):
            key = packet["window_id"]
            original = packet["events"]
            fixed = [e for e in original if e["concept"] not in nurse_tokens]
            if [e for e in original if e["concept"] in nurse_tokens] != before_nurse.pop(key):
                raise ValueError("The unchanged nursing rules did not reproduce the released input")
            present = {e["concept"] for e in fixed + after_nurse[key]}
            missing[key] = monitor_tokens - present
    if before_nurse:
        raise ValueError("Nursing extraction contains windows outside the released cohort")
    return missing


def monitor_events(connection, patients, missing, mapping):
    selected = [p for p in patients if any(missing[stable_window(p, h)] for h in p["_eligible_hours"])]
    start, params = scope(selected)
    candidates = defaultdict(dict)
    qc = Counter()
    for table in ("periodic", "aperiodic"):
        query = QUERIES[table].replace("SELECT p.stay,", "SELECT p.person, p.stay,")
        if table == "periodic":
            query = query.replace(", x.respiration", "").replace(",x.respiration", "")
        with connection.cursor(name="refresh_" + table, row_factory=dict_row) as cursor:
            cursor.itersize = 12000
            cursor.execute(SCOPE + query + " ORDER BY p.person", params)
            for person, rows in groupby(cursor, key=lambda r: r["person"]):
                patient = selected[person]
                for row in rows:
                    for e in mapping.from_row(table, row, start[row["stay"]], {}, {}):
                        for hour in patient["_eligible_hours"]:
                            key = stable_window(patient, hour)
                            if not (e.concept in missing[key] and 0 <= e.occurrence == e.available <= hour * 3600):
                                continue
                            status = e.rejection or "valid_before_deduplication"
                            qc[hour, table, e.concept, status] += 1
                            if not e.rejection:
                                event = Event(e.concept, e.occurrence, e.available, e.value)
                                # Periodic is the first provenance label for exact duplicates only.
                                candidates[key].setdefault(event, table)
    result = {}
    for key, events in candidates.items():
        hour = int(key.rsplit(":", 1)[1][:-1])
        kept, _ = cleaned_events(events, (), hour)
        result[key] = as_packet(kept)
        for event in events:
            qc[hour, events[event], event.concept, "unique_before_clock_conflict"] += 1
        for event in kept:
            qc[hour, events[event], event.concept, "retained"] += 1
    return result, qc


def signature(event):
    return event["concept"], event["occurred_s"], event["recorded_s"], event["value"]


def summarize_change(hour, step, before, after, counts, coverage):
    old, new = {signature(r) for r in before}, {signature(r) for r in after}
    added, removed = new - old, old - new
    values = dict(added=len(added), removed=len(removed), net=len(after) - len(before),
                  patients_with_additions=int(bool(added)),
                  empty_before=int(not before), empty_after=int(not after),
                  empty_recovered=int(not before and bool(after)),
                  newly_empty=int(bool(before) and not after))
    counts.update({(hour, step, k): n for k, n in values.items()})
    old_concepts = {e[0] for e in old}
    for concept, n in Counter(e[0] for e in added).items():
        coverage[hour, step, concept, "added_events"] += n
        coverage[hour, step, concept, "patients_with_additions"] += 1
        coverage[hour, step, concept, "newly_covered_patients"] += concept not in old_concepts
    for concept, n in Counter(e[0] for e in removed).items():
        coverage[hour, step, concept, "removed_events"] += n
    return bool(added)


def emit(target, paths, patients, shared, nurse_tokens, nursing_after, monitor, time_ok):
    private = target / "private"
    private.mkdir()
    schema = json.loads(paths["feature_schema"].read_text(encoding="utf-8"))
    write_json(target / "feature_schema.json", schema)
    names = [item["name"] for item in schema]
    groups = group_concepts(shared)
    lookup = {stable_window(p, h): (p["patient_id"], h) for p in patients for h in p["_eligible_hours"]}
    counts, by_token, missing, input_counts = Counter(), Counter(), Counter(), Counter()
    distinct_people = defaultdict(set)
    original_empty = []
    with ExitStack() as stack:
        def read(role):
            return stack.enter_context(paths[role].open(encoding="utf-8", newline=""))

        def write(name):
            return stack.enter_context((private / name).open("w", encoding="utf-8", newline=""))

        cohort = csv.DictReader(read("cohort"))
        updated_cohort = csv.DictWriter(write("cohort.csv"), fieldnames=cohort.fieldnames, lineterminator="\n")
        updated_cohort.writeheader()
        m0 = csv.writer(write("m0.csv"), lineterminator="\n")
        m0.writerow(("window_id", *names))
        shared_output = write("encoder_windows.jsonl")
        expanded_output = write("encoder_windows_expanded.jsonl")
        for row, old, expanded in zip(cohort, packet_events(read("shared_events")),
                                      packet_events(read("expanded_events")), strict=True):
            key = row["window_id"]
            patient, hour = lookup.pop(key)
            if not key == old["window_id"] == expanded["window_id"] or hour != int(row["landmark_h"]):
                raise ValueError("Baseline inputs are misaligned")
            before = old["events"]
            unchanged = [e for e in before if e["concept"] not in nurse_tokens]
            new_nurse = sorted(unchanged + nursing_after[key], key=order)
            new_monitors = monitor.get(key, [])
            after = sorted(new_nurse + new_monitors, key=order)
            for step, a, b in (("nursing", before, new_nurse), ("monitor", new_nurse, after)):
                if summarize_change(hour, step, a, b, counts, by_token):
                    distinct_people[step].add(patient)
            if not before:
                original_empty.append(dict(window_id=key, landmark_h=hour, eligible_new_nursing_rows=time_ok[patient, hour],
                                           after_nursing=len(new_nurse), added_monitor_events=len(new_monitors),
                                           final_shared_events=len(after)))
            extra = [e for e in expanded["events"] if e["concept"] not in shared]
            if [e for e in expanded["events"] if e["concept"] in shared] != before:
                raise ValueError("Baseline expanded input differs from its shared input")
            combined = sorted(after + extra, key=order)
            row["visible_events"] = len(after)
            updated_cohort.writerow(row)
            features = summarize(after, groups, int(row["age"]), int(row["sex"]), hour, True)
            m0.writerow((key, *(features[name] for name in names)))
            missing.update({(hour, name): int(value is None) for name, value in features.items()})
            input_counts.update({(hour, "windows"): 1, (hour, "shared_events"): len(after),
                                 (hour, "shared_empty"): int(not after), (hour, "expanded_events"): len(combined),
                                 (hour, "extra_events"): len(extra), (hour, "windows_with_extra"): int(bool(extra))})
            for out, events in ((shared_output, after), (expanded_output, combined)):
                out.write(json.dumps(dict(window_id=key, landmark_h=hour, events=events),
                                     allow_nan=False, separators=(",", ":")) + "\n")
    if lookup:
        raise ValueError("Some reference windows did not appear in the updated release")
    (private / "outcomes.csv").write_bytes(paths["outcomes"].read_bytes())
    write_qc(private / "original_empty_windows.csv",
             ("window_id", "landmark_h", "eligible_new_nursing_rows", "after_nursing", "added_monitor_events", "final_shared_events"),
             (row.values() for row in original_empty))
    write_qc(target / "feature_missingness.csv", ("landmark_h", "feature", "missing", "denominator"),
             ((*k, v, input_counts[k[0], "windows"]) for k, v in sorted(missing.items())))
    write_qc(target / "shared_change_by_concept.csv", ("landmark_h", "stage", "concept", "metric", "n"),
             ((*k, v) for k, v in sorted(by_token.items())))
    return dict(
        stages={str(h): {step: {k: n for (hour, s, k), n in counts.items() if (hour, s) == (h, step)}
                         for step in ("nursing", "monitor")} for h in HOURS},
        patients_with_additions_either_landmark={step: len(keys) for step, keys in distinct_people.items()},
        inputs={str(h): {key: n for (hour, key), n in input_counts.items() if hour == h} for h in HOURS},
        original_empty_24h=[{k: v for k, v in row.items() if k != "window_id"}
                            for row in original_empty if row["landmark_h"] == 24],
    )


def build(target, output_name, baseline, paths):
    populations, reference = load_reference()
    shared, config, _, encoders, crosswalk = input_contract(PROJECT)
    if sha256(OLD_MAPPING) != FROZEN_CATALOG:
        raise ValueError("The eICU normalizer differs from its released mapping")
    mapping = Mapping(config, SOURCE_ROOT)
    nurse_tokens = {mapping.token(name) for name in NURSE_NAMES}
    monitor_tokens = {mapping.token(name) for name in MONITOR_NAMES}
    if (len(shared) != 40 or not (nurse_tokens | monitor_tokens) <= shared):
        raise ValueError("Refresh sources do not match the existing shared input contract")
    with make_connector(DB_HELPER)("eicu") as connection:
        verified_snapshot(connection)
        patients = episodes(attach_source(connection, populations), 1)
        before, *_ = nursing(connection, patients, mapping, nurse_tokens, False)
        after, time_ok, time_labels, nurse_qc = nursing(connection, patients, mapping, nurse_tokens, True)
        need = needed_monitors(paths["shared_events"], before, after, nurse_tokens, monitor_tokens)
        print("Released nursing inputs reproduced; reading monitor fallback", flush=True)
        monitor, monitor_qc = monitor_events(connection, patients, need, mapping)

    qc = emit(target, paths, patients, shared, nurse_tokens, after, monitor, time_ok)
    expected = sorted(row["eligible_new_nursing_rows"] for row in qc["original_empty_24h"])
    if expected != [0, 102]:
        raise ValueError(f"Original 24-hour empty-window regression differs: {expected}")
    checked = verify_tables(target, shared, set(config["vocabulary"]), patients)
    for h in map(str, HOURS):
        if (checked[h]["windows_with_additions"] != baseline["expansion_counts"][h]["windows"]
                or checked[h]["additional_records"] != baseline["expansion_counts"][h]["events"]):
            raise ValueError("Expanded-event coverage or counts changed")
    qc.update(reference=reference, source_mapping_sha256=crosswalk, encoders=encoders,
              baseline_analysis_manifest_sha256=sha256(HERE / BASELINE),
              time_rules=dict(nurse="observation and entry clocks", monitor="observationOffset is the entry time and the proxy for occurrence"),
              independent_readback=checked)
    write_qc(target / "nursing_candidates_in_time.csv", ("landmark_h", "category", "label", "field", "rows"),
             ((*k, n) for k, n in sorted(time_labels.items())))
    write_qc(target / "nursing_source_qc.csv",
             ("landmark_h", "concept", "table", "raw_label", "lab_type", "system_unit", "interface_unit", "decision", "n"),
             ((*k, n) for k, n in sorted(nurse_qc.items())))
    write_qc(target / "monitor_source_qc.csv", ("landmark_h", "source", "concept", "decision", "n"),
             ((*k, n) for k, n in sorted(monitor_qc.items())))
    write_json(target / "refresh_qc.json", qc)
    roles = dict(baseline["analysis_inputs"]["eicu"])
    active = dict(baseline, analysis_inputs={"eicu": roles})
    replacements = {"cohort": "private/cohort.csv", "outcomes": "private/outcomes.csv",
                    "m0": "private/m0.csv", "shared_events": "private/encoder_windows.jsonl",
                    "expanded_events": "private/encoder_windows_expanded.jsonl", "feature_schema": "feature_schema.json"}
    roles.update({key: f"{output_name}/{v}" for key, v in replacements.items()})
    roles["shared_refresh_crosswalk"] = REFRESH_CROSSWALK
    active.update(definition="eICU nursing aliases and monitor fallback with previously validated MIMIC-aligned expansion",
                  source_receipt=f"{output_name}/refresh_qc.json",
                  sha256={p: digest for p, digest in baseline["sha256"].items() if p in set(roles.values()) | set(baseline["encoders"].values())
                          or p == "audit/results/shared_concept_crosswalk.csv"})
    active["sha256"].update({f"{output_name}/{v}": sha256(target / v) for v in (*replacements.values(), "refresh_qc.json")})
    active["sha256"][REFRESH_CROSSWALK] = sha256(HERE / REFRESH_CROSSWALK)
    write_json(target / "analysis_manifest.json", active)
    return qc


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path(OUTPUT))
    args = parser.parse_args()
    final = (HERE / args.output).resolve()
    if final.parent != HERE or final.exists():
        parser.error("Choose a new release directory directly under the eICU package")
    baseline, paths = inputs()
    with TemporaryDirectory(prefix=".shared-refresh-", dir=HERE) as folder:
        target = Path(folder) / "payload"
        target.mkdir()
        qc = build(target, final.name, baseline, paths)
        target.rename(final)
    print(json.dumps({key: qc[key] for key in ("stages", "inputs", "original_empty_24h")}, ensure_ascii=False))


if __name__ == "__main__":
    main()
