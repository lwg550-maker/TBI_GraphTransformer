"""Build analysis inputs for confirmed physical ICU entry and supported ICU returns."""

import argparse
import csv
import json
from collections import Counter, defaultdict
from datetime import datetime, timedelta
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from build_icu_origin_subset import (BASE, EXPANSION, M0, MEDICATION, ROOT, TARGET,
                                     dump_rows, read_json, read_rows, rows_by_key)
from extract import DB_HELPER, PROJECT, make_connector, verified_snapshot
from extract_expansion import as_packet, extra_events, extract_mimic, order, source_rate_caps
from events import fetch_mimic, input_contract, medications
from m0_122 import columns, group_concepts, summarize
from rebuild_m0 import sha256, validate_events, verify_hashes, write_json
from summary import cleaned_events
from treatment import assess
from cohorts import identity, sex_code


ARCHIVE = ROOT / "private/reference/Statics"
PHYSICAL = ARCHIVE / "Physical_ICU_start"
DEST = ROOT / "physical_icu_landmarks_run_01"
LANDMARK_HASH = {12: "9c6af93b0e4c6223cc7893cb6afd451a8e004703cdd2eb870788d4ad2b6f866b",
                 24: "d4329f370e97b0b400e461a890f72f523fc5dfe86eed5aedd680c040701ff099"}
TOTALS = {12: (2881, 374), 24: (2290, 306)}
PERIOPERATIVE_REASONS = frozenset({"perioperative_or_sent", "perioperative_operating_room_transfer",
                                   "perioperative_pacu_with_procedure_code"})
MONITORED_UNITS = {unit.casefold(): unit for unit in (
    "Cardiac Vascular Intensive Care Unit (CVICU)", "Coronary Care Unit (CCU)",
    "Intensive Care Unit (ICU)", "Medical Intensive Care Unit (MICU)",
    "Medical/Surgical Intensive Care Unit (MICU/SICU)", "Neuro Surgical Intensive Care Unit (Neuro SICU)",
    "Surgical Intensive Care Unit (SICU)", "Trauma SICU (TSICU)",
    "Cardiology Surgery Intermediate", "Hematology/Oncology Intermediate", "Medicine/Cardiology Intermediate",
    "Neuro Intermediate", "Neuro Stepdown", "Surgery/Vascular/Intermediate", "Surgical Intermediate",
)}
MOTOR = "obs:gcs_motor:score"


def transfer_intervals(row):
    for entry in json.loads(row["transfers_json"]):
        if not entry["intime"] or (entry["eventtype"] or "").strip().casefold() == "discharge":
            continue
        start = datetime.fromisoformat(entry["intime"])
        end = datetime.fromisoformat(entry["outtime"]) if entry["outtime"] else None
        unit = MONITORED_UNITS.get((entry["careunit"] or "").strip().casefold())
        if end is None or end > start:
            yield start, end, unit


def confirmed_units(transfers, time):
    covering = [(end, unit) for start, end, unit in transfers if start <= time and (end is None or time < end)]
    if any(unit is None for _, unit in covering):
        return set()
    return {unit for end, unit in covering if end is not None}


def uncovered_intervals(transfers, start, stop):
    # A return interval may include documented intermediate or stepdown care.
    changes = sorted({start, stop} | {time for a, b, _ in transfers for time in (a, b)
                                      if time is not None and start < time < stop})
    uncovered = []
    for a, b in zip(changes, changes[1:]):
        if not confirmed_units(transfers, a):
            if uncovered and uncovered[-1][1] == a:
                uncovered[-1] = uncovered[-1][0], b
            else:
                uncovered.append((a, b))
    return uncovered


def prepare_roster(source):
    original = {}
    roster = {}
    patient_profiles = {}
    for hour, digest in LANDMARK_HASH.items():
        stem = f"mimiciv31_tbi_landmark_{hour}h_continuous_care"
        old_file = ARCHIVE / "Others" / f"TBI_mimic_{hour}h" / f"{stem}.csv"
        new_file = PHYSICAL / f"{hour}h" / f"{stem}_physical_icu_start.csv"
        verify_hashes(old_file.parent, {old_file.name: source["reference_csv_sha256"][str(hour)]})
        verify_hashes(new_file.parent, {new_file.name: digest})
        old = {r["subject_id"]: r for r in read_rows(old_file)}
        rows = read_rows(new_file)
        if (len(rows), sum(r["hospital_death"] == "1" for r in rows)) != TOTALS[hour]:
            raise ValueError("Physical ICU export counts differ from the reference")
        for row in rows:
            subject = int(row["subject_id"])
            admission = int(row["hadm_id"])
            stay = int(row["stay_id"]) if row["stay_id"] else None
            t0 = datetime.fromisoformat(row["icu_intime"])
            landmark = datetime.fromisoformat(row["landmark_time"])
            end = datetime.fromisoformat(row["continuous_care_outtime"])
            discharge = datetime.fromisoformat(row["dischtime"])
            if landmark != t0 + timedelta(hours=hour) or not landmark < end <= discharge:
                raise ValueError("Invalid landmark or monitored end")
            descriptor = subject, admission, stay, t0, row["hospital_death"]
            if patient_profiles.setdefault(subject, descriptor) != descriptor:
                raise ValueError("MIMIC index differs between the two physical ICU exports")
            key = f"mimic:{identity('mimic', subject)}:{hour}h"
            if key in roster:
                raise ValueError("Duplicate physical ICU window")
            intervals = json.loads(row["monitoring_gaps_json"])
            transfers = list(transfer_intervals(row))
            unit = row.get("careunit_at_landmark") or row["careunit_at_t24"]
            if not set(unit.split(" | ")) <= confirmed_units(transfers, landmark):
                raise ValueError("The reference landmark unit has no confirmed transfer coverage")
            gaps = []
            gap_reasons = []
            pre_landmark_gap_reasons = []
            landmark_in_bridge = False
            for gap in intervals:
                start, stop, exit_icu = (datetime.fromisoformat(gap[name])
                                        for name in ("intime", "outtime", "physical_icu_outtime"))
                reason = gap["reason"]
                within_three_hours = stop - exit_icu <= timedelta(hours=3)
                allowed_reason = (reason == "return_within_3h" if within_three_hours
                                  else reason in PERIOPERATIVE_REASONS)
                if not (t0 <= exit_icu <= start < stop < end and allowed_reason):
                    raise ValueError("Bridge conflicts with the cohort definition")
                gap_reasons.append(reason)
                if start <= landmark:
                    gaps.extend(((a - t0).total_seconds(), (b - t0).total_seconds())
                                for a, b in uncovered_intervals(transfers, start, stop) if a <= landmark)
                    pre_landmark_gap_reasons.append(reason)
                    landmark_in_bridge |= landmark < stop
            if not within_monitoring(hour * 3600, gaps):
                raise ValueError("The reference landmark falls outside confirmed monitoring")
            previous = old.get(row["subject_id"])
            reuse = (previous is not None and int(previous["hadm_id"]) == admission
                     and stay is not None and int(previous["stay_id"]) == stay
                     and datetime.fromisoformat(previous["icu_intime"]) == t0
                     and previous["hospital_death"] == row["hospital_death"] and not pre_landmark_gap_reasons)
            roster[key] = dict(patient_id=subject, admission_id=admission, index_stay_id=stay,
                               index_icu_start=t0, hour=hour, gaps=gaps, reuse=reuse,
                               gap_reasons=gap_reasons, pre_landmark_gap_reasons=pre_landmark_gap_reasons,
                               landmark_in_bridge=landmark_in_bridge,
                               label=row["hospital_death"], origin_ward=row["physical_icu_careunit"],
                               landmark_unit=unit)
            if reuse:
                original[key] = previous
    return roster, original


def verify_membership(roster, digest):
    path = ROOT / "private/source_membership/stays.npz"
    verify_hashes(path.parent, {path.name: digest})
    with np.load(path, allow_pickle=False) as data:
        overlap = set(data["patient_key"]) & {identity("mimic", r["patient_id"]) for r in roster.values()}
    if overlap:
        raise ValueError("A TBI patient overlaps frozen non-TBI pretraining data")


def refresh_profiles(connection, roster):
    refresh = {}
    for r in roster.values():
        if not r["reuse"]:
            p = refresh.setdefault(r["patient_id"], {**r, "_eligible_hours": []})
            p["_eligible_hours"].append(r["hour"])
    if not refresh:
        return refresh
    records = connection.execute("""
        SELECT h.subject_id, h.hadm_id, p.gender, p.anchor_year_group,
               p.anchor_age + extract(year FROM h.admittime)::int - p.anchor_year AS age
        FROM unnest(%s::int[], %s::int[]) AS k(subject_id, hadm_id)
        JOIN mimiciv_hosp.admissions h USING (subject_id, hadm_id)
        JOIN mimiciv_hosp.patients p USING (subject_id)
    """, ([r["patient_id"] for r in refresh.values()],
          [r["admission_id"] for r in refresh.values()])).fetchall()
    if len(records) != len(refresh):
        raise ValueError("Unexpected MIMIC demographics match count")
    for subject, admission, gender, era, age in records:
        if admission != refresh[subject]["admission_id"] or age < 18 or era not in {
                "2008 - 2010", "2011 - 2013", "2014 - 2016", "2017 - 2019", "2020 - 2022"}:
            raise ValueError("Invalid MIMIC demographics for physical ICU cohort")
        refresh[subject].update(age=age, sex=sex_code(gender), era=era, hospital_id="MIMIC",
                                partition="temporal_holdout" if era == "2020 - 2022" else "development")
    return refresh


def kept_packets(path, keys):
    result = {}
    with path.open("r", encoding="utf-8") as stream:
        for line in stream:
            packet = json.loads(line)
            key = packet["window_id"]
            if key in keys:
                if key in result:
                    raise ValueError("Duplicate reusable packet")
                result[key] = packet
    if set(result) != keys:
        raise ValueError("Reused packet set differs from the approved key list")
    return result


def within_monitoring(seconds, gaps):
    return not any(start <= seconds < stop for start, stop in gaps)


def medication_row(key, events, evidence, gaps, hour):
    assessment = min((e["occurred_s"] for e in events
                      if e["concept"] == MOTOR and e["occurred_s"] <= 21600), default=None)
    allowed = []
    for piece in evidence:
        if not within_monitoring(piece.start_s, gaps):
            continue
        end = min([piece.end_s, *(start for start, _ in gaps if piece.start_s < start < piece.end_s)])
        allowed.append(piece._replace(end_s=end))
    late = hour * 3600
    return dict(window_id=key, gcs_motor_assessment_s=assessment,
                sedation_at_assessment=(assess(allowed, "sedative", assessment, assessment, available_by=late)[0]
                                        if assessment is not None else None),
                paralytic_last_12h=assess(allowed, "paralytic", late - 43200, late)[0],
                paralytic_at_assessment=(assess(allowed, "paralytic", assessment, assessment, available_by=late)[0]
                                         if assessment is not None else None))


def materialize(output, roster, original, tokens, refresh, common, notes, additions, treatment, permits):
    mimic_dir = output / "mimic"
    private = mimic_dir / "private"
    private.mkdir(parents=True)
    source_dir = BASE / "mimic/private"
    original_rows = rows_by_key(read_rows(source_dir / "cohort.csv"))
    predictions = rows_by_key(read_rows(source_dir / "outcomes.csv"))
    old_features = rows_by_key(read_rows(M0 / "mimic/private/m0.csv"))
    old_med = rows_by_key(read_rows(MEDICATION / "private/medication_sensitivity.csv"))
    shared_old = kept_packets(source_dir / "encoder_windows.jsonl", set(original))
    expanded_old = kept_packets(EXPANSION / "mimic/private/encoder_windows.jsonl",
                                {key for key in original if roster[key]["hour"] == 24})
    groups = group_concepts(tokens)
    schema = columns(groups, include_recent_gcs=True)
    names = [s["name"] for s in schema]
    if schema != read_json(M0 / "feature_schema.json"):
        raise ValueError("Physical ICU input schema differs from the approved M0 schema")
    write_json(output / "feature_schema.json", schema)
    total, missing, coverage, meds, wards, new_counts, flags = (Counter() for _ in range(7))
    cohort, outcomes, values, med_rows = [], [], [], []
    for key, r in roster.items():
        p = original_rows[key] if r["reuse"] else refresh[r["patient_id"]]
        if r["reuse"] and (p["admission_key"] != identity("mimic-admission", r["admission_id"])
                           or p["index_stay_key"] != identity("mimic-stay", r["index_stay_id"])
                           or predictions[key]["hospital_death"] != r["label"]):
            raise ValueError("A reuse candidate no longer matches the established index and outcome")
    for key, r in sorted(roster.items(), key=lambda kv: (kv[1]["hour"],
                         (original_rows[kv[0]] if kv[1]["reuse"] else refresh[kv[1]["patient_id"]])["partition"], kv[0])):
        hour, subject, gaps = r["hour"], r["patient_id"], r["gaps"]
        prefix = subject, hour
        if r["reuse"]:
            demo = original_rows[key]
            packet = shared_old[key]
            med = old_med[key]
            expanded = expanded_old.get(key)
        else:
            demo = refresh[subject]
            events, _ = cleaned_events([e for e in common.get(prefix, ()) if within_monitoring(e.occurred_s, gaps)],
                                       [n for n in notes.get(prefix, ()) if within_monitoring(n.occurred_s, gaps)], hour)
            packet = dict(window_id=key, landmark_h=hour,
                          events=as_packet([(e.concept, e.occurred_s, e.available_s, e.value) for e in events]))
            med = medication_row(key, packet["events"], treatment.get(subject, ()), gaps, hour)
            expanded = None
            if hour == 24:
                extras = [e for e in additions.get(subject, ()) if within_monitoring(e[1], gaps)]
                expanded = {**packet, "events": sorted(packet["events"] + extra_events(extras, permits, flags), key=order)}
        events = packet["events"]
        validate_events(events, hour, tokens)
        if any(not within_monitoring(e["occurred_s"], gaps) for e in events) or packet["landmark_h"] != hour:
            raise ValueError("Invalid event timing for physical ICU monitored windows")
        feature = summarize(events, groups, int(demo["age"]), int(demo["sex"]), hour, include_recent_gcs=True)
        if r["reuse"] and any(old_features[key][col] != ("" if feature[col] is None else str(feature[col]))
                              for col in names):
            raise ValueError("A reused feature differs from the verified event-derived value")
        group = hour, demo["partition"]
        cohort.append(dict(window_id=key, patient_key=identity("mimic", subject),
                           admission_key=identity("mimic-admission", r["admission_id"]),
                           index_stay_key="" if r["index_stay_id"] is None else identity("mimic-stay", r["index_stay_id"]),
                           landmark_h=hour, partition=demo["partition"], era=demo["era"], hospital_id="MIMIC",
                           age=demo["age"], sex=demo["sex"], sex_status={-1:"female",0:"unknown",1:"male"}[int(demo["sex"])],
                           landmark_unit=r["landmark_unit"], visible_events=len(events)))
        outcomes.append((key, r["label"]))
        values.append((key, *(feature[n] for n in names)))
        med_rows.append(med)
        for field, value in (("n", 1), ("death", r["label"] == "1"), ("reused", r["reuse"]),
                             ("refreshed", not r["reuse"]), ("no_covering_stay", r["index_stay_id"] is None),
                             ("empty", not events), ("shared_events", len(events)), ("with_pre_landmark_gap", bool(gaps)),
                             ("landmark_in_covered_bridge", r["landmark_in_bridge"]),
                             ("early_gcs_motor_available", not feature["gcs_motor_missing"]),
                             ("recent_gcs_motor_available", not feature["gcs_motor_recent_missing"])):
            total[*group, field] += value
        wards[*group, r["landmark_unit"]] += 1
        for col in names:
            missing[*group, col] += feature[col] is None
        for col in ("sedation_at_assessment", "paralytic_at_assessment", "paralytic_last_12h"):
            meds[*group, col, "unknown" if med[col] in (None, "") else str(med[col])] += 1
        observed = Counter(e["concept"] for e in events)
        for token, n in observed.items():
            coverage[*group, token, "windows"] += 1
            coverage[*group, token, "events"] += n
        yield packet, expanded, group, (cohort, outcomes, values, med_rows, total, missing, coverage, meds, wards, new_counts)


def build(output, connection):
    base = read_json(BASE / "mimic/manifest.json")
    m0 = read_json(M0 / "manifest.json")
    exp = read_json(EXPANSION / "manifest.json")
    verify_hashes(BASE / "mimic", m0["databases"]["mimic"]["source_sha256"])
    verify_hashes(M0, m0["output_sha256"])
    verify_hashes(EXPANSION, exp["sha256"])
    verify_hashes(MEDICATION, {"private/medication_sensitivity.csv":read_json(MEDICATION / "manifest.json")["matrix_sha256"]})
    roster, original = prepare_roster(base)
    tokens, _, digest, encoders, _ = input_contract(PROJECT)
    if encoders != base["encoders"] or digest != base["source_membership_sha256"]:
        raise ValueError("Frozen encoder identity differs from the accepted inputs")
    verify_membership(roster, digest)
    refresh = refresh_profiles(connection, roster)
    common, notes, _, _ = fetch_mimic(connection, list(refresh.values()), tokens)
    treatment, _, _ = medications(connection, list(refresh.values()))
    additions, qc = defaultdict(list), Counter()
    extract_mimic(connection, [p for p in refresh.values() if 24 in p["_eligible_hours"]],
                  additions, qc, source_rate_caps())

    payload = materialize(output, roster, original, tokens, refresh, common, notes, additions, treatment,
                          set(exp["databases"]["mimic"]["permitted_tokens"]))
    first = next(payload)
    cohort, outcomes, features, meds, total, missing, coverage, medication_counts, wards, expansion_counts = first[3]
    folder = output / "mimic"
    private = folder / "private"
    observed_additions = Counter()
    with ((private / "encoder_windows.jsonl").open("w", encoding="utf-8", newline="\n") as shared_out,
          (private / "encoder_windows_expanded_24h.jsonl").open("w", encoding="utf-8", newline="\n") as ext_out):
        from itertools import chain
        for packet, expanded, group, _ in chain((first,), payload):
            shared_out.write(json.dumps(packet, separators=(",", ":"), allow_nan=False) + "\n")
            if expanded is None:
                if group[0] == 24:
                    raise ValueError("24-hour window has no expansion packet")
                continue
            if (expanded["window_id"] != packet["window_id"] or group[0] != 24
                    or [e for e in expanded["events"] if e["concept"] in tokens] != packet["events"]):
                raise ValueError("Expanded packet is not aligned with its shared packet")
            ext_out.write(json.dumps(expanded, separators=(",", ":"), allow_nan=False) + "\n")
            extra_count = Counter(e["concept"] for e in expanded["events"] if e["concept"] not in tokens)
            expansion_counts[group[1], "windows"] += 1
            expansion_counts[group[1], "windows_with_additions"] += bool(extra_count)
            expansion_counts[group[1], "extra_events"] += sum(extra_count.values())
            for token, n in extra_count.items():
                observed_additions[group[1], token, "windows"] += 1
                observed_additions[group[1], token, "events"] += n
    schema = [col["name"] for col in read_json(output / "feature_schema.json")]
    dump_rows(private / "cohort.csv", tuple(cohort[0]), (row.values() for row in cohort))
    dump_rows(private / "outcomes.csv", ("window_id", "hospital_death"), outcomes)
    dump_rows(private / "m0.csv", ("window_id", *schema), features)
    med_fields = tuple(meds[0])
    dump_rows(private / "medication_sensitivity.csv", med_fields,
              ((row[k] for k in med_fields) for row in meds))
    groups = sorted({(r["landmark_h"], r["partition"]) for r in cohort})
    dump_rows(folder / "feature_missingness.csv", ("landmark_h","partition","feature","total","missing"),
              ((*g, name, total[*g,"n"], missing[*g,name]) for g in groups for name in schema))
    dump_rows(folder / "landmark_unit_counts.csv", ("landmark_h","partition","landmark_unit","patients"),
              ((*k,n) for k,n in sorted(wards.items())))
    dump_rows(folder / "medication_coverage.csv", ("landmark_h","partition","variable","status","patients"),
              ((*k,n) for k,n in sorted(medication_counts.items())))
    dump_rows(folder / "event_coverage.csv", ("landmark_h","partition","concept","eligible","observed","events"),
              ((*g,t,total[*g,"n"],coverage[*g,t,"windows"],coverage[*g,t,"events"]) for g in groups for t in sorted(tokens)))
    dump_rows(folder / "expanded_event_coverage_24h.csv", ("partition","concept","eligible","observed","events"),
              ((part,t,expansion_counts[part,"windows"],observed_additions[part,t,"windows"],observed_additions[part,t,"events"])
               for hour,part in groups if hour==24 for t in exp["databases"]["mimic"]["permitted_tokens"]))

    summary = [dict(landmark_h=h, partition=p, **{k:n for (a,b,k),n in total.items() if (a,b)==(h,p)})
               for h,p in groups]
    for hour, expected in TOTALS.items():
        if tuple(sum(g[field] for g in summary if g["landmark_h"] == hour) for field in ("n","death")) != expected:
            raise ValueError("Materialized physical ICU cohort does not match reference totals")
    inputs = dict(cohort="cohort.csv", outcomes="outcomes.csv", m0="m0.csv", shared_events="encoder_windows.jsonl",
                  expanded_events_24h="encoder_windows_expanded_24h.jsonl", medication="medication_sensitivity.csv")
    gap_summary = {
        h: {"all": dict(Counter(reason for row in roster.values() if row["hour"] == h
                                for reason in row["gap_reasons"])),
            "before_landmark": dict(Counter(reason for row in roster.values() if row["hour"] == h
                                            for reason in row["pre_landmark_gap_reasons"]))}
        for h in TOTALS
    }
    membership = {h: {r["patient_id"]: r["label"] for r in roster.values() if r["hour"] == h} for h in TOTALS}
    risk_sets = {"both": len(membership[12].keys() & membership[24].keys())}
    for h, other in ((12, 24), (24, 12)):
        exclusive = membership[h].keys() - membership[other].keys()
        risk_sets[f"only_{h}h"] = {"n": len(exclusive), "death": sum(membership[h][k] == "1" for k in exclusive)}
    receipt = dict(rule="First confirmed physical ICU entry; same-admission returns within 3 hours or supported perioperative returns without intervening ward records; assess each landmark independently against documented unit coverage",
                   gap_handling="Keep events occurring in qualifying transfer coverage within return intervals; exclude unconfirmed intervals, using half-open bounds and both event clocks at the landmark.",
                   mimic_risk_set_overlap=risk_sets,
                   mimic_bridged_gap_counts=gap_summary,
                   path_base=".", mimic_reference_sha256=LANDMARK_HASH,
                   analysis_inputs={"mimic":{k:f"{DEST.name}/mimic/private/{v}" for k,v in inputs.items()}},
                   m0_feature_columns=128, m0_missing_indicators=43,
                   cohort={"mimic":summary},
                   expansion_24h={"mimic":[dict(partition=p, **{k:n for (q,k),n in expansion_counts.items() if q==p})
                                          for h,p in groups if h==24]},
                   output_sha256={p.relative_to(output).as_posix():sha256(p) for p in sorted(output.rglob("*")) if p.is_file()})
    write_json(output / "manifest.json", receipt)


def main():
    global DEST
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true", help="Check published data without a database connection")
    parser.add_argument("--output", type=Path, help="Optional new output directory directly under this package")
    args = parser.parse_args()
    if args.output is not None:
        DEST = (ROOT / args.output).resolve()
        if DEST.parent != ROOT:
            parser.error("Output must be directly under this cohort package")
    if args.verify:
        receipt = read_json(DEST / "manifest.json")
        verify_hashes(DEST, receipt["output_sha256"])
        return
    if DEST.exists():
        parser.error("Published data already exist; use --verify")
    with TemporaryDirectory(prefix=".physical-icu-", dir=ROOT) as temporary:
        stage = Path(temporary) / "payload"
        stage.mkdir()
        with make_connector(DB_HELPER)("mimic") as connection:
            verified_snapshot(connection)
            build(stage, connection)
        stage.rename(DEST)
    print(DEST)


if __name__ == "__main__":
    main()
