"""Add eICU recorded infusion rates and audit retained laboratory and pupil inputs."""

import argparse
import csv
import json
import math
import re
from collections import Counter, defaultdict
from itertools import groupby
from pathlib import Path
from tempfile import TemporaryDirectory

from psycopg.rows import dict_row

from prepare_eicu_physical_landmarks import (
    DB_HELPER, HERE, HOURS, attach_source, episodes, load_reference,
    make_connector, stable_window, verified_snapshot, write_qc,
)
from eicu_events import (
    MASS, OLD_MAPPING, QUERIES, RATE_MAX, RATE_UNIT, Mapping, _deduplicate, _number, _unit,
)
from events import input_contract
from extract_expansion import order
from rebuild_m0 import sha256, verify_hashes, write_json
from run_audit import SOURCE_ROOT
from shared_eicu_verify import FROZEN_CATALOG, SCOPE, scope
from verify_analysis import packets, smoke_encoders, verify_data


RUN = "eicu_recorded_rates_run_01"
ARCHIVE = "analysis_manifest_before_recorded_rates.json"
INFUSION = """
SELECT p.person, p.stay, x.infusiondrugid AS row_id, x.infusionoffset AS obs,
       x.drugname AS name, x.drugrate AS value, x.infusionrate AS volume_rate, x.patientweight AS weight
FROM scope p JOIN public.infusiondrug x ON x.patientunitstayid = p.stay
WHERE x.infusionoffset BETWEEN 0 AND p.through
"""
SALINE = "hypertonic_saline_3_percent"
# Only labels that identify sodium chloride as well as its 3% concentration.
SALINE_LABELS = {
    "3 % SALINE (ml/hr)", "3% NACL (ml/hr)", "3% SALINE (ml/hr)", "3% Sodium Chloride IVF Infused (ml/hr)",
    "3%NS (ml/hr)", "3%NaCl (ml/hr)", "NA CHL 3% (ml/hr)", "NaCl 3% (ml/hr)", "Sodium Chloride 3% (ml/hr)",
}
TRACE = (
    "window_id", "landmark_h", "hospital_id", "concept", "agent", "occurred_s", "recorded_s",
    "value", "source_table", "source_row_id", "source_unit_stay_id", "source_label",
    "drug_rate_raw", "volume_rate_raw", "value_field", "raw_unit", "target_unit", "patient_weight_kg_used", "factor",
    "infusion_offset_min", "unit_start_from_index_s", "clock_basis", "decision",
)


def read_source(connection, query, params, name):
    with connection.cursor(name=name, row_factory=dict_row) as cursor:
        cursor.itersize = 12000
        cursor.execute(SCOPE + query + " ORDER BY p.person", params)
        for person, stream in groupby(cursor, key=lambda row: row["person"]):
            yield person, stream


def source_unit(label):
    parts = re.findall(r"\(([^()]*)\)", label or "")
    raw = _unit(parts[-1]) if parts else ""
    return re.sub(r"/hr$", "/hour", raw).replace("unit/", "units/").replace("ug/", "mcg/")


def normalize_rate(row, mapping, vocabulary):
    label = row["name"]
    agent = SALINE if label in SALINE_LABELS else mapping.old["infusions"].get(label)
    if not agent:
        return "", None, "drug_label_unverified"
    target = mapping.rates.get(agent)
    if not target or target[0] not in vocabulary or (agent != SALINE and agent not in RATE_MAX):
        return agent, None, "no_approved_frozen_rate_contract"
    token, unit = target
    raw = source_unit(label)
    source, dest = RATE_UNIT.fullmatch(raw), RATE_UNIT.fullmatch(unit.casefold())
    if not source or not dest:
        return agent, None, "unit_unverified"
    if source[1] == dest[1]:
        mass_factor = 1.0
    elif source[1] in MASS and dest[1] in MASS:
        mass_factor = MASS[source[1]] / MASS[dest[1]]
    else:
        return agent, None, "incompatible_unit_dimension"
    field, value = "drugRate", _number(row["value"])
    if agent == SALINE:
        # The frozen target is volumetric, so the table's volume rate can
        # supply or corroborate the same explicitly labeled mL/hour value.
        if raw != "ml/hour" or unit.casefold() != "ml/hour":
            raise ValueError("Concentrated saline has an unverified volume-rate mapping")
        volume_text = (row["volume_rate"] or "").strip()
        volume = _number(volume_text)
        if not (row["value"] or "").strip() and volume is not None:
            field, value = "infusionRate", volume
        elif value is not None and volume_text and (volume is None or value != volume):
            return agent, None, "conflicting_or_unclear_volume_rate_fields"
    if value is None or value <= 0:
        return agent, None, "no_positive_documented_drug_rate"
    factor = mass_factor * (60 if source[3] == "min" else 1)
    weight = None
    if source[2] != dest[2]:
        weight = _number(row["weight"])
        if weight is None or not 25 <= weight <= 350:
            return agent, None, "same_row_weight_missing_or_out_of_range"
        factor = factor * weight if source[2] else factor / weight
    clean = value * factor
    if not math.isfinite(clean) or not 0 < clean <= RATE_MAX.get(agent, math.inf):
        return agent, None, "normalized_rate_out_of_range"
    return agent, (token, raw, unit, clean, weight, factor, field), ""


def trace_row(patient, hour, agent, row, normalized, start, time, decision):
    token, raw, unit, value, weight, factor, field = normalized
    return (stable_window(patient, hour), hour, patient["hospital_id"], token, agent, time, time,
            value, "infusionDrug", row["row_id"], row["stay"], row["name"], row["value"], row["volume_rate"], field, raw, unit,
            weight, factor, row["obs"], start[row["stay"]], "infusionOffset_entry_proxy", decision)


def rates(connection, patients, start, params, mapping, vocabulary, trace_path):
    additions = defaultdict(list)
    quality, label_counts = Counter(), Counter()
    with trace_path.open("w", encoding="utf-8", newline="") as handle:
        trace = csv.writer(handle, lineterminator="\n")
        trace.writerow(TRACE)
        for i, rows in read_source(connection, INFUSION, params, "recorded_rates"):
            patient = patients[i]
            grouped = defaultdict(list)
            for row in rows:
                time = start[row["stay"]] + row["obs"] * 60
                agent, normalized, rejection = normalize_rate(row, mapping, vocabulary)
                for h in patient["_eligible_hours"]:
                    if 0 <= time <= h * 3600:
                        label_counts[h, agent, row["name"] or "", rejection or "valid_before_dedup"] += 1
                        if rejection:
                            quality[h, patient["hospital_id"], agent, rejection] += 1
                        else:
                            grouped[h, agent, time].append((row, normalized))
            for (h, agent, time), group in sorted(grouped.items()):
                # Equivalent rates can use different labels/units. Prefer a direct
                # measurement in the target weight dimension, then the source PK.
                group.sort(key=lambda item: (item[1][4] is not None, item[0]["row_id"]))
                reference = group[0][1][3]
                conflict = any(not math.isclose(v[3], reference, rel_tol=1e-12) for _, v in group)
                for j, (row, v) in enumerate(group):
                    if conflict:
                        decision = "conflicting_same_drug_and_minute"
                    else:
                        decision = "accepted" if j == 0 else "duplicate_equivalent_rate"
                    quality[h, patient["hospital_id"], agent, decision] += 1
                    trace.writerow(trace_row(patient, h, agent, row, v, start, time, decision))
                    if decision == "accepted":
                        event = dict(concept=v[0], occurred_s=time, recorded_s=time, value=v[3])
                        additions[stable_window(patient, h)].append((event, agent, v[4] is not None))
    return additions, quality, label_counts


def raw_labs(connection, patients, start, params, mapping, shared):
    query = QUERIES["lab"].replace("SELECT p.stay,", "SELECT p.person, p.stay,")
    labs = defaultdict(list)
    for i, rows in read_source(connection, query, dict(params, labs=list(mapping.old["labs"])), "lab_versions"):
        patient = patients[i]
        for row in rows:
            origin = start[row["stay"]]
            occurred = origin + row["obs"] * 60
            available = None if row["available"] is None else origin + row["available"] * 60
            event = mapping.lab(row, occurred, available)
            if event.concept not in shared or event.rejection or available is None or available < occurred:
                continue
            # A separate usable row at the same source stay, lab name, and
            # sampling offset is evidence of a visible value, not version lineage.
            sample = (row["stay"], row["name"], row["obs"])
            for hour in patient["_eligible_hours"]:
                if 0 <= occurred <= hour * 3600:
                    labs[stable_window(patient, hour)].append((sample, event))
    return labs


def pupil_audit(connection, patients, start, params, mapping):
    query = QUERIES["pupils"].replace("SELECT p.stay,", "SELECT p.person, p.stay,")
    counts, covered = Counter(), defaultdict(set)
    for i, rows in read_source(connection, query, params, "pupil_coverage"):
        windows = defaultdict(list)
        for row in rows:
            for event in mapping.from_row("pupils", row, start[row["stay"]], {}, {}):
                if event.rejection or event.concept not in mapping.vocab or event.available is None:
                    continue
                for hour in patients[i]["_eligible_hours"]:
                    if 0 <= event.occurrence <= event.available <= hour * 3600:
                        windows[hour].append(event)
        for hour, events in windows.items():
            cleaned, _ = _deduplicate(events)
            sides = set()
            for event in cleaned:
                side = event.concept.split(":")[1].removeprefix("pupil_")
                counts[hour, side] += 1
                sides.add(side)
            for side in sides:
                covered[hour, side].add(i)
            if sides:
                covered[hour, "either"].add(i)
            if sides == {"left", "right"}:
                covered[hour, "both"].add(i)
    return counts, covered


def event_key(event):
    return event["concept"], event["occurred_s"], event["recorded_s"], event["value"]


def lab_window(hour, labs, shared_events, quality):
    by_sample = defaultdict(list)
    for sample, event in labs:
        by_sample[sample].append(event)
    actual = {event_key(event) for event in shared_events}
    present = {event["concept"] for event in shared_events}
    by_concept = defaultdict(Counter)
    for results in by_sample.values():
        late = [event for event in results if event.available > hour * 3600]
        if not late:
            continue
        concept = late[0].concept
        counts = by_concept[concept]
        counts["late_result_rows"] += len(late)
        counts["late_sample_groups"] += 1
        counts["late_rows_found_in_shared"] += sum(
            (event.concept, event.occurrence, event.available, event.value) in actual for event in late
        )
        # The released lab cleaner drops conflicting values at the same
        # availability clock; a separate retained record can support coverage.
        earlier = [event for event in results if event.available <= hour * 3600]
        clean_earlier, _ = _deduplicate(earlier)
        visible = any((event.concept, event.occurrence, event.available, event.value) in actual
                      for event in clean_earlier)
        if not visible:
            counts["late_rows_without_visible_same_sample"] += len(late)
            counts["sample_groups_without_visible_same_sample"] += 1
    for concept, counts in by_concept.items():
        grouped = quality[hour, concept]
        grouped.update(counts)
        grouped["patients_with_late_rows"] += 1
        if counts["sample_groups_without_visible_same_sample"]:
            grouped["patients_without_visible_same_sample"] += 1
            grouped["patients_with_concept_absent_from_shared"] += concept not in present
    return (bool(by_concept), any(c["sample_groups_without_visible_same_sample"] for c in by_concept.values()),
            any(c["sample_groups_without_visible_same_sample"] and k not in present for k,c in by_concept.items()))


SUMMARY_FIELDS = (
    "eligible", "old_events", "old_patients", "added_events", "added_patients",
    "recovered_patients", "new_events", "new_patients", "weight_events", "weight_patients",
)


def output_sequences(paths, destination, additions, shared, labs):
    overall, hospitals, drugs = defaultdict(Counter), defaultdict(Counter), defaultdict(Counter)
    labels = defaultdict(set)
    lab_quality, lab_patients = defaultdict(Counter), defaultdict(Counter)
    with (paths["cohort"].open(encoding="utf-8", newline="") as cohort,
          paths["shared_events"].open(encoding="utf-8") as common,
          paths["expanded_events"].open(encoding="utf-8") as previous,
          destination.open("w", encoding="utf-8", newline="\n") as final):
        for case, packet, old in zip(csv.DictReader(cohort), packets(common), packets(previous), strict=True):
            key, hour = case["window_id"], int(case["landmark_h"])
            hospital = case["hospital_id"]
            if ((packet["window_id"], packet["landmark_h"]) != (key, hour)
                    or (old["window_id"], old["landmark_h"]) != (key, hour)
                    or [e for e in old["events"] if e["concept"] in shared] != packet["events"]):
                raise ValueError("Parent expanded input and shared packet do not align")
            old_events = [e for e in old["events"] if e["concept"] not in shared]
            if any(e["concept"].startswith("obs:pupil_") or ":rate:" in e["concept"] for e in old_events):
                raise ValueError("Parent expansion includes pupils or infusion rates")
            observed, unresolved, absent = lab_window(hour, labs.pop(key, ()), packet["events"], lab_quality)
            lab_patients[hour].update({"with_late_rows": observed, "without_visible_same_sample": unresolved,
                                       "with_concept_absent_from_shared": absent})
            new = additions.pop(key, ())
            emitted = {}
            for event, _, weight in new:
                signature = event_key(event)
                # An identical frozen event can have more than one drug-level
                # source. Retain all provenance; count the encoder event once.
                emitted[signature] = (event, emitted.get(signature, (None, True))[1] and weight)
            drug_groups = defaultdict(list)
            for event, agent, weight in new:
                drug_groups[agent].append((event, weight))
            for agent, events in drug_groups.items():
                converted = sum(weight for _, weight in events)
                for location in (hospital, "all"):
                    c = drugs[hour, location, agent]
                    c.update(events=len(events), patients=1, weight_events=converted, weight_patients=bool(converted))
            weight_count = sum(weight for _, weight in emitted.values())
            row = dict(eligible=1, old_events=len(old_events), old_patients=bool(old_events),
                       added_events=len(emitted), added_patients=bool(emitted), recovered_patients=bool(emitted and not old_events),
                       new_events=len(old_events) + len(emitted), new_patients=bool(old_events or emitted),
                       weight_events=weight_count, weight_patients=bool(weight_count))
            overall[hour].update(row)
            hospitals[hour, hospital].update(row)
            for sample in (old_events, [event for event, _ in emitted.values()]):
                for token, group in groupby(sorted(sample, key=lambda e: e["concept"]), key=lambda e: e["concept"]):
                    totals = labels[hour, token]
                    totals.add((key, hospital, sum(1 for _ in group)))
            content = sorted(old["events"] + [event for event, _ in emitted.values()], key=order) if emitted else old["events"]
            final.write(json.dumps(dict(old, events=content), ensure_ascii=False, allow_nan=False, separators=(",", ":")) + "\n")
    if additions or labs:
        raise ValueError("Raw source rows did not match a frozen patient-window key")
    return overall, hospitals, drugs, labels, lab_quality, lab_patients


def update_crosswalk(source, target, coverage, trace_path):
    labels = defaultdict(set)
    with trace_path.open(encoding="utf-8", newline="") as trace:
        for row in csv.DictReader(trace):
            if row["decision"] == "accepted":
                labels[int(row["landmark_h"]), row["concept"]].add(row["source_label"])
    with (source.open(encoding="utf-8-sig", newline="") as src,
          target.open("w", encoding="utf-8", newline="") as dst):
        old = csv.DictReader(src)
        writer = csv.DictWriter(dst, fieldnames=old.fieldnames, lineterminator="\n")
        writer.writeheader()
        for row in old:
            token, hour = row["mimic_concept"], int(row["landmark_h"])
            if ":rate:" in token:
                events = coverage[hour, token]
                row.update(eicu_source="infusionDrug", eicu_occurrence="infusionOffset (entry-time proxy)",
                           eicu_availability="infusionOffset",
                           eicu_rule=("explicit 3% sodium chloride; mL/hour drugRate or infusionRate; recorded rate only"
                                      if token == "therapy:osmotherapy_any:rate:mL" else
                                      "charted drugRate; explicit unit; same-row weight if necessary; recorded rate only"),
                           eicu_status="mapped_recorded_rate" if events else "no_eligible_valid_recorded_rate",
                           eicu_events=sum(n for _, _, n in events), eicu_patients=len(events),
                           eicu_hospitals=len({hospital for _, hospital, _ in events}),
                           observed_source_labels=json.dumps(sorted(labels[hour, token]), ensure_ascii=False))
                if row["mimic_status"].startswith("included"):
                    row["mimic_occurrence"] = "inputevents.starttime (infusion segment start)"
            writer.writerow(row)


def write_reports(target, results, quality, label_counts, pupils):
    overall, hospitals, drugs, _, lab_quality, lab_patients = results
    write_qc(target / "expansion_coverage.csv", ("landmark_h", *SUMMARY_FIELDS, "old_pct", "new_pct"),
             ((h, *(c[k] for k in SUMMARY_FIELDS), 100*c["old_patients"]/c["eligible"], 100*c["new_patients"]/c["eligible"])
              for h,c in sorted(overall.items())))
    write_qc(target / "coverage_by_hospital.csv", ("landmark_h", "hospital_id", *SUMMARY_FIELDS),
             ((*key, *(c[k] for k in SUMMARY_FIELDS)) for key,c in sorted(hospitals.items())))
    write_qc(target / "coverage_by_drug_hospital.csv",
             ("landmark_h", "hospital_id", "agent", "eligible", "events", "patients", "weight_events", "weight_patients"),
             ((*key, (overall[key[0]] if key[1] == "all" else hospitals[key[:2]])["eligible"],
               c["events"], c["patients"], c["weight_events"], c["weight_patients"]) for key,c in sorted(drugs.items())))
    write_qc(target / "rate_exclusions.csv", ("landmark_h", "hospital_id", "agent", "decision", "rows"),
             ((*key, n) for key,n in sorted(quality.items())))
    decisions = Counter()
    for (hour, _, _, decision), n in quality.items():
        decisions[hour, decision] += n
    write_qc(target / "rate_deduplication.csv", ("landmark_h", "decision", "rows"),
             ((h, key, count) for h in HOURS for key, count in (
                 ("accepted_before_frozen_event_coalescing", decisions[h, "accepted"]),
                 ("duplicate_equivalent_rate", decisions[h, "duplicate_equivalent_rate"]),
                 ("conflicting_same_drug_and_minute", decisions[h, "conflicting_same_drug_and_minute"]),
                 ("identical_frozen_event_with_multiple_drug_sources", decisions[h, "accepted"] - overall[h]["added_events"]),
             )))
    write_qc(target / "rate_label_audit.csv", ("landmark_h", "agent", "source_label", "decision", "rows"),
             ((*key, n) for key,n in sorted(label_counts.items())))
    lab_fields = ("late_result_rows", "late_sample_groups", "late_rows_found_in_shared", "patients_with_late_rows",
                  "late_rows_without_visible_same_sample", "sample_groups_without_visible_same_sample",
                  "patients_without_visible_same_sample", "patients_with_concept_absent_from_shared")
    write_qc(target / "shared_lab_version_audit.csv", ("landmark_h", "concept", *lab_fields),
             ((*key, *(c[k] for k in lab_fields)) for key,c in sorted(lab_quality.items())))
    counts, covered = pupils
    write_qc(target / "pupil_coverage_audit.csv", ("landmark_h", "side", "eligible", "events", "patients"),
             ((h, side, overall[h]["eligible"], counts[h, side] if side in ("left", "right") else "",
               len(covered[h,side])) for h in HOURS for side in ("left", "right", "either", "both")))
    return {str(h): dict(c) for h,c in sorted(lab_patients.items())}


def analysis_paths(manifest):
    return {key: HERE / value for key,value in manifest["analysis_inputs"]["eicu"].items()}


def restore_segments(populations):
    return {stable_window(patient, h): (patient["t0"], patient["segments"])
            for h, group in populations.items() for patient in group.values()}


def verify_delta(parent, current, trace, populations, mapping, vocabulary):
    by_window = defaultdict(Counter)
    same_drug_time = defaultdict(list)
    seen_source_rows = set()
    home = restore_segments(populations)
    decisions = Counter()
    with trace.open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            key, obs, h = row["window_id"], int(row["infusion_offset_min"]), int(row["landmark_h"])
            sid = int(row["source_unit_stay_id"])
            t0, segments = home[key]
            start, _, stop, _, _ = segments[sid]
            event_time = (start + obs - t0) * 60
            if (not key.endswith(f":{h}h") or int(row["unit_start_from_index_s"]) != (start - t0) * 60
                    or not start <= start + obs < stop or not 0 <= event_time <= h * 3600
                    or event_time != int(row["occurred_s"]) or event_time != int(row["recorded_s"])
                    or row["clock_basis"] != "infusionOffset_entry_proxy" or row["source_table"] != "infusionDrug"):
                raise ValueError("Infusion provenance does not satisfy the accepted monitor interval and cutoff")
            agent, norm, reason = normalize_rate(dict(name=row["source_label"], value=row["drug_rate_raw"],
                                                      volume_rate=row["volume_rate_raw"],
                                                      weight=row["patient_weight_kg_used"]), mapping, vocabulary)
            if (reason or agent != row["agent"] or norm != (row["concept"], row["raw_unit"], row["target_unit"],
                     float(row["value"]), _number(row["patient_weight_kg_used"]), float(row["factor"]), row["value_field"])):
                raise ValueError("Infusion provenance does not reproduce the frozen rate")
            identity = (key, int(row["source_row_id"]))
            if identity in seen_source_rows:
                raise ValueError("A source row was reported twice in the same patient window")
            seen_source_rows.add(identity)
            same_drug_time[key, agent, event_time].append(
                (norm[4] is not None, identity[1], norm[3], row["decision"])
            )
            decisions[h, row["decision"]] += 1
            if row["decision"] == "accepted":
                by_window[key][row["concept"], event_time, event_time, float(row["value"])] += 1
    for group in same_drug_time.values():
        group.sort()
        if all(math.isclose(row[2], group[0][2], rel_tol=1e-12) for row in group):
            expected = ["accepted", *["duplicate_equivalent_rate"] * (len(group) - 1)]
        else:
            expected = ["conflicting_same_drug_and_minute"] * len(group)
        if [row[3] for row in group] != expected:
            raise ValueError("Infusion deduplication or conflict decision did not reproduce")
    samples, data = {}, defaultdict(Counter)
    with parent.open(encoding="utf-8") as first, current.open(encoding="utf-8") as second:
        for old, new in zip(packets(first), packets(second), strict=True):
            key, hour = new["window_id"], new["landmark_h"]
            if (old["window_id"], old["landmark_h"]) != (key, hour):
                raise ValueError("The parent expansion uses a different patient window")
            prior = [event for event in new["events"] if ":rate:" not in event["concept"]]
            added = [event_key(e) for e in new["events"] if ":rate:" in e["concept"]]
            if (prior != old["events"] or len(added) != len(set(added)) or
                    set(added) != by_window.pop(key, {}).keys()
                    or any(e["concept"].startswith("obs:pupil_") for e in new["events"])):
                raise ValueError("Published expansion failed the retained sequence or rate provenance check")
            data[hour].update(windows=1, added_events=len(added), added_patients=bool(added))
            label = "recorded_rate" if added else "no_new_rate"
            samples.setdefault((label, hour), new)
    if by_window or len(samples) != 2 * len(HOURS):
        raise ValueError("Missing patient window or rate/no-rate smoke sample")
    return samples, {str(h): {**dict(data[h]), "trace_accepted_rows": decisions[h, "accepted"]}
                     for h in HOURS}


def json_file(path):
    return json.loads(path.read_text(encoding="utf-8"))


def validate(parent, manifest, resources, populations, mapping, frozen, smoke=False):
    paths = analysis_paths(manifest) | resources
    vocabulary = set(frozen["vocabulary"])
    encoders = [HERE / name for name in manifest["encoders"].values()]
    verify_data(paths, json_file(paths["feature_schema"]), vocabulary, manifest)
    samples, result = verify_delta(analysis_paths(parent)["expanded_events"], paths["expanded_events"],
                                   paths["infusion_event_sources"], populations, mapping, vocabulary)
    if smoke:
        smoke_encoders(encoders, samples)
    return dict(verified=result, smoke_encoders=list(manifest["encoders"]) if smoke else [],
                smoke_windows_per_encoder=len(samples) if smoke else 0,
                smoke_classes=["recorded_rate", "no_new_rate"] if smoke else [],
                smoke_landmark_h=list(HOURS) if smoke else [])


def build(parent_path, destination, populations, reference, shared, frozen, mapping, encoders):
    parent = json_file(parent_path)
    verify_hashes(HERE, parent["sha256"])
    paths = analysis_paths(parent)
    if "infusion_event_sources" in paths:
        raise ValueError("Use the archived release from before recorded rates")
    vocabulary = set(frozen["vocabulary"])
    with TemporaryDirectory(prefix=".recorded-rates-", dir=HERE) as folder:
        target = Path(folder) / "payload"
        (target / "private").mkdir(parents=True)
        trace = target / "private/infusion_event_sources.csv"
        expanded = target / "private/encoder_windows_expanded.jsonl"
        with make_connector(DB_HELPER)("eicu") as connection:
            verified_snapshot(connection)
            patients = episodes(attach_source(connection, populations), 1)
            start, params = scope(patients)
            print("Reading infusionDrug on the released monitoring intervals", flush=True)
            additions, quality, label_counts = rates(connection, patients, start, params, mapping, vocabulary, trace)
            print("Recorded infusion audit complete; auditing lab result revisions", flush=True)
            labs = raw_labs(connection, patients, start, params, mapping, shared)
            print("Laboratory audit complete; auditing left and right pupil coverage", flush=True)
            pupils = pupil_audit(connection, patients, start, params, mapping)

        results = output_sequences(paths, expanded, additions, shared, labs)
        overall, _, _, labels, lab_qc, _ = results
        for hour, counts in overall.items():
            expected = parent["expansion_counts"][str(hour)]
            if (counts["old_patients"], counts["old_events"]) != (expected["windows"], expected["events"]):
                raise ValueError("Previous coverage differs from the active parent manifest")
        crosswalk = target / "expanded_event_crosswalk.csv"
        update_crosswalk(paths["expansion_crosswalk"], crosswalk, labels, trace)
        lab_patients = write_reports(target, results, quality, label_counts, pupils)
        active = dict(parent)
        roles = dict(parent["analysis_inputs"]["eicu"])
        roles["retained_expansion_crosswalk"] = roles["expansion_crosswalk"]
        roles["parent_expanded_events"] = roles["expanded_events"]
        roles["prior_infusion_audit"] = roles["infusion_audit"]
        resources = dict(expanded_events=expanded, infusion_event_sources=trace, expansion_crosswalk=crosswalk,
                         infusion_audit=target / "rate_exclusions.csv",
                         shared_lab_version_audit=target / "shared_lab_version_audit.csv",
                         pupil_coverage_audit=target / "pupil_coverage_audit.csv")
        roles.update({key: f"{destination.name}/{path.relative_to(target).as_posix()}" for key,path in resources.items()})
        active.update(definition="eICU frozen shared input plus retained expansion and audited recorded infusion rates",
                      analysis_inputs={"eicu": roles}, source_receipt=f"{destination.name}/extraction_qc.json",
                      expansion_counts={str(h): dict(windows=c["new_patients"], events=c["new_events"])
                                        for h,c in overall.items()})
        result = validate(parent, active, resources, populations, mapping, frozen)
        for hour, counts in overall.items():
            verified = result["verified"][str(hour)]
            if (verified["added_events"], verified["added_patients"]) != (counts["added_events"], counts["added_patients"]):
                raise ValueError("Coverage reports differ from independent replay")
        owner = Path(__file__).resolve()
        inputs = [owner, HERE / "verify_analysis.py", HERE / "prepare_eicu_physical_landmarks.py", OLD_MAPPING,
                  HERE / "audit/eicu_events.py", HERE / "audit/shared_eicu_verify.py",
                  SOURCE_ROOT.parent / "reference/contracts/TREATMENT_AGENT_CONTRACTS.csv"]
        input_hashes = {path.relative_to(HERE).as_posix(): sha256(path) for path in inputs}
        write_json(target / "extraction_qc.json", dict(
            parent_manifest_sha256=sha256(parent_path), reference=reference, frozen_encoders=encoders,
            coverage={str(h): dict(c) for h,c in sorted(overall.items())}, lab_patients=lab_patients,
            late_lab_rows_in_released_shared=sum(c["late_rows_found_in_shared"] for c in lab_qc.values()),
            rule_inputs_sha256=input_hashes, rate_caps=dict(sorted(RATE_MAX.items())),
            weight_range_kg=[25,350], **result,
        ))
        write_json(target / "parent_analysis_manifest.json", parent)
        active["sha256"] = dict(parent["sha256"], **input_hashes)
        active["sha256"].update({f"{destination.name}/{path.relative_to(target).as_posix()}": sha256(path)
                                 for path in target.rglob("*") if path.is_file()})
        write_json(target / "analysis_manifest.json", active)
        target.rename(destination)
    print(json.dumps({str(h): dict(c) for h,c in sorted(overall.items())}, ensure_ascii=False), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path(RUN))
    parser.add_argument("--parent", type=Path)
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--smoke-encoders", action="store_true")
    args = parser.parse_args()
    destination = (HERE / args.output).resolve()
    if destination.parent != HERE:
        parser.error("Choose a release directory directly under the eICU package")
    reference, reference_hashes = load_reference()
    shared, frozen, _, encoders, _ = input_contract(HERE)
    if sha256(OLD_MAPPING) != FROZEN_CATALOG:
        raise ValueError("eICU mapping differs from the verified source catalog")
    mapping = Mapping(frozen, SOURCE_ROOT)
    if args.verify:
        parent = json_file(destination / "parent_analysis_manifest.json")
        release = json_file(destination / "analysis_manifest.json")
        verify_hashes(HERE, release["sha256"])
        result = validate(parent, release, {}, reference, mapping, frozen, args.smoke_encoders)
        print(json.dumps(result, indent=2))
    else:
        if destination.exists():
            parser.error("Choose a new release directory")
        if args.smoke_encoders:
            parser.error("Use --smoke-encoders with --verify")
        saved = HERE / ARCHIVE
        parent = HERE / args.parent if args.parent else saved if saved.exists() else HERE / "analysis_manifest.json"
        build(parent, destination, reference, reference_hashes, shared, frozen, mapping, encoders)


if __name__ == "__main__":
    main()
