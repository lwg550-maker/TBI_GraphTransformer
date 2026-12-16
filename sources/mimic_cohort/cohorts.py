"""Landmark eligibility and demographic linkage for the continuous-care protocol."""

import csv
import hashlib
from collections import Counter
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
from psycopg.rows import dict_row


HOURS = (12, 24)
COHORT_ROOT = Path(__file__).resolve().parent / "private/reference/Statics/Others"
REFERENCE_TOTALS = {12: (3288, 382), 24: (2606, 312)}
PHYSICAL_ICU = (
    "cardiac icu", "ccu-cticu", "csicu", "cticu", "med-surg icu", "micu", "neuro icu", "sicu",
)
STEP_DOWN = ("sdu/step down", "step-down unit (sdu)", "step down unit", "intermediate care")
ICU_DESTINATIONS = {"icu", "other icu", "other icu (cabg)"}
STEP_DOWN_DESTINATIONS = {*STEP_DOWN, "stepdown", "step-down", "step down"}


def identity(namespace, value):
    return hashlib.sha256(f"GNNT24h:{namespace}:{value}".encode()).hexdigest()[:24]


def sex_code(value):
    value = (value or "").strip().casefold()
    return {"m": 1, "male": 1, "f": -1, "female": -1}.get(value, 0)


def load_mimic_landmarks():
    patients = {}
    snapshots = {}
    for hour in HOURS:
        path = COHORT_ROOT / f"TBI_mimic_{hour}h" / f"mimiciv31_tbi_landmark_{hour}h_continuous_care.csv"
        snapshots[hour] = hashlib.sha256(path.read_bytes()).hexdigest()
        with path.open(encoding="utf-8-sig", newline="") as handle:
            rows = list(csv.DictReader(handle))
        if (len(rows), sum(row["hospital_death"] == "1" for row in rows)) != REFERENCE_TOTALS[hour]:
            raise ValueError(f"MIMIC {hour}h snapshot differs from the accepted cohort counts")
        seen = set()
        for row in rows:
            person = int(row["subject_id"])
            index_time = datetime.fromisoformat(row["icu_intime"])
            landmark = datetime.fromisoformat(row["landmark_time"])
            care_end = datetime.fromisoformat(row["continuous_care_outtime"])
            discharge = datetime.fromisoformat(row["dischtime"])
            if (person in seen or row["hospital_death"] not in {"0", "1"}
                    or landmark != index_time + timedelta(hours=hour)
                    or not landmark < care_end <= discharge):
                raise ValueError(f"Invalid or repeated MIMIC reference row at {hour}h")
            seen.add(person)
            core = dict(patient_id=person, admission_id=int(row["hadm_id"]),
                        index_stay_id=int(row["stay_id"]), index_icu_start=index_time,
                        outcome=int(row["hospital_death"]))
            if hour == HOURS[0]:
                patients[person] = {**core, "_eligible_hours": [], "landmark_unit": {}}
            profile = patients.get(person)
            if profile is None or any(profile[field] != value for field, value in core.items()):
                raise ValueError("MIMIC timepoints do not share the same patient, admission, anchor and outcome")
            profile["_eligible_hours"].append(hour)
            profile["landmark_unit"][hour] = row.get("careunit_at_landmark") or row.get("careunit_at_t24")
    return list(patients.values()), snapshots


def check_source_membership(patients, path, expected_digest):
    if hashlib.sha256(path.read_bytes()).hexdigest() != expected_digest:
        raise ValueError("Source patient partition differs from the frozen encoder packages")
    with np.load(path, allow_pickle=False) as data:
        by_split = {split: set(data["patient_key"][data["split"] == split])
                    for split in ("train", "validation", "audit")}
    overlaps = {}
    for hour in HOURS:
        keys = {identity("mimic", row["patient_id"]) for row in patients if hour in row["_eligible_hours"]}
        overlaps[hour] = {split: len(keys & members) for split, members in by_split.items()}
    if any(n for result in overlaps.values() for n in result.values()):
        raise ValueError("A formal MIMIC patient is present in a frozen source partition")
    return overlaps


def attach_mimic_demographics(connection, patients):
    with connection.cursor(row_factory=dict_row) as cur:
        cur.execute("""
            SELECT p.subject_id, a.hadm_id, i.stay_id, i.intime, p.gender, p.anchor_year_group,
                   p.anchor_age + extract(year FROM a.admittime)::int - p.anchor_year AS age
            FROM unnest(%s::int[], %s::int[], %s::int[]) AS x(subject_id, hadm_id, stay_id)
            JOIN mimiciv_hosp.patients p USING (subject_id)
            JOIN mimiciv_hosp.admissions a USING (subject_id, hadm_id)
            JOIN mimiciv_icu.icustays i USING (subject_id, hadm_id, stay_id)
        """, ([p["patient_id"] for p in patients], [p["admission_id"] for p in patients],
              [p["index_stay_id"] for p in patients]))
        by_person = {r["subject_id"]: r for r in cur}
    for person in patients:
        r = by_person.get(person["patient_id"])
        if r is None or r["intime"] != person["index_icu_start"] or r["age"] is None or r["age"] < 18:
            raise ValueError("MIMIC database does not match the reference admission and age")
        era = r["anchor_year_group"]
        if era not in {"2008 - 2010", "2011 - 2013", "2014 - 2016", "2017 - 2019", "2020 - 2022"}:
            raise ValueError("Unexpected MIMIC anchor era")
        person.update(age=r["age"], sex=sex_code(r["gender"]), era=era, hospital_id="MIMIC",
                      partition="temporal_holdout" if era == "2020 - 2022" else "development")


def eicu_cohort_query(audited_sql):
    """Keep the audited diagnosis and earliest-admission CTEs, replacing bed qualification."""
    prefix, separator, _ = audited_sql.partition("), units_for_episode AS MATERIALIZED (")
    old_unit = "lower(btrim(unitstaytype)) IN ('admit', 'transfer', 'readmit') AS is_icu,"
    if not separator or prefix.count(old_unit) != 1:
        raise ValueError("Existing eICU audit query has an unexpected shape")
    prefix = prefix.replace(old_unit, """
           lower(btrim(unittype)) AS ward_type,
           lower(btrim(gender)) AS sex_label,
           CASE WHEN lower(btrim(unittype)) = ANY(%(icu)s)
                     AND lower(btrim(unitstaytype)) IN ('admit', 'transfer', 'readmit') THEN 'icu'
                WHEN lower(btrim(unittype)) = ANY(%(step_down)s)
                     AND lower(btrim(unitstaytype)) IN ('admit', 'transfer', 'readmit', 'stepdown/other')
                     THEN 'step_down' END AS care_level,
           (CASE WHEN lower(btrim(unittype)) = ANY(%(icu)s)
                      AND lower(btrim(unitstaytype)) IN ('admit', 'transfer', 'readmit') THEN true
                 WHEN lower(btrim(unittype)) = ANY(%(step_down)s)
                      AND lower(btrim(unitstaytype)) IN ('admit', 'transfer', 'readmit', 'stepdown/other')
                      THEN true ELSE false END) AS is_icu,""")
    return prefix + """
), selected_units AS (
    SELECT u.patient_id, jsonb_agg(to_jsonb(u) ORDER BY u.unit_start, u.visit_number, u.stay_id) AS units
    FROM selected s JOIN candidate_units u USING (patient_id, admission_id)
    GROUP BY u.patient_id
)
SELECT p.patient_id, to_jsonb(s) AS index_admission, u.units,
       CASE WHEN s.patient_id IS NOT NULL THEN 'index_admission_selected'
            WHEN p.unknown_year THEN 'unresolved_discharge_year'
            WHEN p.first_year IS NOT NULL THEN 'multiple_qualifying_admissions_in_earliest_year'
            WHEN p.ambiguous_icu THEN 'ambiguous_index_monitoring_unit'
            WHEN p.invalid_timing THEN 'invalid_timing'
            WHEN p.age_unknown THEN 'age_unknown'
            WHEN p.underage THEN 'underage'
            WHEN p.no_icu THEN 'no_identifiable_monitoring_unit'
            ELSE 'broad_head_injury_only' END AS screen_status
FROM person_order p LEFT JOIN selected s USING (patient_id)
LEFT JOIN selected_units u USING (patient_id)
ORDER BY p.patient_id;
"""


def valid_interval(unit):
    start, end = unit["unit_start"], unit["unit_end"]
    return start is not None and end is not None and 0 <= start < end


def compatible_transfer(previous, following):
    destinations = ICU_DESTINATIONS if following["care_level"] == "icu" else STEP_DOWN_DESTINATIONS
    origins = ICU_DESTINATIONS if previous["care_level"] == "icu" else STEP_DOWN_DESTINATIONS
    corroborated_origin = following["unit_origin"] in origins or (
        following["unit_type"] == "transfer" and (following["unit_origin"] or "") in {"", "other"}
    )
    return (previous["hospitalid"] == following["hospitalid"]
            and previous["unit_status"] != "expired" and following["unit_type"] != "readmit"
            and previous["unit_destination"] in destinations and corroborated_origin)


def continuous_episode(index, units):
    """Stitch timestamped, corroborated transfers without crossing an observed interruption."""
    t0 = index["index_start"]
    first = next(u for u in units if u["stay_id"] == index["index_stay_id"])
    cap = min([index["hospital_end"]] + [u["unit_start"] for u in units
               if not u["is_icu"] and u["unit_type"] == "stepdown/other"
               and valid_interval(u) and u["unit_start"] >= t0])
    segments = [first]
    current = first
    transitions = Counter()
    while current["unit_end"] < cap:
        offers = [u for u in units if u["is_icu"] and valid_interval(u)
                  and current["unit_start"] < u["unit_start"] <= current["unit_end"] < u["unit_end"]
                  and u["unit_start"] < cap and compatible_transfer(current, u)]
        if not offers:
            break
        first_start = min(u["unit_start"] for u in offers)
        options = [u for u in offers if u["unit_start"] == first_start]
        if len(options) != 1:
            transitions["unresolved_handoff"] += 1
            break
        following = options[0]
        transitions["adjacent_handoff" if first_start == current["unit_end"] else "overlapping_handoff"] += 1
        segments.append(following)
        current = following
    if cap < min(current["unit_end"], index["hospital_end"]):
        transitions["clipped_at_unverified_stepdown"] += 1
    end = min(cap, current["unit_end"])
    return [(u, min(end, u["unit_end"])) for u in segments if u["unit_start"] < end], end, transitions


def build_eicu_landmarks(connection, query):
    from run_audit import landmark_status

    with connection.cursor(row_factory=dict_row) as cur:
        cur.execute(query, {"icu": list(PHYSICAL_ICU), "step_down": list(STEP_DOWN)})
        candidates = cur.fetchall()
    flow = Counter(row["screen_status"] for row in candidates)
    unit_transitions = Counter()
    exclusions = {hour: Counter() for hour in HOURS}
    patients = []
    for record in candidates:
        index = record["index_admission"]
        if index is None:
            continue
        segments, end, transitions = continuous_episode(index, record["units"])
        unit_transitions.update(transitions)
        t0 = index["index_start"]
        unit_death = index["unit_death"]
        if unit_death is not None and unit_death <= index["hospital_end"]:
            death = unit_death
        elif index["known_statuses"] == 1 and index["hospital_status"] == "expired":
            death = index["hospital_end"]
        else:
            death = None
        outcome = None
        if index["known_statuses"] == 1:
            if index["hospital_status"] == "expired":
                outcome = 1
            elif index["hospital_status"] == "alive" and unit_death is None:
                outcome = 0
        elif all(u["hospital_status"] is None for u in record["units"]) and any(
            u["unit_status"] == "expired" and u["unit_destination"] == "death"
            for u in record["units"]
        ):
            outcome = 1
        patient = dict(patient_id=record["patient_id"], admission_id=index["admission_id"],
                       index_stay_id=index["index_stay_id"], hospital_id=str(index["hospital_id"]),
                       age=index["age"], era=str(index["year"]), partition="external", outcome=outcome,
                       status="accepted", icu_end_s=(end - t0) * 60,
                       hospital_end_s=(index["hospital_end"] - t0) * 60,
                       death_s=None if death is None else (death - t0) * 60,
                       episode_stay_ids=[u["stay_id"] for u, _ in segments],
                       episode_start_s=[(u["unit_start"] - t0) * 60 for u, _ in segments],
                       episode_end_s=[(stop - t0) * 60 for _, stop in segments],
                       landmark_unit={}, _eligible_hours=[])
        if segments:
            patient["sex"] = sex_code(segments[0][0]["sex_label"])
        for hour in HOURS:
            status = landmark_status(patient, hour)
            exclusions[hour][status] += 1
            if status == "eligible":
                patient["_eligible_hours"].append(hour)
                at = t0 + hour * 60
                patient["landmark_unit"][hour] = "|".join(sorted({u["ward_type"] for u, stop in segments
                                                                   if u["unit_start"] <= at < stop}))
        if patient["_eligible_hours"]:
            patients.append(patient)
    if not patients or len({r["patient_id"] for r in patients}) != len(patients):
        raise ValueError("eICU cohort is empty or contains duplicate patients")
    return patients, dict(screening=flow, monitored_transitions=unit_transitions, by_landmark=exclusions)
