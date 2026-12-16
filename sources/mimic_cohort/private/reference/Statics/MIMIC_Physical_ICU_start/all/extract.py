"""Build first-ICU TBI cohorts with short and supported perioperative returns."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
import csv
from dataclasses import dataclass
from datetime import datetime, timedelta
import io
import json
from pathlib import Path
import sys


PACKAGE = Path(__file__).resolve().parent
HOURS = (0, 6, 12, 24, 48)
MAX_RETURN_GAP = timedelta(hours=3)
OPERATING_UNITS = frozenset({"operating room", "or", "pacu"})
NON_WARD_UNITS = frozenset({
    "", "unknown", "emergency department", "emergency department observation",
    "observation", "discharge lounge",
})
OPERATING_ROOM_SENT = 225470
# Selected ICD-10-PCS open surgical operations or procedures named as operations
# in the ICD dictionary. This screen corroborates PACU transfers at date resolution.
OPERATIVE_CODE_SCREEN = """
    d.long_title ~* '(craniotomy|craniectomy|cranioplasty|laminectomy|laparotomy|thoracotomy|open reduction|spinal fusion|nephrectomy|splenectomy|colectomy|arthroplasty)'
    OR (p.icd_version=10 AND left(p.icd_code,1)='0' AND substring(p.icd_code,5,1)='0'
        AND substring(p.icd_code,3,1) IN ('B','T','Q','N','9','C','R','G','S','L','3'))
"""
ANCHOR_FIELDS = (
    "physical_icu_careunit", "mimic_stay_intime", "original_stay_id",
    "original_icu_intime", "original_icu_outtime", "monitoring_gaps_json",
)
STAY_QUERY = """
WITH requested AS (
    SELECT * FROM jsonb_to_recordset(%s::jsonb) AS x(
        subject_id integer, hadm_id integer, stay_id integer,
        raw_intime timestamp, raw_outtime timestamp, t0 timestamp, units text[]
    )
)
SELECT x.subject_id, s.stay_id, s.intime, s.outtime,
       original.stay_id IS NOT NULL AS original_matches,
       ARRAY(
           SELECT DISTINCT lower(btrim(t.careunit)) FROM mimiciv_hosp.transfers t
           WHERE t.subject_id=x.subject_id AND t.hadm_id=x.hadm_id
             AND lower(btrim(t.careunit))=ANY(x.units)
             AND t.intime=x.t0 AND t.outtime>x.t0
             AND lower(btrim(t.eventtype)) IS DISTINCT FROM 'discharge'
           ORDER BY 1
       ) AS transfer_units
FROM requested x
LEFT JOIN mimiciv_icu.icustays original
    ON original.subject_id=x.subject_id AND original.hadm_id=x.hadm_id
    AND original.stay_id=x.stay_id AND original.intime=x.raw_intime
    AND original.outtime IS NOT DISTINCT FROM x.raw_outtime
LEFT JOIN mimiciv_icu.icustays s
    ON s.subject_id=x.subject_id AND s.hadm_id=x.hadm_id
    AND s.intime<=x.t0 AND (s.outtime IS NULL OR s.outtime>x.t0)
ORDER BY x.subject_id, s.stay_id
"""


def cohort_dir(hours):
    return f"{hours}h" if hours else "all"


def filename(hours):
    stem = (f"mimiciv31_tbi_landmark_{hours:02}h_continuous_care" if hours
            else "mimiciv31_tbi_master")
    return f"{stem}_physical_icu_start.csv"


def load_project(workspace):
    others = workspace / "Statics" / "Others"
    source_dir = others / "TBI_mimic_all"
    if not source_dir.is_dir():
        source_dir = workspace / "Statics" / "TBI_mimic_all"
    methods = others / "TBI_L06_L12_L48_ContinuousCare_MIMIC-IV_v2_20261205"
    if not methods.is_dir():
        methods = workspace / "Others" / methods.name
    sys.path.insert(0, str(source_dir))
    sys.path.insert(0, str(methods))
    import extract_cohort
    import extract_landmarks

    return extract_cohort, extract_landmarks


def physical_entries(row, rules):
    canonical = {name.casefold(): name for name in rules.PHYSICAL}
    locations = []
    for event in json.loads(row["transfers_json"]):
        if (event["eventtype"] or "").strip().casefold() == "discharge":
            continue
        unit = (event["careunit"] or "").strip().casefold()
        start, end = rules.parse(event["intime"]), rules.parse(event["outtime"])
        if start is not None and (end is None or end > start):
            locations.append(rules.Segment(unit, start, end))
    physical = [s for s in locations if s.unit in canonical and s.end is not None]
    other = [s for s in locations if s.unit not in canonical]
    for t0 in sorted({s.start for s in physical}):
        if any(s.start <= t0 and (s.end is None or t0 < s.end) for s in other):
            continue
        units = sorted({canonical[s.unit] for s in physical if s.start == t0})
        yield t0, units


@dataclass(frozen=True)
class MonitoringGap:
    start: datetime
    end: datetime
    physical_exit: datetime
    reason: str

    def covers(self, time):
        return self.start <= time < self.end


@dataclass(frozen=True)
class MonitoringEpisode:
    outtime: datetime | None
    segments: tuple
    gaps: tuple[MonitoringGap, ...] = ()

    def gaps_json(self):
        return json.dumps([
            {"intime": gap.start.isoformat(), "outtime": gap.end.isoformat(),
             "physical_icu_outtime": gap.physical_exit.isoformat(), "reason": gap.reason}
            for gap in self.gaps
        ], separators=(",", ":"))


def read_operative_evidence(conn, rows, entries):
    from psycopg.types.json import Jsonb

    candidates = [
        {"subject_id": int(row["subject_id"]), "hadm_id": int(row["hadm_id"]),
         "t0": row["icu_intime"]}
        for row in rows if len(entries[row["subject_id"]]) > 1
    ]
    requested = """WITH cohort AS (
        SELECT * FROM jsonb_to_recordset(%s::jsonb)
          AS x(subject_id integer, hadm_id integer, t0 timestamp)
    )"""
    events = conn.execute(requested + """
        SELECT c.subject_id, e.starttime, e.endtime
        FROM cohort c
        JOIN mimiciv_icu.procedureevents e USING (subject_id, hadm_id)
        WHERE e.itemid=%s AND e.statusdescription='FinishedRunning'
          AND COALESCE(e.endtime,e.starttime)>=c.t0
    """, (Jsonb(candidates), OPERATING_ROOM_SENT))
    sent = defaultdict(list)
    for subject, start, end in events:
        if start is not None:
            sent[str(subject)].append((start, end or start))
    dates = defaultdict(set)
    codes = conn.execute(requested + """
        SELECT DISTINCT c.subject_id, p.chartdate
        FROM cohort c
        JOIN mimiciv_hosp.procedures_icd p USING (subject_id, hadm_id)
        JOIN mimiciv_hosp.d_icd_procedures d USING (icd_code, icd_version)
        WHERE p.chartdate>=c.t0::date AND (""" + OPERATIVE_CODE_SCREEN + ")",
        (Jsonb(candidates),),
    )
    for subject, day in codes:
        dates[str(subject)].add(day)
    return sent, dates


def perioperative_reason(transfers, physical_exit, entry, sent, dates, rules):
    intermediate = {unit.casefold() for unit in rules.INTERMEDIATE}
    non_ward = OPERATING_UNITS | intermediate | NON_WARD_UNITS
    locations = [
        (unit, start, end) for unit, start, end in transfers
        if start is not None and start < entry
        and (end > max(start, physical_exit) if end is not None else start >= physical_exit)
    ]
    if any(unit not in non_ward for unit, _, _ in locations):
        return None
    if any(start < entry and end >= physical_exit for start, end in sent):
        return "perioperative_or_sent"
    if any(unit == "operating room" or unit == "or" for unit, _, _ in locations):
        return "perioperative_operating_room_transfer"
    if any(
        unit == "pacu" and any(physical_exit.date() <= day <= max(start, physical_exit).date() for day in dates)
        for unit, start, _ in locations
    ):
        return "perioperative_pacu_with_procedure_code"
    return None


def monitoring_episode(row, entries, rules, sent=(), dates=()):
    allowed = rules.PHYSICAL | rules.INTERMEDIATE
    current = rules.monitoring_episode(row, allowed)
    if not current.segments:
        return MonitoringEpisode(current.outtime, current.segments)

    discharge = rules.parse(row["dischtime"])
    transfers = json.loads(row["transfers_json"])
    discharge_events = {
        rules.parse(event["intime"]) for event in transfers
        if (event["eventtype"] or "").strip().casefold() == "discharge" and event["intime"]
    }
    locations = [
        ((event["careunit"] or "").strip().casefold(), rules.parse(event["intime"]), rules.parse(event["outtime"]))
        for event in transfers if (event["eventtype"] or "").strip().casefold() != "discharge"
    ]
    segments = list(current.segments)
    gaps = []
    for entry, _ in entries:
        if entry <= current.outtime:
            continue
        physical_exit = max(s.end for s in current.segments if s.unit in rules.PHYSICAL)
        if (physical_exit > current.outtime
                or (discharge is not None and entry >= discharge)
                or any(physical_exit <= time <= entry for time in discharge_events)):
            break
        if entry - physical_exit <= MAX_RETURN_GAP:
            reason = "return_within_3h"
        else:
            reason = perioperative_reason(locations, physical_exit, entry, sent, dates, rules)
        if reason is None:
            break
        joined = rules.monitoring_episode({**row, "icu_intime": entry.isoformat()}, allowed)
        if joined.outtime is None or joined.outtime <= entry:
            break
        gaps.append(MonitoringGap(current.outtime, entry, physical_exit, reason))
        segments.extend(joined.segments)
        current = joined
    return MonitoringEpisode(current.outtime, tuple(dict.fromkeys(segments)), tuple(gaps))


def qualifying_units_at_landmark(row, landmark, episode, rules):
    segments = episode.segments
    if any(gap.covers(landmark) for gap in episode.gaps):
        # An interval between physical ICU stays can include documented stepdown care.
        # Check the actual unit at this instant, independently of the later ICU return.
        at_landmark = {**row, "icu_intime": landmark.isoformat()}
        segments = rules.monitoring_episode(at_landmark, rules.PHYSICAL | rules.INTERMEDIATE).segments
    return sorted({segment.unit for segment in segments if segment.covers(landmark)})


def assess_landmark(row, hours, episode, rules, observation=None):
    reason = rules.assess(row, hours, episode, observation)
    if reason not in rules.ALIVE and reason != "alive_unknown":
        return reason
    landmark = rules.cutoff(row, hours)
    if not qualifying_units_at_landmark(row, landmark, episode, rules):
        return "landmark_in_monitoring_gap"
    return reason


def bind_stays(conn, candidates, rules):
    from psycopg.types.json import Jsonb

    request = [
        {**dict(zip(rules.IDS, rules.key(row))), "t0": t0.isoformat(),
         "raw_intime": row["icu_intime"], "raw_outtime": row["icu_outtime"] or None,
         "units": sorted(u.casefold() for u in units)}
        for row, t0, units in candidates
    ]
    records = conn.execute(STAY_QUERY, (Jsonb(request),)).fetchall()
    mapping = {}
    issues = Counter()
    expected = {r["subject_id"]: r["units"] for r in request}
    for subject, stay, intime, outtime, original_matches, units in records:
        if not original_matches or units != expected[subject]:
            issues["source_mismatch"] += 1
        if subject in mapping:
            issues["multiple_stays"] += 1
        mapping[subject] = stay, intime, outtime
    if issues or mapping.keys() != expected.keys():
        raise ValueError(f"Unexpected physical ICU source bindings: {dict(issues)}")

    anchored = []
    for row, t0, units in candidates:
        stay, intime, outtime = mapping[int(row["subject_id"])]
        anchored.append({
            **row,
            "stay_id": str(stay) if stay is not None else "",
            "icu_intime": t0.isoformat(),
            "icu_outtime": outtime.isoformat() if outtime else "",
            "physical_icu_careunit": " | ".join(units),
            "mimic_stay_intime": intime.isoformat() if intime else "",
            "original_stay_id": row["stay_id"],
            "original_icu_intime": row["icu_intime"],
            "original_icu_outtime": row["icu_outtime"],
        })
    return anchored


def bedside_evidence(conn, scoped, rules):
    from psycopg.types.json import Jsonb

    cases = [
        {"subject_id": int(row["subject_id"]), "hadm_id": int(row["hadm_id"]),
         "stay_id": int(row["stay_id"] or row["original_stay_id"]), "landmark_hours": h,
         "cutoff": rules.cutoff(row, h).isoformat(), "dischtime": row["dischtime"],
         "deathtime": row["deathtime"] or None,
         "hospital_expire_flag": int(row["hospital_expire_flag"]) if row["hospital_expire_flag"] else None}
        for h in HOURS[1:] for row, episode in scoped
        if assess_landmark(row, h, episode, rules) == "alive_unknown"
    ]
    if not cases:
        return {}, {}
    items = conn.execute(
        "SELECT itemid,label,linksto FROM mimiciv_icu.d_items WHERE itemid=ANY(%s)",
        (list(rules.ITEMS),),
    ).fetchall()
    if {i: (label, table) for i, label, table in items} != rules.ITEMS:
        raise ValueError("Bedside item mapping has changed.")
    sql = (rules.PACKAGE / "verify_bedside_multilandmark.sql").read_text(encoding="utf-8-sig")
    query = sql.split("-- QUERY_START\n", 1)[1]
    original = "COALESCE(i.intime + make_interval(hours => x.landmark_hours) = x.cutoff,false)"
    if query.count(original) != 1:
        raise ValueError("Archived bedside source check has changed.")
    # The transfer clock and any covering stay were checked in this same transaction.
    # The query still binds the admission and searches bedside records across its stays.
    evidence = conn.execute(query.replace(original, "true"), (Jsonb(cases),)).fetchall()
    expected = {(c["landmark_hours"], c["subject_id"], c["hadm_id"], c["stay_id"]) for c in cases}
    if (len(evidence) != len(expected) or {e[:4] for e in evidence} != expected
            or not all(e[4] for e in evidence)):
        raise ValueError("Bedside query failed to bind to confirmed ICU stays.")
    return {(e[0], str(e[1])): e[5] for e in evidence if e[5] is not None}, dict(Counter(c["landmark_hours"] for c in cases))


def derive_landmarks(scoped, evidence, rules):
    cohorts, summaries = {}, {}
    for hours in HOURS[1:]:
        rows, decisions = [], Counter()
        for row, episode in scoped:
            observation = evidence.get((hours, row["subject_id"]))
            reason = assess_landmark(row, hours, episode, rules, observation)
            decisions[reason] += 1
            if reason not in rules.ALIVE:
                continue
            landmark = rules.cutoff(row, hours)
            t0 = rules.cutoff(row, 0)
            if rules.parse(row["admittime"]) > landmark and not any(
                (event["eventtype"] or "").casefold() == "admit"
                and event["intime"] and rules.parse(event["intime"]) <= t0
                for event in json.loads(row["transfers_json"])
            ):
                raise ValueError("Late administrative admission lacks a same-admission transfer marker.")
            units = qualifying_units_at_landmark(row, landmark, episode, rules)
            if not units:
                raise ValueError("No confirmed monitoring unit at landmark.")
            unit_field = "careunit_at_t24" if hours == 24 else "careunit_at_landmark"
            rows.append({
                **row,
                "landmark_time": landmark.isoformat(),
                "landmark_alive_source": reason,
                "bedside_confirmation_time": observation.isoformat() if observation else "",
                "continuous_care_outtime": episode.outtime.isoformat(),
                "continuous_care_segments": str(len(episode.segments)),
                unit_field: " | ".join(units),
            })
        cohorts[hours] = rows
        summaries[hours] = dict(decisions)
    return cohorts, summaries


def build(workspace, config, hours):
    source, rules = load_project(workspace)
    blob = (source.PACKAGE / rules.MASTER_DATA).read_bytes()
    if rules.digest(blob) != rules.MASTER_SHA:
        raise ValueError("Source differs from the frozen TBI mother cohort.")
    rows = rules.load_rows(blob, rules.MASTER_FIELDS)
    entries = {row["subject_id"]: tuple(physical_entries(row, rules)) for row in rows}
    candidates = [(row, *entries[row["subject_id"]][0]) for row in rows if entries[row["subject_id"]]]
    with source.connect(config or source.CONFIG) as conn:
        conn.execute("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ READ ONLY")
        state = conn.execute(
            "SELECT current_database(), current_setting('transaction_read_only'), current_setting('transaction_isolation')"
        ).fetchone()
        if state != ("mimiciv31", "on", "repeatable read"):
            raise ValueError("Unexpected database or transaction state.")
        mother = bind_stays(conn, candidates, rules)
        sent, dates = read_operative_evidence(conn, mother, entries)
        scoped = [
            (row, monitoring_episode(row, entries[row["subject_id"]], rules,
                                     sent[row["subject_id"]], dates[row["subject_id"]]))
            for row in mother
        ]
        for row, episode in scoped:
            row["monitoring_gaps_json"] = episode.gaps_json()
        if hours == (0,):
            cohorts, summary = {}, {}
        else:
            evidence, requests = bedside_evidence(conn, scoped, rules)
            cohorts, summary = derive_landmarks(scoped, evidence, rules)
            print(json.dumps({"landmark_audit": summary, "bedside_requests": requests}))
    cohorts[0] = mother
    mother_ids = {row["subject_id"] for row in mother}
    previous = mother_ids
    master_fields = rules.MASTER_FIELDS + ANCHOR_FIELDS
    for h in HOURS:
        if h not in cohorts:
            continue
        cohort = cohorts[h]
        subjects = {row["subject_id"] for row in cohort}
        if not subjects or len(subjects) != len(cohort) or not subjects <= mother_ids:
            raise ValueError("Cohorts must be nonempty, patient-unique subsets of the mother cohort.")
        if h:
            print(json.dumps({"hours": h, "absent_from_previous_landmark": len(subjects - previous)}))
        previous = subjects
        if h in hours:
            fields = rules.FIELDS[:-1] + ("careunit_at_t24",) if h == 24 else rules.FIELDS
            yield h, cohort, master_fields + (fields[len(rules.MASTER_FIELDS):] if h else ())


def csv_data(rows, fields):
    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=fields)
    writer.writeheader()
    writer.writerows(rows)
    return buffer.getvalue().encode("utf-8-sig")


def main(default_hours=0):
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", type=Path, default=PACKAGE.parents[2])
    parser.add_argument("--config", type=Path, help="Existing local MIMIC connection settings")
    output = parser.add_mutually_exclusive_group(required=True)
    output.add_argument("--out", type=Path, help="Path to a new CSV")
    output.add_argument("--batch-out", type=Path, help="Write all five CSVs beneath an existing directory")
    args = parser.parse_args()
    hours = HOURS if args.batch_out else (default_hours,)
    paths = {h: args.batch_out / cohort_dir(h) / filename(h) if args.batch_out else args.out for h in hours}
    for target in paths.values():
        if target.exists() or not target.parent.is_dir():
            parser.error("Choose a new CSV path in an existing output directory.")
    results = list(build(args.workspace, args.config, hours))
    for h, rows, fields in results:
        with paths[h].open("xb") as out:
            out.write(csv_data(rows, fields))
        print(json.dumps({"hours": h, "patients": len(rows), "hospital_death": dict(Counter(
            row["hospital_death"] or "unknown" for row in rows))}))


if __name__ == "__main__":
    main()
