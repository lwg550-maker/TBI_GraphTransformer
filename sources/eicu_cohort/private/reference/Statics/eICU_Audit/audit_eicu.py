"""Read-only, aggregate eICU audit against the confirmed MIMIC TBI definition."""

from collections import Counter, defaultdict
from contextlib import contextmanager
from dataclasses import dataclass
import ipaddress
import json
import os
from pathlib import Path
import re

import psycopg
from psycopg.rows import dict_row


CONFIG = None
HOURS = (6, 12, 24, 48)
ICD9 = re.compile(r"(?:85[0-4][0-9]{1,2}|80[0134][12346789][0-9])\Z")
ICD10 = re.compile(r"S06[A-Z0-9]{3}A\Z")
OPERATIVE = {"operating room", "recovery room", "pacu"}
WARD = {"floor", "acute care/floor", "telemetry"}
ICU_TYPES = {"med-surg icu", "micu", "ccu-cticu", "neuro icu", "cardiac icu", "sicu", "csicu", "cticu"}
DEATH_DESTINATIONS = {"death", "died", "expired"}
PATIENT_SQL = """
SELECT patientunitstayid,patienthealthsystemstayid,uniquepid,hospitalid,
       age,hospitaldischargeyear,hospitaladmitoffset,hospitaldischargeoffset,
       hospitaldischargestatus,hospitaldischargelocation,
       unittype,unitstaytype,unitvisitnumber,unitadmitsource,unitdischargelocation,
       unitdischargestatus,unitdischargeoffset
FROM public.patient
"""


@contextmanager
def read_only(database):
    key = "TBI_EICU_DSN" if database=="eicu" else "TBI_MIMIC_DSN"
    with psycopg.connect(os.environ[key], connect_timeout=8,
            options="-c default_transaction_read_only=on -c statement_timeout=120000") as conn:
        conn.execute("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ READ ONLY")
        assert conn.execute("SELECT current_database(),current_setting('transaction_read_only')").fetchone() == (database, "on")
        yield conn


def token(value):
    return re.sub(r"[.\s]", "", value.upper())


def clean(value):
    return (value or "").strip().casefold()


def integer(value):
    return int(value) if str(value).isdigit() else None


def is_adult(value):
    if clean(value) == "> 89":
        return True
    n = integer(value)
    return None if n is None else n >= 18


def kind(row):
    source = clean(row["unitadmitsource"])
    stay_type = clean(row["unitstaytype"])
    if source == "icu to sdu":
        return "stepdown_proxy"
    if clean(row["unittype"]) in ICU_TYPES and stay_type in {"admit", "transfer", "readmit"}:
        return "icu_proxy"
    return "unit_uncertain"


@dataclass(frozen=True)
class Interval:
    row: dict
    role: str
    start: int
    end: int

    def covers(self, time):
        return self.start <= time < self.end


def interval(row):
    at = row["hospitaladmitoffset"]
    length = row["unitdischargeoffset"]
    if at is None or length is None or length <= 0:
        return None
    return Interval(row, kind(row), -at, -at + length)


def choose_index(admissions):
    if len(admissions) == 1:
        return admissions[0]
    years = [a[0] for a in admissions]
    if None in years or years.count(min(years)) > 1:
        return None
    return min(admissions, key=lambda a: a[0])


@dataclass(frozen=True)
class HospitalOutcome:
    state: str
    death_proxy: int | None = None
    proxy_source: str | None = None


def admission_outcome(rows, spans, discharge):
    states = {
        status for row in rows if (status := clean(row["hospitaldischargestatus"])) in {"alive", "expired"}
    }
    unit_expired = any(clean(z["unitdischargestatus"]) == "expired" for z in rows)
    if len(states) > 1 or ("alive" in states and unit_expired):
        return HospitalOutcome("conflict")
    hospital_death = "expired" in states

    def supports_death(row):
        return clean(row["unitdischargestatus"]) == "expired" and (
            hospital_death or clean(row["unitdischargelocation"]) in DEATH_DESTINATIONS
        )

    if not hospital_death:
        if "alive" in states:
            return HospitalOutcome("alive")
        if any(clean(row["hospitaldischargestatus"]) for row in rows) or not any(
            supports_death(row) for row in rows
        ):
            return HospitalOutcome("unknown")

    expired_ends = [s.end for s in spans if supports_death(s.row)]
    proxy = min(expired_ends, default=discharge)
    if proxy is not None and any(
        s.end >= proxy and clean(s.row["unitdischargestatus"]) == "alive" for s in spans
    ):
        return HospitalOutcome("conflict")
    if proxy is None:
        return HospitalOutcome("expired")
    source = "unit_discharge_expired" if expired_ends else "hospital_discharge"
    return HospitalOutcome("expired", proxy, source)


def merged_episode(monitored, anchor, admission_boundary):
    """Use recorded unit intervals and the confirmed three-hour return rule."""
    members = [anchor]
    gaps = []
    # Preserve the source exit clock for a stay that began before the boundary.
    finish = anchor.end
    eligible = [s for s in monitored if s.start >= anchor.start and s != anchor]
    for current in eligible:
        if admission_boundary is not None and current.start >= admission_boundary:
            break
        if current.start > finish:
            previous_physical_exit = max(s.end for s in members if s.role == "icu_proxy")
            # A short unrecorded interval is bridgeable only if an ICU return is documented.
            next_icu = next((s for s in eligible if s.role == "icu_proxy" and s.start >= current.start), None)
            if (next_icu is None or next_icu.start - previous_physical_exit > 180
                    or admission_boundary is not None and next_icu.start >= admission_boundary):
                break
            gaps.append((finish, current.start))
        members.append(current)
        finish = max(finish, current.end)
        if clean(current.row["unitdischargestatus"]) == "expired":
            break
    return members, finish, gaps


def qualifies(landmark, covered, finish, discharge, outcome, uncertain):
    if discharge is None or discharge == landmark:
        return "not_confirmed_in_hospital", None
    if discharge < landmark:
        if finish <= landmark:
            return "not_confirmed_in_hospital", None
        if outcome.state != "alive":
            return "crosses_landmark_without_surviving_discharge", None
        if landmark - discharge >= finish - landmark:
            return "crosses_landmark_earlier_time_not_closer", None
        clock_rule = "surviving_discharge_conflict"
    else:
        clock_rule = None
    if finish <= landmark:
        return "episode_ended", None
    if outcome.death_proxy is not None and outcome.death_proxy <= landmark:
        return "proxy_death_by_landmark", None
    at_landmark = [x for x in covered if x.covers(landmark)]
    if not at_landmark or any(s.covers(landmark) for s in uncertain):
        return "no_confirmed_monitored_location", None
    if outcome.state == "alive":
        return "included", clock_rule
    if outcome.state == "expired" and outcome.death_proxy is not None and outcome.death_proxy > landmark:
        return "included", "death_proxy_after_landmark"
    # A documented live departure from the unit after the landmark corroborates
    # survival at that landmark. The final hospital outcome may remain unknown.
    if any(clean(s.row["unitdischargestatus"]) == "alive" and s.end <= discharge for s in at_landmark):
        return "included", "documented_live_unit_discharge"
    return "survival_uncertain", None


def index_export_row(rows, anchor, discharge, outcome, finish, gaps, first_tbi_code):
    """Project the audited index admission onto a local patient-level export."""
    source = anchor.row
    raw_stays = sorted(
        rows,
        key=lambda row: (row["hospitaladmitoffset"] is None,
                         -(row["hospitaladmitoffset"] or 0), row["patientunitstayid"]),
    )
    stays = []
    for row in raw_stays:
        offset = row["hospitaladmitoffset"]
        duration = row["unitdischargeoffset"]
        stays.append({
            "patientunitstayid": row["patientunitstayid"],
            "unitvisitnumber": row["unitvisitnumber"],
            "unittype": row["unittype"],
            "unitstaytype": row["unitstaytype"],
            "unitadmitsource": row["unitadmitsource"],
            "unitdischargelocation": row["unitdischargelocation"],
            "unitdischargestatus": row["unitdischargestatus"],
            "observed_unit_role": kind(row),
            "unit_start_min_from_hospital_admission": -offset if offset is not None else None,
            "unit_end_min_from_hospital_admission": duration - offset if None not in (offset, duration) else None,
        })
    return {
        "uniquepid": source["uniquepid"],
        "patienthealthsystemstayid": source["patienthealthsystemstayid"],
        "patientunitstayid": source["patientunitstayid"],
        "hospitalid": source["hospitalid"],
        "hospitaldischargeyear": source["hospitaldischargeyear"],
        "unittype": source["unittype"],
        "unitadmitsource": source["unitadmitsource"],
        "unitdischargelocation": source["unitdischargelocation"],
        "unitdischargestatus": source["unitdischargestatus"],
        "hospitaldischargestatus": source["hospitaldischargestatus"],
        "icu_start_min_from_hospital_admission": anchor.start,
        "icu_end_min_from_hospital_admission": anchor.end,
        "hospital_discharge_min_from_hospital_admission": discharge,
        "first_monitored_episode_end_min_from_hospital_admission": finish,
        "first_tbi_code_min_from_hospital_admission": first_tbi_code,
        "hospital_death": {"alive": 0, "expired": 1}.get(outcome.state),
        "hospital_outcome_status": outcome.state,
        "death_proxy_min_from_hospital_admission": outcome.death_proxy,
        "death_proxy_source": outcome.proxy_source,
        "unit_stays_json": json.dumps(stays, separators=(",", ":")),
        "monitoring_gaps_json": json.dumps([
            {"start_min_from_hospital_admission": start, "end_min_from_hospital_admission": end}
            for start, end in gaps
        ], separators=(",", ":")),
    }


def audit(cohort_rows=None):
    """Fill the explicitly requested patient-level export lists, if supplied."""
    with read_only("mimiciv31") as conn:
        dictionary = {
            token(raw) for version, raw in conn.execute(
                "SELECT icd_version,icd_code FROM mimiciv_hosp.d_icd_diagnoses WHERE icd_version IN (9,10)"
            ) if (ICD9 if version == 9 else ICD10).fullmatch(token(raw))
        }
    with read_only("eicu") as conn:
        unit_rows = conn.cursor(row_factory=dict_row).execute(PATIENT_SQL).fetchall()
        diagnoses = conn.execute("""
            SELECT patientunitstayid,diagnosisoffset,icd9code
            FROM public.diagnosis
            WHERE upper(icd9code) ~ 'S06|85[0-4]|80[0134]'
        """).fetchall()
        tables = {name for name, in conn.execute(
            "SELECT table_name FROM information_schema.tables WHERE table_schema='public'"
        )}

    by_admission = defaultdict(list)
    by_unit = {}
    for row in unit_rows:
        by_admission[row["patienthealthsystemstayid"]].append(row)
        by_unit[row["patientunitstayid"]] = row
    assert len(unit_rows) == len(by_unit)
    assert all(len({(r["uniquepid"], r["hospitalid"]) for r in stay}) == 1 for stay in by_admission.values())
    diagnosis_minutes = defaultdict(list)
    code_classes = defaultdict(set)
    partial_s06 = set()
    tokens_exact = Counter()
    for unit_id, minute, raw in diagnoses:
        row = by_unit.get(unit_id)
        if row is None:
            continue
        admission_id = row["patienthealthsystemstayid"]
        for value in map(token, re.split(r"[,;|]", raw)):
            if value in dictionary:
                tokens_exact[value] += 1
                code_classes[admission_id].add("icd10" if value.startswith("S") else "icd9")
                if minute is not None and row["hospitaladmitoffset"] is not None:
                    diagnosis_minutes[admission_id].append(minute - row["hospitaladmitoffset"])
            elif value.startswith("S06"):
                partial_s06.add(admission_id)

    screen = Counter()
    index_candidates = defaultdict(list)
    for admission_id in code_classes:
        admission = by_admission[admission_id]
        timed = [z for z in admission if z["hospitaladmitoffset"] is not None]
        if not timed:
            screen["no_timed_unit"] += 1
            continue
        first = min(timed, key=lambda z: (-z["hospitaladmitoffset"], z["unitvisitnumber"], z["patientunitstayid"]))
        adult = is_adult(first["age"])
        if adult is not True:
            screen["age_unknown" if adult is None else "under_18"] += 1
            continue
        screen["adult_exact_coded_admissions"] += 1
        index_candidates[first["uniquepid"]].append((integer(first["hospitaldischargeyear"]), admission_id))

    links = Counter()
    merged = {h: Counter() for h in HOURS}
    clock_rules = {h: Counter() for h in HOURS}
    screening_by_site = defaultdict(set)
    exact_timing = Counter()
    for admissions in index_candidates.values():
        if len(admissions) > 1:
            screen["patients_with_multiple_candidate_admissions"] += 1
        index = choose_index(admissions)
        if index is None:
            screen["index_admission_order_unresolved"] += 1
            continue
        _, admission_id = index
        rows = by_admission[admission_id]
        spans = [item for row in rows if (item := interval(row)) is not None]
        spans.sort(key=lambda item: (item.start, item.end, item.row["patientunitstayid"]))
        monitored = [s for s in spans if s.role in {"icu_proxy", "stepdown_proxy"}]
        physical = [s for s in monitored if s.role == "icu_proxy"]
        if not physical:
            screen["no_confirmed_icu_proxy"] += 1
            continue
        anchor, *later = physical
        if (later and later[0].start == anchor.start) or any(
            s.role != "icu_proxy" and s.covers(anchor.start) for s in spans
        ):
            screen["ambiguous_first_icu_proxy_time"] += 1
            continue
        screen["mother_icu_proxy"] += 1
        screening_by_site["mother"].add(anchor.row["hospitalid"])
        screen["earlier_recorded_non_icu_unit"] += any(s.start < anchor.start and s.role != "icu_proxy" for s in spans)
        screen["anchor_before_administrative_admission"] += anchor.start < 0
        term = anchor.row["hospitaldischargeoffset"]
        discharge = anchor.start + term if term is not None else None
        outcome = admission_outcome(rows, spans, discharge)
        screen[f"mother_outcome_{outcome.state}"] += 1
        if outcome.proxy_source:
            screen[f"death_proxy_{outcome.proxy_source}"] += 1
        terminal_offsets = {
            z["hospitaldischargeoffset"] - z["hospitaladmitoffset"]
            for z in rows if z["hospitaldischargeoffset"] is not None and z["hospitaladmitoffset"] is not None
        }
        screen["mother_inconsistent_hospital_end"] += len(terminal_offsets) > 1
        stops = [point for point in (discharge, outcome.death_proxy) if point is not None]
        timeline, finish, gaps = merged_episode(monitored, anchor, min(stops, default=None))
        screen["mother_multiple_icu_proxy_records"] += bool(later)
        screen["mother_with_stepdown_proxy_records"] += any(s.role == "stepdown_proxy" for s in monitored)
        screen["mother_with_merged_short_gap"] += bool(gaps)
        for first, second in zip(physical, physical[1:]):
            gap = second.start - first.end
            links["adjacent_icu_pairs"] += 1
            links["negative_gap"] += gap < 0
            links["zero_gap"] += gap == 0
            links["short_positive_gap"] += 0 < gap <= 180
            links["long_gap"] += gap > 180
            left, right = clean(first.row["unitdischargelocation"]), clean(second.row["unitadmitsource"])
            if gap > 180:
                links["long_gap_either_endpoint_operation"] += left in OPERATIVE or right in OPERATIVE
                links["long_gap_either_endpoint_operation_no_ward_endpoint"] += (
                    (left in OPERATIVE or right in OPERATIVE) and left not in WARD and right not in WARD
                )
                links["long_gap_both_endpoints_operation"] += left in OPERATIVE and right in OPERATIVE
                links["long_gap_operation_endpoint_and_icu_return_by_48h"] += (
                    (left in OPERATIVE or right in OPERATIVE) and second.start <= anchor.start + 48 * 60
                )
        earliest_dx = min(diagnosis_minutes[admission_id], default=None)
        if cohort_rows is not None:
            export = index_export_row(rows, anchor, discharge, outcome, finish, gaps, earliest_dx)
            if 0 in cohort_rows:
                cohort_rows[0].append(export)
        uncertain = [s for s in spans if s.role == "unit_uncertain"]
        for h in HOURS:
            at = anchor.start + 60 * h
            reason, clock_rule = qualifies(at, timeline, finish, discharge, outcome, uncertain)
            merged[h][reason] += 1
            if reason == "included":
                merged[h][f"hospital_outcome_{outcome.state}"] += 1
                screening_by_site[f"merged_{h}h"].add(anchor.row["hospitalid"])
                if cohort_rows is not None and h in cohort_rows:
                    locations = [s for s in timeline if s.covers(at)]
                    cohort_rows[h].append({
                        **export,
                        "landmark_hours_from_icu_start": h,
                        "landmark_min_from_hospital_admission": at,
                        "landmark_unit_stay_ids_json": json.dumps(
                            sorted(s.row["patientunitstayid"] for s in locations), separators=(",", ":")
                        ),
                        "landmark_unit_roles": " | ".join(sorted({s.role for s in locations})),
                        "landmark_eligibility_basis": clock_rule or "surviving_hospital_discharge",
                    })
            if clock_rule:
                clock_rules[h][clock_rule] += 1
            exact_timing[f"mother_code_by_{h}h"] += earliest_dx is not None and earliest_dx <= at
            exact_timing[f"merged_code_by_{h}h"] += reason == "included" and earliest_dx is not None and earliest_dx <= at
    screen["exact_coded_admissions"] = len(code_classes)
    screen["exact_coded_admissions_icd9_only"] = sum(c == {"icd9"} for c in code_classes.values())
    screen["exact_coded_admissions_icd10_only"] = sum(c == {"icd10"} for c in code_classes.values())
    screen["exact_coded_admissions_both_icd"] = sum(len(c) == 2 for c in code_classes.values())
    screen["s06_nonmatching_without_any_exact_code"] = len(partial_s06 - code_classes.keys())
    screen["adult_exact_coded_patients"] = len(index_candidates)
    assert screen["exact_coded_admissions"] == sum(
        screen[k] for k in ("adult_exact_coded_admissions", "no_timed_unit", "age_unknown", "under_18")
    )
    assert screen["adult_exact_coded_patients"] == sum(
        screen[k] for k in ("index_admission_order_unresolved", "no_confirmed_icu_proxy",
                            "ambiguous_first_icu_proxy_time", "mother_icu_proxy")
    )
    assert sum(v for k, v in screen.items() if k.startswith("mother_outcome_")) == screen["mother_icu_proxy"]
    for tally in merged.values():
        assert sum(v for k, v in tally.items() if not k.startswith("hospital_outcome_")) == screen["mother_icu_proxy"]
        assert sum(v for k, v in tally.items() if k.startswith("hospital_outcome_")) == tally["included"]
    return {
        "source": {
            "unit_records": len(unit_rows), "hospital_admissions": len(by_admission),
            "patients": len({z["uniquepid"] for z in unit_rows}), "hospitals": len({z["hospitalid"] for z in unit_rows}),
            "has_adt_transfers": "transfers" in tables,
            "unit_roles": dict(Counter(kind(z) for z in unit_rows)),
        },
        "screening": dict(screen),
        "timing": dict(exact_timing),
        "physical_proxy_pairs": dict(links),
        "merge_supported_by_recorded_units": {h: dict(c) for h, c in merged.items()},
        "landmark_clock_rules": {h: dict(c) for h, c in clock_rules.items()},
        "hospitals_by_cohort": {k: len(v) for k, v in screening_by_site.items()},
        "unique_exact_codes": len(tokens_exact),
        "dictionary_eligible_codes": len(dictionary),
    }


if __name__ == "__main__":
    print(json.dumps(audit(), indent=2))
