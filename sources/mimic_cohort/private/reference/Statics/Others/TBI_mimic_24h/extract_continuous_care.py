"""Build the 24 h continuous ICU/intermediate/stepdown cohort from frozen transfers."""
from __future__ import annotations

import argparse
from collections import Counter
import csv
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
import hashlib
import io
import json
import os
from pathlib import Path

PACKAGE = Path(__file__).resolve().parent
SOURCE = PACKAGE.parent / "TBI_L24_InHospital_MIMIC-IV_v1_20261205"
SOURCE_DATA = "mimiciv31_tbi_landmark_24h.csv"
SOURCE_SHA = "9eaee88701aa2b2a00c441529a23388e7ba673d895f470309c3a260b0765adf4"
DATA = "mimiciv31_tbi_landmark_24h_continuous_care.csv"
QC = "extraction_qc.json"
PHYSICAL_ICU = frozenset((
    "Cardiac Vascular Intensive Care Unit (CVICU)",
    "Coronary Care Unit (CCU)",
    "Intensive Care Unit (ICU)",
    "Medical Intensive Care Unit (MICU)",
    "Medical/Surgical Intensive Care Unit (MICU/SICU)",
    "Neuro Surgical Intensive Care Unit (Neuro SICU)",
    "Surgical Intensive Care Unit (SICU)",
    "Trauma SICU (TSICU)",
))
INTERMEDIATE_STEPDOWN = frozenset((
    "Cardiology Surgery Intermediate",
    "Hematology/Oncology Intermediate",
    "Medicine/Cardiology Intermediate",
    "Neuro Intermediate",
    "Neuro Stepdown",
    "Surgery/Vascular/Intermediate",
    "Surgical Intermediate",
))
ELIGIBLE_UNITS = PHYSICAL_ICU | INTERMEDIATE_STEPDOWN
CANONICAL = {unit.casefold():unit for unit in ELIGIBLE_UNITS}
IDS = ("subject_id","hadm_id","stay_id")
SOURCE_FIELDS = IDS + (
    "admittime","dischtime","icu_intime","icu_outtime","hospital_death","hospital_expire_flag",
    "discharge_died_flag","deathtime","death_time_quality","death_status_conflict","death_label_source",
    "transfers_json","landmark_time","landmark_alive_source","bedside_confirmation_time",
)
FIELDS = SOURCE_FIELDS + ("continuous_care_outtime","continuous_care_segments","careunit_at_t24")


@dataclass(frozen=True)
class Segment:
    unit: str
    start: datetime | None
    end: datetime | None

    @property
    def complete(self) -> bool:
        return self.start is not None and self.end is not None and self.start < self.end

    def covers(self, t: datetime) -> bool:
        return self.complete and self.start <= t < self.end


@dataclass(frozen=True)
class Decision:
    reason: str
    outtime: datetime | None = None
    segment_count: int = 0
    start_units: tuple[str, ...] = ()
    landmark_units: tuple[str, ...] = ()
    saw_physical_icu_by_t24: bool = False

    @property
    def accepted(self) -> bool:
        return self.reason == "included"


def parse(s: str | None) -> datetime | None:
    return datetime.fromisoformat(s) if s else None


def read_segments(row: dict[str,str]) -> set[Segment]:
    records=json.loads(row["transfers_json"])
    if not isinstance(records,list):
        raise ValueError("Expected same-admission transfers in a JSON list.")
    segments=set()
    for node in records:
        if set(node) != {"careunit","intime","outtime","eventtype"}:
            raise ValueError("Unexpected transfer schema.")
        # Hospital discharge is handled separately. Its UNKNOWN unit is not a ward interval.
        if (node["eventtype"] or "").strip().casefold()=="discharge":
            continue
        name=(node["careunit"] or "").strip()
        segments.add(Segment(CANONICAL.get(name.casefold(),name),parse(node["intime"]),parse(node["outtime"])))
    return segments


def assess(row: dict[str,str]) -> Decision:
    t0=datetime.fromisoformat(row["icu_intime"])
    t24=datetime.fromisoformat(row["landmark_time"])
    if t24-t0!=timedelta(hours=24):
        raise ValueError("Source landmark is not original ICU intime + 24 h.")
    discharge=parse(row["dischtime"])
    if discharge is None or discharge<=t24:
        return Decision("hospital_not_open_at_t24")
    segments=read_segments(row)
    eligible=sorted(
        (s for s in segments if s.unit in ELIGIBLE_UNITS and s.complete and s.end>t0),
        key=lambda s:(s.start,s.end,s.unit),
    )
    units_at_t0=tuple(sorted({s.unit for s in eligible if s.covers(t0)}))
    other=[s for s in segments if s.unit not in ELIGIBLE_UNITS and
           s.start is not None and (s.end is None or s.end>s.start)]
    if not units_at_t0:
        if any(s.unit in ELIGIBLE_UNITS and s.start is not None and s.start<=t0 and s.end is None
               for s in segments):
            return Decision("missing_outtime_for_monitored_anchor")
        return Decision("no_allowed_unit_cover_at_original_index")
    if any(s.start<=t0 and (s.end is None or s.end>t0) for s in other):
        return Decision("conflicting_nonmonitored_unit_at_original_index",start_units=units_at_t0)

    finish=t0
    connected=[]
    for s in eligible:
        if s.start>finish:
            break  # A non-zero gap ends the episode; later readmissions cannot fill it.
        connected.append(s)
        finish=max(finish,s.end)
    barriers=[s.start for s in other if t0<s.start<=finish]
    barrier=min(barriers) if barriers else None
    finish=min(finish,discharge) if barrier is None else min(finish,discharge,barrier)
    connected=[s for s in connected if s.start<finish]
    if finish<=t24:
        why = "transfer_out_of_eligible_care_by_t24" if barrier==finish else "continuous_care_end_not_after_t24"
        return Decision(why,finish,len(connected),units_at_t0)

    units_at_t24=tuple(sorted({s.unit for s in connected if s.covers(t24)}))
    if not units_at_t24:
        raise ValueError("Joined episode has no confirmed careunit at T24.")
    saw_physical=any(s.unit in PHYSICAL_ICU and s.start<=t24 for s in connected)
    return Decision("included",finish,len(connected),units_at_t0,units_at_t24,saw_physical)


def verify_no_break_through_landmark(row: dict[str,str]) -> None:
    """Check every location change, including exactly T24, independent of the merging loop."""
    begin=datetime.fromisoformat(row["icu_intime"])
    landmark=datetime.fromisoformat(row["landmark_time"])
    seg=read_segments(row)
    candidates={begin,landmark}
    for s in seg:
        candidates.update(t for t in (s.start,s.end) if t is not None and begin<t<landmark)
    for t in candidates:
        confirmed=any(s.unit in ELIGIBLE_UNITS and s.covers(t) for s in seg)
        contradiction=any(s.unit not in ELIGIBLE_UNITS and
                          (s.covers(t) or (s.start is not None and s.start<=t and s.end is None)) for s in seg)
        if not confirmed or contradiction:
            raise ValueError("Coverage / conflicting location check failed for an included patient.")


def sha(content: bytes) -> str:
    return hashlib.sha256(content).hexdigest()


def load_rows(content: bytes, fields: tuple[str,...]) -> list[dict[str,str]]:
    csv.field_size_limit(4*1024*1024)
    rd=csv.DictReader(io.StringIO(content.decode("utf-8-sig"),newline=""))
    if tuple(rd.fieldnames or [])!=fields:
        raise ValueError("Unexpected source or export columns.")
    rows=list(rd)
    if not rows or any(set(r)!=set(fields) or any(v is None for v in r.values()) for r in rows):
        raise ValueError("Empty or ragged data.")
    for name in IDS:
        keys={row[name] for row in rows}
        if len(keys)!=len(rows) or not all(k.isdecimal() for k in keys):
            raise ValueError(f"Non-unique or invalid {name}.")
    return rows


def read_source(source: Path) -> list[dict[str,str]]:
    source_qc=json.loads((source/QC).read_text(encoding="utf-8-sig"))
    content=(source/SOURCE_DATA).read_bytes()
    if sha(content)!=SOURCE_SHA or source_qc["csv_sha256"]!=SOURCE_SHA:
        raise ValueError("Input is not the bound v1 in-hospital landmark extract.")
    rows=load_rows(content,SOURCE_FIELDS)
    if len(rows)!=source_qc["summary"]["included_patients"]:
        raise ValueError("Source row count does not reconcile.")
    return rows


def derive(rows: list[dict[str,str]]) -> tuple[list[dict[str,str]],dict]:
    out=[]
    decisions=Counter()
    source_index_outtime_ended=0
    included_after_early_index_end=0
    intermediate_or_stepdown_at_index=0
    intermediate_or_stepdown_at_landmark=0
    only_intermediate_stepdown_through_landmark=0
    joined_more_than_one=0
    landmark_unit_counts=Counter()
    outcomes=Counter()
    for row in rows:
        t24=datetime.fromisoformat(row["landmark_time"])
        raw_end=parse(row["icu_outtime"])
        raw_ended=raw_end is not None and raw_end<=t24
        source_index_outtime_ended+=int(raw_ended)
        d=assess(row)
        decisions[d.reason]+=1
        if not d.accepted:
            continue
        verify_no_break_through_landmark(row)
        included_after_early_index_end+=int(raw_ended)
        intermediate_or_stepdown_at_index+=int(all(u in INTERMEDIATE_STEPDOWN for u in d.start_units))
        intermediate_or_stepdown_at_landmark+=int(all(u in INTERMEDIATE_STEPDOWN for u in d.landmark_units))
        only_intermediate_stepdown_through_landmark+=int(not d.saw_physical_icu_by_t24)
        joined_more_than_one+=int(d.segment_count>1)
        name=" | ".join(d.landmark_units)
        landmark_unit_counts[name]+=1
        outcomes[row["hospital_death"] or "unknown"]+=1
        out.append({**row,"continuous_care_outtime":d.outtime.isoformat(),
                    "continuous_care_segments":str(d.segment_count),"careunit_at_t24":name})
    if not out or len(out)!=decisions["included"] or sum(decisions.values())!=len(rows):
        raise ValueError("Eligibility accounting does not reconcile.")
    return out,{
        "source_v1_patients":len(rows),"included_v2_patients":len(out),
        "excluded_v2_patients":len(rows)-len(out),
        "included_admissions":len(out),"included_index_stays":len(out),
        "hospital_deaths_after_t24":outcomes["1"],"alive_at_discharge":outcomes["0"],
        "hospital_death_unknown":outcomes["unknown"],
        "original_stay_ended_by_t24_in_v1":source_index_outtime_ended,
        "retained_despite_original_stay_end_by_t24":included_after_early_index_end,
        "intermediate_or_stepdown_at_original_index":intermediate_or_stepdown_at_index,
        "intermediate_or_stepdown_at_t24":intermediate_or_stepdown_at_landmark,
        "only_intermediate_or_stepdown_through_t24":only_intermediate_stepdown_through_landmark,
        "joined_more_than_one_eligible_interval":joined_more_than_one,
        "decisions":dict(decisions),"careunit_at_t24":dict(landmark_unit_counts),
    }


def source_hashes() -> dict[str,str]:
    return {name:sha((PACKAGE/name).read_bytes())
            for name in ("README.md","extract_continuous_care.py","test_continuous_care.py")}


def verify(source: Path, output: Path) -> dict:
    content=(output/DATA).read_bytes()
    qc=json.loads((output/QC).read_text(encoding="utf-8"))
    if (qc["input_csv_sha256"]!=SOURCE_SHA or qc["csv_sha256"]!=sha(content)
            or qc["code_sha256"]!=source_hashes()):
        raise ValueError("Source, code, or output SHA-256 mismatch.")
    expected,summary=derive(read_source(source))
    if load_rows(content,FIELDS)!=expected or qc["summary"]!=summary:
        raise ValueError("On-disk values or cohort membership diverge from the frozen derivation.")
    return qc


def main() -> None:
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir",type=Path,default=SOURCE)
    parser.add_argument("--out",type=Path,metavar="EXISTING_DIRECTORY")
    parser.add_argument("--verify",action="store_true",help="Read and check the saved export against its source.")
    args=parser.parse_args()
    output=(args.out or PACKAGE).resolve(strict=True)
    if args.verify:
        print(json.dumps({"verified":True,**verify(args.source_dir,output)["summary"]}))
        return
    if args.out is None or not output.is_dir() or output==args.source_dir.resolve(strict=True):
        parser.error("Use a separate, existing --out directory.")
    if any(os.path.lexists(output/name) for name in (DATA,QC)):
        parser.error("Cohort export already exists, no overwrite.")
    data,summary=derive(read_source(args.source_dir))
    buffer=io.StringIO(newline="")
    writer=csv.DictWriter(buffer,fieldnames=FIELDS)
    writer.writeheader()
    writer.writerows(data)
    content=buffer.getvalue().encode("utf-8-sig")
    if load_rows(content,FIELDS)!=data:
        raise ValueError("CSV did not round-trip.")
    qc={
        "version":"2","input_data_release":"MIMIC-IV v3.1",
        "input_csv_sha256":SOURCE_SHA,"csv_sha256":sha(content),"code_sha256":source_hashes(),
        "created_at_utc":datetime.now(timezone.utc).isoformat(),"summary":summary,
        "eligible_physical_icu_units":sorted(PHYSICAL_ICU),
        "eligible_intermediate_stepdown_units":sorted(INTERMEDIATE_STEPDOWN),
    }
    with (output/DATA).open("xb") as f:
        f.write(content)
    with (output/QC).open("x",encoding="utf-8",newline="\n") as f:
        json.dump(qc,f,indent=2)
        f.write("\n")
    print(json.dumps({"verified":True,**verify(args.source_dir,output)["summary"]}))


if __name__=="__main__":
    main()
