"""Derive 06/12/48 h risk sets using the frozen 24 h v2 monitoring and outcome policy."""
from __future__ import annotations

import argparse
from collections import Counter
import csv
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from hashlib import sha256
import io
import ipaddress
import json
import os
from pathlib import Path

PACKAGE = Path(__file__).resolve().parent
OUTPUT_HOURS = (6,12,48)
CHECK_HOURS = (6,12,24,48)
MASTER_DIR = "TBI_Master_MIMIC-IV_v1_20261205"
MASTER_DATA = "mimiciv31_tbi_master.csv"
MASTER_SHA = "76d996a00b2f94f9890e8f3f2b0f13e48e418c104b9a50663580b4695b6f0142"
REFERENCE_DIR = "TBI_L24_ContinuousCare_MIMIC-IV_v2_20261205"
REFERENCE_DATA = "mimiciv31_tbi_landmark_24h_continuous_care.csv"
REFERENCE_SHA = "7bb88121b6952d3685954187608158712fe61e4b38a9e662edfeda7f965df678"
QC = "extraction_qc.json"
CONFIG = None
IDS = ("subject_id","hadm_id","stay_id")
MASTER_FIELDS = IDS+(
    "admittime","dischtime","icu_intime","icu_outtime","hospital_death","hospital_expire_flag",
    "discharge_died_flag","deathtime","death_time_quality","death_status_conflict","death_label_source",
    "transfers_json",
)
FIELDS = MASTER_FIELDS+(
    "landmark_time","landmark_alive_source","bedside_confirmation_time",
    "continuous_care_outtime","continuous_care_segments","careunit_at_landmark",
)
PHYSICAL = frozenset({
    "Cardiac Vascular Intensive Care Unit (CVICU)","Coronary Care Unit (CCU)",
    "Intensive Care Unit (ICU)","Medical Intensive Care Unit (MICU)",
    "Medical/Surgical Intensive Care Unit (MICU/SICU)",
    "Neuro Surgical Intensive Care Unit (Neuro SICU)","Surgical Intensive Care Unit (SICU)",
    "Trauma SICU (TSICU)",
})
INTERMEDIATE = frozenset({
    "Cardiology Surgery Intermediate","Hematology/Oncology Intermediate",
    "Medicine/Cardiology Intermediate","Neuro Intermediate","Neuro Stepdown",
    "Surgery/Vascular/Intermediate","Surgical Intermediate",
})
ITEMS = {
    223900:("GCS - Verbal Response","chartevents"),
    223901:("GCS - Motor Response","chartevents"),
    228096:("Richmond-RAS Scale","chartevents"),
    225819:("Brain Death","procedureevents"),
}
ALIVE = {"alive_by_discharge","alive_by_deathtime","alive_by_bedside"}


def parse(value: str | None) -> datetime | None:
    return datetime.fromisoformat(value) if value else None


def cutoff(row: dict[str,str], hours: int) -> datetime:
    return datetime.fromisoformat(row["icu_intime"])+timedelta(hours=hours)


@dataclass(frozen=True)
class Segment:
    unit: str
    start: datetime | None
    end: datetime | None

    def covers(self,t: datetime) -> bool:
        return self.start is not None and self.end is not None and self.start<=t<self.end


@dataclass(frozen=True)
class Episode:
    outtime: datetime | None
    segments: tuple[Segment,...]=()


def monitoring_episode(row: dict[str,str], allowed: frozenset[str]) -> Episode:
    t0=cutoff(row,0)
    aliases={u.casefold():u for u in allowed}
    segments=set()
    for node in json.loads(row["transfers_json"]):
        if (node["eventtype"] or "").strip().casefold()=="discharge":
            continue
        name=(node["careunit"] or "").strip()
        segments.add(Segment(aliases.get(name.casefold(),name),parse(node["intime"]),parse(node["outtime"])))
    good=sorted(
        (s for s in segments if s.unit in allowed and s.start is not None and s.end is not None
         and s.start<s.end and s.end>t0),
        key=lambda s:(s.start,s.end,s.unit),
    )
    bad=[s for s in segments if s.unit not in allowed and s.start is not None
         and (s.end is None or s.end>s.start)]
    if not any(s.covers(t0) for s in good) or any(
        s.start<=t0 and (s.end is None or t0<s.end) for s in bad
    ):
        return Episode(None)
    finish=t0
    joined=[]
    for seg in good:
        if seg.start>finish:
            break
        joined.append(seg)
        finish=max(finish,seg.end)
    limits=[s.start for s in bad if t0<s.start<=finish]
    if discharge:=parse(row["dischtime"]):
        limits.append(discharge)
    finish=min([finish]+limits)
    return Episode(finish,tuple(s for s in joined if s.start<finish))


def assess(row: dict[str,str], hours: int, episode: Episode, bedside_time: datetime | None=None) -> str:
    t=cutoff(row,hours)
    dch=parse(row["dischtime"])
    if dch is None or dch<=t:
        return "not_in_hospital_at_landmark"
    if episode.outtime is None:
        return "monitoring_at_anchor_unconfirmed"
    if episode.outtime<=t:
        return "monitoring_ended_by_landmark"
    death=row["hospital_death"]
    if death=="1" and row["death_time_quality"]=="within_admission":
        timed_death=parse(row["deathtime"])
        if timed_death is None or not datetime.fromisoformat(row["admittime"])<=timed_death<=dch:
            raise ValueError("Source death clock conflicts with its recorded quality.")
        return "alive_by_deathtime" if timed_death>t else "dead_by_landmark"
    if death=="0" and row["death_status_conflict"]=="0":
        return "alive_by_discharge"
    if bedside_time is not None and t<=bedside_time<dch:
        return "alive_by_bedside"
    return "alive_unknown"


def digest(blob: bytes) -> str:
    return sha256(blob).hexdigest()


def load_rows(blob: bytes, fields: tuple[str,...]) -> list[dict[str,str]]:
    csv.field_size_limit(4*1024*1024)
    reader=csv.DictReader(io.StringIO(blob.decode("utf-8-sig"),newline=""))
    if tuple(reader.fieldnames or [])!=fields:
        raise ValueError("Unexpected CSV columns.")
    rows=list(reader)
    if not rows or any(set(r)!=set(fields) or any(v is None for v in r.values()) for r in rows):
        raise ValueError("Missing or incomplete data rows.")
    for f in IDS:
        ids={r[f] for r in rows}
        if len(ids)!=len(rows) or not all(i.isdecimal() for i in ids):
            raise ValueError(f"Duplicate or invalid {f}.")
    return rows


def read_inputs(root: Path):
    def bound(subdir,name,want):
        d=root/subdir
        meta=json.loads((d/QC).read_text(encoding="utf-8-sig"))
        blob=(d/name).read_bytes()
        if meta["csv_sha256"]!=want or digest(blob)!=want:
            raise ValueError("Source CSV does not match the frozen file fingerprint.")
        return blob,meta

    master,m=bound(MASTER_DIR,MASTER_DATA,MASTER_SHA)
    ref,v=bound(REFERENCE_DIR,REFERENCE_DATA,REFERENCE_SHA)
    if (set(v["eligible_physical_icu_units"])!=PHYSICAL or
            set(v["eligible_intermediate_stepdown_units"])!=INTERMEDIATE):
        raise ValueError("Monitoring policy differs from the archived v2 policy.")
    mothers=load_rows(master,MASTER_FIELDS)
    reference=load_rows(ref,FIELDS[:-1]+("careunit_at_t24",))
    if len(mothers)!=m["summary"]["patients"] or len(reference)!=v["summary"]["included_v2_patients"]:
        raise ValueError("Source row count does not match extraction summary.")
    for row in reference:
        row["careunit_at_landmark"]=row.pop("careunit_at_t24")
    return [(r,monitoring_episode(r,PHYSICAL|INTERMEDIATE)) for r in mothers],reference


def key(row: dict[str,str]) -> tuple[int,int,int]:
    return (int(row["subject_id"]),int(row["hadm_id"]),int(row["stay_id"]))


def bedside_times(rows: list[dict[str,str]], hours: int) -> dict:
    return {(hours,*key(r)):parse(r["bedside_confirmation_time"])
            for r in rows if r["bedside_confirmation_time"]}


def pending(rows: list) -> list[dict]:
    return [{
        **dict(zip(IDS,key(r))),"landmark_hours":h,"cutoff":cutoff(r,h).isoformat(),
        "dischtime":r["dischtime"],"deathtime":r["deathtime"] or None,
        "hospital_expire_flag":int(r["hospital_expire_flag"]) if r["hospital_expire_flag"] else None,
    } for h in OUTPUT_HOURS for r,ep in rows if assess(r,h,ep)=="alive_unknown"]


def fetch_bedside(cases: list[dict], config: Path) -> dict:
    if not cases:
        return {}
    from psycopg import connect
    from psycopg.types.json import Jsonb


    sql=(PACKAGE/"verify_bedside_multilandmark.sql").read_text(encoding="utf-8-sig")
    _,marker,query=sql.partition("-- QUERY_START\n")
    if not marker:
        raise ValueError("Missing SQL query marker.")
    with connect(os.environ["TBI_MIMIC_DSN"], connect_timeout=8,
                 options="-c default_transaction_read_only=on -c statement_timeout=60000") as conn:
        conn.execute("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ READ ONLY")
        if conn.execute("SELECT current_database(),current_setting('transaction_read_only')").fetchone()!=("mimiciv31","on"):
            raise ValueError("Unexpected database session.")
        verified=conn.execute("SELECT itemid,label,linksto FROM mimiciv_icu.d_items WHERE itemid=ANY(%s)",
                              (list(ITEMS),)).fetchall()
        if {i:(l,s) for i,l,s in verified}!=ITEMS:
            raise ValueError("Bedside item dictionary differs from the frozen mapping.")
        evidence=conn.execute(query,(Jsonb(cases),)).fetchall()
    want={(c["landmark_hours"],c["subject_id"],c["hadm_id"],c["stay_id"]) for c in cases}
    if ({tuple(r[:4]) for r in evidence}!=want or len(evidence)!=len(want) or
            not all(r[4] for r in evidence)):
        raise ValueError("Index admission/ICU bindings do not match the frozen source.")
    return {tuple(r[:4]):r[5] for r in evidence if r[5] is not None}


def derive(scoped: list, proof: dict) -> tuple[dict,dict]:
    sets={}
    summary={}
    for h in CHECK_HOURS:
        out=[]
        reasons=Counter()
        deaths=Counter()
        only_mid=raw_end_earlier=admission_clock_anomalies=0
        for r,ep in scoped:
            observation=proof.get((h,*key(r)))
            reason=assess(r,h,ep,observation)
            reasons[reason]+=1
            if observation is not None and reason!="alive_by_bedside":
                raise ValueError("Unused or out-of-window bedside evidence.")
            if reason not in ALIVE:
                continue
            t=cutoff(r,h)
            units=sorted({s.unit for s in ep.segments if s.covers(t)})
            if not units or ep.outtime<=t:
                raise ValueError("Included row does not have continuous eligible care through its landmark.")
            deaths[r["hospital_death"] or "unknown"]+=1
            only_mid+=int(not any(s.unit in PHYSICAL and s.start<=t for s in ep.segments))
            end=parse(r["icu_outtime"])
            raw_end_earlier+=int(end is not None and end<=t)
            if datetime.fromisoformat(r["admittime"])>t:
                # The ADT admit marker and the already-proven continuous segment
                # can corroborate physical presence despite the header timestamp.
                if not any(
                    (z["eventtype"] or "").casefold()=="admit"
                    and (entry:=parse(z["intime"])) is not None and entry<=cutoff(r,0)
                    for z in json.loads(r["transfers_json"])
                ):
                    raise ValueError("Late administrative admission has no corroborating same-admission ADT marker.")
                admission_clock_anomalies+=1
            out.append({**r,"landmark_time":t.isoformat(),"landmark_alive_source":reason,
                        "bedside_confirmation_time":"" if observation is None else observation.isoformat(),
                        "continuous_care_outtime":ep.outtime.isoformat(),
                        "continuous_care_segments":str(len(ep.segments)),"careunit_at_landmark":" | ".join(units)})
        if not out or sum(reasons.values())!=len(scoped) or sum(deaths.values())!=len(out):
            raise ValueError("Landmark counts do not reconcile.")
        sets[h]=out
        summary[str(h)]={"patients":len(out),"hospital_deaths_after_landmark":deaths["1"],
                         "alive_at_discharge":deaths["0"],"hospital_death_unknown":deaths["unknown"],
                         "only_intermediate_or_stepdown_through_landmark":only_mid,
                         "retained_despite_original_icu_outtime_by_landmark":raw_end_earlier,
                         "administrative_admittime_after_landmark_with_transfer_admit":admission_clock_anomalies,
                         "decisions":dict(reasons)}
    return sets,summary


def check_consistency(sets: dict, reference: list[dict[str,str]]) -> None:
    if sets[24]!=reference:
        old={key(r) for r in reference}
        fresh={key(r) for r in sets[24]}
        raise ValueError(f"24 h regression disagrees: {len(old-fresh)} missing, {len(fresh-old)} added, or column values differ.")
    for earlier,later in zip(CHECK_HOURS,CHECK_HOURS[1:]):
        if not {key(r) for r in sets[later]}<={key(r) for r in sets[earlier]}:
            raise ValueError("Landmark risk sets are not nested by original patient/admission/stay key.")


def filename(h: int) -> str:
    return f"mimiciv31_tbi_landmark_{h:02}h_continuous_care.csv"


def as_csv(rows: list[dict[str,str]]) -> bytes:
    out=io.StringIO(newline="")
    writer=csv.DictWriter(out,fieldnames=FIELDS)
    writer.writeheader()
    writer.writerows(rows)
    blob=out.getvalue().encode("utf-8-sig")
    if load_rows(blob,FIELDS)!=rows:
        raise ValueError("CSV round trip failed.")
    return blob


def code_fingerprints() -> dict:
    return {name:digest((PACKAGE/name).read_bytes()) for name in (
        "README.md","extract_landmarks.py","test_landmarks.py","verify_bedside_multilandmark.sql",
    )}


def verify(out: Path, root: Path) -> dict:
    meta=json.loads((out/QC).read_text(encoding="utf-8"))
    if (meta["code_sha256"]!=code_fingerprints() or meta["master_csv_sha256"]!=MASTER_SHA
            or meta["reference_24h_csv_sha256"]!=REFERENCE_SHA):
        raise ValueError("Recorded source or code fingerprint differs.")
    scoped,reference=read_inputs(root)
    proof=bedside_times(reference,24)
    actual={}
    for h in OUTPUT_HOURS:
        blob=(out/filename(h)).read_bytes()
        if digest(blob)!=meta["csv_sha256"][filename(h)]:
            raise ValueError("Output SHA-256 mismatch.")
        actual[h]=load_rows(blob,FIELDS)
        proof.update(bedside_times(actual[h],h))
    expected,summary=derive(scoped,proof)
    check_consistency(expected,reference)
    if (any(actual[h]!=expected[h] for h in OUTPUT_HOURS) or summary!=meta["summary"] or
            meta["bedside_review_cases"]!=dict(Counter(str(c["landmark_hours"]) for c in pending(scoped)))):
        raise ValueError("Exported rows or counts do not match the frozen derivation.")
    return meta


def main() -> None:
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root",type=Path,default=PACKAGE.parent)
    parser.add_argument("--config",type=Path,default=CONFIG)
    parser.add_argument("--out",type=Path)
    parser.add_argument("--verify",action="store_true",help="Verify data and nesting without a database connection.")
    args=parser.parse_args()
    out=(args.out or PACKAGE).resolve(strict=True)
    root=args.source_root.resolve(strict=True)
    if args.verify:
        print(json.dumps({"verified":True,**verify(out,root)["summary"]}))
        return
    if (args.out is None or not out.is_dir() or out in {root,root/MASTER_DIR,root/REFERENCE_DIR,
                                                     root/"TBI_L24_InHospital_MIMIC-IV_v1_20261205"}):
        parser.error("Use an existing, separate output directory.")
    if any(os.path.lexists(out/n) for n in (QC,*(filename(h) for h in OUTPUT_HOURS))):
        parser.error("No overwrite: one or more output files already exist.")
    scoped,reference=read_inputs(root)
    cases=pending(scoped)
    proof=bedside_times(reference,24)
    proof.update(fetch_bedside(cases,args.config))
    cohorts,summary=derive(scoped,proof)
    check_consistency(cohorts,reference)
    blobs={filename(h):as_csv(cohorts[h]) for h in OUTPUT_HOURS}
    meta={
        "version":"2","source":"MIMIC-IV v3.1","master_csv_sha256":MASTER_SHA,
        "reference_24h_csv_sha256":REFERENCE_SHA,"code_sha256":code_fingerprints(),
        "csv_sha256":{name:digest(blob) for name,blob in blobs.items()},
        "created_at_utc":datetime.now(timezone.utc).isoformat(),
        "verified_24h_matches_existing_rows_and_fields":True,
        "verified_nested_by_patient_admission_stay":True,
        "bedside_review_cases":dict(Counter(str(c["landmark_hours"]) for c in cases)),
        "summary":summary,
    }
    for name,blob in blobs.items():
        with (out/name).open("xb") as f:
            f.write(blob)
    with (out/QC).open("x",encoding="utf-8",newline="\n") as f:
        json.dump(meta,f,indent=2)
        f.write("\n")
    print(json.dumps({"verified":True,**verify(out,root)["summary"]}))


if __name__=="__main__":
    main()
