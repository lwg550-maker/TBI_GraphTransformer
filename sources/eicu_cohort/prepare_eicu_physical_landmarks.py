"""Prepare fresh shared and expanded eICU events for the approved physical-ICU landmarks."""

import argparse
import csv
import json
import math
import re
from collections import Counter, defaultdict
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory

from psycopg.rows import dict_row

from cohorts import identity, sex_code
from extract import COHORT_FIELDS, DB_HELPER, HERE, PROJECT, make_connector, verified_snapshot
from extract_expansion import as_packet, extra_events, extract_eicu, order
from events import fetch_eicu, input_contract
from m0_122 import columns, group_concepts, summarize
from rebuild_m0 import sha256, verify_hashes, write_json
from summary import cleaned_events


REFERENCE = HERE / "private/reference/Statics/eICU_Physical_ICU_start"
DEST = HERE / "eicu_physical_icu_landmarks_run_01"
HOURS = (12, 24)
EXPECTED = {12: (3828, 442, 42, 130), 24: (3023, 358, 33, 118)}
ROLES = {"icu_proxy", "stepdown_proxy"}
UNIT_START = "unit_start_min_from_hospital_admission"
UNIT_END = "unit_end_min_from_hospital_admission"


def load_reference():
    populations = {hour: {} for hour in HOURS}
    hashes = {}
    for hour, population in populations.items():
        folder = REFERENCE / f"{hour}h"
        path = folder / f"eicu_crd20_tbi_landmark_{hour}h_physical_icu_start.csv"
        documentation = (folder / "README.md").read_text(encoding="utf-8-sig")
        digest = sha256(path)
        if re.findall(r"SHA-256 为 `([a-f0-9]{64})`", documentation) != [digest]:
            raise ValueError(f"The {hour} hour reference checksum differs from its README")
        hashes[str(hour)] = {"file": str(path), "sha256": digest}
        with path.open(encoding="utf-8-sig", newline="") as f:
            for line in csv.DictReader(f):
                patient = line["uniquepid"].strip()
                if not patient or patient in population:
                    raise ValueError("Missing or duplicated reference patient")
                population[patient] = parse_reference(line, hour)
        count = (len(population), sum(p["outcome"] == 1 for p in population.values()),
                 sum(p["outcome"] is None for p in population.values()),
                 len({p["hospital_id"] for p in population.values()}))
        if count != EXPECTED[hour]:
            raise ValueError(f"The {hour} hour reference cohort has unexpected totals")

    early, later = (populations[h] for h in HOURS)
    common = early.keys() & later.keys()
    for patient in common:
        a, b = early[patient], later[patient]
        if any(a[k] != b[k] for k in a.keys()-{"_eligible_hours", "landmark_unit"}):
            raise ValueError("Reference trajectories differ between the same patient's landmarks")
    if len(common) != len(later):
        raise ValueError("Unexpected overlap of the two frozen reference tables")
    return populations, hashes


def parse_reference(row, hour):
    who = row["uniquepid"].strip()
    t0 = int(row["icu_start_min_from_hospital_admission"])
    landmark = int(row["landmark_min_from_hospital_admission"])
    hospital_end = int(row["hospital_discharge_min_from_hospital_admission"])
    episode_end = int(row["first_monitored_episode_end_min_from_hospital_admission"])
    death_time = row["death_proxy_min_from_hospital_admission"]
    label = row["hospital_death"]
    if (int(row["landmark_hours_from_icu_start"]) != hour or landmark != t0 + hour * 60
            or not landmark < min(hospital_end, episode_end) or label not in ("", "0", "1")
            or (label == "1" and (not death_time or int(death_time) <= landmark))):
        raise ValueError("A reference row violates the documented landmark or outcome definition")
    units = json.loads(row["unit_stays_json"])
    gaps = json.loads(row["monitoring_gaps_json"])
    for gap in gaps:
        a, b = gap["start_min_from_hospital_admission"], gap["end_min_from_hospital_admission"]
        if not t0 <= a < b <= episode_end or b-a > 180 or a <= landmark < b:
            raise ValueError("A reference gap conflicts with the landmark coverage")
    segments = {}
    for unit in units:
        start, end = unit[UNIT_START], unit[UNIT_END]
        if unit["observed_unit_role"] not in ROLES:
            continue
        if start is None or end is None or start > end:
            raise ValueError("Missing effective clock in a monitored reference unit")
        sid = int(unit["patientunitstayid"])
        clipped = min(end, episode_end, hospital_end)
        if t0 <= start < clipped:
            if sid in segments:
                raise ValueError("Duplicated reference unit")
            segments[sid] = (start, end, clipped, unit["unittype"], unit["observed_unit_role"])
    origin = int(row["patientunitstayid"])
    if origin not in segments or segments[origin][0] != t0 or segments[origin][4] != "icu_proxy":
        raise ValueError("Reference origin not confirmed by a physical ICU segment")
    actual = {sid for sid, (a, _, b, _, _) in segments.items() if a <= landmark < b}
    if actual != set(json.loads(row["landmark_unit_stay_ids_json"])):
        raise ValueError("Reference landmark units disagree with recorded monitor coverage")
    return dict(patient_id=who, admission_id=int(row["patienthealthsystemstayid"]), index_stay_id=origin,
                hospital_id=str(row["hospitalid"]), era=str(row["hospitaldischargeyear"]),
                partition="external", outcome=int(label) if label else None, t0=t0,
                label_status=row["hospital_outcome_status"], segments=segments,
                gaps=gaps, landmark_unit={hour:"|".join(sorted({segments[sid][3] for sid in actual}))},
                _eligible_hours=[hour])


def attach_source(connection, populations):
    merged = {}
    for population in populations.values():
        for key, patient in population.items():
            if key in merged:
                merged[key]["_eligible_hours"].extend(patient["_eligible_hours"])
                merged[key]["landmark_unit"].update(patient["landmark_unit"])
            else:
                merged[key] = dict(patient, _eligible_hours=patient["_eligible_hours"].copy(),
                                   landmark_unit=patient["landmark_unit"].copy())
    expected_units = {sid:(p, s) for p in merged.values() for sid,s in p["segments"].items()
                      if s[0] <= p["t0"] + max(p["_eligible_hours"]) * 60}
    if sum(s[0] <= p["t0"] + max(p["_eligible_hours"]) * 60
           for p in merged.values() for s in p["segments"].values()) != len(expected_units):
        raise ValueError("The same monitor unit was assigned to more than one patient")
    with connection.cursor(row_factory=dict_row) as cursor:
        cursor.execute("""
            SELECT patientunitstayid AS id, btrim(uniquepid) AS who, patienthealthsystemstayid AS admission,
                   hospitalid AS hospital, hospitaldischargeyear AS era, unittype AS ward,
                   -hospitaladmitoffset AS start_min, unitdischargeoffset-hospitaladmitoffset AS end_min,
                   age, gender
            FROM public.patient WHERE patientunitstayid=ANY(%s::int[])
        """, (list(expected_units),))
        rows = cursor.fetchall()
    if len(rows) != len(expected_units) or {x["id"] for x in rows} != expected_units.keys():
        raise ValueError("The live database did not match all accepted reference units")
    for r in rows:
        p, s = expected_units[r["id"]]
        if (r["who"], r["admission"], str(r["hospital"]), str(r["era"]),
            r["start_min"], r["end_min"], r["ward"]) != (p["patient_id"], p["admission_id"], p["hospital_id"],
                                                       p["era"], s[0], s[1], s[3]):
            raise ValueError("A live monitoring unit disagrees with its verified reference")
        if p["index_stay_id"] == r["id"]:
            age = re.sub(r"\s+", "", r["age"] or "")
            age = 90 if age == ">89" else int(age)
            if age < 18:
                raise ValueError("Reference index unit age is below 18")
            p.update(age=age, sex=sex_code(r["gender"]))
    for p in merged.values():
        if "age" not in p:
            raise ValueError("Missing live index demographics")
    return list(merged.values())


def episodes(patients, half_open_adjustment=0):
    result = []
    for person in patients:
        active = [(sid, (start-person["t0"])*60, (stop-person["t0"])*60-half_open_adjustment)
                  for sid,(start,_,stop,_,_) in person["segments"].items()
                  if start <= person["t0"] + 60 * max(person["_eligible_hours"])]
        result.append(dict(person, episode_stay_ids=[s[0] for s in active],
                           episode_start_s=[s[1] for s in active], episode_end_s=[s[2] for s in active]))
    return result


def stable_window(person, hour):
    return f"eicu:{identity('eicu',person['patient_id'])}:{hour}h"


def extract_events(connection, patients, shared, config):
    common, notes, common_sources, deduplication = fetch_eicu(connection, episodes(patients, 1), shared, config)
    extras, expansion_qc, clock_only = {}, {}, {}
    for hour in HOURS:
        scoped = episodes([dict(p, _eligible_hours=[hour]) for p in patients if hour in p["_eligible_hours"]])
        additions, qc = defaultdict(list), Counter()
        clock_only[hour] = extract_eicu(connection, scoped, config, additions, qc, hour=hour, half_open=True)
        extras[hour], expansion_qc[hour] = additions, qc
    return common, notes, common_sources, deduplication, extras, expansion_qc, clock_only


def write_tables(target, patients, shared, vocabulary, result):
    common, notes, sources, deduplication, additions, exp_qc, clock_only = result
    groups = group_concepts(shared)
    schema = columns(groups, include_recent_gcs=True)
    reference_schema = json.loads((HERE/"physical_icu_landmarks_run_01/feature_schema.json").read_text(encoding="utf-8"))
    if schema != reference_schema:
        raise ValueError("The generated 128-column schema differs from the current M0 contract")
    write_json(target/"feature_schema.json", schema)
    names = [f["name"] for f in schema]
    totals = Counter()
    coverage = defaultdict(lambda: [0, 0, set()])
    missing = Counter()
    destination = target/"private"
    destination.mkdir()
    with ExitStack() as stack:
        def create(name, fields=None):
            stream = stack.enter_context((destination/name).open("w",encoding="utf-8",newline=""))
            if fields is None:
                return stream
            writer = csv.writer(stream,lineterminator="\n")
            writer.writerow(fields)
            return writer
        cohort = create("cohort.csv", COHORT_FIELDS)
        outcome = create("outcomes.csv", ("window_id","hospital_death","hospital_outcome_status"))
        matrix = create("m0.csv", ("window_id", *names))
        packets = create("encoder_windows.jsonl")
        all_events = create("encoder_windows_expanded.jsonl")
        for h in HOURS:
            for p in sorted(patients,key=lambda r:stable_window(r,h)):
                if h not in p["_eligible_hours"]:
                    continue
                person, key = p["patient_id"], stable_window(p,h)
                joined, removed = cleaned_events(common.get((person,h),()),notes.get((person,h),()),h)
                data = as_packet((e.concept,e.occurred_s,e.available_s,e.value) for e in joined)
                extra = extra_events(additions[h].get(person,()),vocabulary-shared,exp_qc[h])
                grown = sorted(data+extra,key=order)
                features = summarize(data,groups,p["age"],p["sex"],h,True)
                cohort.writerow((key,identity("eicu",person),identity("eicu-admission",p["admission_id"]),
                                 identity("eicu-stay",p["index_stay_id"]),h,"external",p["era"],p["hospital_id"],
                                 p["age"],p["sex"],{-1:"female",0:"unknown",1:"male"}[p["sex"]],
                                 p["landmark_unit"][h],len(data)))
                outcome.writerow((key,p["outcome"],p["label_status"]))
                matrix.writerow((key,*(features[name] for name in names)))
                for stream, events in ((packets,data),(all_events,grown)):
                    stream.write(json.dumps(dict(window_id=key,landmark_h=h,events=events),allow_nan=False,
                                            ensure_ascii=False,separators=(",",":"))+"\n")
                totals.update({(h,"n"):1,(h,"deaths"):int(p["outcome"]==1),(h,"unknown"):int(p["outcome"] is None),
                               (h,"shared_records"):len(data),(h,"shared_empty"):int(not data),
                               (h,"expanded_records"):len(grown),(h,"expanded_empty"):int(not grown),
                               (h,"additional_records"):len(extra),(h,"windows_with_additions"):int(bool(extra)),
                               (h,"shared_clock_conflicts_discarded"):removed})
                missing.update({(h,name):int(features[name] is None) for name in names})
                for kind, records in (("shared",data),("additional",extra)):
                    for token,count in Counter(e["concept"] for e in records).items():
                        bucket = coverage[h,kind,token]
                        bucket[0]+=1
                        bucket[1]+=count
                        bucket[2].add(p["hospital_id"])
    write_qc(target/"event_coverage.csv", ("landmark_h","input","token","patients","events","hospitals"),
             ((*k,values[0],values[1],len(values[2])) for k, values in sorted(coverage.items())))
    write_qc(target/"feature_missingness.csv", ("landmark_h","feature","missing","denominator"),
             ((*k,v,totals[k[0],"n"]) for k,v in sorted(missing.items())))
    write_qc(target/"expansion_event_qc.csv", ("landmark_h","source","concept","reason","n"),
             ((h,*k,n) for h,qc in exp_qc.items() for k,n in sorted(qc.items())))
    write_qc(target/"infusion_entry_only.csv", ("landmark_h","concept","patients","events"),
             ((h,*r) for h,records in clock_only.items() for r in records))
    write_qc(target/"shared_source_qc.csv",
             ("landmark_h","concept","table","raw_label","lab_type","system_unit","interface_unit","decision","n"),
             ((*k,v) for k,v in sorted(sources.items())))
    return {str(h): {label: n for (hour,label),n in totals.items() if hour==h} for h in HOURS}, deduplication


def write_qc(path, names, records):
    with path.open("w",encoding="utf-8",newline="") as f:
        writer=csv.writer(f,lineterminator="\n")
        writer.writerow(names)
        writer.writerows(records)


def verify_tables(folder, shared, vocabulary, patients=None):
    ids=set()
    checked=Counter()
    lookup = {stable_window(p,h):p for p in patients for h in p["_eligible_hours"]}
    private=folder/"private"
    schema=json.loads((folder/"feature_schema.json").read_text(encoding="utf-8"))
    groups=group_concepts(shared)
    with ExitStack() as stack:
        def open_file(name):
            return stack.enter_context((private/name).open(encoding="utf-8",newline=""))
        cohort,outcome,matrix=(csv.DictReader(open_file(n)) for n in ("cohort.csv","outcomes.csv","m0.csv"))
        shared_packets, expanded=(map(json.loads,open_file(n)) for n in ("encoder_windows.jsonl","encoder_windows_expanded.jsonl"))
        if matrix.fieldnames != ["window_id",*(f["name"] for f in schema)]:
            raise ValueError("Saved M0 columns are not in the accepted order")
        for a,b,m,c,e in zip(cohort,outcome,matrix,shared_packets,expanded,strict=True):
            key=a["window_id"]
            h=int(a["landmark_h"])
            if not key==b["window_id"]==m["window_id"]==c["window_id"]==e["window_id"] or key in ids:
                raise ValueError("Duplicated or unaligned output window")
            ids.add(key)
            full=[]
            for packet, permitted in ((c,shared),(e,vocabulary)):
                distinct={}
                records=packet["events"]
                if records!=sorted(records,key=order) or packet["landmark_h"]!=h:
                    raise ValueError("Noncanonical packet order or horizon")
                for rec in records:
                    concept,t,avail,v=(rec[k] for k in ("concept","occurred_s","recorded_s","value"))
                    if (concept not in permitted or not 0<=t<=avail<=h*3600
                            or v is not None and not math.isfinite(v)
                            or packet is c and v is None):
                        raise ValueError("Input token, value, or dual clock outside contract")
                    distinct[concept,t,avail,v]=rec
                if len(distinct)!=len(records):
                    raise ValueError("Duplicate serialized event")
                full.append(distinct.keys())
            if not full[0] <= full[1] or any(x[0] in shared for x in full[1]-full[0]):
                raise ValueError("Expansion changed a shared event")
            p=lookup[key]
            if (b["hospital_death"] != ("" if p["outcome"] is None else str(p["outcome"]))
                    or b["hospital_outcome_status"] != p["label_status"]):
                raise ValueError("Serialized outcome differs from accepted cohort")
            intervals=[((s[0]-p["t0"])*60,(s[2]-p["t0"])*60) for s in p["segments"].values()]
            if any(not any(lo<=event[1]<hi for lo,hi in intervals) for event in full[1]):
                raise ValueError("A serialized event is outside observed monitoring")
            values=summarize(c["events"],groups,int(a["age"]),int(a["sex"]),h,True)
            if any(m[name]!=("" if value is None else str(value)) for name,value in values.items()):
                raise ValueError("The serialized M0 matrix cannot be derived from the shared input")
            checked.update({(h,"n"):1,(h,"deaths"):int(b["hospital_death"]=="1"),
                            (h,"unknown"):int(b["hospital_death"]==""),
                            (h,"shared_records"):len(full[0]),(h,"expanded_records"):len(full[1]),
                            (h,"additional_records"):len(full[1]-full[0]),
                            (h,"windows_with_additions"):int(full[0]!=full[1])})
    if ids != lookup.keys():
        raise ValueError("Published windows do not match the reference windows")
    for h in HOURS:
        if tuple(checked[h,k] for k in ("n","deaths","unknown"))!=EXPECTED[h][:3]:
            raise ValueError("Serialized cohort counts differ from the verified references")
    return {str(h):{k:n for (hour,k),n in checked.items() if hour==h} for h in HOURS}


def main():
    global DEST
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify",action="store_true")
    parser.add_argument("--reference-only",action="store_true")
    parser.add_argument("--output", type=Path, help="Optional new output directory directly under this package")
    args=parser.parse_args()
    if args.output is not None:
        DEST = (HERE / args.output).resolve()
        if DEST.parent != HERE:
            parser.error("Output must be directly under this cohort package")
    populations, reference_hashes=load_reference()
    if args.reference_only:
        print({h:len(rows) for h,rows in populations.items()},flush=True)
        return
    shared,config,_,encoders,crosswalk=input_contract(PROJECT)
    vocabulary=set(config["vocabulary"])
    if args.verify:
        receipt=json.loads((DEST/"manifest.json").read_text(encoding="utf-8"))
        verify_hashes(DEST,receipt["output_sha256"])
        if ({h: r["sha256"] for h, r in reference_hashes.items()}
                != {h: r["sha256"] for h, r in receipt["reference"].items()} or encoders != receipt["encoders"]):
            raise ValueError("Reference or frozen packages changed")
        reference_rows=[p for population in populations.values() for p in population.values()]
        checked=verify_tables(DEST,shared,vocabulary,reference_rows)
        if checked != receipt["independent_counts"]:
            raise ValueError("Read-back counts changed")
        print(json.dumps(checked,ensure_ascii=False),flush=True)
        return
    if DEST.exists():
        parser.error("Published data already exist; use --verify")
    with make_connector(DB_HELPER)("eicu") as connection:
        verified_snapshot(connection)
        patients=attach_source(connection,populations)
        print("Live index demographics and monitoring unit clocks verified",flush=True)
        result=extract_events(connection,patients,shared,config)
    with TemporaryDirectory(prefix=".eicu-physical-",dir=HERE) as tmp:
        target=Path(tmp)/"payload"
        target.mkdir()
        totals, qc=write_tables(target,patients,shared,vocabulary,result)
        checked=verify_tables(target,shared,vocabulary,patients)
        if any(totals[h][key]!=n for h,row in checked.items() for key,n in row.items()):
            raise ValueError("Independent output counts differ from staging counts")
        if reference_hashes != load_reference()[1]:
            raise ValueError("A reference file changed during extraction")
        inputs={"cohort":"cohort.csv","outcomes":"outcomes.csv","m0":"m0.csv",
                "shared_events":"encoder_windows.jsonl","expanded_events":"encoder_windows_expanded.jsonl"}
        receipt=dict(reference=reference_hashes,encoders=encoders,event_mapping_sha256=crosswalk,
                     extraction_scope="read-only and repeatable-read eICU snapshot; documented ICU and step-down intervals",
                     cutoff="occurrence and availability by landmark; stay intervals half-open",
                     analysis_inputs={"eicu":{k:f"{DEST.name}/private/{v}" for k,v in inputs.items()}},
                     path_base=".",shared_concepts=len(shared),
                     m0_feature_columns=128,m0_missing_indicators=43,cohort=totals,
                     independent_counts=checked,source_deduplication=qc,
                     output_sha256={p.relative_to(target).as_posix():sha256(p)
                                    for p in sorted(target.rglob("*")) if p.is_file()})
        write_json(target/"manifest.json",receipt)
        target.rename(DEST)
    print(json.dumps(totals,ensure_ascii=False),flush=True)


if __name__=="__main__":
    main()
