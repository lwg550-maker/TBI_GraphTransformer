"""Materialize eICU expansions under the MIMIC token, action and dual-clock contract."""

import argparse
import csv
import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory

from psycopg.rows import dict_row

from extract_expansion import AIRWAY, BLOOD, VENT, VENT_PREFIX, Mapping, SOURCE_ROOT, eicu_scope, order
from prepare_eicu_physical_landmarks import (
    DB_HELPER, DEST as SHARED_RUN, HERE, HOURS, PROJECT, attach_source, episodes, input_contract,
    load_reference, make_connector, sha256, stable_window, verified_snapshot, verify_hashes, write_json, write_qc,
)


DEST = HERE / "eicu_mimic_aligned_expansion_run_01"
MIMIC = HERE / "physical_icu_landmarks_run_01"
CATALOG = HERE / "expansion_24h_run_02/expanded_event_crosswalk.csv"
SCOPE = """
WITH scope AS (
    SELECT * FROM unnest(%(stays)s::int[], %(through)s::int[]) AS p(stay, through)
)
"""
QUERIES = {
    "respiratoryCharting": """
        SELECT p.stay, x.respchartid AS id, x.respchartoffset AS obs, x.respchartentryoffset AS entry,
               x.respcharttypecat || '|' || x.respchartvaluelabel AS label, x.respchartvalue AS raw
        FROM scope p JOIN public.respiratorycharting x ON x.patientunitstayid=p.stay
        WHERE x.respchartoffset BETWEEN 0 AND p.through
          AND (x.respchartvaluelabel ~* '^(mechanical ventilator mode|ventilator support mode|ventilator mode|ventilation mode|mode of ventilation)$'
               OR (x.respcharttypecat='respFlowCareData' AND lower(x.respchartvaluelabel)='mode'))
    """,
    "respiratoryCare": """
        SELECT p.stay, x.respcareid AS id, x.respcarestatusoffset AS entry, x.airwaytype AS airway,
               x.ventstartoffset AS first, x.ventendoffset AS last,
               x.priorventstartoffset AS prior_first, x.priorventendoffset AS prior_last
        FROM scope p JOIN public.respiratorycare x ON x.patientunitstayid=p.stay
        WHERE x.respcarestatusoffset BETWEEN 0 AND p.through
           OR x.ventstartoffset BETWEEN 0 AND p.through OR x.ventendoffset BETWEEN 1 AND p.through
           OR x.priorventstartoffset BETWEEN 0 AND p.through OR x.priorventendoffset BETWEEN 1 AND p.through
    """,
    "intakeOutput": """
        SELECT p.stay, x.intakeoutputid AS id, x.intakeoutputoffset AS obs, x.intakeoutputentryoffset AS entry,
               x.cellpath AS path, x.celllabel AS label, x.cellvaluenumeric AS value
        FROM scope p JOIN public.intakeoutput x ON x.patientunitstayid=p.stay
        WHERE x.intakeoutputoffset BETWEEN 0 AND p.through
          AND (x.cellpath=ANY(%(blood)s::text[]) OR (
              x.cellpath LIKE 'flowsheet|Flowsheet Cell Labels|I&O|Intake (ml)|%%'
              AND x.celllabel ~* %(intake_candidates)s
          ))
    """,
    "note": """
        SELECT p.stay, x.noteid AS id, x.noteoffset AS obs, x.noteenteredoffset AS entry,
               x.notetype AS label, x.notepath AS path, x.notevalue AS evidence
        FROM scope p JOIN public.note x ON x.patientunitstayid=p.stay
        WHERE x.noteoffset BETWEEN 0 AND p.through AND lower(x.notetype) IN ('intubation','extubation')
          AND x.notepath LIKE 'notes/Procedure Notes/%%'
    """,
}
AGENTS = {
    "antiepileptic_any": r"levetiracetam|keppra|fosphenytoin|phenytoin|dilantin|cerebyx",
    "benzodiazepine": r"midazolam|versed|lorazepam|ativan",
    "dexmedetomidine": r"dexmedetomidine|precedex",
    "nmb_any": r"cisatracurium|nimbex|rocuronium|zemuron|vecuronium|norcuron",
    "opioid_any": r"fentanyl|sublimaze|morphine|hydromorphone|dilaudid",
    "propofol": r"propofol|diprivan",
    "vasopressor_any": r"norepinephrine|levophed|phenylephrine|neosynephrine|epinephrine|adrenalin|dopamine|vasopressin",
}
SALINE = re.compile(r"^(?:volume \(ml\)[ -]*)?(?:sodium chloride\s+3\s*%\s*(?:solution)?|"
                    r"hypertonic saline\s+3\s*%|3\s*%\s*(?:nacl|sodium chloride))$", re.I)
PREMIX = re.compile(r"^volume \(ml\)-levetiracetam \(keppra\) ivpb ([\d,]+) mg/([\d,]+) ml premix$", re.I)
OSMO = "therapy:osmotherapy_any:dose:mL"
MIMIC_FIELDS = ("concept", "status", "source", "occurrence", "available", "rule")


def csv_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def standard(shared, vocabulary):
    mimic = {r["concept"]: r for r in csv_rows(CATALOG) if r["database"] == "mimic"}
    if set(mimic) != vocabulary - shared:
        raise ValueError("The MIMIC catalog does not match the frozen additional vocabulary")
    permitted = {token for token, row in mimic.items() if row["status"] != "excluded_from_model_input"}
    return mimic, permitted


def intake_rule(label, path, blood, value):
    if path in blood:
        return BLOOD, blood[path], value, "component_volume"
    clean = label.strip()
    if SALINE.fullmatch(clean):
        return OSMO, "hypertonic_saline_3_percent", value, "labelled_3_percent_volume"
    match = PREMIX.fullmatch(clean)
    if match:
        amount, volume = (int(x.replace(",", "")) for x in match.groups())
        if not 0 < value <= volume or amount <= 0:
            return None, "", None, "premix_amount_outside_labelled_bag"
        return "therapy:antiepileptic_any:dose:mg", "levetiracetam", value * amount / volume, "explicit_premix_concentration"
    agents = [group for group, names in AGENTS.items() if re.search(rf"\b(?:{names})\b", clean, re.I)]
    if len(agents) != 1 or not re.match(r"^volume \(ml\)\s*[- ]", clean, re.I):
        return None, "", None, "no_verified_discrete_amount_or_ineligible_fluid"
    group = agents[0]
    discrete = re.search(r"\biv\s+bolus\b", clean, re.I) or (
        group == "antiepileptic_any" and re.search(r"\bivpb\b", clean, re.I)
    )
    if not discrete or re.search(r"\b(total|pca|cumulative)\b", clean, re.I):
        return None, "", None, "continuous_or_ambiguous_volume"
    return f"therapy:{group}:dose_unquantified", group, None, "documented_discrete_volume_mass_unverified"


def performed_note(row):
    label, path = row["label"].casefold(), row["path"].casefold()
    if not (row["evidence"] or "").strip():
        return None
    prefix = f"notes/procedure notes/{label}/"
    if label == "intubation" and path.startswith(tuple(prefix + "technical description/" + item for item in (
        "endotracheal tube inserted/", "tube passed/", "tube position evaluated by ",
    ))):
        return "procedure:intubation"
    if label == "extubation" and path.startswith(tuple(prefix + "evaluation/" + item for item in (
        "air movement/", "oxygenation/", "outcome/", "hemodynamics/",
    ))):
        return "procedure:extubation"
    return None


def extract_hour(connection, patients, mapping, permitted, hour):
    window = episodes([dict(p, _eligible_hours=[hour]) for p in patients if hour in p["_eligible_hours"]])
    scope = eicu_scope(window, hour * 3600, True)
    blood = {path: product.split("::")[0] for path, product in mapping.old["io_paths"].items()
             if "|Intake (ml)|Blood Products (ml)|" in path and product in {
                 "fresh_frozen_plasma::bolus", "packed_red_blood_cells::bolus", "platelets::bolus"}}
    cutoff = hour * 3600
    args = dict(stays=list(scope), through=[v[2] for v in scope.values()], blood=sorted(blood),
                intake_candidates="(" + "|".join((*AGENTS.values(), r"mannitol|hypertonic|3\s*%|cryoprecipitate")) + ")")
    events, amounts, qc = defaultdict(list), defaultdict(list), Counter()

    def clocks(stay, obs, entry):
        _, origin, through = scope[stay]
        if obs is not None and entry is not None and 0 <= obs <= through and obs <= entry:
            t, a = origin + obs * 60, origin + entry * 60
            if 0 <= t <= a <= cutoff:
                return t, a
        return None

    def emit(table, token, label, row, time, value=None, corroboration=""):
        qc[table, label, token, "accepted_candidate"] += 1
        person = scope[row["stay"]][0]
        t, a = time
        event = dict(concept=token, occurred_s=t, recorded_s=a, value=value)
        events[person].append((event, table, label, row["id"], corroboration))

    for table, query in QUERIES.items():
        with connection.cursor(name=f"eicu_{table}_{hour}", row_factory=dict_row) as cursor:
            cursor.itersize = 4000
            cursor.execute(SCOPE + query, args)
            if table == "respiratoryCare":
                process_ventilation(list(cursor), clocks, emit, qc)
                continue
            for row in cursor:
                label = row["label"]
                time = clocks(row["stay"], row["obs"], row["entry"])
                if time is None:
                    qc[table, label, "", "outside_dual_clock_window"] += 1
                    continue
                if table == "note":
                    token = performed_note(row)
                    if token is not None:
                        emit(table, token, row["path"], row, time)
                    else:
                        qc[table, label, "", "no_performed_procedure_evidence"] += 1
                elif table == "respiratoryCharting":
                    for event in mapping.from_row("respiratory", dict(row, name="respFlowCareData|Mechanical Ventilator Mode",
                            raw_value=row["raw"], available=row["entry"]), 0, {}, {}):
                        if event.concept in permitted and not event.rejection:
                            emit(table, event.concept, f"{label}|{row['raw']}", row, time)
                        else:
                            qc[table, label, event.concept, event.rejection or "outside_mimic_scope"] += 1
                else:
                    value = float(row["value"]) if row["value"] is not None else math.nan
                    if not math.isfinite(value) or value <= 0:
                        qc[table, label, "", "nonpositive_or_missing_row_amount"] += 1
                        continue
                    token, product, value, rule = intake_rule(label, row["path"], blood, value)
                    if token not in permitted:
                        qc[table, label, token or "", rule] += 1
                        continue
                    person = scope[row["stay"]][0]
                    amounts[person, token, product, time[0]].append((time, value, row, rule))
    for (_, token, _, _), candidates in amounts.items():
        if len({value for _, value, _, _ in candidates}) > 1:
            for _, _, row, _ in candidates:
                qc["intakeOutput", row["label"], token, "conflicting_same_product_same_time"] += 1
            continue
        time, value, row, rule = min(candidates, key=lambda x: (x[0], x[2]["id"]))
        emit("intakeOutput", token, row["path"], row, time, value, rule)
        qc["intakeOutput", row["label"], token, "duplicate_observations"] += len(candidates) - 1
    return events, qc


def process_ventilation(rows, clocks, emit, qc):
    table = "respiratoryCare"
    invasive = {}
    for row in rows:
        if row["airway"] not in AIRWAY:
            continue
        start = row["first"]
        available = row["entry"]
        if start is None or available is None or start > available:
            continue
        key = row["stay"], start
        candidate = available, row["id"]
        invasive[key] = min(invasive.get(key, candidate), candidate)
        time = clocks(row["stay"], start, available)
        if time is not None:
            emit(table, VENT+"start", "ventStartOffset|" + row["airway"], row, time)
        stop = row["last"]
        if stop is not None and stop > max(start, 0):
            time = clocks(row["stay"], stop, available)
            if time is not None:
                emit(table, VENT+"stop", "ventEndOffset|" + row["airway"], row, time)
    for row in rows:
        start, stop, available = row["prior_first"], row["prior_last"], row["entry"]
        if start is None or stop is None or available is None or not max(start, 0) < stop <= available:
            continue
        corroboration = invasive.get((row["stay"], start))
        if corroboration is None:
            qc[table, "priorVentEndOffset", VENT+"stop", "prior_interval_airway_unverified"] += 1
            continue
        time = clocks(row["stay"], stop, max(available, corroboration[0]))
        if time is not None:
            emit(table, VENT+"stop", "priorVentEndOffset|matched invasive ventStartOffset", row, time,
                 corroboration=str(corroboration[1]))


def accepted_events(records, qc):
    modes = defaultdict(set)
    kept = {}
    for row in records:
        event = row[0]
        t, a, token, _, value = order(event)
        if token.startswith(VENT_PREFIX):
            modes[t, a].add(token)
        key = (t, token) if token.startswith("procedure:") else (t, a, token, value)
        if key in kept:
            qc[row[1], row[2], token, "duplicate_normalized_event"] += 1
        if key not in kept or (a, row[1], row[3]) < (
            kept[key][0]["recorded_s"], kept[key][1], kept[key][3]
        ):
            kept[key] = row
    output = []
    for row in kept.values():
        event = row[0]
        t, a, token, _, _ = order(event)
        if token.startswith(VENT_PREFIX) and len(modes[t, a]) > 1:
            qc[row[1], row[2], token, "conflicting_modes_at_same_clocks"] += 1
        else:
            output.append(row)
    return sorted(output, key=lambda row: order(row[0]))


def crosswalk(token, permitted):
    if token not in permitted:
        return "outside_mimic_scope", "", "", "", "MIMIC does not use this extra token"
    if token.startswith(VENT_PREFIX):
        return "mapped", "respiratoryCharting", "respChartOffset", "respChartEntryOffset", "explicit ventilator-mode field; frozen mode mapping"
    if token.startswith(VENT):
        return ("mapped", "respiratoryCare", "ventStartOffset/ventEndOffset/priorVentEndOffset",
                "respCareStatusOffset", "invasive airway; earlier invasive start must identify any historical stop")
    if token in {"procedure:intubation", "procedure:extubation"}:
        return "mapped", "note", "noteOffset", "noteEnteredOffset", "typed structured procedure note with performed-event evidence"
    if token in {"procedure:unplanned_extubation_patient", "procedure:unplanned_extubation_nonpatient"}:
        return "unmatched", "note/respiratoryCare/treatment", "", "", "no verified performed event with the specific unplanned cause"
    if token == BLOOD:
        return "mapped", "intakeOutput", "intakeOutputOffset", "intakeOutputEntryOffset", "positive row-level mL of a MIMIC-matched named blood component"
    if token == OSMO:
        return "mapped", "intakeOutput", "intakeOutputOffset", "intakeOutputEntryOffset", "positive row-level mL with explicit 3% sodium chloride"
    if token == "therapy:antiepileptic_any:dose:mg":
        return "mapped", "intakeOutput", "intakeOutputOffset", "intakeOutputEntryOffset", "explicit IVPB premix mass per volume, applied to verified row volume"
    if token.endswith(":dose_unquantified") and token.split(":")[1] in AGENTS:
        return "mapped", "intakeOutput", "intakeOutputOffset", "intakeOutputEntryOffset", "explicit discrete administration label and positive intake; exact drug mass unavailable"
    if ":rate:" in token:
        return "unmatched", "infusionDrug/medication", "", "infusionOffset", "entry-only infusion; order does not establish administration time"
    return ("unmatched", "medication/treatment/intakeOutput", "", "",
            "orders or treatment entry cannot establish performed action, exact quantity, or independent clocks")


TRACE = ("window_id", "landmark_h", "concept", "occurred_s", "recorded_s", "value",
         "source_table", "source_label", "source_record_id", "corroborating_record_or_rule")


def emit_payload(target, people, mimic, permitted, results, shared_files):
    counts, coverage, checks = Counter(), defaultdict(lambda: [0, set(), set(), set()]), {}
    of_window = {stable_window(p, h): p for p in people for h in p["_eligible_hours"]}
    payload = target/"private"
    payload.mkdir()
    with (shared_files["shared_events"].open(encoding="utf-8") as baseline,
          shared_files["expanded_events"].open(encoding="utf-8") as previous,
          (payload/"encoder_windows_expanded.jsonl").open("w",encoding="utf-8",newline="") as output,
          (payload/"expanded_event_sources.csv").open("w",encoding="utf-8",newline="") as provenance):
        trace = csv.writer(provenance,lineterminator="\n")
        trace.writerow(TRACE)
        for shared, old in zip(map(json.loads, baseline), map(json.loads, previous), strict=True):
            key, h = shared["window_id"], shared["landmark_h"]
            if key != old["window_id"] or h != old["landmark_h"] or key in checks:
                raise ValueError("The preserved reference packets do not align")
            person = of_window[key]
            candidates, qc = results[h]
            accepted = accepted_events(candidates.get(person["patient_id"], ()), qc)
            additions = [r[0] for r in accepted]
            older = {order(e) for e in old["events"] if e["concept"] in permitted}
            if len(old["events"]) - len(older) != len(shared["events"]):
                raise ValueError("Previous extension has tokens outside the aligned scope")
            current = {order(e) for e in additions}
            grown = sorted(shared["events"] + additions, key=order)
            checks[key] = h
            counts.update({(h,"windows"):1,(h,"shared_events"):len(shared["events"]),(h,"extra_events"):len(additions),
                           (h,"expanded_events"):len(grown),(h,"windows_with_extra"):int(bool(additions)),
                           (h,"windows_empty"):int(not grown),(h,"new_vs_prior"):len(current-older),
                           (h,"dropped_vs_prior"):len(older-current)})
            output.write(json.dumps(dict(window_id=key,landmark_h=h,events=grown),ensure_ascii=False,
                                    allow_nan=False,separators=(",",":"))+"\n")
            for event, table, label, record_id, evidence in accepted:
                c = event["concept"]
                bucket = coverage[h,c]
                bucket[0] += 1
                bucket[1].add(key)
                bucket[2].add(person["hospital_id"])
                bucket[3].add((table,label))
                trace.writerow((key,h,c,event["occurred_s"],event["recorded_s"],event["value"],table,label,record_id,evidence))
    if checks.keys() != of_window.keys():
        raise ValueError("Alignment omitted a certified eICU window")
    mimic_counts = Counter()
    for r in csv_rows(MIMIC/"mimic/expanded_event_coverage_24h.csv"):
        mimic_counts[r["concept"]] += int(r["observed"])
    write_qc(target/"expanded_event_crosswalk.csv", (*[f"mimic_{k}" for k in MIMIC_FIELDS],
              "mimic_24h_patients", "landmark_h", "eicu_status", "eicu_source", "eicu_occurrence",
              "eicu_availability", "eicu_rule", "eicu_events", "eicu_patients", "eicu_hospitals", "observed_source_labels"),
             (crosswalk_row(h, token, mimic, mimic_counts, permitted, coverage) for h in HOURS for token in sorted(mimic)))
    write_qc(target/"expansion_event_qc.csv", ("landmark_h","source","source_label","concept","decision","rows"),
             ((h,*k,n) for h,(_,qc) in results.items() for k,n in sorted(qc.items()) if n))
    return {str(h): {k:n for (at,k),n in counts.items() if at==h} for h in HOURS}


def crosswalk_row(hour, token, mimic, mimic_counts, permitted, coverage):
    status, table, obs, entry, rule = crosswalk(token, permitted)
    n, people, hospitals, labels = coverage[hour,token]
    if status == "mapped":
        status = "included_observed" if n else "mapped_no_eligible_record"
    else:
        assert not n
    return (*(mimic[token][k] for k in MIMIC_FIELDS),mimic_counts[token],hour,status,table,obs,entry,rule,
            n,len(people),len(hospitals),json.dumps(sorted(labels),ensure_ascii=False))


def checksums():
    prior = json.loads((SHARED_RUN/"manifest.json").read_text(encoding="utf-8"))
    mimic = json.loads((MIMIC/"manifest.json").read_text(encoding="utf-8"))
    verify_hashes(SHARED_RUN, prior["output_sha256"])
    name = "mimic/expanded_event_coverage_24h.csv"
    verify_hashes(MIMIC, {name:mimic["output_sha256"][name]})
    paths = dict(prior["analysis_inputs"]["eicu"])
    paths["infusion_audit"] = f"{SHARED_RUN.name}/infusion_entry_only.csv"
    files = {key:HERE/path for key,path in paths.items()}
    receipts = {str(path.relative_to(HERE)):sha256(path) for path in (
        SHARED_RUN/"manifest.json", MIMIC/"manifest.json", MIMIC/name, CATALOG
    )}
    return paths, files, receipts


def verify(target, shared_files, permitted, populations):
    known = {stable_window(p,h):p for h,people in populations.items() for p in people.values()}
    seen = set()
    counts = Counter()
    provenance = defaultdict(list)
    for row in csv_rows(target/"private/expanded_event_sources.csv"):
        value = float(row["value"]) if row["value"] else None
        provenance[row["window_id"]].append(dict(concept=row["concept"],value=value,
            occurred_s=int(row["occurred_s"]),recorded_s=int(row["recorded_s"])))
    with (shared_files["shared_events"].open(encoding="utf-8") as baseline,
          (target/"private/encoder_windows_expanded.jsonl").open(encoding="utf-8") as output):
        for base, current in zip(map(json.loads, baseline), map(json.loads, output), strict=True):
            key, hour = base["window_id"], base["landmark_h"]
            assert key not in seen and (key,hour) == (current["window_id"], current["landmark_h"])
            seen.add(key)
            person = known[key]
            added = provenance.pop(key, [])
            assert current["events"] == sorted(base["events"] + added,key=order)
            assert len({order(e) for e in added}) == len(added)
            for event in added:
                t, a, token, numeric, value = order(event)
                assert token in permitted and 0 <= t <= a <= hour * 3600
                assert not numeric or math.isfinite(value)
                assert any((s[0]-person["t0"])*60 <= t < (s[2]-person["t0"])*60 for s in person["segments"].values())
            counts.update({(hour,"windows"):1,(hour,"expanded_events"):len(current["events"]),(hour,"extra_events"):len(added),
                           (hour,"windows_with_extra"):int(bool(added))})
    assert seen == known.keys() and not provenance
    return {str(h): {k:n for (at,k),n in counts.items() if at==h} for h in HOURS}


def main():
    global DEST, SHARED_RUN
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--shared-run", type=Path, help="Optional eICU shared run directly under this package")
    parser.add_argument("--output", type=Path, help="Optional new aligned output directory directly under this package")
    args = parser.parse_args()
    if args.shared_run is not None:
        SHARED_RUN = (HERE / args.shared_run).resolve()
        if SHARED_RUN.parent != HERE:
            parser.error("Shared run must be directly under this cohort package")
    if args.output is not None:
        DEST = (HERE / args.output).resolve()
        if DEST.parent != HERE:
            parser.error("Output must be directly under this cohort package")
    paths, shared_files, receipts = checksums()
    populations, reference = load_reference()
    shared, config, _, encoders, _ = input_contract(PROJECT)
    mimic, permitted = standard(shared, set(config["vocabulary"]))
    if args.verify:
        saved = json.loads((DEST/"manifest.json").read_text(encoding="utf-8"))
        assert saved["source_sha256"] == receipts and saved["encoders"] == encoders
        assert {h: v["sha256"] for h, v in saved["reference"].items()} == {h: v["sha256"] for h, v in reference.items()}
        verify_hashes(DEST,saved["output_sha256"])
        checked = verify(DEST,shared_files,permitted,populations)
        assert checked == saved["verified_counts"]
        print(json.dumps(checked),flush=True)
        return
    if DEST.exists():
        parser.error("Aligned data already exist; use --verify")
    with make_connector(DB_HELPER)("eicu") as connection:
        verified_snapshot(connection)
        people = attach_source(connection,populations)
        mapping = Mapping(config,SOURCE_ROOT)
        results = {}
        for hour in HOURS:
            results[hour] = extract_hour(connection,people,mapping,permitted,hour)
            print(f"{hour} h aligned sources queried",flush=True)
    with TemporaryDirectory(dir=HERE,prefix=".eicu-mimic-aligned-") as tmp:
        target = Path(tmp)/"payload"
        target.mkdir()
        counts = emit_payload(target,people,mimic,permitted,results,shared_files)
        checked = verify(target,shared_files,permitted,populations)
        assert all(counts[h][k] == n for h,row in checked.items() for k,n in row.items())
        paths["expanded_events"] = f"{DEST.name}/private/encoder_windows_expanded.jsonl"
        output = {p.relative_to(target).as_posix():sha256(p) for p in sorted(target.rglob("*")) if p.is_file()}
        write_json(target/"manifest.json",dict(source_sha256=receipts,reference=reference,encoders=encoders,
                   shared_concepts=len(shared),mimic_eligible_additional_tokens=sorted(permitted),
                   path_base=".",analysis_inputs={"eicu":paths},counts=counts,
                   verified_counts=checked,output_sha256=output,source_dictionary="expanded_event_crosswalk.csv",
                   expanded_source_data="private/expanded_event_sources.csv",
                   cutoffs="Same approved cohort, observed monitoring intervals and both clocks at each landmark."))
        target.rename(DEST)
    print(json.dumps(counts),flush=True)


if __name__ == "__main__":
    main()
