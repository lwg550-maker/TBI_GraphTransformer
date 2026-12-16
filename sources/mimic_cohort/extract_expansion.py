"""Build 24 h expanded encoder inputs from the accepted continuous-care windows."""

import argparse
import csv
import importlib.util
import json
import math
import re
import sys
from collections import Counter, defaultdict
from datetime import timedelta
from pathlib import Path
from tempfile import TemporaryDirectory

from psycopg.rows import dict_row

from cohorts import build_eicu_landmarks, identity, load_mimic_landmarks
from extract import DB_HELPER, HERE, PROJECT, dump_rows, make_connector, verified_snapshot
import eicu_events
from eicu_events import OLD_MAPPING, RATE_MAX, Mapping, QUERIES, SCOPE
from events import input_contract
from rebuild_m0 import read_source, sha256, verify_hashes, write_json
from run_audit import SOURCE_ROOT


HOUR = 24
END = HOUR * 3600
BASE = HERE / "run_01"
VENT_PREFIX = "obs:ventilator_mode:"
BLOOD = "therapy:transfusion_any:dose:mL"
VENT = "procedure:invasive_ventilation_order:"
ADMIN_STATUS = {"finishedrunning", "changedose/rate", "paused", "stopped", "bolus"}
AIRWAY = {"Oral ETT", "Nasal ETT", "Double-Lumen Tube", "Tracheostomy", "Cricothyrotomy"}
MIMIC_SCOPE = """
WITH scope AS (
  SELECT * FROM unnest(%(subjects)s::int[], %(admissions)s::int[], %(origins)s::timestamp[])
      AS p(subject, admission, intime)
)
"""
MIMIC_QUERIES = {
    "observations_chartevents": """
        SELECT p.subject, p.intime, 'chartevents' AS source_table, x.itemid,
               x.charttime AS effective_time,
               CASE WHEN isfinite(x.storetime) THEN x.storetime END AS available_time, x.value,
               x.valuenum, x.valueuom
        FROM scope p JOIN mimiciv_icu.chartevents x
          ON x.subject_id=p.subject AND x.hadm_id=p.admission
        WHERE x.itemid=ANY(%(items)s::int[])
          AND x.charttime BETWEEN p.intime AND p.intime + interval '24 hours'
    """,
    "treatments": """
        SELECT p.subject, p.intime, x.itemid, x.starttime,
               CASE WHEN isfinite(x.endtime) THEN x.endtime END AS endtime,
               CASE WHEN isfinite(x.storetime) THEN x.storetime END AS storetime,
               x.statusdescription, x.amount, x.amountuom, x.rate, x.rateuom
        FROM scope p JOIN mimiciv_icu.inputevents x
          ON x.subject_id=p.subject AND x.hadm_id=p.admission
        WHERE x.itemid=ANY(%(items)s::int[])
          AND x.starttime BETWEEN p.intime AND p.intime + interval '24 hours'
    """,
    "procedures": """
        SELECT p.subject, p.intime, x.itemid, x.starttime,
               CASE WHEN isfinite(x.endtime) THEN x.endtime END AS endtime,
               CASE WHEN isfinite(x.storetime) THEN x.storetime END AS storetime,
               x.statusdescription
        FROM scope p JOIN mimiciv_icu.procedureevents x
          ON x.subject_id=p.subject AND x.hadm_id=p.admission
        WHERE x.itemid=ANY(%(items)s::int[])
          AND x.starttime BETWEEN p.intime AND p.intime + interval '24 hours'
    """,
}


def load_normalizer():
    path = SOURCE_ROOT / "source_extract.py"
    spec = importlib.util.spec_from_file_location("frozen_source_event_normalizer", path)
    module = importlib.util.module_from_spec(spec)
    sys.path.insert(0, str(path.parent))
    try:
        spec.loader.exec_module(module)
    finally:
        # The source module also inserts its reference src directory.
        sys.path.remove(str(path.parent))
    from tbi_event_features.registry import CONCEPT_SPECS

    candidates = {
        "observations_chartevents": {
            item for row in CONCEPT_SPECS if row.source_table == "chartevents"
            and row.concept == "ventilator_mode" for item in row.itemids},
        "treatments": {
            item for row in CONCEPT_SPECS if row.source_table == "inputevents" for item in row.itemids},
        "procedures": set(module.PROCEDURE_CONCEPTS),
    }
    return module, candidates


def source_rate_caps():
    contract = SOURCE_ROOT.parent / "reference" / "contracts" / "TREATMENT_AGENT_CONTRACTS.csv"
    with contract.open(encoding="utf-8", newline="") as stream:
        return {int(row["itemid"]): (row["agent_or_product_key"], row["canonical_unit"],
                                    RATE_MAX[row["agent_or_product_key"]])
                for row in csv.DictReader(stream) if row["action"] == "rate-update"
                and row["agent_or_product_key"] in RATE_MAX}


def keep_mimic_value(token, value, limit):
    if value is None or ":rate:" not in token or limit is None:
        return True
    _, unit, cap = limit
    if token.rsplit(":", 1)[-1] != unit.removesuffix("/hour"):
        raise ValueError("Audited rate ceiling unit differs from frozen normalization")
    return value <= cap


def extract_mimic(connection, patients, additions, qc, rate_caps):
    source, items = load_normalizer()
    with connection.cursor(row_factory=dict_row) as cursor:
        cursor.execute("""
            SELECT itemid,label,linksto,unitname FROM mimiciv_icu.d_items
            WHERE itemid=ANY(%s::int[]) ORDER BY itemid
        """, (sorted(set().union(*items.values())),))
        dictionary = {row["itemid"]: row for row in cursor}
    tables = {"observations_chartevents": "chartevents",
              "treatments": "inputevents", "procedures": "procedureevents"}
    for family, ids in items.items():
        if any(item not in dictionary or dictionary[item]["linksto"] != tables[family] for item in ids):
            raise ValueError(f"MIMIC {family} dictionary differs from the source registry")
    scoped = dict(subjects=[p["patient_id"] for p in patients],
                  admissions=[p["admission_id"] for p in patients],
                  origins=[p["index_icu_start"] for p in patients])
    for family, sql in MIMIC_QUERIES.items():
        with connection.cursor(name=f"exp_{family}", row_factory=dict_row) as cursor:
            cursor.itersize = 4000
            cursor.execute(MIMIC_SCOPE + sql, dict(scoped, items=sorted(items[family])))
            for row in cursor:
                label = str(row["itemid"])
                if family != "observations_chartevents":
                    if (row["statusdescription"] or "").strip().casefold() not in ADMIN_STATUS:
                        qc[family, label, "status_without_confirmed_action"] += 1
                        continue
                    if family == "treatments" and not (source._num(row["amount"]) or 0) > 0:
                        qc[family, label, "no_positive_administered_amount"] += 1
                        continue
                clocks = ("effective_time", "available_time") if family.startswith("observations") else ("starttime", "storetime")
                finite_clocks = all(isinstance(row[name], type(row["intime"])) for name in clocks)
                if not finite_clocks:
                    qc[family, label, "missing_or_invalid_clock"] += 1
                    continue
                if row[clocks[1]] < row[clocks[0]] or row[clocks[1]] - row["intime"] > timedelta(seconds=END):
                    qc[family, label, "outside_dual_clock_window"] += 1
                    continue
                normalized = source.normalize(family, row)
                if not normalized:
                    qc[family, label, "unmapped_or_invalid_value"] += 1
                for occurred, recorded, token, value in normalized:
                    if not keep_mimic_value(token, value, rate_caps.get(row["itemid"])):
                        qc[family, label, "rate_outside_existing_agent_audit_ceiling"] += 1
                        continue
                    add_event(additions, qc, row["subject"], family, label, token, occurred, recorded, value)
        print(f"MIMIC {family} read complete", flush=True)
    return dictionary


def add_event(additions, qc, person, table, label, token, t, a, value, cutoff=END):
    if a is None or t is None or not 0 <= t <= a <= cutoff:
        qc[table, label, "outside_dual_clock_window"] += 1
    elif value is not None and not math.isfinite(value):
        qc[table, label, "invalid_numeric_value"] += 1
    else:
        additions[person].append((token, t, a, value))
        qc[table, label, "accepted_before_deduplication"] += 1


def eicu_scope(batch, cutoff=END, half_open=False):
    scope = {}
    for p in batch:
        for stay, begin, end in zip(p["episode_stay_ids"], p["episode_start_s"], p["episode_end_s"], strict=True):
            if begin > cutoff:
                continue
            if stay in scope or not 0 <= begin < end or begin % 60 or end % 60:
                raise ValueError("Unexpected eICU monitoring segment")
            included_end = end - int(half_open)
            scope[stay] = (p["patient_id"], begin, (min(cutoff, included_end)-begin)//60)
    return scope


def extract_eicu(connection, patients, config, additions, qc, *, hour=HOUR, half_open=False):
    mapping = Mapping(config, SOURCE_ROOT)
    respiratory = sorted(label for label, name in mapping.old["respiratory"].items() if name == "ventilator_mode")
    blood_paths = {label: product for label, product in mapping.old["io_paths"].items()
                   if "|Intake (ml)|Blood Products (ml)|" in label and product in {
                       "fresh_frozen_plasma::bolus", "packed_red_blood_cells::bolus", "platelets::bolus"}}
    if not respiratory or not blood_paths:
        raise ValueError("Missing reviewed eICU source selectors")
    infusion = defaultdict(set)
    infusion_events = Counter()
    ventilation = {}
    blood = defaultdict(list)
    cutoff = hour * 3600
    scope = eicu_scope(patients, cutoff, half_open)
    params = dict(stays=list(scope), through=[record[2] for record in scope.values()],
                  respiratory=respiratory, io_paths=sorted(blood_paths),
                  infusions=sorted(mapping.old["infusions"]))
    for kind in ("respiratory", "ventilation", "io", "infusion"):
        with connection.cursor(name=f"exp_{kind}", row_factory=dict_row) as cursor:
            cursor.itersize = 4000
            cursor.execute(SCOPE + QUERIES[kind], params)
            for row in cursor:
                person, offset, through = scope[row["stay"]]
                a = None if row["available"] is None else offset+row["available"]*60
                if kind == "ventilation":
                    if row["airway"] in AIRWAY:
                        collect_ventilation(ventilation, qc, person, offset, through, row, a, cutoff)
                    continue
                t = offset+row["obs"]*60
                if kind == "io":
                    value = row["value"]
                    if a is None or not 0 <= t <= a <= cutoff:
                        qc["intakeOutput", "blood_product_volume", "outside_dual_clock_window"] += 1
                    elif value is None or not math.isfinite(value) or value <= 0:
                        qc["intakeOutput", "blood_product_volume", "invalid_numeric_value"] += 1
                    else:
                        blood[person, t, blood_paths[row["name"]]].append((a, float(value)))
                    continue
                for event in mapping.from_row(kind, row, offset, {}, {}):
                    if kind == "infusion":
                        if event.rejection:
                            qc["infusionDrug", event.concept or "other", event.rejection] += 1
                        else:
                            infusion[event.concept].add(person)
                            infusion_events[event.concept] += 1
                            qc["infusionDrug", event.concept, "entry_clock_only_audit"] += 1
                    elif event.rejection:
                        qc["respiratoryCharting", "ventilator_mode", event.rejection] += 1
                    elif event.concept.startswith(VENT_PREFIX):
                        add_event(additions, qc, person, "respiratoryCharting",
                                  "ventilator_mode", event.concept, t, a, None, cutoff)
        print(f"eICU {kind} read complete", flush=True)
    for (person, token, t), a in ventilation.items():
        add_event(additions, qc, person, "respiratoryCare", "invasive_ventilation", token, t, a, None, cutoff)
    for (person, t, product), values in blood.items():
        if len({value for _, value in values}) != 1:
            qc["intakeOutput", product.split("::")[0], "same_product_time_conflict"] += len(values)
        else:
            a, value = min(values)
            add_event(additions, qc, person, "intakeOutput", product.split("::")[0], BLOOD, t, a, value, cutoff)
            qc["intakeOutput", product.split("::")[0], "duplicate_product_same_time"] += len(values)-1
    return [(token, len(people), infusion_events[token]) for token, people in sorted(infusion.items())]


def collect_ventilation(ventilation, qc, person, offset, through, row, a, cutoff=END):
    first, last = row["start"], row["stop"]
    for action, minute in (("start", first), ("stop", last)):
        if minute is None:
            continue
        if action == "stop" and (first is None or minute <= max(first, 0)):
            qc["respiratoryCare", "invasive_ventilation", "stop_without_verified_interval"] += 1
            continue
        t = offset + minute*60
        if a is None or not 0 <= minute <= through or not 0 <= t <= a <= cutoff:
            qc["respiratoryCare", "invasive_ventilation", "outside_dual_clock_window"] += 1
            continue
        key = person, VENT+action, t
        if key in ventilation:
            qc["respiratoryCare", "invasive_ventilation", "duplicate_interval_action"] += 1
        ventilation[key] = min(ventilation.get(key, a), a)


def load_patients(database, conn, source_meta):
    if database == "mimic":
        patients, snapshots = load_mimic_landmarks()
        if {str(h): digest for h, digest in snapshots.items()} != source_meta["reference_csv_sha256"]:
            raise ValueError("MIMIC reference patients differ from accepted extraction")
    else:
        sql = BASE / "eicu" / "eicu_candidate_query.sql"
        verify_hashes(sql.parent, {sql.name: source_meta["sha256"][sql.name]})
        lines = sql.read_text(encoding="utf-8").splitlines()
        if lines[:2] != ["SET default_transaction_read_only = on;", "SET statement_timeout = '10min';"]:
            raise ValueError("Unexpected eICU source query header")
        patients, _ = build_eicu_landmarks(conn, "\n".join(lines[2:]))
    return [p for p in patients if HOUR in p["_eligible_hours"]]


def as_packet(events):
    return [dict(concept=token, occurred_s=t, recorded_s=a, value=value)
            for token, t, a, value in events]


def order(event):
    value = event["value"]
    return (event["occurred_s"], event["recorded_s"], event["concept"],
            value is not None, 0 if value is None else value)


def extra_events(events, vocabulary, qc):
    modes = defaultdict(set)
    chosen = set()
    for token, t, a, value in events:
        if token not in vocabulary:
            qc["model_vocabulary", token, "absent_from_frozen_extra_vocabulary"] += 1
            continue
        if token.startswith(VENT_PREFIX):
            modes[t, a].add(token)
        chosen.add((token, t, a, value))
    qc["event_cleaning", "all", "exact_duplicate"] += sum(e[0] in vocabulary for e in events)-len(chosen)
    answer = []
    for token, t, a, value in chosen:
        if token.startswith(VENT_PREFIX) and len(modes[t, a]) != 1:
            qc["respiratory_mode", "conflict", "same_clock_conflicting_modes"] += 1
            continue
        answer.append((token, t, a, value))
    return sorted(as_packet(answer), key=order)


def match_person(database, row, by_key):
    person = by_key.pop(row["patient_key"])
    if (identity(database+"-admission", person["admission_id"]) != row["admission_key"]
            or identity(database+"-stay", person["index_stay_id"]) != row["index_stay_key"]):
        raise ValueError(f"{database} admission or index timing anchor differs")
    if database == "eicu" and str(person["hospital_id"]) != row["hospital_id"]:
        raise ValueError("eICU hospital differs from accepted file")
    return person["patient_id"]


def write_windows(database, target, patients, additions, allowed, qc):
    folder = BASE / database / "private"
    by_key = {identity(database, p["patient_id"]): p for p in patients}
    if len(by_key) != len(patients):
        raise ValueError("Repeated key in reconstructed cohort")
    denominators = Counter()
    observed, totals = Counter(), Counter()
    hospital_observed = defaultdict(set)
    hospital_counts = Counter()
    with ((folder / "cohort.csv").open(encoding="utf-8", newline="") as cohort,
          (folder / "encoder_windows.jsonl").open(encoding="utf-8") as base,
          target.open("w", encoding="utf-8", newline="\n") as output):
        for row, line in zip(csv.DictReader(cohort), base, strict=True):
            if int(row["landmark_h"]) != HOUR:
                continue
            packet = json.loads(line)
            if row["window_id"] != packet["window_id"] or packet["landmark_h"] != HOUR:
                raise ValueError("Accepted source windows are misaligned")
            person = match_person(database, row, by_key)
            extra = extra_events(additions.get(person, ()), allowed, qc)
            common = packet["events"]
            p, hospital = row["partition"], row["hospital_id"]
            denominators[p, hospital] += 1
            totals[p, "windows"] += 1
            totals[p, "windows_with_additions"] += bool(extra)
            totals[p, "base_empty"] += not common
            totals[p, "expanded_empty"] += not common and not extra
            totals[p, "base_events"] += len(common)
            totals[p, "extra_events"] += len(extra)
            counts = Counter(event["concept"] for event in extra)
            for token, count in counts.items():
                observed[p, hospital, token] += 1
                hospital_observed[token].add(hospital)
                hospital_counts[token] += count
            packet["events"] = sorted(common+extra, key=order)
            output.write(json.dumps(packet, ensure_ascii=False, allow_nan=False, separators=(",", ":"))+"\n")
    if by_key:
        raise ValueError(f"{database} reconstructed cohort has extra patients")
    rows = [(p, h, token, n, observed[p, h, token])
            for (p, h), n in sorted(denominators.items()) for token in sorted(allowed)]
    by_token = {token: dict(patients=sum(n for (*_, t), n in observed.items() if t == token),
                            hospitals=len(hospital_observed[token]), events=hospital_counts[token])
                for token in sorted(allowed)}
    groups = [dict(partition=p, **{metric: n for (group, metric), n in totals.items() if group == p})
              for p in sorted({group for group, _ in totals})]
    return rows, by_token, groups


def verify_windows(base_path, expanded_path, common, permitted):
    count = 0
    tokens = common | permitted
    with base_path.open(encoding="utf-8") as base, expanded_path.open(encoding="utf-8") as expanded:
        subset = (packet for line in base if (packet := json.loads(line))["landmark_h"] == HOUR)
        for before, line in zip(subset, expanded, strict=True):
            after = json.loads(line)
            if before["window_id"] != after["window_id"] or after["landmark_h"] != HOUR:
                raise ValueError("Expanded window does not correspond to base window")
            events = after["events"]
            if events != sorted(events, key=order):
                raise ValueError("Noncanonical order in expanded input")
            if [e for e in events if e["concept"] in common] != sorted(before["events"], key=order):
                raise ValueError("A shared event changed or was lost")
            seen = set()
            for e in events:
                token, t, a, value = (e[name] for name in ("concept", "occurred_s", "recorded_s", "value"))
                key = token, t, a, value
                if (token not in tokens or not 0 <= t <= a <= END or key in seen
                        or (value is not None and not math.isfinite(value))):
                    raise ValueError("Invalid expanded event or duplicate")
                seen.add(key)
            count += 1
    return count


def token_rule(token, database):
    if token.startswith(VENT_PREFIX):
        return (("chartevents", "charttime", "storetime") if database == "mimic" else
                ("respiratoryCharting", "respChartOffset", "respChartEntryOffset")), "documented_ventilator_mode"
    if token.startswith(("obs:pupil_", "obs:temperature_f:", "obs:respiratory_rate_spontaneous:")):
        return ("", "", ""), "outside_treatment_operation_scope_or_temperature_alias"
    if database == "mimic" and token.startswith("procedure:"):
        return ("procedureevents", "starttime/endtime", "storetime"), "registry_procedure_with_documented_action"
    if database == "mimic" and token.startswith("therapy:"):
        return ("inputevents", "starttime/endtime", "storetime"), "registry_administered_positive_amount"
    if token.startswith(VENT):
        return ("respiratoryCare", "ventStartOffset/ventEndOffset", "respCareStatusOffset"), "invasive_airway_and_documented_vent_interval"
    if token == BLOOD:
        return ("intakeOutput", "intakeOutputOffset", "intakeOutputEntryOffset"), "positive_component_volume_on_named_blood_product_path"
    if token.startswith("therapy:") and ":rate:" in token:
        return ("infusionDrug", "", "infusionOffset"), "audit_only_no_independent_occurrence_clock"
    return ("", "", ""), "no_verified_eicu_equivalent_for_this_token"


def db_payload(connect, database, folder, common, vocabulary, config, rate_caps):
    base = BASE / database
    manifest, hashes, seen_tokens = read_source(base, database)
    if common != seen_tokens:
        raise ValueError("Frozen shared mapping differs from accepted feature schema")
    permits = {token for token in vocabulary if token_rule(token, database)[1] in {
        "documented_ventilator_mode", "registry_procedure_with_documented_action",
        "registry_administered_positive_amount", "invasive_airway_and_documented_vent_interval",
        "positive_component_volume_on_named_blood_product_path"}}
    additions, qc = defaultdict(list), Counter()
    with connect(database) as conn:
        verified_snapshot(conn)
        patients = load_patients(database, conn, manifest)
        print(f"{database} 24 h cohort resolved: {len(patients)}", flush=True)
        if database == "mimic":
            dictionary = extract_mimic(conn, patients, additions, qc, rate_caps)
            dump_rows(folder / "live_dictionary.csv", ("itemid", "label", "linksto", "unitname"),
                      ((r["itemid"], r["label"], r["linksto"], r["unitname"]) for r in dictionary.values()))
        else:
            audit = extract_eicu(conn, patients, config, additions, qc)
            dump_rows(folder / "infusion_clock_audit.csv", ("concept", "patients", "entry_records_only"), audit)
    private = folder / "private"
    private.mkdir()
    path = private / "encoder_windows.jsonl"
    coverage, concepts, groups = write_windows(database, path, patients, additions, permits, qc)
    verified = verify_windows(base / "private/encoder_windows.jsonl", path, common, permits)
    if verified != len(patients) or verified != sum(g["n"] for g in manifest["groups"] if g["landmark_h"] == HOUR):
        raise ValueError("Expanded population differs from accepted 24 h cohort")
    verify_hashes(base, hashes)
    dump_rows(folder / "event_coverage.csv",
              ("partition", "hospital_id", "concept", "eligible", "patients_with_token"), coverage)
    dump_rows(folder / "event_qc.csv", ("source", "label_or_itemid", "decision", "n"),
              ((*key, n) for key, n in sorted(qc.items()) if n))
    rows = []
    for token in sorted(vocabulary):
        (table, event_time, available_time), rule = token_rule(token, database)
        counts = concepts.get(token, dict(patients=0, hospitals=0, events=0))
        status = ("included_observed" if counts["events"] else "supported_not_observed") if token in permits else "excluded_from_model_input"
        rows.append((database, token, status, table, event_time, available_time, rule, *counts.values()))
    return dict(source_hashes=hashes, groups=groups, permitted_tokens=sorted(permits),
                verified_windows=verified), rows


def run():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true", help="Verify released output and original 40 events without the database")
    parser.add_argument("--run", default="expansion_24h_run_02")
    args = parser.parse_args()
    if not re.fullmatch(r"expansion_24h_run_[0-9]+", args.run):
        parser.error("Invalid expansion run name")
    target = HERE / args.run
    if target.resolve().parent != HERE:
        raise ValueError("Output must be in the cohort package")

    common, config, _, models, contract_hash = input_contract(PROJECT)
    vocabulary = set(config["vocabulary"])-common
    if len(common) != 40 or len(vocabulary) != 60:
        raise ValueError("Unexpected common and expanded token counts")
    if args.verify:
        saved = json.loads((target / "manifest.json").read_text(encoding="utf-8"))
        verify_hashes(target, saved["sha256"])
        if saved["encoders"] != models or saved["first_layer_mapping_sha256"] != contract_hash:
            raise ValueError("Frozen inputs differ from the expanded release")
        for database, info in saved["databases"].items():
            verify_hashes(BASE / database, info["source_hashes"])
            n = verify_windows(BASE/database/"private/encoder_windows.jsonl",
                               target/database/"private/encoder_windows.jsonl",
                               common, set(info["permitted_tokens"]))
            if n != info["verified_windows"]:
                raise ValueError("Read-back expanded patient count mismatch")
            print(database, json.dumps(info["groups"]), flush=True)
        return

    if target.exists():
        raise FileExistsError("Use --verify for an existing expanded release")
    connect = make_connector(DB_HELPER)
    dependency_files = [Path(__file__), Path(eicu_events.__file__), SOURCE_ROOT / "source_extract.py"]
    reference = SOURCE_ROOT.parent / "reference"
    for directory, extensions in ((reference/"src"/"tbi_event_features", {".py"}), (reference/"contracts", {".csv"})):
        dependency_files.extend(p for p in sorted(directory.iterdir()) if p.is_file() and p.suffix in extensions)
    dependency_files.append(OLD_MAPPING)
    dependencies = {str(p): sha256(p) for p in dependency_files}
    rate_caps = source_rate_caps()

    with TemporaryDirectory(prefix=".expansion-24h-", dir=HERE) as temp:
        stage = Path(temp) / "payload"
        stage.mkdir()
        metadata = dict(landmark_h=HOUR, common_tokens=40, vocabulary_additions=60, encoders=models,
                        first_layer_mapping_sha256=contract_hash, normalization_sha256=dependencies,
                        database_transactions="read only / repeatable read",
                        mimic_rate_audit_ceilings={item: dict(agent=agent, unit=unit, max=cap)
                                                   for item, (agent, unit, cap) in sorted(rate_caps.items())},
                        databases={})
        crosswalk = []
        for database in ("mimic", "eicu"):
            folder = stage / database
            folder.mkdir()
            result, rows = db_payload(connect, database, folder, common, vocabulary, config, rate_caps)
            metadata["databases"][database] = result
            crosswalk.extend(rows)
            print(database, json.dumps(result["groups"]), flush=True)
        dump_rows(stage / "expanded_event_crosswalk.csv",
                  ("database", "concept", "status", "source", "occurrence", "available", "rule",
                   "patients", "hospitals", "events"), crosswalk)
        metadata["sha256"] = {p.relative_to(stage).as_posix(): sha256(p)
                              for p in sorted(stage.rglob("*")) if p.is_file()}
        write_json(stage / "manifest.json", metadata)
        stage.rename(target)


if __name__ == "__main__":
    run()
