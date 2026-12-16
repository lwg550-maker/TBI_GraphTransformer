"""Re-extract local MIMIC-IV events through hour 606, with two clocks."""
from collections import Counter, defaultdict
import csv
from datetime import datetime
import gzip
import hashlib
import json
from math import isfinite
from pathlib import Path
import re
import sys

from windows import CAP, HORIZON, HOUR, landmark_hours

ROOT = Path(__file__).resolve().parent
OLD = ROOT.parent
REF = OLD / "reference"
CFG = OLD.parent / "9.26_update/feature-pipeline/configs/source_pretraining_v3.json"
EXROOT = OLD / 'inputs'
LABELS = OLD / "data/landmarks_v1/targets_only.csv.gz"
EXCLUSIONS = EXROOT / "data/mimic_tbi_exclusions.csv"
EX_BIND = EXROOT / "reports/mimic_cohort_recheck.json"
DB_HELPER = OLD.parent
RAW = ROOT / "data" / "events606"
FAMILIES = ("procedures", "observations_outputevents", "observations_labevents",
            "treatments", "observations_chartevents")
PARTS = 32
MAX_SECONDS = (CAP + HORIZON) * HOUR

sys.path.insert(0, str(REF / "src"))
from tbi_event_features.events import RawEvent, build_categorical_token, build_event_token
from tbi_event_features.model_payload import PROCEDURE_CONCEPTS
from tbi_event_features.pretraining_config import load_pretraining_config
from tbi_event_features.registry import lookup_concept
from tbi_event_features.source_export import (
    FROZEN_SOURCE_CONFIG_SHA256, build_source_queries_v3,
)
from tbi_event_features.treatment import normalize_administered_amount, normalize_continuous_rate


def sha(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def json_write(path, obj):
    with path.open("x", encoding="utf8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False)
        f.write("\n")


def cohort_keys():
    claim = json.loads(EX_BIND.read_text(encoding="utf8"))
    if sha(LABELS) != claim["original_labels_sha256"] or sha(EXCLUSIONS) != claim["local_exclusion_file_sha256"]:
        raise ValueError("The cohort or verified exclusion list no longer matches its receipt")
    with EXCLUSIONS.open(encoding="utf-8-sig", newline="") as f:
        excluded = {int(r["subject_id"]) for r in csv.DictReader(f)}
    if len(excluded) != 517:
        raise ValueError("Exclusion count mismatch")
    keys, people, removed = {}, {}, set()
    with gzip.open(LABELS, "rt", encoding="utf8", newline="") as f:
        for row in csv.DictReader(f):
            subject, stay, hadm, split = int(row["subject_id"]), int(row["stay_id"]), int(row["hadm_id"]), row["split"]
            if subject in excluded:
                removed.add(subject)
                continue
            key = (subject, hadm, split)
            if keys.setdefault(stay, key) != key or people.setdefault(subject, split) != split:
                raise ValueError("Nonunique stay or patient crossover")
    if removed != excluded or len(keys) != 62046 or len(people) != 41089:
        raise ValueError("Verified MIMIC cohort counts no longer match")
    if Counter(k[2] for k in keys.values())["pretrain_train"] != 49500:
        raise ValueError("Unexpected training stay count")
    return keys


# Stay keys come from the already accepted cohort, not a new re-selection.
# The observation end (within-stay and any unambiguous earlier death time) is
# used only to define eligible windows/label censoring, never as a token.
COHORT_SQL = """
WITH c AS MATERIALIZED (
 SELECT i.subject_id, i.hadm_id, i.stay_id, i.intime,
        least(i.outtime, CASE WHEN a.hospital_expire_flag=1 AND a.deathtime > i.intime
                            THEN a.deathtime END) AS observed_end
 FROM unnest(%(stays)s::int[]) AS k(stay_id)
 JOIN mimiciv_icu.icustays i USING (stay_id)
 JOIN mimiciv_hosp.admissions a USING (subject_id,hadm_id)
 WHERE isfinite(i.intime) AND isfinite(i.outtime) AND i.outtime > i.intime
)
"""


def event_queries():
    if sha(CFG) != FROZEN_SOURCE_CONFIG_SHA256:
        raise ValueError("Frozen concept registry configuration changed")
    refs = build_source_queries_v3(load_pretraining_config(CFG))
    result = {}
    alias = dict(procedures="pe", treatments="ie", observations_chartevents="ce",
                 observations_labevents="le", observations_outputevents="oe")
    for name in FAMILIES:
        legacy = refs[name + ".csv.gz"]
        # Retain only the concept filters and raw columns, never the old cohort
        # CTE or seven-landmark eligibility/target rules.
        body_at = legacy.index("SELECT c.subject_id, c.hadm_id, c.stay_id, c.intime,")
        body = legacy[body_at:].rsplit("ORDER BY", 1)[0]
        body = body.replace("interval '50 hours'", f"interval '{CAP + HORIZON} hours'")
        body = body.replace("c.intime + interval '606 hours'",
                            "least(c.observed_end, c.intime + interval '606 hours')")
        if "interval '606 hours'" not in body or "50 hours" in body:
            raise ValueError("Unexpected source event SQL structure")
        a = alias[name]
        body += f" AND {a}.storetime IS NOT NULL AND {a}.storetime <= least(c.observed_end, c.intime + interval '606 hours')"
        result[name] = COHORT_SQL + body.strip()
    return result


def _dt(v):
    if isinstance(v, datetime):
        return v
    return datetime.fromisoformat(str(v)) if v not in (None, "") else None


def _num(v):
    try:
        v = float(v)
        return v if isfinite(v) else None
    except (TypeError, ValueError):
        return None


def normalize(family, row):
    origin = _dt(row.get("intime") or row.get("icu_intime"))
    item = int(row["itemid"])
    is_observation = family.startswith("observations_")
    store = _dt(row.get("available_time") if is_observation else row.get("storetime"))
    if origin is None or store is None:
        return []
    output = []

    def add(occ, key, value=None):
        if occ is None:
            return
        t, a = (occ-origin).total_seconds(), (store-origin).total_seconds()
        if 0 <= t and max(t, a) <= MAX_SECONDS:
            output.append((t, a, key, value))

    if is_observation:
        source = row["source_table"]
        spec = lookup_concept(source, item)
        occurred = _dt(row.get("effective_time"))
        if spec is None or occurred is None:
            return []
        categorical = spec.value_kind == "categorical"
        raw = RawEvent(source_table=source, concept=spec.concept, itemid=item,
                       effective_time=occurred, available_time=store,
                       value=row.get("value" if categorical else "valuenum"),
                       unit=str(row.get("valueuom") or ""))
        from datetime import timedelta
        cap = origin + timedelta(seconds=MAX_SECONDS)
        token = (build_categorical_token if categorical else build_event_token)(raw, landmark=cap)
        if token is not None:
            if categorical:
                add(occurred, f"obs:{spec.concept}:{token.value}")
            else:
                add(occurred, f"obs:{spec.concept}:{token.unit}", float(token.value))
        return output

    start, end = _dt(row.get("starttime")), _dt(row.get("endtime"))
    status = str(row.get("statusdescription") or "").strip()
    if status == "Rewritten" or start is None or (end is not None and end < start):
        return []
    if family == "procedures":
        definition = PROCEDURE_CONCEPTS.get(item)
        if definition is None:
            return []
        concept, kind = definition
        add(start, f"procedure:{concept}:start" if kind == "continuous" else f"procedure:{concept}")
        if kind == "continuous":
            add(end, f"procedure:{concept}:stop")
        return output

    spec = lookup_concept("inputevents", item)
    if spec is None:
        return []
    rate_raw = _num(row.get("rate"))
    rate = normalize_continuous_rate(item, status, rate_raw, str(row.get("rateuom") or ""))
    if rate is not None:
        add(start, f"therapy:{spec.concept}:rate:{rate.exposure_unit}", rate.rate_per_hour)
        add(end, f"therapy:{spec.concept}:stop")
    elif rate_raw is not None and rate_raw > 0 and status != "Bolus":
        add(start, f"therapy:{spec.concept}:start")
        add(end, f"therapy:{spec.concept}:stop")
    else:
        amount = normalize_administered_amount(item, _num(row.get("amount")), str(row.get("amountuom") or ""))
        if amount is None:
            add(end, f"therapy:{spec.concept}:dose_unquantified")
        else:
            add(end, f"therapy:{spec.concept}:dose:{amount.unit}", amount.amount)
    return output


def dependency_binding():
    files = [Path(__file__), ROOT / "windows.py", CFG, LABELS, EXCLUSIONS, EX_BIND]
    files.extend(p for p in REF.rglob("*") if p.is_file() and p.suffix in {".py", ".csv", ".json"})
    return {str(p): sha(p) for p in sorted(files)}


def _verify_db(cur, queries):
    cur.execute("SELECT current_database(),current_setting('transaction_read_only')")
    if cur.fetchone() != ("mimiciv31", "on"):
        raise RuntimeError("Not the intended read-only MIMIC-IV v3.1 connection")
    table_by_family = dict(procedures="procedureevents", treatments="inputevents",
                           observations_chartevents="chartevents", observations_labevents="labevents",
                           observations_outputevents="outputevents")
    counts = {}
    for name, query in queries.items():
        expected = set(map(int, re.search(r"\.itemid IN \(([0-9,\s]+)\)", query).group(1).split(",")))
        table = table_by_family[name]
        if table == "labevents":
            cur.execute("SELECT itemid FROM mimiciv_hosp.d_labitems WHERE itemid=ANY(%s)", (sorted(expected),))
        else:
            cur.execute("SELECT itemid FROM mimiciv_icu.d_items WHERE linksto=%s AND itemid=ANY(%s)",
                        (table, sorted(expected)))
        hit = {r[0] for r in cur.fetchall()}
        if hit != expected:
            raise RuntimeError(f"{table}: dictionary mapping incomplete ({len(hit)}/{len(expected)})")
        counts[table] = len(hit)
    return counts


def export():
    import pyarrow as pa
    import pyarrow.parquet as pq
    pa.set_cpu_count(1)
    pa.set_io_thread_count(1)
    sys.path.insert(0, str(DB_HELPER))
    from db_readonly import connect
    keys, queries = cohort_keys(), event_queries()
    binding = dependency_binding()
    RAW.mkdir(parents=True, exist_ok=True)
    schema = pa.schema([("stay_id", pa.int32()), ("occurred_s", pa.float64()),
                        ("recorded_s", pa.float64()), ("concept", pa.string()), ("value", pa.float32())])
    ids = sorted(keys)
    with connect("mimic") as con:
        with con.cursor() as cur:
            cur.execute("SET default_transaction_read_only = on")
            cur.execute("SET statement_timeout = '10min'")
            dictionary = _verify_db(cur, queries)
            cohort_path = RAW / "cohort.json"
            if cohort_path.exists():
                cohort_evidence = json.loads(cohort_path.read_text(encoding="utf8"))
                if cohort_evidence["binding"] != binding:
                    raise ValueError("Existing extraction cohort bindings changed")
            else:
                cur.execute(COHORT_SQL + "SELECT stay_id,subject_id,hadm_id,EXTRACT(epoch FROM observed_end-intime)::float8 FROM c", {"stays": ids})
                stays = {}
                for sid, sub, hadm, end in cur.fetchall():
                    if keys[sid][:2] != (sub, hadm) or sid in stays or not landmark_hours(end):
                        raise ValueError("Cohort identity or eligible first landmark mismatch")
                    stays[sid] = [keys[sid][2], end]
                if len(stays) != len(keys):
                    raise ValueError("MIMIC source did not resolve every eligible stay")
                counts = Counter(t for _, (_, e) in stays.items() for t in landmark_hours(e))
                json_write(cohort_path, dict(source="mimiciv31", binding=binding, dictionary=dictionary,
                                            stayed=len(stays), patients=len({k[0] for k in keys.values()}),
                                            landmarks=dict(counts), stays=stays))
            print("cohort and dictionary checked", len(ids), dictionary, flush=True)
            cur.execute("SET statement_timeout = '120min'")
            cur.execute("SET max_parallel_workers_per_gather = 0")
        for family, query in queries.items():
            destination = RAW / family
            stage = RAW / f"{family}.partial"
            signature = hashlib.sha256(query.encode()).hexdigest()
            if destination.exists():
                receipt = json.loads((destination / "receipt.json").read_text(encoding="utf8"))
                if receipt["query_sha256"] != signature or receipt["cohort_sha256"] != sha(cohort_path) or any(
                    sha(destination / k) != h for k, h in receipt["files"].items()
                ):
                    raise ValueError(f"{family}: existing shard hashes do not match")
                print("reused", family, receipt["tokens"], flush=True)
                continue
            stage.mkdir()
            writers = {}
            raw_rows = tokens = 0
            try:
                with con.cursor(name="mimic_event_stream") as rows:
                    rows.execute(query, {"stays": ids})
                    columns = [c.name for c in rows.description] if rows.description else None
                    while batch := rows.fetchmany(16000):
                        if columns is None:
                            columns = [c.name for c in rows.description]
                        parts = defaultdict(list)
                        for record in batch:
                            row = dict(zip(columns, record, strict=True))
                            stay = row["stay_id"]
                            if keys[stay][:2] != (row["subject_id"], row["hadm_id"]):
                                raise ValueError("Event belongs to a different stay or patient")
                            for t, a, concept, value in normalize(family, row):
                                parts[stay % PARTS].append((stay, t, a, concept, value))
                                tokens += 1
                        raw_rows += len(batch)
                        for part, records in parts.items():
                            if part not in writers:
                                writers[part] = pq.ParquetWriter(stage / f"{part:02}.parquet", schema, compression="zstd")
                            columns_data = list(zip(*records))
                            writers[part].write_table(pa.Table.from_arrays(
                                [pa.array(values, type=f.type) for values, f in zip(columns_data, schema, strict=True)], schema=schema))
                        if raw_rows % 3200000 == 0:
                            print("progress", family, raw_rows, tokens, flush=True)
            finally:
                for writer in writers.values():
                    writer.close()
            if not raw_rows or not tokens:
                raise RuntimeError(f"{family}: no eligible records")
            json_write(stage / "receipt.json", dict(
                query_sha256=signature, cohort_sha256=sha(cohort_path),
                rows=raw_rows, tokens=tokens, files={p.name: sha(p) for p in stage.glob("*.parquet")},
            ))
            stage.rename(destination)
            print("completed", family, raw_rows, tokens, flush=True)
        con.rollback()


if __name__ == "__main__":
    export()
