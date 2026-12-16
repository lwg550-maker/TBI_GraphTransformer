
"""Read the local eICU v2.x cohort and construct point-in-time training keys."""
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys
import pandas as pd

ROOT = Path(__file__).resolve().parent
WORKSPACE = ROOT.parents[1]
DATA = ROOT / "data"
sys.dont_write_bytecode = True
sys.path.insert(0, str(WORKSPACE))
from db_readonly import connect
sys.path.insert(0, str(WORKSPACE.parent / "sources/eicu_cohort/runtime/normalization/reference/src"))

HOURS = (6, 12, 24, 36, 48, 60, 72)
ICD = r"\m(85[0-4]([.]?[0-9]{1,2})?|80[0134][.]?[12346789][0-9]?|S06([.]?[A-Z0-9]{1,5})?)\M"
TBI_TERMS = r"\m(traumatic brain injury|intracranial injury|cerebral contusion|diffuse axonal injury|concussion|closed head injury|traumatic (subdural|epidural|subarachnoid|intracerebral|intraparenchymal) (hemorrhage|hematoma)|(subdural|epidural|subarachnoid|intracerebral) (hemorrhage|hematoma)\|secondary to trauma)\M"
REQUIRED_TAB = ("patient","diagnosis","admissiondx","vitalperiodic","vitalaperiodic","nursecharting","nurseassessment","lab",
                "respiratorycharting","respiratorycare","intakeoutput","infusiondrug")

def digest(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()

def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(path.suffix + ".pending")
    partial.write_text(json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2), encoding="utf8")
    partial.replace(path)

def sql(name):
    lines = (ROOT / "sql" / name).read_text(encoding="utf-8-sig").lstrip("\r\n").splitlines()
    if lines[:2] != ['SET default_transaction_read_only = on;', "SET statement_timeout = '10min';"]:
        raise ValueError("Missing the read-only SQL header")
    return "\n".join(lines[2:]).strip()

def query(conn, statement, parameters=None):
    with conn.cursor() as cur:
        cur.execute(statement, parameters)
        return pd.DataFrame(cur.fetchall(), columns=[c.name for c in cur.description])

def ensure_readonly(conn):
    with conn.cursor() as cur:
        cur.execute("SELECT current_database(), current_setting('transaction_read_only')")
        database, mode = cur.fetchone()
        if "eicu" not in database.lower() or mode != "on":
            raise ValueError("Unexpected database or non-read-only transaction")
        return database

def split_for(person):
    code = hashlib.sha256(("20260928-source-pretraining-v3:" + str(person)).encode()).hexdigest()[:15]
    return {0: "pretrain_audit", 1: "pretrain_validation"}.get(int(code, 16) % 10, "pretrain_train")

def label(row, t):
    upper = t + 360
    unit, hospital = int(row.unit_end), int(row.hospital_end)
    exit = min(unit, hospital)
    if t >= exit:
        raise ValueError("The landmark must be strictly before the effective cutoff")
    if (row.unit_status == "expired" and row.hospital_status == "alive") or (
        row.hospital_status == "expired" and row.unit_status == "alive" and hospital < unit
    ):
        return -1, "conflicting_discharge_evidence", min(upper, exit) - t
    death = min([end for end, status in ((unit, row.unit_status), (hospital, row.hospital_status))
                 if status == "expired"], default=None)
    if death is not None:
        return int(death <= upper), "expired_within_window" if death <= upper else "expired_later", min(upper, exit) - t
    if (row.hospital_status == "alive" and hospital >= upper) or (row.unit_status == "alive" and unit >= upper):
        return 0, "documented_alive_through_window", min(upper, exit) - t
    return -1, "survival_after_last_observation_unknown", min(upper, exit) - t

def cohort():
    with connect("eicu") as conn:
        database = ensure_readonly(conn)
        table = query(conn, "SELECT c.relname AS table_name, c.reltuples::bigint AS estimated_rows, "
                      "pg_total_relation_size(c.oid) AS bytes FROM pg_class c JOIN pg_namespace n ON n.oid=c.relnamespace "
                      "WHERE n.nspname='public' AND c.relname=ANY(%s) ORDER BY c.relname", (list(REQUIRED_TAB),))
        if set(table.table_name) != set(REQUIRED_TAB):
            raise ValueError("Missing eICU source tables")
        table.to_csv(ROOT / "reports/db_tables.csv", index=False)
        query(conn, "SELECT tablename,indexname,indexdef FROM pg_indexes WHERE schemaname='public' AND tablename=ANY(%s) "
              "ORDER BY tablename,indexname", (list(REQUIRED_TAB),)).to_csv(ROOT / "reports/db_indexes.csv", index=False)
        query(conn, "SELECT table_name,column_name,data_type FROM information_schema.columns WHERE table_schema='public' "
              "AND table_name=ANY(%s) ORDER BY table_name,ordinal_position", (list(REQUIRED_TAB),)).to_csv(
              ROOT / "reports/db_columns.csv", index=False)
        raw = query(conn, sql("source_stays.sql"), {"icd": ICD, "terms": TBI_TERMS})
    return database, raw

def main():
    path = DATA / "landmarks_v1"
    if (path / "manifest.json").exists():
        raise FileExistsError("Cohort already prepared")
    database, raw = cohort()
    assert not raw.stay.duplicated().any()
    ids = raw.person.notna() & raw.admission.notna() & raw.hospital.notna()
    adults = ids & raw.age.ge(18)
    blocked = raw.tbi_sources.map(bool)
    clocks = raw.unit_end.gt(0) & raw.hospital_end.gt(0)
    eligible = adults & ~blocked & clocks & raw.unit_end.gt(360) & raw.hospital_end.gt(360)
    roster = raw.loc[eligible].copy()
    roster["split"] = roster.person.map(split_for)
    roster["person_id"] = pd.factorize(roster.person, sort=True)[0] + 1
    roster["through_minute"] = roster[["unit_end", "hospital_end"]].min(axis=1).clip(upper=4680).astype(int)
    # Consecutive stay-id shards cooperate with the underlying PostgreSQL indexes.
    roster["shard"] = ((pd.RangeIndex(len(roster)) * 32) // len(roster)).astype(int)
    assert roster.groupby("person_id").split.nunique().eq(1).all()
    positives = Counter()
    targets = []
    for row in roster.itertuples(index=False):
        for h in HOURS:
            t = h * 60
            if t >= min(row.unit_end, row.hospital_end):
                continue
            y, reason, observed = label(row, t)
            assert 0 < observed <= 360
            targets.append((row.stay, row.person_id, row.admission, row.hospital, row.split, h, observed,
                            observed / 60., y, reason))
            if y == 1:
                positives[row.person_id] += 1
    target = pd.DataFrame(targets, columns=["stay_id","subject_id","hadm_id","hospital","split","landmark_hour",
                                            "icu_observed_minutes","icu_observed_hours","y","death_reason"])
    assert not target.duplicated(["stay_id", "landmark_hour"]).any()
    assert set(target.stay_id) == set(roster.stay)
    path.mkdir(parents=True, exist_ok=True)
    roster.drop(columns="tbi_sources").to_parquet(path / "roster.parquet", index=False)
    target.to_parquet(path / "targets.parquet", index=False)
    source_tbi_people = raw.loc[blocked & ids, "person"].nunique()
    phases = {"all_icu_stays": len(raw), "valid_identity_stays": int(ids.sum()), "valid_identity_adult_stays": int(adults.sum()),
              "adults_with_no_documented_tbi": int((adults & ~blocked).sum()),
              "adult_and_non_tbi_positive_clocks": int((adults & ~blocked & clocks).sum()),
              "eligible_stays_at_6h": len(roster), "all_tbi_people_excluded": int(source_tbi_people),
              "tbi_excluded_adult_stays": int((adults & blocked).sum()),
              "tbi_evidence_people_by_source": {
                  x: int(raw.loc[raw.tbi_sources.map(lambda v: x in v), "person"].nunique())
                  for x in ("coded_diagnosis", "structured_diagnosis", "structured_admission", "apache_admission")}}
    labels = (target.groupby(["landmark_hour", "split", "y", "death_reason"], dropna=False)
              .agg(rows=("stay_id","size"), people=("subject_id","nunique")).reset_index())
    labels.to_csv(ROOT / "reports/landmarks_and_death_counts.csv", index=False)
    aggregates = (roster.groupby("split").agg(stays=("stay","size"), people=("person_id","nunique"), hospitals=("hospital","nunique"))
                  .join(target.groupby("split").size().rename("landmarks")))
    aggregates.to_csv(ROOT / "reports/partitions.csv")
    report = dict(database=database, read_only=True, flow=phases, patients=int(roster.person_id.nunique()),
                  hospitals=int(roster.hospital.nunique()), stays=len(roster), landmarks=len(target),
                  by_hour={int(k): int(v) for k,v in target.landmark_hour.value_counts().sort_index().items()},
                  partial_icu_windows=int(target.icu_observed_minutes.lt(360).sum()),
                  death_positive=int((target.y == 1).sum()), death_positive_patients=len(positives),
                  death_known_negative=int((target.y == 0).sum()), death_unknown=int((target.y == -1).sum()),
                  patient_partitions=aggregates.to_dict(orient="index"), disjoint_from_all_excluded_tbi_people=True,
                  files={p.name: digest(p) for p in path.glob("*.parquet")},
                  non_tbi_rule={"codes": ICD, "structured_paths": TBI_TERMS, "exclude": "any matched stay excludes the patient",
                                "code_sha256": digest(ROOT / "sql/source_stays.sql")},
                  generated_utc=datetime.now(timezone.utc).isoformat())
    assert not (set(roster.person) & set(raw.loc[blocked, "person"]))
    write_json(path / "manifest.json", report)
    write_json(ROOT / "reports/cohort.json", report)
    print(json.dumps({k:v for k,v in report.items() if k not in ("files","non_tbi_rule")}, ensure_ascii=False), flush=True)

if __name__ == "__main__":
    main()
