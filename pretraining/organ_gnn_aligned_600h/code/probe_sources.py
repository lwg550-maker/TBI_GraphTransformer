"""Read-only inventory of potential eICU sources for missing GNN concepts."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import file_digest
from pathlib import Path
import json
import sys

import pyarrow.parquet as pq


SOURCE = (Path(__file__).resolve().parents[2] / 'inputs/landmarks/data/landmarks_v1')
BASE = (Path(__file__).resolve().parents[2] / 'rolling_600h/private_rolling')
DB_HELPER = (Path(__file__).resolve().parents[2])
SPLITS = {"pretrain_train": 142018, "pretrain_validation": 18026}
CAP_MINUTES = 624 * 60

AIRWAY = r"extub|intub|tube.{0,14}(remov|insert)|self.{0,6}extub"
MODES = r"^(asv|adaptive support ventilation|stand[ -]?by|niv|non[ -]?invasive( ventilation| mode| positive pressure ventilation)?)$"
DRUGS = (r"mannitol|osmitrol|hypertonic|3[.]?0? *%|levetiracetam|keppra|phenytoin|dilantin|"
         r"fosphenytoin|cerebyx|lacosamide|vimpat|valpro|depak|phenobarb|midazolam|versed|lorazepam|"
         r"ativan|fentanyl|sublimaze|hydromorphone|dilaudid|morphine|rocuronium|vecuronium|"
         r"cisatracurium|nimbex|atracurium|succinylcholine|pancuronium|dexmedetomidine|precedex|propofol|diprivan")
EVENTS = r"stop|start|discont|begin|end|hold|bolus|given|administ|complete"
SCOPE = """
WITH scope AS MATERIALIZED (
    SELECT * FROM unnest(%(stay)s::integer[],%(end)s::integer[]) AS cohort(stay, through)
)
"""

QUERIES = {
    "respiratory_charting": """
SELECT x.respcharttypecat, x.respchartvaluelabel,
       CASE WHEN x.respchartvalue ~* %(modes)s OR x.respchartvalue ~* %(airway)s
            THEN lower(left(x.respchartvalue,64)) ELSE '<other>' END AS category_value,
       count(*)::bigint
FROM scope s JOIN public.respiratorycharting x ON x.patientunitstayid=s.stay
WHERE x.respchartoffset BETWEEN 0 AND s.through AND x.respchartentryoffset BETWEEN 0 AND s.through
  AND (x.respchartvaluelabel ~* %(airway)s OR x.respchartvalue ~* %(modes)s
       OR x.respchartvalue ~* %(airway)s)
GROUP BY 1,2,3 ORDER BY 4 DESC
""",
    "nursing_chart": """
SELECT x.nursingchartcelltypecat, x.nursingchartcelltypevallabel, x.nursingchartcelltypevalname,
       count(*)::bigint
FROM scope s JOIN public.nursecharting x ON x.patientunitstayid=s.stay
WHERE x.nursingchartoffset BETWEEN 0 AND s.through AND x.nursingchartentryoffset BETWEEN 0 AND s.through
  AND (x.nursingchartcelltypevallabel ~* %(airway)s OR x.nursingchartcelltypevalname ~* %(airway)s
       OR x.nursingchartcelltypevallabel ~* %(drugs)s OR x.nursingchartcelltypevalname ~* %(drugs)s
       OR x.nursingchartvalue ~* %(modes)s)
GROUP BY 1,2,3 ORDER BY 4 DESC
""",
    "nurse_care": """
SELECT x.cellattributepath, x.celllabel, x.cellattribute, count(*)::bigint
FROM scope s JOIN public.nursecare x ON x.patientunitstayid=s.stay
WHERE x.nursecareoffset BETWEEN 0 AND s.through AND x.nursecareentryoffset BETWEEN 0 AND s.through
  AND (x.celllabel ~* %(airway)s OR x.cellattribute ~* %(airway)s
       OR x.celllabel ~* %(drugs)s OR x.cellattribute ~* %(drugs)s
       OR x.cellattributevalue ~* %(modes)s)
GROUP BY 1,2,3 ORDER BY 4 DESC
""",
    "nurse_assessment": """
SELECT x.cellattributepath, x.celllabel, x.cellattribute, count(*)::bigint
FROM scope s JOIN public.nurseassessment x ON x.patientunitstayid=s.stay
WHERE x.nurseassessoffset BETWEEN 0 AND s.through AND x.nurseassessentryoffset BETWEEN 0 AND s.through
  AND (x.celllabel ~* %(airway)s OR x.cellattribute ~* %(airway)s
       OR x.celllabel ~* %(drugs)s OR x.cellattribute ~* %(drugs)s
       OR x.cellattributevalue ~* %(modes)s)
GROUP BY 1,2,3 ORDER BY 4 DESC
""",
    "intake_output": """
SELECT x.cellpath, x.celllabel, count(x.cellvaluenumeric)::bigint, count(*)::bigint
FROM scope s JOIN public.intakeoutput x ON x.patientunitstayid=s.stay
WHERE x.intakeoutputoffset BETWEEN 0 AND s.through AND x.intakeoutputentryoffset BETWEEN 0 AND s.through
  AND (x.celllabel ~* %(drugs)s OR
       (x.celllabel ~* '(transfus|platelet|plasma|prbc|red blood)' AND x.celllabel ~* %(events)s))
GROUP BY 1,2 ORDER BY 4 DESC
""",
    "infusion_chart": """
SELECT x.drugname, CASE
           WHEN x.drugrate ~* '^(stop(ped)?|discontinued|hold|held|paused)$'
                THEN lower(x.drugrate)
           WHEN x.infusionrate ~* '^(stop(ped)?|discontinued|hold|held|paused)$'
                THEN lower(x.infusionrate)
           ELSE '<rate>' END AS rate_status, count(*)::bigint
FROM scope s JOIN public.infusiondrug x ON x.patientunitstayid=s.stay
WHERE x.infusionoffset BETWEEN 0 AND s.through AND
      (x.drugname ~* %(drugs)s OR
       (x.drugname ~* '(norepinephrine|levophed|epinephrine|adrenalin|dopamine|phenylephrine|neosynephrine|vasopressin|vasostrict)'
        AND (x.drugname ~* %(events)s OR x.drugrate ~* %(events)s OR x.infusionrate ~* %(events)s)))
GROUP BY 1,2 ORDER BY 3 DESC
""",
    "treatment_chart": """
SELECT x.treatmentstring, count(*)::bigint
FROM scope s JOIN public.treatment x ON x.patientunitstayid=s.stay
WHERE x.treatmentoffset BETWEEN 0 AND s.through AND x.treatmentstring ~* %(airway)s
GROUP BY 1 ORDER BY 2 DESC
""",
}


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def frozen_roster():
    manifest = json.loads((BASE / "manifest.json").read_bytes())
    receipt = json.loads((SOURCE / "manifest.json").read_bytes())
    path = SOURCE / "roster.parquet"
    if (not receipt["disjoint_from_all_excluded_tbi_people"] or
            digest(path) != receipt["files"][path.name] or
            digest(path) != manifest["data_binding"]["eicu_frozen_roster_sha256"]):
        raise ValueError("The existing eICU cohort binding differs")
    roster = pq.read_table(path, columns=["stay", "unit_end", "hospital_end", "split", "shard",
                                          "hospital", "person_id"],
                           filters=[("split", "in", list(SPLITS))]).to_pandas()
    if (roster.groupby("split").size().to_dict() != SPLITS or roster.stay.duplicated().any()
            or roster.groupby("person_id").split.nunique().max() != 1):
        raise ValueError("The selected non-TBI memberships changed")
    roster["through"] = roster[["unit_end", "hospital_end"]].min(axis=1).clip(upper=CAP_MINUTES).astype(int)
    return roster


def scope_params(roster):
    return {"stay": roster.stay.astype(int).tolist(), "end": roster.through.tolist(),
            "airway": AIRWAY, "modes": MODES, "drugs": DRUGS, "events": EVENTS}


def read_connection():
    sys.path.insert(0, str(DB_HELPER))
    from db_readonly import connect
    return connect("eicu")


def read_query(name, sql, params):
    with read_connection() as con, con.cursor() as cur:
        cur.execute("SELECT current_database(), current_setting('transaction_read_only')")
        if cur.fetchone() != ("eicu", "on"):
            raise ValueError("Expected the local read-only eICU database")
        cur.execute("SET LOCAL statement_timeout = '8min'")
        cur.execute(SCOPE + sql, params)
        rows = cur.fetchall()
        con.rollback()
    return name, rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    roster = frozen_roster()
    params = scope_params(roster)
    report = {"scope": SPLITS, "maximum_offset_min": CAP_MINUTES, "source_manifest_sha256": digest(BASE / "manifest.json"),
              "read_only": True, "tables": {}}
    with ThreadPoolExecutor(max_workers=3) as pool:
        pending = {name: pool.submit(read_query, name, sql, params) for name, sql in QUERIES.items()}
        for name, job in pending.items():
            try:
                _, rows = job.result()
                report["tables"][name] = {"distinct_keys": len(rows), "total_rows": sum(row[-1] for row in rows),
                                          "histogram": rows}
                print(f"{name}: {len(rows)} keys, {sum(row[-1] for row in rows)} records", flush=True)
            except Exception as exc:
                report["tables"][name] = {"error": type(exc).__name__}
                print(f"{name}: {type(exc).__name__}", flush=True)
    with args.output.open("x", encoding="utf-8") as out:
        json.dump(report, out, ensure_ascii=False, indent=2, allow_nan=False)
    print("Source inventory saved.", flush=True)


if __name__ == "__main__":
    main()
