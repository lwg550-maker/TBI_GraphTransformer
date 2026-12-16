"""Extract eICU medication orders for the frozen adult non-TBI cohort."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import sys

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from extract_delta import SOURCE
from rolling_schedule import EXTRACTION_H, MINUTES, SOURCE_SPLITS

DB_HELPER = (Path(__file__).resolve().parents[1])
NAME = {
    "norepinephrine": r"\b(?:norepinephrine|levophed|noradrenaline)\b",
    "epinephrine": r"\b(?:epinephrine|adrenalin|adrenaline)\b",
    "dopamine": r"\bdopamine\b",
    "phenylephrine": r"\b(?:phenylephrine|neo[- ]?synephrine)\b",
    "vasopressin": r"\b(?:vasopressin|pitressin|vasostrict)\b",
    "mannitol": r"\b(?:mannitol|osmitrol)\b",
    "hypertonic_saline_3_percent": r"(?:\b3(?:\.0)?\s*%.*(?:sodium chloride|\bnacl\b|saline)|(?:sodium chloride|\bnacl\b|saline).*\b3(?:\.0)?\s*%)",
    "packed_red_blood_cells": r"\b(?:packed red blood cells?|packed rbc[s]?|prbc[s]?|red blood cells?)\b",
    "fresh_frozen_plasma": r"\b(?:fresh frozen plasma|ffp)\b",
    "platelets": r"\b(?:platelets?|platelet pheresis)\b",
}
FAMILY = {agent: ("vasopressor" if i < 5 else "osmotherapy" if i < 7 else "transfusion")
          for i, agent in enumerate(NAME)}
COMPOUND = re.compile(r"(?:lidocaine|bupivacaine|tetracaine|epipen|racemic|ophthalmic|phenylephrine.*(nasal|eye))", re.I)
PATTERN = ("norepinephrine|levophed|noradrenaline|epinephrine|adrenalin|dopamine|phenylephrine|neosynephrine|"
           "neo.synephrine|vasopressin|pitressin|vasostrict|mannitol|osmitrol|sodium chloride|nacl|saline|"
           "packed red|packed rbc|prbc|red blood cell|fresh frozen plasma|ffp|platelet")
QUERY = """
WITH scope AS MATERIALIZED (
 SELECT stay, observed FROM unnest(%(stays)s::integer[], %(ends)s::integer[]) AS x(stay, observed)
)
SELECT q.stay, m.medicationid, m.drugname, m.routeadmin,
       m.drugorderoffset, m.drugstartoffset, m.drugstopoffset,
       m.drugordercancelled, m.frequency
FROM scope q JOIN public.medication m ON m.patientunitstayid=q.stay
WHERE coalesce(m.drugordercancelled,'') <> 'Yes'
  AND coalesce(m.drugorderoffset, m.drugstartoffset) <= %(cutoff)s
  AND (m.drugstartoffset IS NULL OR (m.drugstartoffset <= %(cutoff)s AND m.drugstartoffset < q.observed))
  AND (m.drugstopoffset IS NULL OR m.drugstopoffset >= 0 OR m.drugstartoffset >= 0)
  AND m.drugname ~* %(names)s ORDER BY q.stay, m.medicationid
"""
SCHEMA = pa.schema([(key, pa.int32()) for key in ("stay","order_id","recorded","start","stop")] +
                   [(key, pa.string()) for key in ("family","agent","route","frequency")])


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def classify(name, route):
    if not name or COMPOUND.search(name):
        return None
    hits = [agent for agent, pattern in NAME.items() if re.search(pattern, name, flags=re.I)]
    if len(hits) != 1:
        return None
    agent = hits[0]
    clean_route = (route or "").strip().casefold()
    if (not re.search(r"^(?:iv(?:\W|$)|intravenous(?:\W|$)|ivpb(?:\W|$)|piggyback(?:\W|$))", clean_route)
            and not (FAMILY[agent] == "transfusion" and clean_route in {"blood", "transfusion"})):
        return None
    if FAMILY[agent] == "transfusion" and re.search(r"\bcount|aggregat|antibod|screen|antigen", name, re.I):
        return None
    return agent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--source", default=SOURCE, type=Path)
    a = parser.parse_args()
    sys.path.insert(0, str(DB_HELPER))
    from db_readonly import connect
    roster_path = a.source / "data/landmarks_v1/roster.parquet"
    manifest = json.loads(roster_path.with_name("manifest.json").read_bytes())
    if (sha(roster_path) != manifest["files"][roster_path.name]
            or not manifest["disjoint_from_all_excluded_tbi_people"]):
        raise ValueError("Cohort pin differs")
    roster = pd.read_parquet(roster_path, columns=["stay","unit_end","hospital_end","split"])
    roster = roster[roster.split.isin(SOURCE_SPLITS.values())]
    out = a.root / "private_orders"
    out.mkdir(parents=True, exist_ok=False)
    out_file = out / "orders.parquet"
    labels, routes, unmatched = Counter(), Counter(), Counter()
    with connect("eicu") as con, con.cursor() as admin:
        admin.execute("SELECT current_database(), current_setting('transaction_read_only')")
        if admin.fetchone() != ("eicu", "on"):
            raise ValueError("Expected local read-only eICU database")
        admin.execute("SET LOCAL statement_timeout = '20min'")
        with con.cursor("orders_eicu_joint") as q, pq.ParquetWriter(out_file, SCHEMA, compression="zstd") as writer:
            q.execute(QUERY, {"stays":roster.stay.astype(int).tolist(),
                              "ends":roster[["unit_end","hospital_end"]].min(axis=1).astype(int).tolist(),
                              "names": PATTERN,"cutoff": EXTRACTION_H * MINUTES})
            while batch := q.fetchmany(32768):
                data = []
                for stay, order, label, route, entered, start, stop, cancel, frequency in batch:
                    if (cancel or "").strip().casefold() not in {"no", "n", "false", "0"}:
                        continue
                    agent = classify(label, route)
                    if agent is None:
                        if label and re.search(r"transfus|platelet|plasma|mannitol|levophed", label, re.I):
                            unmatched[(label,route)] += 1
                        continue
                    family = FAMILY[agent]
                    labels[(family,agent)] += 1
                    routes[(family,route)] += 1
                    data.append(dict(stay=stay,order_id=order,recorded=entered,start=start,stop=stop,
                                     family=family,agent=agent,route=route,frequency=frequency))
                writer.write_table(pa.Table.from_pylist(data, schema=SCHEMA))
        con.rollback()
    (out / "manifest.json").write_text(json.dumps({
        "database":"eicu", "read_only":True, "rows": sum(labels.values()),
        "frozen_roster_sha256":sha(roster_path),"extractor_sha256":sha(Path(__file__)),
        "source_splits":list(SOURCE_SPLITS.values()),"extraction_h":EXTRACTION_H,
        "files":{"orders.parquet":sha(out_file)},
        "orders_by_agent":[[family,agent,n] for (family,agent),n in labels.most_common()],
        "routes":[[family,route,n] for (family,route),n in routes.most_common()],
        "excluded_candidate_terms":[[label,route,n] for (label,route),n in unmatched.most_common(30)],
    }, indent=2, ensure_ascii=False), encoding="utf-8")
    print("Order counts by drug or blood product:", dict(labels), flush=True)


if __name__ == "__main__":
    main()
