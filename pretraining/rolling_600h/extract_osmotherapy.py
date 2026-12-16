"""Extend the named osmotherapy infusion extract from 96h to 624h."""
import argparse
import re
import sys
from pathlib import Path

import pandas as pd
import pyarrow as pa
from extract_delta import SOURCE, EXTRACTION_MIN, OLD_MIN
from rolling_schedule import SOURCE_SPLITS

MANNITOL = re.compile(r"\b(?:mannitol|osmitrol)\b",re.I)
PERCENT = re.compile(r"(?<![\d.])3(?:\.0)?\s*%",re.I)
SALINE = re.compile(r"\b(?:saline|nacl|sodium chloride|hypertonic)\b",re.I)
NAME_QUERY = """
WITH scope AS MATERIALIZED (
  SELECT stay, through
  FROM unnest(%(stays)s::integer[], %(ends)s::integer[]) AS x(stay, through)
)
SELECT DISTINCT d.drugname
FROM scope s JOIN public.infusiondrug d ON d.patientunitstayid=s.stay
WHERE d.infusionoffset > %(old)s AND d.infusionoffset <= s.through
  AND d.drugname ~* 'mannitol|osmitrol|saline|nacl|sodium chloride|hypertonic'
ORDER BY d.drugname
"""


def agent(name):
    if MANNITOL.search(name):
        return "mannitol"
    if PERCENT.search(name) and SALINE.search(name):
        return "hypertonic_saline_3_percent"
    return None


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,required=True)
    p.add_argument("--source",type=Path,default=SOURCE)
    a=p.parse_args()
    sys.path.insert(0,str(a.source))
    import event_io as extract
    from prepare_landmarks import connect, digest, ensure_readonly, write_json
    pa.set_cpu_count(3)
    pa.set_io_thread_count(2)
    src=a.source/"data/landmarks_v1/roster.parquet"
    import json
    roster_manifest = json.loads(src.with_name("manifest.json").read_bytes())
    if not roster_manifest["disjoint_from_all_excluded_tbi_people"] or digest(src) != roster_manifest["files"]["roster.parquet"]:
        raise ValueError("Frozen eICU source roster differs")
    study=pd.read_parquet(src,columns=["stay","shard","unit_end","hospital_end","split"])
    study["through_minute"]=study[["unit_end","hospital_end"]].min(axis=1).clip(upper=EXTRACTION_MIN)
    study = study[(study.through_minute > OLD_MIN) & study.split.isin(SOURCE_SPLITS.values())]
    catalog=a.source/"reports/catalog_infusiondrug.csv"
    base=extract.load_config()
    candidates=set(pd.read_csv(catalog).name.dropna().unique())
    with connect("eicu") as con, con.cursor() as cur:
        ensure_readonly(con)
        cur.execute(NAME_QUERY, {"stays":study.stay.astype(int).tolist(),
                                 "ends":study.through_minute.astype(int).tolist(),"old": OLD_MIN})
        candidates.update(name for name, in cur.fetchall())
    names={name:agent(name) for name in sorted(candidates) if agent(name)}
    if not {"mannitol","hypertonic_saline_3_percent"}<=set(names.values()):
        raise ValueError("Explicit 3% saline and mannitol names are both needed")
    dest=a.root/"source_osmotherapy"
    for name in ("data/landmarks_v1","reports","sql"):
        (dest/name).mkdir(parents=True,exist_ok=True)
    write_json(dest/"data/landmarks_v1/manifest.json",{
        "source_roster_sha256":digest(src),"source_catalog_sha256":digest(catalog),
        "extractor_sha256":digest(Path(__file__)),"from_minute_exclusive":OLD_MIN,
        "horizon_min":EXTRACTION_MIN,"source_splits":list(SOURCE_SPLITS.values()),"name_map":names
    })
    query=extract.sql("extract_infusion.sql")+f"\nAND x.infusionoffset > {OLD_MIN}\n"
    (dest/"sql/extract_infusion.sql").write_text(query,encoding="utf8")
    extract.ROOT,extract.DATA,extract.sql=dest,dest/"data",lambda _:query
    extract.CFG=dest/"data/landmarks_v1/manifest.json"
    result=extract.extract(study,{**base,"infusions":names},"infusion")
    print(result["rows"],"osmotherapy source rows",flush=True)


if __name__=="__main__":
    main()
