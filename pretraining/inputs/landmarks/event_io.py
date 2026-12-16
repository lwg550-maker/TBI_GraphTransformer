
"""Stream a complete, scoped eICU event extract to partitioned local Parquet."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import time

import pandas as pd
import pyarrow as pa
import pyarrow.csv as ac
import pyarrow.dataset as ds
import pyarrow.parquet as pq
from psycopg import ClientCursor

from prepare_landmarks import ROOT, DATA, connect, digest, ensure_readonly, sql, write_json
from source_mapping import create_contract

CFG = DATA / "mapping.json"
FAMILIES = ("periodic","aperiodic","lab","nurse","pupils","respiratory","ventilation","infusion","io")
FIELD_TYPES = {
    "stay": pa.int32(), "shard": pa.int16(), "obs": pa.int32(), "available": pa.int32(), "row_id": pa.int64(),
    "temperature": pa.float64(), "hr": pa.int32(), "spo2": pa.int32(), "rr": pa.int32(), "sbp": pa.float64(),
    "dbp": pa.float64(), "map": pa.float64(), "value": pa.float64(), "lab_type": pa.int16(),
    "start_min": pa.int32(), "stop_min": pa.int32(),
    **{name:pa.string() for name in ("name","category","label","side","unit_system","unit_interface",
                                     "raw_value","airway","drug_rate","volume_rate","weight","path")}
}
SCOPE = """WITH scope AS MATERIALIZED (
  SELECT stay, through, shard
  FROM unnest(%(stay)s::integer[], %(through)s::integer[], %(shard)s::smallint[]) AS x(stay,through,shard)
)
"""
PARTITION = ds.partitioning(pa.schema([("shard", pa.int16())]), flavor="hive")

def load_config():
    if not CFG.is_file():
        return create_contract()
    value = json.loads(CFG.read_text(encoding="utf8"))
    for family, sha in value["catalog_hashes"].items():
        if digest(ROOT / "reports" / f"catalog_{family}.csv") != sha:
            raise ValueError("A source catalog changed after mapping")
    return value

def extract(study, mapping, family):
    start = time.monotonic()
    psql = shutil.which("psql.exe") or shutil.which("psql")
    if not psql:
        raise FileNotFoundError("The local PostgreSQL psql client is unavailable")
    out = DATA / "raw78" / family
    stage = DATA / "raw78" / (family + ".partial")
    dependence = {"cohort_sha256": digest(DATA / "landmarks_v1/manifest.json"), "mapping_sha256":digest(CFG),
                  "query_sha256":digest(ROOT / "sql" / f"extract_{family}.sql"),
                  "extractor_sha256":digest(Path(__file__))}
    if out.is_dir():
        manifest = json.loads((out / "manifest.json").read_text(encoding="utf8"))
        if manifest["dependencies"] != dependence:
            raise ValueError("Existing extract uses another cohort or query: " + family)
        for rel,file in manifest["files"].items():
            if digest(out / rel) != file["sha256"]:
                raise ValueError("Existing extract damaged: " + family)
        return manifest
    if stage.exists():
        raise FileExistsError(f"Prior incomplete extraction in {stage}")
    timing = "SET LOCAL statement_timeout='20min'; SET LOCAL work_mem='96MB';"
    data = {k:study[k].astype(int).tolist() for k in ("stay","shard")}
    data["through"] = study.through_minute.astype(int).tolist()
    data.update({k:list(mapping[k]) for k in ("labs","respiratory","infusions","io_paths")})
    # Bind SQL on the client so psql can stream COPY output without exposing
    # connection credentials in the argv or persisting patient keys as SQL.
    with connect("eicu") as con, ClientCursor(con) as cur:
        database = ensure_readonly(con)
        options = {**os.environ, "PGCLIENTENCODING":"UTF8",
                   "PGHOST":con.info.host, "PGPORT":str(con.info.port), "PGUSER":con.info.user,
                   "PGDATABASE":database, "PGPASSWORD":con.info.password,
                   "PGOPTIONS":"-c default_transaction_read_only=on -c lock_timeout=10000"}
        query = cur.mogrify(SCOPE + sql(f"extract_{family}.sql"), data)
    stage.mkdir(parents=True)
    print(f"extracting {family}", flush=True)
    log = ROOT / "reports" / f"extract_{family}.stderr"
    with tempfile.TemporaryFile(dir=DATA) as script, log.open("wb") as errors:
        script.write(("BEGIN READ ONLY;\n" + timing + "\nCOPY (" + query +
                      ") TO STDOUT WITH (FORMAT csv, HEADER true);\nCOMMIT;\n").encode("utf8"))
        script.seek(0)
        with subprocess.Popen([psql,"-X","-q","-w","-v","ON_ERROR_STOP=1","-f","-"],
                              stdin=script,stdout=subprocess.PIPE,stderr=errors,env=options,
                              creationflags=getattr(subprocess,"CREATE_NO_WINDOW",0)) as proc:
            try:
                batches = ac.open_csv(proc.stdout, read_options=ac.ReadOptions(block_size=16*1024*1024),
                                      parse_options=ac.ParseOptions(newlines_in_values=True),
                                      convert_options=ac.ConvertOptions(column_types=FIELD_TYPES,strings_can_be_null=True))
                ds.write_dataset(batches,str(stage),format="parquet",partitioning=PARTITION,
                                 max_open_files=64,max_rows_per_file=1500000,min_rows_per_group=65536,max_rows_per_group=131072)
            except Exception:
                proc.terminate()
                raise
            if proc.wait() != 0:
                raise RuntimeError(f"{family} COPY failed, see {log}")
    files = {}
    for p in sorted(stage.rglob("*.parquet")):
        records = pq.ParquetFile(p).metadata.num_rows
        files[p.relative_to(stage).as_posix()] = {"rows":records, "bytes":p.stat().st_size, "sha256":digest(p)}
    if not files:
        raise ValueError("Extraction yielded no data for " + family)
    receipt = {"source_family":family,"database":database,"read_only":True,"dependencies":dependence,
               "rows":sum(f["rows"] for f in files.values()),"bytes":sum(f["bytes"] for f in files.values()),
               "files":files,"wall_seconds":round(time.monotonic()-start,2)}
    write_json(stage / "manifest.json", receipt)
    stage.rename(out)
    print(f"{family}: {receipt['rows']:,} rows in {receipt['wall_seconds']:.1f}s",flush=True)
    return receipt

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--families",nargs="+",default=FAMILIES,choices=FAMILIES)
    parser.add_argument("--workers",type=int,default=2)
    a=parser.parse_args()
    pa.set_cpu_count(3)
    pa.set_io_thread_count(2)
    roster=DATA / "landmarks_v1/roster.parquet"
    m=json.loads((roster.parent / "manifest.json").read_text(encoding="utf8"))
    if digest(roster)!=m["files"][roster.name]:
        raise ValueError("Cohort receipt changed")
    df=pd.read_parquet(roster,columns=["stay","through_minute","shard"])
    mapping=load_config()
    with ThreadPoolExecutor(max_workers=a.workers) as pool:
        tasks=[pool.submit(extract,df,mapping,f) for f in a.families]
        for future in as_completed(tasks):
            future.result()
    rows=[]
    for family in FAMILIES:
        r=DATA / "raw78" / family / "manifest.json"
        if r.is_file():
            obj=json.loads(r.read_text(encoding="utf8"))
            rows.append({k:obj[k] for k in ("source_family","rows","bytes","wall_seconds")})
    pd.DataFrame(rows).to_csv(ROOT/"reports/extraction_volume.csv",index=False)
    write_json(ROOT/"reports/raw_extraction.json",{"complete":len(rows)==len(FAMILIES),"sources":rows,
               "total_rows":sum(item["rows"] for item in rows),"manifest_sha256":{
                   f:digest(DATA / "raw78" / f / "manifest.json") for f in FAMILIES if (DATA / "raw78" / f / "manifest.json").exists()},
               "completed_utc":datetime.now(timezone.utc).isoformat()})

if __name__ == "__main__":
    main()
