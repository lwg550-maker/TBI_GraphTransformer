"""Extract only eICU observations newly eligible when extending 96h to 624h."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import sys
import json
from pathlib import Path

import pandas as pd
import pyarrow as pa
from rolling_schedule import EXTRACTION_H, MINUTES, PREVIOUS_EXTRACTION_H, ROSTER_EXPORT_H, SOURCE_SPLITS

SOURCE = (Path(__file__).resolve().parents[1] / 'inputs/landmarks')
EXTRACTION_MIN = EXTRACTION_H * MINUTES
OLD_MIN = PREVIOUS_EXTRACTION_H * MINUTES
DELTA = {
    "periodic": "v.observationoffset > {cut}",
    "aperiodic": "v.observationoffset > {cut}",
    "infusion": "x.infusionoffset > {cut}",
    "lab": "greatest(x.labresultoffset,x.labresultrevisedoffset) > {cut}",
    "nurse": "greatest(n.nursingchartoffset,n.nursingchartentryoffset) > {cut}",
    "pupils": "greatest(n.nurseassessoffset,n.nurseassessentryoffset) > {cut}",
    "respiratory": "greatest(r.respchartoffset,r.respchartentryoffset) > {cut}",
    "io": "greatest(x.intakeoutputoffset,x.intakeoutputentryoffset) > {cut}",
    "ventilation": ("r.respcarestatusoffset > {cut} OR NOT "
                    "(coalesce(r.ventstartoffset BETWEEN 0 AND {cut},false) OR "
                    "coalesce(r.ventendoffset BETWEEN 0 AND {cut},false))"),
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--source", type=Path, default=SOURCE)
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    root = args.root.resolve()
    src = args.source.resolve()
    sys.path.insert(0, str(src))
    import event_io as extract
    from prepare_landmarks import digest, write_json
    pa.set_cpu_count(4)
    pa.set_io_thread_count(2)
    manifests = src / "data" / "landmarks_v1"
    original = json.loads((manifests / "manifest.json").read_bytes())
    if (not original["disjoint_from_all_excluded_tbi_people"]
            or digest(manifests / "roster.parquet") != original["files"]["roster.parquet"]):
        raise ValueError("Cohort receipt differs")
    mapping = extract.load_config()
    study = pd.read_parquet(manifests / "roster.parquet",
                            columns=["stay", "shard", "unit_end", "hospital_end", "through_minute", "split"])
    observed = study[["unit_end", "hospital_end"]].min(axis=1)
    if not study.through_minute.eq(observed.clip(upper=ROSTER_EXPORT_H * MINUTES)).all():
        raise ValueError("Frozen roster extraction scope differs")
    study["through_minute"] = observed.clip(upper=EXTRACTION_MIN).astype(int)
    study = study[(study.through_minute > OLD_MIN) & study.split.isin(SOURCE_SPLITS.values())]
    dest = root / "source_delta"
    for name in ("reports", "sql", "data/landmarks_v1"):
        (dest / name).mkdir(parents=True, exist_ok=True)
    write_json(dest / "data/landmarks_v1/manifest.json", {
        "frozen_eicu_cohort_sha256": digest(manifests / "manifest.json"),
        "frozen_eicu_roster_sha256": original["files"]["roster.parquet"],
        "source_delta_script_sha256": digest(__file__),
        "previous_extraction_minute": OLD_MIN,
        "extraction_minute": EXTRACTION_MIN,
        "source_splits": list(SOURCE_SPLITS.values()),
        "eligible_extended_stays": len(study),
    })
    queries = {}
    for family, condition in DELTA.items():
        path = f"extract_{family}.sql"
        query = extract.sql(path) + "\nAND (" + condition.format(cut=OLD_MIN) + ")\n"
        file = dest / "sql" / path
        file.write_text(query, encoding="utf-8")
        queries[path] = query
    extract.ROOT, extract.DATA, extract.sql = dest, dest / "data", queries.__getitem__
    extract.CFG = src / "data/mapping.json"
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        receipts = list(pool.map(lambda family: extract.extract(study, mapping, family), DELTA))
    write_json(dest / "reports/extraction.json", {
        "status": "complete",
        "read_only": True,
        "source_scope_sha256": digest(dest / "data/landmarks_v1/manifest.json"),
        "rows": {r["source_family"]: r["rows"] for r in receipts},
        "manifest_sha256": {f: digest(dest / "data/raw78" / f / "manifest.json") for f in DELTA},
    })


if __name__ == "__main__":
    main()
