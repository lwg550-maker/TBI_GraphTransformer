"""Build deterministic final-landmark labels for the frozen eICU validation partition."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

import prepare_eicu as prep
from rolling_schedule import (BASE_EICU, CAP_H, EXTRACTION_H, MINUTES,
                              SECONDS, SOURCE_SPLITS, history_length)


def build(root, source, mimic, previous, extraction_root):
    prepared = root/"private_rolling"
    manifest = prep.json_read(prepared/"manifest.json")
    audit = prep.json_read(root/"reports/data_audit.json")
    if audit["prepared_manifest_sha256"] != prep.digest(prepared/"manifest.json"):
        raise ValueError("The extended data audit is bound to a different dataset")
    support = set(manifest["data_binding"]["order_families_with_source_evidence"])
    prep.init(extraction_root,root,previous,source,mimic,support)
    c = prep.CONTEXT
    from convert_eicu import first_actual_records
    from order_labels import first_actual, labels as order_labels

    keys = {spec.key:i for i,spec in enumerate(c["specs"])}
    base_columns = [keys[spec.key] for spec in c["base"]]
    labeler = c["Labels"](c["base"],list(c["vocab"]))
    window_start = CAP_H*SECONDS
    roster = c["roster"]
    roster = roster[roster.split.eq(SOURCE_SPLITS["validation"]) & (roster.end > CAP_H * MINUTES)]
    rows = []
    for part, part_roster in roster.groupby("shard",sort=True):
        part = int(part)
        rel = f"validation/{part:02}.npz"
        if prep.digest(prepared/rel) != manifest["files"][rel]:
            raise ValueError("Read-only validation shard differs from its manifest")
        raw = {}
        for family in ("io", "infusion"):
            frame = prep.read_raw(family,part)
            raw[family] = frame[frame.stay.isin(part_roster.stay)]
        raw["infusion"] = raw["infusion"].drop_duplicates("row_id")
        actual, _ = first_actual_records(raw,c["mapping"])
        del raw
        orders = c["orders"]
        orders = orders[orders.stay.isin(part_roster.stay)]
        order_keys = ["family","agent","recorded","start","stop"]
        by_stay = {
            int(stay): [tuple(None if pd.isna(v) else v for v in row)
                        for row in frame[order_keys].itertuples(index=False,name=None)]
            for stay,frame in orders.groupby("stay",sort=False)
        }
        with np.load(prepared/rel,allow_pickle=False) as part_data:
            offsets = part_data["offsets"]
            source_fields = tuple(part_data[k] for k in ("occurred","recorded","concept","value"))
            positions = {key:i for i,key in enumerate(part_data["stay_key"])}
            for stay,end_min,death in part_roster[["stay","end","death"]].itertuples(index=False,name=None):
                key = "eicu:"+str(stay)
                position = positions[key]
                observed = int(end_min)*MINUTES
                assert observed == part_data["observed_s"][position]
                lo,hi = offsets[position:position+2]
                t,a,concept,value = (field[lo:hi] for field in source_fields)
                target = np.full(len(keys),np.nan,dtype=np.float32)
                target[base_columns] = labeler.sample(t,a,concept,value,observed,CAP_H,death)
                revised = c["observed_labels"](t,a,concept,window_start,observed,c["vocab"])
                revised.update(order_labels(by_stay.get(int(stay),()),CAP_H*MINUTES,int(end_min),support))
                for family in ("transfusion","osmotherapy"):
                    record = actual.get(int(stay),{}).get(family)
                    revised[family+"_new_start"] = first_actual(record,CAP_H*MINUTES,int(end_min))
                for target_key,value in revised.items():
                    if target_key not in prep.MASK_ALWAYS:
                        target[keys[target_key]] = value
                rows.append((key,part,position,observed,history_length(t,a,window_start),target))
    assert len(rows) == audit["results"]["validation"]["eligible_stays_at_last_landmark"]
    assert len({row[0] for row in rows}) == len(rows)
    stay_keys, part, position, observed, visible, data = zip(*rows,strict=True)
    values = np.asarray(data,dtype=np.float32)
    short = np.asarray(observed) < EXTRACTION_H*SECONDS
    assert all(not np.isfinite(values[:,keys[k]]).any() for k in prep.MASK_ALWAYS)
    assert not (values[short,keys["pupil_reactivity"]] == 2).any()
    valid = np.isfinite(values)
    out = root/"private_validation_600h"
    out.mkdir(exist_ok=True)
    stage = out/"labels.pending.npz"
    np.savez(stage, stay_key=np.asarray(stay_keys), shard=np.asarray(part,dtype=np.uint8),
             stay_index=np.asarray(position,dtype=np.int64), observed_s=np.asarray(observed,dtype=np.int64),
             hours=np.full(len(rows),CAP_H,dtype=np.uint16),input_events=np.asarray(visible,dtype=np.int64),
             labels=values)
    stage.replace(out/"labels.npz")
    summary = {
        "status":"passed","source":"eicu","split":"validation","landmark_h":CAP_H,
        "prepared_manifest_sha256":audit["prepared_manifest_sha256"],
        "target_definition_sha256":manifest["target_definition_sha256"],
        "label_file":"labels.npz","label_file_sha256":prep.digest(out/"labels.npz"),
        "base_shard_sha256":{f"validation/{p:02}.npz":manifest["files"][f"validation/{p:02}.npz"] for p in sorted(set(part))},
        "windows":len(rows),"supervised_windows":int(valid.any(axis=1).sum()),
        "short_windows":int(short.sum()),"full_windows":int((~short).sum()),
    }
    count_rows = []
    for i,spec in enumerate(c["specs"]):
        count_rows.append({
            "key":spec.key,"description":spec.description,"windows":len(rows),
            "valid":int(valid[:,i].sum()),"masked":int((~valid[:,i]).sum()),
            "positive":int((values[:,i] == 1).sum()) if spec.family in prep.BINARY else "",
        })
    pd.DataFrame(count_rows).to_csv(root/"reports/validation_600h_coverage.csv",index=False,encoding="utf-8-sig")
    prep.json_write(out/"manifest.json",summary)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,required=True)
    parser.add_argument("--source",type=Path,default=prep.SOURCE)
    parser.add_argument("--mimic",type=Path,default=prep.MIMIC)
    parser.add_argument("--previous-eicu",type=Path,default=BASE_EICU)
    parser.add_argument("--extraction-root",type=Path)
    args = parser.parse_args()
    print(json.dumps(build(args.root,args.source,args.mimic,args.previous_eicu,
                           args.extraction_root or args.root),indent=2))


if __name__=="__main__":
    main()
