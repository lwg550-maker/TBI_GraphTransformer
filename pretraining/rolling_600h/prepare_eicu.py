"""Prepare the frozen non-TBI eICU cohort for the 600-hour rolling schedule."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from extract_delta import SOURCE, DELTA
from dataset import PREPARED_FORMAT, SEED, PARTS, shard_rng
from order_labels import first_actual, labels as order_labels
from rolling_schedule import (BASE_EICU, CAP_H, CLOCKS, EXTRACTION_H, HORIZON_H,
                              LANDMARKS, LANDMARK_DIVISOR, LOOKBACK_H, MINUTES,
                              PREVIOUS_EXTRACTION_H, SECONDS, SOURCE_SPLITS,
                              eligible_hours, history_length)

MIMIC = (Path(__file__).resolve().parents[1] / 'inputs/early_event_transformer_mortality')
REVIEW = "treatment_course_landmark_review"
SPLIT = SOURCE_SPLITS
HERE = Path(__file__).resolve().parent
BINARY = ("mortality","occurrence")
MASK_ALWAYS = ("intubation_documented", "unplanned_extubation_documented", "invasive_ventilation_stop")
CONTEXT = {}


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def json_read(path):
    return json.loads(path.read_bytes())


def json_write(path, value):
    path.parent.mkdir(parents=True,exist_ok=True)
    partial = path.with_suffix(".pending")
    partial.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+"\n",encoding="utf8")
    partial.replace(path)


def init(root, output_root, previous, source, mimic, supported):
    sys.path.insert(0,str(source))
    sys.path.insert(0,str(mimic))
    sys.path.insert(0,str(mimic/REVIEW))
    from prepare_data import Labels, Moments
    from targets import load_targets
    from window_labels import observed_labels
    from convert_eicu import convert
    pa.set_cpu_count(2)
    pa.set_io_thread_count(2)
    source_roster = source/"data/landmarks_v1/roster.parquet"
    cols = ["stay","person_id","admission","hospital","split","shard","unit_end","hospital_end","unit_status","hospital_status"]
    roster = pd.read_parquet(source_roster,columns=cols)
    roster["end"] = roster[["unit_end","hospital_end"]].min(axis=1).astype("int32")
    known = roster.hospital_status.where(roster.hospital_status.isin(["alive","expired"]))
    concordant = known.groupby([roster.person_id,roster.admission]).transform("nunique").le(1)
    coherent = ~(roster.unit_status.eq("expired") & roster.hospital_status.eq("alive"))
    roster["death"] = np.where(concordant & coherent,known.map({"alive":0.,"expired":1.}),np.nan)
    assert roster.groupby("person_id").split.nunique().max() == 1
    mimic_manifest = json_read(mimic/REVIEW/"private_early/manifest.json")
    vocab = {token:i for i,token in enumerate(mimic_manifest["vocabulary"])}
    specs = load_targets(HERE/"targets.json",mimic_manifest["vocabulary"])
    if len(specs)!=109:
        raise ValueError("Unexpected MIMIC task inventory")
    base = [s for s in specs if s.family in {"physiology","ratio","treatment","mortality"}]
    reader = {}
    for family in DELTA:
        paths = (source/"data/raw78"/family, previous/"source_delta/data/raw78"/family,
                 root/"source_delta/data/raw78"/family)
        if family == "infusion":
            paths += (previous/"source_osmotherapy/data/raw78/infusion",
                      root/"source_osmotherapy/data/raw78/infusion")
        reader[family] = [(path,json_read(path/"manifest.json")["files"]) for path in paths]
    mapping=json_read(source/"data/mapping.json")
    for directory in (previous, root):
        supplement=json_read(directory/"source_osmotherapy/data/landmarks_v1/manifest.json")
        mapping["infusions"].update(supplement["name_map"])
    orders = pd.read_parquet(root/"private_orders/orders.parquet")
    CONTEXT.update(root=output_root, source=source, mimic=mimic, roster=roster, vocab=vocab,
                   specs=specs, base=base, reader=reader, orders=orders, supported=supported,
                   mapping=mapping, convert=convert, Labels=Labels,
                   Moments=Moments, observed_labels=observed_labels)


def read_raw(family, part):
    pieces = []
    for prefix, files in CONTEXT["reader"][family]:
        names = [name for name in files if name.startswith(f"shard={part}/")]
        for name in names:
            if digest(prefix/name)!=files[name]["sha256"]:
                raise ValueError(f"Raw input differs: {family}/{name}")
        if names:
            pieces.append(pd.read_parquet([prefix/name for name in names]))
    if pieces:
        return pd.concat(pieces,ignore_index=True) if len(pieces)>1 else pieces[0]
    prefix,files = CONTEXT["reader"][family][0]
    return pq.ParquetFile(prefix/next(iter(files))).schema_arrow.empty_table().to_pandas()


def tally(table, short, categorical, hours):
    valid = np.isfinite(table)
    return {
        "rows":len(table),"supervised":int(valid.any(axis=1).sum()),"short":int(short.sum()),
        "valid":valid.sum(axis=0).tolist(),"valid_short":valid[short].sum(axis=0).tolist(),
        "positive":(table==1).sum(axis=0).tolist(),
        "pupil":[int((table[:,categorical]==c).sum()) for c in range(3)],
        "by_landmark":np.bincount(hours,minlength=CAP_H+1)[list(LANDMARKS)].tolist(),
    }


def build(part):
    c = CONTEXT
    root = c["root"]
    output = root/"private_rolling"
    receipt = root/"part_reports"/f"{part:02}.json"
    if receipt.exists():
        prior = json_read(receipt)
        if prior["building_sha256"]==digest(Path(__file__)) and all(
            digest(output/name)==value for name,value in prior["files"].items()
        ):
            return prior
        raise ValueError("Existing part has different code or data")
    roster = c["roster"]
    # The prior eICU holdout stays remain outside the new train/validation pool.
    roster = roster[(roster.shard==part) & roster.split.isin(SPLIT.values())].copy().sort_values("stay")
    order_columns = ["family","agent","recorded","start","stop"]
    orders = c["orders"]
    orders = orders[orders.stay.isin(roster.stay)].copy()
    by_stay = {int(key):[tuple(None if pd.isna(v) else v for v in row) for row in data[order_columns].itertuples(index=False,name=None)]
               for key,data in orders.groupby("stay",sort=False)}
    raw = {family:read_raw(family,part) for family in DELTA}
    # Raw data contain the pre-existing frozen holdout. Select only at build time.
    for family,table in raw.items():
        raw[family] = table[table.stay.isin(roster.stay)]
    raw["infusion"]=raw["infusion"].drop_duplicates("row_id")
    events,quality,actual = c["convert"](raw,roster.set_index("stay").end.clip(upper=EXTRACTION_H*MINUTES),
                                         c["mapping"],orders,c["vocab"])
    del raw
    event_stay = events.stay.to_numpy("int64")
    fields = (events.obs.to_numpy("int32")*MINUTES,events.available.to_numpy("int32")*MINUTES,
              events.concept.to_numpy("int16"),events.value.to_numpy("float32"))
    keys = [s.key for s in c["specs"]]
    columns = {key:i for i,key in enumerate(keys)}
    base_columns = np.asarray([columns[s.key] for s in c["base"]],dtype=np.int64)
    core = c["Labels"](c["base"],list(c["vocab"]))
    input_scale,target_scale = c["Moments"](list(c["vocab"])), c["Moments"](keys)
    vis_codes,vis_values = [],[]
    result = {"part":part,"files":{},"max_tokens":{},"counts":{},"concept_counts":{},"eligible_by_landmark":{},
              "quality":dict(quality),"building_sha256":digest(Path(__file__))}
    for split,source_split in SPLIT.items():
        selected = roster[roster.split.eq(source_split)]
        result["eligible_by_landmark"][split] = (selected.end.to_numpy()[:,None] >
                                                  (CLOCKS//MINUTES)[None,:]).sum(axis=0).tolist()
        offsets,window_offsets,landmark_hours = [0],[0],[]
        packed = [[] for _ in fields]
        y,short,held,sampled = [],[],[],[]
        maxima = 0
        rng = shard_rng(SEED,0,part)
        for stay,end_min,death in selected[["stay","end","death"]].itertuples(index=False,name=None):
            end = int(end_min)*MINUTES
            seq = slice(event_stay.searchsorted(stay,side="left"),
                        event_stay.searchsorted(stay,side="right"))
            t,a,tokens,value = (field[seq] for field in fields)
            eligible = eligible_hours(end)
            if not len(eligible):
                raise ValueError("Frozen rosters must be at risk at ICU+6h")
            pick = int(rng.choice(len(eligible)))
            if split=="train":
                chosen=eligible
                sampled.append(window_offsets[-1]+pick)
                visible_at = CLOCKS.searchsorted(np.maximum(t,a),side="left")
                candidate = CLOCKS[np.minimum(visible_at,len(CLOCKS)-1)]
                v = (visible_at<len(CLOCKS)) & (candidate<end) & (candidate-t<=LOOKBACK_H*SECONDS)
                vis_codes.append(tokens[v])
                vis_values.append(value[v])
            else:
                chosen=(eligible[pick],)
                held.append((window_offsets[-1],len(eligible)))
            offsets.append(offsets[-1]+len(t))
            for dest, items in zip(packed,(t,a,tokens,value),strict=True):
                dest.append(items)
            for hour in chosen:
                row=np.full(len(keys),np.nan,np.float32)
                row[base_columns] = core.sample(t,a,tokens,value,end,hour,death)
                clock=hour*SECONDS
                revised = c["observed_labels"](t,a,tokens,clock,end,c["vocab"])
                revised.update(order_labels(by_stay.get(int(stay),()),hour*MINUTES,int(end_min),c["supported"]))
                for family in ("transfusion","osmotherapy"):
                    revised[family+"_new_start"]=first_actual(actual.get(int(stay),{}).get(family),
                                                               hour*MINUTES,int(end_min))
                for name,val in revised.items():
                    if name not in MASK_ALWAYS:
                        row[columns[name]]=val
                y.append(row)
                landmark_hours.append(hour)
                short.append(end < clock+HORIZON_H*SECONDS)
                maxima=max(maxima,history_length(t,a,clock))
            window_offsets.append(len(y))
        table=np.asarray(y,dtype=np.float32)
        short=np.asarray(short,dtype=bool)
        hours=np.asarray(landmark_hours,dtype=np.uint16)
        categorical=columns["pupil_reactivity"]
        result["counts"][split]=tally(table,short,categorical,hours)
        if split=="train":
            result["counts"]["train_epoch0"]=tally(table[sampled],short[sampled],categorical,hours[sampled])
            for i,spec in enumerate(c["specs"]):
                if spec.family in ("physiology","treatment","duration"):
                    target_scale.add_column(i,table[:,i])
        occurred,recorded,concept,value = map(np.concatenate,packed)
        result["concept_counts"][split]=np.bincount(concept,minlength=len(c["vocab"])).tolist()
        result["max_tokens"][split]=maxima
        dest=output/split/f"{part:02}.npz"
        stage=dest.with_suffix(".pending.npz")
        np.savez(stage,stay_key=np.asarray(["eicu:"+str(x) for x in selected.stay]),
                 observed_s=selected.end.to_numpy("int64")*MINUTES,offsets=np.asarray(offsets),
                 occurred=occurred,recorded=recorded,concept=concept,value=value,
                 window_offsets=np.asarray(window_offsets),hours=hours,
                 labels=table,held_index=np.asarray(held,dtype=np.int64))
        stage.replace(dest)
        result["files"][dest.relative_to(output).as_posix()]=digest(dest)
    vc,vv = np.concatenate(vis_codes),np.concatenate(vis_values)
    for i in np.unique(vc):
        input_scale.add_column(int(i),vv[vc==i])
    result["input_scaling"]=input_scale.result()
    result["target_scaling"]=target_scale.result()
    json_write(receipt,result)
    print("prepared shard",part,"max tokens",result["max_tokens"],flush=True)
    return result


def merge_scales(results, key):
    out={}
    for result in results:
        for name,(m,u,sd) in result[key].items():
            if name not in out:
                out[name]=(m,u,m*sd**2)
                continue
            n,v,ss=out[name]
            d=u-v
            out[name]=(n+m,v+d*m/(n+m),ss+m*sd**2+d*d*n*m/(n+m))
    return {name:[n,mean,max(float(np.sqrt(ss/n)),1e-6)] for name,(n,mean,ss) in out.items()}


def finalize(root, mimic, binding, results):
    latest=mimic/REVIEW
    shared=json_read(latest/"private_early/manifest.json")
    manifest = {key:shared[key] for key in ("vocabulary","targets","target_definition_sha256")}
    manifest.update(format=PREPARED_FORMAT, landmarks=list(LANDMARKS), cap_h=CAP_H,
                    horizon_h=HORIZON_H, lookback_h=LOOKBACK_H, extraction_h=EXTRACTION_H,
                    landmark_divisor=LANDMARK_DIVISOR, fixed_validation_seed=SEED)
    aggregates={}
    for split in ("train","train_epoch0","validation"):
        rows=[r["counts"][split] for r in results]
        aggregates[split]={key:np.sum([r[key] for r in rows],axis=0).tolist() for key in rows[0]}
    manifest.update(source="eicu", files={k:v for r in results for k,v in r["files"].items()},
                    data_binding=binding, counts=aggregates,
                    input_scaling=merge_scales(results,"input_scaling"),
                    target_scaling=merge_scales(results,"target_scaling"),
                    max_input_events={s:max(r["max_tokens"][s] for r in results) for s in SPLIT})
    target_rows=[]
    for i,s in enumerate(manifest["targets"]):
        row={key:s[key] for key in ("key","description","family","unit","aggregate")}
        row["eicu_semantics"]=("masked_in_eicu_source" if s["key"] in MASK_ALWAYS else "medication_order_proxy" if s["key"] in
                              {"vasopressor_new_start","vasopressor_continuation_hours"}
                              else "first_actual_record_proxy" if s["key"] in {"transfusion_new_start","osmotherapy_new_start"}
                              else "hospital_discharge_status" if s["family"]=="mortality"
                              else "source_mapped_observation")
        for split,counts in aggregates.items():
            row.update({split+"_windows":counts["rows"],split+"_valid":counts["valid"][i],
                        split+"_masked":counts["rows"]-counts["valid"][i],
                        split+"_short_valid":counts["valid_short"][i],
                        split+"_positive":counts["positive"][i] if s["family"] in BINARY else ""})
        target_rows.append(row)
    (root/"reports").mkdir(exist_ok=True)
    pd.DataFrame(target_rows).to_csv(root/"reports/coverage.csv",index=False,encoding="utf-8-sig")
    mapping = pd.DataFrame({"concept":manifest["vocabulary"], **{split:np.sum(
        [r["concept_counts"][split] for r in results],axis=0) for split in SPLIT}})
    mapping.to_csv(root/"reports/input_coverage.csv",index=False,encoding="utf-8-sig")
    landmark_counts=pd.DataFrame({
        "landmark_h":LANDMARKS,
        "train_candidates":aggregates["train"]["by_landmark"],
        "train_epoch0":aggregates["train_epoch0"]["by_landmark"],
        "validation_candidates":np.sum([r["eligible_by_landmark"]["validation"] for r in results],axis=0),
        "validation_fixed":aggregates["validation"]["by_landmark"],
    })
    landmark_counts.to_csv(root/"reports/landmark_coverage.csv",index=False)
    json_write(root/"private_rolling/manifest.json",manifest)
    quality=Counter()
    for r in results:
        quality.update(r["quality"])
    json_write(root/"reports/preparation.json",{"counts":aggregates,"quality":dict(quality),
               "max_input_events":manifest["max_input_events"],
               "manifest_sha256":digest(root/"private_rolling/manifest.json")})


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root",type=Path,required=True)
    ap.add_argument("--previous-eicu",type=Path,default=BASE_EICU)
    ap.add_argument("--source",type=Path,default=SOURCE)
    ap.add_argument("--mimic",type=Path,default=MIMIC)
    ap.add_argument("--workers",type=int,default=2)
    ap.add_argument("--output-root",type=Path)
    ap.add_argument("--parts",type=int,nargs="+",default=list(range(PARTS)))
    a=ap.parse_args()
    root,source,mimic=(p.resolve() for p in (a.root,a.source,a.mimic))
    previous=a.previous_eicu.resolve()
    output=(a.output_root or root).resolve()
    roster=source/"data/landmarks_v1/roster.parquet"
    r=json_read(roster.with_name("manifest.json"))
    if digest(roster)!=r["files"][roster.name] or not r["disjoint_from_all_excluded_tbi_people"]:
        raise ValueError("eICU roster provenance differs")
    order=root/"private_orders/manifest.json"
    receipt=json_read(order)
    earlier=root/"source_delta/reports/extraction.json"
    delta=json_read(earlier)
    new_mimic=mimic/REVIEW/"private_early/manifest.json"
    target=HERE/"targets.json"
    prior_manifest=previous/"private_early/manifest.json"
    prior_eicu=json_read(prior_manifest)
    if (json_read(new_mimic)["target_definition_sha256"]!=digest(target)
            or prior_eicu["target_definition_sha256"]!=digest(target)):
        raise ValueError("MIMIC target definition differs from reviewed data")
    if (receipt["frozen_roster_sha256"]!=digest(roster) or receipt["extraction_h"]!=EXTRACTION_H
            or receipt["source_splits"]!=list(SPLIT.values())
            or digest(order.with_name("orders.parquet"))!=receipt["files"]["orders.parquet"]):
        raise ValueError("Treatment order cohort or content differs")
    updated_delta={f:digest(root/"source_delta/data/raw78"/f/"manifest.json") for f in DELTA}
    scope=root/"source_delta/data/landmarks_v1/manifest.json"
    source_scope=json_read(scope)
    if delta["manifest_sha256"]!=updated_delta:
        raise ValueError("Extended eICU delta provenance differs")
    if (delta["source_scope_sha256"]!=digest(scope)
            or source_scope["previous_extraction_minute"]!=PREVIOUS_EXTRACTION_H*MINUTES
            or source_scope["extraction_minute"]!=EXTRACTION_H*MINUTES
            or source_scope["frozen_eicu_roster_sha256"]!=digest(roster)
            or source_scope["source_splits"]!=list(SPLIT.values())):
        raise ValueError("The extended extraction scope differs")
    prior={f:digest(source/"data/raw78"/f/"manifest.json") for f in DELTA}
    previous_delta={f:digest(previous/"source_delta/data/raw78"/f/"manifest.json") for f in DELTA}
    previous_supplement=previous/"source_osmotherapy/data/raw78/infusion/manifest.json"
    prior_binding=prior_eicu["data_binding"]
    if (prior_eicu["extraction_h"]!=PREVIOUS_EXTRACTION_H
            or prior_binding["eicu_raw_78h_manifest_sha256"]!=prior
            or prior_binding["eicu_delta_manifest_sha256"]!=previous_delta
            or prior_binding["eicu_frozen_roster_sha256"]!=digest(roster)
            or prior_binding["eicu_osmotherapy_supplement_sha256"]!=digest(previous_supplement)
            or prior_binding["eicu_osmotherapy_names_sha256"]!=digest(previous/"source_osmotherapy/data/landmarks_v1/manifest.json")):
        raise ValueError("Prior 96h extraction does not match the delivered eICU data")
    supplemental=root/"source_osmotherapy/data/landmarks_v1/manifest.json"
    supplement_scope=json_read(supplemental)
    if (supplement_scope["source_roster_sha256"]!=digest(roster)
            or supplement_scope["from_minute_exclusive"]!=PREVIOUS_EXTRACTION_H*MINUTES
            or supplement_scope["horizon_min"]!=EXTRACTION_H*MINUTES):
        raise ValueError("Osmotherapy supplement has a different eICU scope")
    supported=sorted({family for family,agent,n in receipt["orders_by_agent"] if n > 0})
    binding={"eicu_frozen_roster_sha256":digest(roster),"eicu_frozen_roster_manifest_sha256":digest(roster.with_name("manifest.json")),
             "eicu_raw_78h_manifest_sha256":prior,"eicu_source_mapping_sha256":digest(source/"data/mapping.json"),
             "eicu_78_to_96h_manifest_sha256":previous_delta,
             "eicu_96_to_624h_manifest_sha256":updated_delta,"eicu_order_manifest_sha256":digest(order),
             "eicu_previous_prepared_manifest_sha256":digest(prior_manifest),
             "eicu_osmotherapy_supplement_sha256":digest(root/"source_osmotherapy/data/raw78/infusion/manifest.json"),
             "eicu_osmotherapy_names_sha256":digest(supplemental),
             "mimic_target_reference_manifest_sha256":digest(new_mimic),"mimic_targets_sha256":digest(target),
             "shared_label_code_sha256":{
                 "prepare_data.py":digest(mimic/"prepare_data.py"),
                 "targets.py":digest(mimic/REVIEW/"targets.py"),
                 "window_labels.py":digest(mimic/REVIEW/"window_labels.py"),
             },
             "order_families_with_source_evidence":supported,"all_window_masked_from_missing_procedure_source":list(MASK_ALWAYS),
             "excluded_eicu_holdout":r["patient_partitions"]["pretrain_audit"],
             "sources": {name:digest(Path(__file__).with_name(name)) for name in
                         ("prepare_eicu.py","order_labels.py","convert_eicu.py","extract_delta.py","extract_orders.py",
                          "extract_osmotherapy.py","rolling_schedule.py","dataset.py")},
             "original_eicu_mapping_code_sha256":{name:digest(source/name) for name in ("eicu_events.py","source_mapping.py")}}
    binding_path=output/"part_reports/binding.json"
    if binding_path.is_file() and json_read(binding_path)!=binding:
        raise ValueError("Existing data were built from a different input binding")
    if not binding_path.is_file():
        json_write(binding_path,binding)
    for split in SPLIT:
        (output/"private_rolling"/split).mkdir(parents=True,exist_ok=True)
    if not set(a.parts)<=set(range(PARTS)) or len(a.parts)!=len(set(a.parts)):
        raise ValueError("Unexpected part numbers")
    if a.workers==1:
        init(root,output,previous,source,mimic,supported)
        results=[build(part) for part in a.parts]
    else:
        with ProcessPoolExecutor(max_workers=a.workers,initializer=init,initargs=(root,output,previous,source,mimic,supported)) as pool:
            results=list(pool.map(build,a.parts))
    if set(a.parts)==set(range(PARTS)):
        finalize(output,mimic,binding,results)


if __name__=="__main__":
    main()
