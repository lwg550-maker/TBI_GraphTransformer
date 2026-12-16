"""Validate the new data with the common rolling trainer and shared scalars."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np

from prepare_eicu import digest, json_read, json_write
from rolling_schedule import CAP_H, EXTRACTION_H, SECONDS

TRAINER = (Path(__file__).resolve().parents[1] / 'inputs/rolling_event_transformer_mortality')


def apply_shared_scaling(data, scaling):
    normalizers = scaling["input_scaling"]
    for i, name in enumerate(data.vocabulary):
        _, data.means[i], data.sds[i] = normalizers.get(name,(0,0,np.nan))
    target = scaling["target_scaling"]
    rows = [(i,target[spec["key"]]) for i,spec in enumerate(data.target_specs)
            if spec["key"] in target and spec["family"] in {"physiology","treatment","duration"}]
    data.regression = np.asarray([i for i,_ in rows],dtype=np.int64)
    data.target_mean = np.asarray([value[1] for _,value in rows])
    data.target_sd = np.asarray([value[2] for _,value in rows])


def prepare_window(data, region_file, stay, hour, target, fields_at):
    with np.load(data.prepared/region_file,allow_pickle=False) as shard:
        region = slice(*shard["offsets"][stay:stay+2])
        ids, fields = fields_at(
            *(shard[k][region] for k in ("occurred","recorded","concept","value")),
            hour * SECONDS, data.means, data.sds
        )
    target = target.copy()
    target[data.regression] = np.clip(
        (target[data.regression]-data.target_mean)/data.target_sd,-20,20)
    return ids,fields,hour,target


def read_window(data, location, fields_at):
    with np.load(data.prepared/location["shard"],allow_pickle=False) as shard:
        stay, row = location["stay_index"], location["label_row"]
        offsets = shard["window_offsets"]
        assert offsets[stay] <= row < offsets[stay+1]
        hour = int(shard["hours"][row])
        target = shard["labels"][row]
    assert hour == location["landmark_h"]
    return prepare_window(data,location["shard"],stay,hour,target,fields_at)


def read_last_validation(data, root, fields_at):
    directory = root/"private_validation_600h"
    receipt = json_read(directory/"manifest.json")
    assert receipt["prepared_manifest_sha256"] == data.manifest_digest
    assert receipt["target_definition_sha256"] == data.manifest["target_definition_sha256"]
    path = directory/receipt["label_file"]
    assert digest(path) == receipt["label_file_sha256"]
    with np.load(path,allow_pickle=False) as shard:
        all_targets = shard["labels"]
        assert len(all_targets) == receipt["windows"] and (shard["hours"] == CAP_H).all()
        row = int(np.flatnonzero(np.isfinite(all_targets).any(axis=1))[0])
        part = f"validation/{shard['shard'][row]:02}.npz"
        assert receipt["base_shard_sha256"][part] == data.manifest["files"][part]
        stay = int(shard["stay_index"][row])
        batch_row = prepare_window(data,part,stay,CAP_H,all_targets[row],fields_at)
        assert len(batch_row[0]) == shard["input_events"][row]
    return batch_row


def find_last_window(prepared, split, duration_h):
    for f in sorted((prepared/split).glob("*.npz")):
        with np.load(f,allow_pickle=False) as shard:
            rows = np.flatnonzero(shard["hours"] == CAP_H)
            if not len(rows):
                continue
            offsets = shard["window_offsets"]
            stays = offsets.searchsorted(rows,side="right") - 1
            for row,stay in zip(rows,stays,strict=True):
                if shard["observed_s"][stay] > duration_h * SECONDS and np.isfinite(shard["labels"][row]).any():
                    return {"shard":f.relative_to(prepared).as_posix(),"stay_index":int(stay),
                            "label_row":int(row),"landmark_h":CAP_H}
    raise ValueError("No supervised final landmark with the requested observation length")


def verify(root, trainer, mimic_prepared):
    import torch
    trainer_digest = digest(trainer/"train_rolling.py")
    sys.path.insert(0,str(trainer))
    from dataset import RollingData, fields_at
    from train_rolling import prepare, objective, batch_terms, pack_windows
    eicu_path = root/"private_rolling"
    model, eicu, device, binding = prepare(eicu_path,trainer/"training.json")
    mimic = RollingData(mimic_prepared)
    stats = json_read(root/"reports/joint_scaling.json")
    assert stats["data_manifests_sha256"] == {
        "mimic":mimic.manifest_digest,"eicu":eicu.manifest_digest
    }
    assert model is not None and device.type == "cuda"
    assert mimic.target_specs == eicu.target_specs and mimic.vocabulary == eicu.vocabulary
    for data in (mimic,eicu):
        apply_shared_scaling(data,stats)
    audit = json_read(root/"reports/data_audit.json")
    assert audit["prepared_manifest_sha256"] == eicu.manifest_digest

    split_batches = [next(data.iter_batches("train",0,binding["seed"],**binding["batch"]))
                     for data in (mimic,eicu)]
    mixed = split_batches[0][:2] + split_batches[1][:2]

    def backward(batch):
        model.zero_grad(set_to_none=True)
        loss = objective(batch_terms(model,batch,device),binding)
        assert loss is not None and torch.isfinite(loss)
        loss.backward()
        assert any(params.grad is not None for params in model.parameters())
        assert all(torch.isfinite(params.grad).all() for params in model.parameters() if params.grad is not None)

    backward(mixed)
    with torch.no_grad():
        z = model.encode(*pack_windows([row[:3] for row in mixed],device))
    assert z.shape == (len(mixed),128) and torch.isfinite(z).all()

    late_location = find_last_window(eicu_path,"train",EXTRACTION_H)
    late = read_window(eicu,late_location,fields_at)
    assert late[2] == CAP_H
    if len(late[0]):
        assert np.all((late[1][:,:2] >= 0) & (late[1][:,:2] <= 1))
    backward([late])

    validation = read_last_validation(eicu,root,fields_at)
    with torch.no_grad():
        terms = batch_terms(model,[validation],device,validation=True)
    assert terms[0] and all(torch.isfinite(value) for value in terms[0].values())

    longest = read_window(eicu,audit["results"]["train"]["longest_location"],fields_at)
    assert len(longest[0]) == eicu.manifest["max_input_events"]["train"]
    model.zero_grad(set_to_none=True)
    torch.cuda.reset_peak_memory_stats()
    backward([longest])
    assert trainer_digest == digest(trainer/"train_rolling.py")
    return {
        "status":"passed","device":torch.cuda.get_device_name(device),
        "eicu_manifest_sha256":eicu.manifest_digest,"mimic_manifest_sha256":mimic.manifest_digest,
        "joint_scaling_sha256":digest(root/"reports/joint_scaling.json"),
        "rolling_trainer_sha256":trainer_digest,"mixed_batch_windows":len(mixed),
        "checked_final_landmark_h":late[2],"checked_final_landmark_input_events":len(late[0]),
        "checked_supplemental_validation_h":validation[2],
        "embedding_width":128,"longest_eicu_window_events":len(longest[0]),
        "peak_longest_allocated_mib":round(torch.cuda.max_memory_allocated()/2**20,1),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,required=True)
    parser.add_argument("--trainer",type=Path,default=TRAINER)
    parser.add_argument("--mimic-prepared",type=Path)
    parser.add_argument("--report",type=Path)
    args = parser.parse_args()
    result = verify(args.root,args.trainer,args.mimic_prepared or args.trainer/"private_rolling")
    if args.report:
        json_write(args.report,result)
    print(json.dumps(result,indent=2))


if __name__=="__main__":
    main()
