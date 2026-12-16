"""Exercise the aligned eICU reader and the existing GNN weights without updating them."""
import argparse
from io import BytesIO
import json
from pathlib import Path
import sys
from zipfile import ZipFile

import numpy as np
import torch

from aligned_data import BASE, CHECKPOINT_ARCHIVE, GNN_ROOT, EicuGnnData
from build_alignment import read_checkpoint_contract, save_json
from probe_sources import digest


def read_model(data):
    contract, receipt = read_checkpoint_contract()
    if (contract["vocabulary"] != data.vocabulary or contract["scaling"] != data.scaling
            or receipt["checkpoint_sha256"] != data.manifest["source_checkpoint_sha256"]):
        raise ValueError("The loaded GNN input contract differs")
    sys.path[:0] = [str(GNN_ROOT), str(GNN_ROOT.parent / "organ_gnn_hospital_mortality")]
    from aux_train import MortalityGNN
    from model import load_ontology

    vocab, index, edges = load_ontology()
    if vocab != data.vocabulary or index.tolist() != contract["organ_index"] or edges.tolist() != contract["adjacency"]:
        raise ValueError("The original organ graph differs")
    model = MortalityGNN(index, edges, **contract["config"])
    model.mortality = torch.nn.Linear(contract["embedding_width"], 1)
    with ZipFile(CHECKPOINT_ARCHIVE) as archive:
        payload = archive.read(receipt["checkpoint"])
    saved = torch.load(BytesIO(payload), map_location="cpu", weights_only=True)
    model.load_state_dict(saved["state"], strict=True)
    return model.eval()


def check_batch(data, model, samples):
    from aux_train import batch_terms
    from model import pack_windows

    device = torch.device("cpu")
    with torch.inference_mode():
        vectors = model.encode(*pack_windows([(row[0], row[1], row[6]) for row in samples], device))
        terms, scores, _ = batch_terms(model, samples, device, validation=True)
    if vectors.shape != (len(samples), 128) or not torch.isfinite(vectors).all():
        raise ValueError("Invalid 128-dimensional GNN encoding")
    if not torch.isfinite(torch.stack(terms)).all() or not torch.isfinite(scores).all():
        raise ValueError("The original joint loss failed on the aligned format")
    for i, row in enumerate(samples):
        ids, fields, positive, mask, numeric, ratio, hour, _, _ = row
        if (fields.shape != (len(ids), 4) or np.min(fields[:, :2], initial=0.0) < 0
                or np.max(fields[:, :2], initial=0.0) > 1 or len(numeric) != 100 or len(ratio) != 4
                or positive.shape != mask.shape or (positive[~mask] != 0).any()
                or hour not in data.base["landmarks"]):
            raise ValueError(f"Invalid event history or original supervision at sample {i}")
    return {"windows": len(samples), "embedding_shape": list(vectors.shape),
            "landmarks_h": [row[6] for row in samples], "visible_events": [len(row[0]) for row in samples],
            "valid_mortality": int(terms[-1]), "valid_event_counts": [int(terms[pos]) for pos in (1, 3, 5)]}


def latest_landmark(data):
    folder = BASE.parent / "private_validation_600h"
    manifest = json.loads((folder / "manifest.json").read_bytes())
    path = folder / manifest["label_file"]
    if (manifest["prepared_manifest_sha256"] != data.manifest["base_manifest_sha256"]
            or manifest["label_file_sha256"] != digest(path)):
        raise ValueError("Existing eICU 600h supplemental labels changed")
    with np.load(path, allow_pickle=False) as frozen:
        part = int(frozen["shard"][0])
        i = int(frozen["stay_index"][0])
        hour = int(frozen["hours"][0])
        outcome = float(frozen["labels"][0, data.death_column])
        stay = str(frozen["stay_key"][0])
    shard = data.shard("validation", part)
    if f"eicu:{shard.stays[i]}" != stay or hour != 600:
        raise ValueError("The 600-hour window changed stays")
    return data.sample_at(shard, i, hour, outcome)


def check_supplement(data, model):
    if not data.supplements:
        return {}
    clocks = np.array(data.base["landmarks"], dtype=np.int64) * 3600
    wanted = {int(code) for item in data.supplements.values() for code in item[2]}
    checked = {}
    for (split, part), roster in data.parts.items():
        if split != "train":
            continue
        matches = []
        for i, row in enumerate(roster.itertuples(index=False)):
            records = data.supplements.get(int(row.stay))
            if records is None:
                continue
            end = min(row.unit_end, row.hospital_end) * 60
            for t, a, code in zip(*records[:3], strict=True):
                if code not in wanted:
                    continue
                j = int(clocks.searchsorted(a, side="left"))
                if j < len(clocks) and clocks[j] < end and clocks[j] - t <= data.original.LOOKBACK_H * 3600:
                    matches.append((i, code, int(clocks[j] // 3600)))
                    wanted.remove(code)
        if matches:
            shard = data.shard(split, part)
            for i, code, hour in matches:
                row = int(shard.window_offsets[i]) + data.base["landmarks"].index(hour)
                sample = data.sample(shard, i, row)
                if sample[6] != hour or code + 2 not in sample[0]:
                    raise ValueError("A supplemental event did not reach its eligible GNN input")
                checked[data.vocabulary[code]] = check_batch(data, model, [sample])
        if not wanted:
            break
    if wanted:
        raise ValueError("A supplemental concept could not be checked in an eligible training input")
    return checked


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepared", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(2)
    data = EicuGnnData(args.prepared)
    model = read_model(data)
    seed = data.manifest["fixed_validation_seed"]
    result = {"status": "passed", "manifest_sha256": data.manifest_digest, "device": "cpu",
              "fixed_validation": check_batch(data, model, next(data.iter_batches("validation", 0, seed))),
              "first_train_epoch": check_batch(data, model, next(data.iter_batches("train", 0, seed))),
              "last_landmark": check_batch(data, model, [latest_landmark(data)]),
              "added_concepts": check_supplement(data, model)}
    if args.output:
        save_json(args.output, result)
    print(json.dumps(result, ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    main()
