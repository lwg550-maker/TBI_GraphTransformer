"""Bind new eICU supplemental events to the original GNN and verify the frozen cohort."""
import argparse
from collections import defaultdict
import csv
from hashlib import sha256
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from aligned_data import (BASE, BASE_SHA, CHECKPOINT_ARCHIVE, CHECKPOINT_ARCHIVE_SHA, FORMAT, GNN_DATA_SHA,
                          GNN_ROOT, PARTITIONS, PROXY_CONCEPTS, Shard, load_base, load_original_data,
                          load_supplements, roster_parts)
from probe_sources import SOURCE, digest, frozen_roster


def read_checkpoint_contract():
    if digest(CHECKPOINT_ARCHIVE) != CHECKPOINT_ARCHIVE_SHA:
        raise ValueError("The requested epoch-60 GNN archive changed")
    with ZipFile(CHECKPOINT_ARCHIVE) as backup:
        manifest = json.loads(backup.read("manifest.json"))
        binding = json.loads(backup.read("runs/joint_seed20260926/run.json"))
        checkpoint = backup.read(manifest["checkpoint"])
    contract = binding["contract"]
    if (sha256(checkpoint).hexdigest() != manifest["checkpoint_sha256"]
            or manifest["final_epoch"] != 60 or contract["arm"] != "organ_attention_gnn"
            or manifest["steps"] != 115498 or contract["embedding_width"] != 128
            or contract["ontology_sha256"] != digest(GNN_ROOT / "assets/ontology.json")):
        raise ValueError("The backup does not describe the requested organ GNN")
    return contract, manifest


def count_by_hospital(shard, width, hospital_codes, drop):
    original = shard.events[2]
    if not np.logical_and(original >= 0, original < width).all():
        raise ValueError("Historic concept outside the original GNN dictionary")
    ordinal = np.asarray([hospital_codes[hospital] for hospital in shard.hospitals], dtype=np.int32)
    cells = np.repeat(ordinal, np.diff(shard.offsets))
    flat = cells * width + original
    totals = np.bincount(flat, minlength=len(hospital_codes) * width).reshape(-1, width)
    totals[:, drop] = 0
    return np.bincount(original, minlength=width), totals


def audit(base, roster, original, vocabulary, supplement, drop):
    groups = roster_parts(roster)
    hospitals = sorted(int(key) for key in roster.hospital.unique())
    hospital_codes = {key: i for i, key in enumerate(hospitals)}
    width = len(vocabulary)
    death_column = next(i for i, row in enumerate(base["targets"]) if row["key"] == "hospital_mortality")
    before, after, summary = {}, {}, {}
    for split, source in PARTITIONS.items():
        before[split] = np.zeros(width, dtype=np.int64)
        after[split] = np.zeros((len(hospitals), width), dtype=np.int64)
        stats = defaultdict(int)
        for part in range(original.PARTS):
            key = f"{split}/{part:02d}.npz"
            if digest(BASE / key) != base["files"][key]:
                raise ValueError(f"Frozen base shard changed: {key}")
            shard = Shard(split, part, base, groups[(split, part)], death_column)
            eligible = np.searchsorted(np.asarray(base["landmarks"], dtype=np.int64) * 3600,
                                       shard.end, side="left")
            if split == "train":
                if not np.array_equal(np.diff(shard.window_offsets), eligible):
                    raise ValueError("Train landmark counts differ from the frozen risk sets")
                expected_hours = np.broadcast_to(np.asarray(base["landmarks"]), (len(shard.stays), len(base["landmarks"])))
                if not np.array_equal(shard.hours, expected_hours[np.arange(len(base["landmarks"])) < eligible[:, None]]):
                    raise ValueError("Train landmark order differs")
            elif not np.array_equal(shard.held[:, 1], eligible):
                raise ValueError("The fixed validation sampling frame differs")
            if (np.repeat(shard.end, np.diff(shard.window_offsets)) <= shard.hours.astype(np.int64) * 3600).any():
                raise ValueError("A window starts after ICU observation ends")
            raw, reused = count_by_hospital(shard, width, hospital_codes, drop)
            before[split] += raw
            after[split] += reused
            stats["stays"] += len(shard.stays)
            stats["windows"] += len(shard.hours)
            valid = np.isfinite(shard.death)
            stats["mortality_valid"] += int(valid.sum())
            stats["mortality_positive"] += int((shard.death[valid] == 1).sum())
            stats["mortality_valid_short"] += int((valid & (
                np.repeat(shard.end, np.diff(shard.window_offsets)) <
                (shard.hours.astype(np.int64) + original.HORIZON_H) * 3600)).sum())
        stats["patients"] = int(roster.loc[roster.split.eq(source), "person_id"].nunique())
        summary[split] = dict(stats)
        print(f"Verified {split} source: {stats['stays']} stays, {stats['windows']} frozen windows.", flush=True)

    added = {split: np.zeros(width, dtype=np.int64) for split in PARTITIONS}
    if not supplement.empty:
        joined = supplement.merge(roster[["stay", "hospital", "split"]], validate="many_to_one", on="stay")
        if len(joined) != len(supplement):
            raise ValueError("A supplement escaped the frozen eICU roster")
        for (source, hospital), rows in joined.groupby(["split", "hospital"]):
            split = next(key for key, name in PARTITIONS.items() if name == source)
            counts = np.bincount(rows.concept.to_numpy(dtype=np.int64), minlength=width)
            overlap = (counts > 0) & (before[split] > 0) & ~drop
            if overlap.any():
                raise ValueError("A supplement repeats an already supported base concept")
            added[split] += counts
            after[split][hospital_codes[hospital]] += counts
    scoped = {str(hospital): [name for name, valid in zip(vocabulary, after["train"][i] > 0, strict=True) if valid]
              for i, hospital in enumerate(hospitals)}
    records = []
    for index, name in enumerate(vocabulary):
        entry = {"concept": name}
        for split in PARTITIONS:
            entry.update({f"{split}_source": int(before[split][index]),
                          f"{split}_reused": int(np.sum(after[split][:, index]) - added[split][index]),
                          f"{split}_supplement": int(added[split][index]),
                          f"{split}_supported_hospitals": int((after[split][:, index] > 0).sum())})
        records.append(entry)
    return summary, scoped, records


def save_json(path, value):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="New directory with a completed supplement")
    args = parser.parse_args()
    root = args.output.resolve(strict=True)
    if root == BASE.resolve() or root.is_relative_to(BASE.resolve()) or (root / "manifest.json").exists():
        raise ValueError("Use an independent directory for the new data artifact")
    original = load_original_data()
    base = load_base(original)
    contract, checkpoint = read_checkpoint_contract()
    vocabulary = contract["vocabulary"]
    if (vocabulary != base["vocabulary"] or contract["training_landmarks_h"] != base["landmarks"]
            or contract["lookback_h"] != base["lookback_h"] or contract["extraction_cap_h"] != base["extraction_h"]
            or contract["landmark_input"]["divisor"] != base["landmark_divisor"]
            or contract["prediction_horizon_h"] != base["horizon_h"]):
        raise ValueError("The existing GNN temporal or event contract differs")
    roster = frozen_roster()
    supplement_path = root / "supplement.parquet"
    supplement_sha = digest(supplement_path)
    supplement_receipt = json.loads((root / "supplement_manifest.json").read_bytes())
    if supplement_receipt["sha256"] != supplement_sha or supplement_receipt["eicu_base_sha256"] != BASE_SHA:
        raise ValueError("Supplement lineage differs")
    _, supplement = load_supplements(supplement_path, roster, vocabulary)
    drop = np.isin(vocabulary, PROXY_CONCEPTS)
    summary, support, counts = audit(base, roster, original, vocabulary, supplement, drop)
    for split in PARTITIONS:
        expected = base["counts"][split]["rows"]
        if summary[split]["windows"] != expected:
            raise ValueError(f"{split} members or windows were lost")
    with (root / "concept_coverage.csv").open("x", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(counts[0]))
        writer.writeheader()
        writer.writerows(counts)
    save_json(root / "manifest.json", {
        "format": FORMAT, "vocabulary": vocabulary, "mimic_input_scaling": contract["scaling"],
        "base_manifest_sha256": BASE_SHA, "base_sha256": base["files"],
        "source_checkpoint_archive_sha256": CHECKPOINT_ARCHIVE_SHA,
        "source_checkpoint_sha256": checkpoint["checkpoint_sha256"],
        "source_epoch": checkpoint["final_epoch"], "source_gnn_data_sha256": GNN_DATA_SHA,
        "source_gnn_ontology_sha256": contract["ontology_sha256"],
        "supplement_sha256": supplement_sha, "supplement_metadata_sha256": digest(root / "supplement_manifest.json"),
        "data_loader_sha256": digest(Path(__file__).with_name("aligned_data.py")),
        "roster_file_sha256": digest(SOURCE / "roster.parquet"),
        "drop_from_base": list(PROXY_CONCEPTS),
        "no_event_negative_rule": "full observed window and evidence the concept is recorded at that hospital in training",
        "train_recorded_concepts_by_hospital": support,
        "time": {k: base[k] for k in ("landmarks", "horizon_h", "lookback_h", "cap_h", "extraction_h", "landmark_divisor")},
        "fixed_validation_seed": base["fixed_validation_seed"],
        "targets": {"occurrence": 100, "last_numeric_value": 100,
                    "abnormal_fraction": original.RULES, "hospital_mortality": "whole hospitalization"},
        "cohort": summary, "concept_coverage_sha256": digest(root / "concept_coverage.csv"),
    })
    print(json.dumps({"base_and_roster_unchanged": True, "counts": summary, "supplement_events": len(supplement),
                      "manifest_sha256": digest(root / "manifest.json")}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
