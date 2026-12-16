"""Read the frozen eICU windows using the original organ GNN's data and labels."""
from importlib.util import module_from_spec, spec_from_file_location
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from probe_sources import BASE, SOURCE, digest, frozen_roster


GNN_ROOT = (Path(__file__).resolve().parents[3] / 'inputs/organ_attention_gnn')
GNN_DATA_SHA = "54f0a70a697cfe8f5d4db4ace6726dbda7c73e1bdccf6f3740c89100c92bbb1d"
BASE_SHA = "0ac23f6e87b83ecf4d0933f6fb041235d265434ed03fc0852b6d593e31f41774"
CHECKPOINT_ARCHIVE = GNN_ROOT.parent / "organ_gnn_hospital_mortality/backups/joint_epoch60.zip"
CHECKPOINT_ARCHIVE_SHA = "f9ba083edd005599ca47b4ea84335d2a0e143746f3b434532ae930f746966e4d"
PROXY_CONCEPTS = tuple(f"therapy:{family}_any:{action}"
                       for family in ("vasopressor", "osmotherapy", "transfusion") for action in ("start", "stop"))
PARTITIONS = {"train": "pretrain_train", "validation": "pretrain_validation"}
FORMAT = "eicu_frozen_organ_gnn_overlay"


def load_original_data():
    path = GNN_ROOT / "data.py"
    if digest(path) != GNN_DATA_SHA:
        raise ValueError("The original GNN data implementation differs")
    spec = spec_from_file_location("frozen_gnn_data", path)
    original = module_from_spec(spec)
    spec.loader.exec_module(original)
    return original


def load_base(original):
    path = BASE / "manifest.json"
    if digest(path) != BASE_SHA:
        raise ValueError("The frozen eICU base manifest changed")
    spec = json.loads(path.read_bytes())
    expected = {"format": "rolling_icu_mortality_windows", "landmarks": list(original.LANDMARKS),
                "cap_h": original.CAP_H, "lookback_h": original.LOOKBACK_H, "horizon_h": original.HORIZON_H,
                "extraction_h": original.EXTRACTION_H, "landmark_divisor": original.CAP_H}
    keys = {f"{split}/{part:02d}.npz" for split in PARTITIONS for part in range(original.PARTS)}
    if (spec["source"] != "eicu" or any(spec[k] != value for k, value in expected.items())
            or set(spec["files"]) != keys):
        raise ValueError("The base is not the frozen 600-hour eICU data")
    return spec


def roster_parts(roster):
    return {(target, int(part)): group.sort_values("stay") for target, source in PARTITIONS.items()
            for part, group in roster[roster.split.eq(source)].groupby("shard")}


def load_supplements(path, roster, vocabulary):
    names = ("stay", "concept", "occurred_s", "recorded_s", "value")
    table = pq.read_table(path, columns=list(names)).to_pandas()
    lookup = {name: i for i, name in enumerate(vocabulary)}
    if not table.concept.isin(lookup).all():
        raise ValueError("Supplement contains an out-of-vocabulary concept")
    end = table.stay.map(roster.set_index("stay").through) * 60
    physical = (table.occurred_s.ge(0) & table.occurred_s.le(end)
                & table.recorded_s.ge(table.occurred_s) & table.recorded_s.le(end))
    values = table.value.to_numpy(dtype=np.float32)
    if not physical.all() or np.isinf(values).any() or table.duplicated(list(names)).any():
        raise ValueError("Supplement has an invalid, duplicate or out-of-cohort event")
    table["concept"] = table.concept.map(lookup)
    columns = ("occurred_s", "recorded_s", "concept", "value")
    types = (np.int32, np.int32, np.int16, np.float32)
    groups = {int(stay): tuple(rows[col].to_numpy(dtype=dtype) for col, dtype in zip(columns, types, strict=True))
              for stay, rows in table.groupby("stay", sort=False)}
    return groups, table


class Shard:
    def __init__(self, split, part, base, roster, death_column):
        key = f"{split}/{part:02d}.npz"
        with np.load(BASE / key, allow_pickle=False) as raw:
            self.stays = roster.stay.to_numpy(dtype=np.int64)
            self.hospitals = roster.hospital.to_numpy(dtype=np.int64)
            if not np.array_equal(raw["stay_key"], np.char.add("eicu:", self.stays.astype(str))):
                raise ValueError(f"Freeze membership or order differs in {key}")
            self.end = raw["observed_s"]
            self.offsets = raw["offsets"]
            self.window_offsets = raw["window_offsets"]
            self.hours = raw["hours"]
            self.death = raw["labels"][:, death_column].copy()
            self.held = raw["held_index"]
            self.events = tuple(raw[k] for k in ("occurred", "recorded", "concept", "value"))
        boundaries = roster[["unit_end", "hospital_end"]].min(axis=1).to_numpy(dtype=np.int64) * 60
        if (not np.array_equal(self.end, boundaries) or len(self.hours) != len(self.death)
                or self.window_offsets[-1] != len(self.hours) or self.offsets[-1] != len(self.events[0])
                or len(self.end) + 1 != len(self.window_offsets) or np.any(np.diff(self.window_offsets) < 1)
                or not np.isin(self.death[np.isfinite(self.death)], [0.0, 1.0]).all()
                or not np.isin(self.hours, base["landmarks"]).all()):
            raise ValueError(f"Freeze time or outcome data differ in {key}")
        if split == "validation" and (len(self.held) != len(self.stays)
                                      or not np.array_equal(self.held[:, 0], self.window_offsets[:-1])):
            raise ValueError(f"Fixed validation rows differ in {key}")

    def event_window(self, i, dropped, supplements):
        section = slice(self.offsets[i], self.offsets[i + 1])
        events = tuple(values[section] for values in self.events)
        if dropped.any():
            keep = ~dropped[events[2]]
            events = tuple(values[keep] for values in events)
        add = supplements.get(int(self.stays[i]))
        if add is None:
            return events
        events = tuple(np.concatenate([old, new]) for old, new in zip(events, add, strict=True))
        t, a, c, v = events
        order = np.lexsort((v, c, a, t))
        return tuple(values[order] for values in events)


class EicuGnnData:
    """Return the original nine-field organ GNN samples with a fixed eICU hold."""
    def __init__(self, path):
        self.path = Path(path).resolve(strict=True)
        index = self.path / "manifest.json"
        self.manifest_digest = digest(index)
        self.manifest = json.loads(index.read_bytes())
        self.original = load_original_data()
        self.base = load_base(self.original)
        roster = frozen_roster()
        self.parts = roster_parts(roster)
        self.vocabulary = self.manifest["vocabulary"]
        self.scaling = self.manifest["mimic_input_scaling"]
        if (self.manifest["format"] != FORMAT or self.vocabulary != self.base["vocabulary"]
                or self.manifest["base_manifest_sha256"] != BASE_SHA
                or self.manifest["source_checkpoint_archive_sha256"] != CHECKPOINT_ARCHIVE_SHA
                or self.manifest["base_sha256"] != self.base["files"]
                or self.manifest["fixed_validation_seed"] != self.base["fixed_validation_seed"]
                or self.manifest["source_gnn_data_sha256"] != GNN_DATA_SHA
                or self.manifest["drop_from_base"] != list(PROXY_CONCEPTS)
                or self.manifest["data_loader_sha256"] != digest(Path(__file__))
                or self.manifest["roster_file_sha256"] != digest(SOURCE / "roster.parquet")):
            raise ValueError("The aligned data do not match the frozen eICU cohort or GNN signature")
        lookup = {name: i for i, name in enumerate(self.vocabulary)}
        self.dropped = np.isin(self.vocabulary, self.manifest["drop_from_base"])
        self.means, self.sds = self.original.normalization(lookup, self.scaling)
        self.rule_ids = [lookup[name] for name in self.original.RULES]
        self.death_column = next(i for i, row in enumerate(self.base["targets"]) if row["key"] == "hospital_mortality")
        file = self.path / "supplement.parquet"
        if (digest(file) != self.manifest["supplement_sha256"]
                or digest(self.path / "supplement_manifest.json") != self.manifest["supplement_metadata_sha256"]):
            raise ValueError("Aligned supplemental events differ")
        self.supplements, _ = load_supplements(file, roster, self.vocabulary)
        self.support = {int(hospital): np.isin(self.vocabulary, names) for hospital, names in
                        self.manifest["train_recorded_concepts_by_hospital"].items()}
        self.no_support = np.zeros(len(self.vocabulary), dtype=bool)
        for name, expected in self.base["files"].items():
            if digest(BASE / name) != expected:
                raise ValueError(f"Frozen base shard differs: {name}")

    def shard(self, split, part):
        return Shard(split, part, self.base, self.parts[(split, part)], self.death_column)

    def sample(self, shard, i, row):
        return self.sample_at(shard, i, int(shard.hours[row]), float(shard.death[row]))

    def sample_at(self, shard, i, hour, outcome):
        events = shard.event_window(i, self.dropped, self.supplements)
        ids, fields, positive, mask, numeric, ratio = self.original.raw_sample(
            *events, shard.end[i], hour, len(self.vocabulary), self.rule_ids)
        # An explicitly recorded positive is usable even at a site lacking training coverage.
        support = self.support.get(int(shard.hospitals[i]), self.no_support)
        mask &= support | (positive > 0)
        self.original.normalize_arrays(ids, fields, numeric, ratio, self.means, self.sds, self.rule_ids)
        has_outcome = np.isfinite(outcome)
        return ids, fields, positive, mask, numeric, ratio, hour, outcome if has_outcome else 0.0, has_outcome

    def iter_batches(self, split, epoch, seed, *, max_batch_size=16, max_padded_tokens=2048, singleton_above=768):
        if split not in PARTITIONS or min(max_batch_size, max_padded_tokens, singleton_above) < 1:
            raise ValueError("Invalid eICU split or batch limits")
        if split == "validation" and seed != self.base["fixed_validation_seed"]:
            raise ValueError("Validation uses the original fixed eICU seed")
        epoch = epoch if split == "train" else 0
        order = np.random.default_rng(np.random.SeedSequence([seed, epoch]))
        parts = order.permutation(self.original.PARTS) if split == "train" else range(self.original.PARTS)
        for part in parts:
            shard = self.shard(split, part)
            random = np.random.default_rng(np.random.SeedSequence([seed, epoch, int(part)]))
            samples = []
            for i, (start, stop) in enumerate(zip(shard.window_offsets[:-1], shard.window_offsets[1:], strict=True)):
                if split == "train":
                    row = start + int(random.choice(stop - start))
                else:
                    random.choice(int(shard.held[i, 1]))
                    row = int(shard.held[i, 0])
                item = self.sample(shard, i, row)
                if item[3].any() or np.isfinite(item[4]).any() or np.isfinite(item[5]).any() or item[8]:
                    samples.append(item)
            indices = random.permutation(len(samples))
            for start in range(0, len(indices), 128):
                bucket = sorted((samples[i] for i in indices[start:start + 128]), key=lambda row: len(row[0]))
                batch = []
                for sample in bucket:
                    length = len(sample[0])
                    if batch and (len(batch) >= max_batch_size or length > singleton_above
                                  or (length + 1) * (len(batch) + 1) > max_padded_tokens):
                        yield batch
                        batch = []
                    batch.append(sample)
                if batch:
                    yield batch
