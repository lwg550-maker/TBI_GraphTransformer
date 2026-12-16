"""Verified ICU tensors for rolling event and hospital-outcome supervision."""
from hashlib import file_digest
import json
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
DEFAULT_PREPARED = HERE / "private_rolling"
PREPARED_FORMAT = "rolling_icu_mortality_windows"
LOOKBACK_H = 72
HORIZON_H = 24
CAP_H = 600
EXTRACTION_H = CAP_H + HORIZON_H
LANDMARKS = (6, *range(12, CAP_H + 1, 12))
LANDMARK_DIVISOR = 600
SECONDS = 3600
CLOCKS = np.asarray(LANDMARKS, dtype=np.int64) * SECONDS
SEED = 20260926
PARTS = 32
SPLITS = ("train", "validation")


def digest(path):
    with Path(path).open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def verify(path, expected):
    if digest(path) != expected:
        raise ValueError(f"SHA-256 mismatch for {path.name}")


def eligible_hours(end_s):
    return LANDMARKS[:CLOCKS.searchsorted(end_s, side="left")]


def shard_rng(seed, epoch, part):
    return np.random.default_rng(np.random.SeedSequence([seed, epoch, part]))


def split_shards(split):
    return [f"{split}/{part:02}.npz" for part in range(PARTS)]


def fields_at(occurred, recorded, concept, values, clock, means, sds):
    # The frozen event representation uses the original four numerical fields.
    first = occurred.searchsorted(max(0, clock - LOOKBACK_H * SECONDS), side="left")
    last = occurred.searchsorted(clock, side="right")
    chosen = np.flatnonzero(recorded[first:last] <= clock) + first
    codes = concept[chosen].astype(np.int64)
    fields = np.zeros((len(codes), 4), dtype=np.float32)
    fields[:, 0] = (clock - occurred[chosen]) / (LOOKBACK_H * SECONDS)
    fields[:, 1] = (clock - np.maximum(occurred[chosen], recorded[chosen])) / (LOOKBACK_H * SECONDS)
    numeric = np.isfinite(values[chosen]) & np.isfinite(sds[codes])
    active = codes[numeric]
    fields[numeric, 2] = np.clip((values[chosen[numeric]] - means[active]) / sds[active], -20, 20)
    fields[:, 3] = numeric
    return codes + 2, fields


class RollingData:
    def __init__(self, prepared=DEFAULT_PREPARED):
        self.prepared = Path(prepared)
        self.manifest_path = self.prepared / "manifest.json"
        self.manifest_digest = digest(self.manifest_path)
        self.manifest = json.loads(self.manifest_path.read_bytes())
        expected = {"format": PREPARED_FORMAT, "landmarks": list(LANDMARKS), "cap_h": CAP_H,
                    "horizon_h": HORIZON_H, "lookback_h": LOOKBACK_H, "extraction_h": EXTRACTION_H,
                    "landmark_divisor": LANDMARK_DIVISOR, "fixed_validation_seed": SEED}
        if any(self.manifest.get(k) != v for k, v in expected.items()):
            raise ValueError("Prepared data do not match the 600-hour rolling ICU schedule")
        self.vocabulary = self.manifest["vocabulary"]
        self.scaling = self.manifest["input_scaling"]
        self.target_specs = self.manifest["targets"]
        self.target_scaling = self.manifest["target_scaling"]
        self.means = np.zeros(len(self.vocabulary), dtype=np.float64)
        self.sds = np.full(len(self.vocabulary), np.nan, dtype=np.float64)
        for code, name in enumerate(self.vocabulary):
            if name in self.scaling:
                _, self.means[code], self.sds[code] = self.scaling[name]
        regression = [(idx, row["key"]) for idx, row in enumerate(self.target_specs)
                      if row["family"] in ("physiology", "treatment", "duration")
                      and row["key"] in self.target_scaling]
        self.regression = np.asarray([idx for idx, _ in regression], dtype=np.int64)
        self.target_mean = np.asarray([self.target_scaling[key][1] for _, key in regression])
        self.target_sd = np.asarray([self.target_scaling[key][2] for _, key in regression])
        files = self.manifest["files"]
        if set(files) != set(split_shards("train") + split_shards("validation")):
            raise ValueError("Prepared data do not contain both complete partitions")
        for relative, expected_hash in files.items():
            verify(self.prepared / relative, expected_hash)

    def iter_batches(self, split, epoch, seed, *, max_batch_size=16, max_padded_tokens=2048,
                     singleton_above=768):
        if split not in SPLITS or min(max_batch_size, max_padded_tokens, singleton_above) < 1:
            raise ValueError("Invalid split or batch limits")
        if split == "validation" and seed != self.manifest["fixed_validation_seed"]:
            raise ValueError("This prepared validation partition has a fixed, recorded seed")
        epoch = epoch if split == "train" else 0
        order = np.random.default_rng(np.random.SeedSequence([seed, epoch]))
        parts = order.permutation(PARTS) if split == "train" else range(PARTS)
        for part in parts:
            rng = shard_rng(seed, epoch, int(part))
            with np.load(self.prepared / f"{split}/{part:02}.npz", allow_pickle=False) as shard:
                offsets = shard["offsets"]
                events = tuple(shard[k] for k in ("occurred", "recorded", "concept", "value"))
                window_offsets, hours, labels = (shard[k] for k in ("window_offsets", "hours", "labels"))
                held = shard["held_index"]
            labels[:, self.regression] = np.clip(
                (labels[:, self.regression] - self.target_mean) / self.target_sd, -20, 20)
            samples = []
            for i, (start, end) in enumerate(zip(window_offsets[:-1], window_offsets[1:], strict=True)):
                if split == "train":
                    row = start + int(rng.choice(end - start))
                else:
                    # Recreate the post-draw RNG position used by the reference batching order.
                    rng.choice(int(held[i, 1]))
                    row = held[i, 0]
                if not np.isfinite(labels[row]).any():
                    continue
                event_slice = slice(offsets[i], offsets[i + 1])
                hour = int(hours[row])
                ids, values = fields_at(*(x[event_slice] for x in events), hour * SECONDS,
                                        self.means, self.sds)
                samples.append((ids, values, hour, labels[row]))
            indices = rng.permutation(len(samples))
            for start in range(0, len(indices), 128):
                bucket = sorted((samples[i] for i in indices[start:start + 128]), key=lambda row: len(row[0]))
                batch = []
                for row in bucket:
                    length = len(row[0])
                    if batch and (len(batch) >= max_batch_size or length > singleton_above
                                  or (length + 1) * (len(batch) + 1) > max_padded_tokens):
                        yield batch
                        batch = []
                    batch.append(row)
                if batch:
                    yield batch
