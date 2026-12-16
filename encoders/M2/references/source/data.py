"""Non-TBI source landmark samples and deterministic length-aware minibatches."""
import hashlib
import json
from pathlib import Path

import numpy as np


RULES = {
    "obs:heart_rate:bpm": (40, 111),
    "obs:respiratory_rate:/min": (8, 21),
    "obs:sbp:mmHg": (100, 180),
    "obs:spo2:%": (93, None),
}
PARTS = 32
CAP_H = 600
LOOKBACK_H = 72
HORIZON_H = 24
EXTRACTION_H = CAP_H + HORIZON_H
LANDMARKS = (6, *range(12, CAP_H + 1, 12))
CLOCKS = np.asarray(LANDMARKS, dtype=np.float64) * 3600


def eligible_hours(observed_s):
    return LANDMARKS[:int(CLOCKS.searchsorted(observed_s, side="left"))]


def digest(path):
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def input_fields(occurred, recorded, ids, values, clock):
    """Encode sorted candidate events in the input window, applying the availability cutoff."""
    visible = np.flatnonzero(recorded <= clock)
    x = ids[visible].astype(np.int64) + 2
    fields = np.empty((len(x), 4), dtype=np.float32)
    fields[:, 0] = (clock - occurred[visible]) / 259200
    fields[:, 1] = (clock - np.maximum(occurred[visible], recorded[visible])) / 259200
    fields[:, 2] = values[visible]
    fields[:, 3] = np.isfinite(fields[:, 2])
    fields[fields[:, 3] == 0, 2] = 0
    return x, fields


def raw_sample(occurred, recorded, ids, values, end, hour, width, rule_ids):
    """Make an unscaled sample from a single sorted stay with zero-based concept ids."""
    clock = hour * 3600
    if hour not in LANDMARKS or not clock < end:
        raise ValueError("Ineligible source landmark")
    middle, right = occurred.searchsorted([clock, min(clock + 86400, end)], side="right")
    left = occurred.searchsorted(max(0, clock - LOOKBACK_H * 3600), side="left")
    sl = slice(left, middle)
    x, fields = input_fields(occurred[sl], recorded[sl], ids[sl], values[sl], clock)

    pos = np.zeros(width, dtype=np.float32)
    last = np.full(width, np.nan, dtype=np.float32)
    ratio = np.full(len(rule_ids), np.nan, dtype=np.float32)
    future = np.flatnonzero(
        (recorded[middle:right] <= min(end, clock + 86400)) & (occurred[middle:right] < end)
    ) + middle
    pos[ids[future]] = 1
    mask = (pos > 0) | (end >= clock + 86400)
    numeric = future[np.isfinite(values[future])]
    if len(numeric):
        # The final element of each concept/time/availability group has the greatest value.
        # Comparing both ends detects contradictory measurements at the same two clocks.
        ordered = numeric[np.lexsort((values[numeric], recorded[numeric], occurred[numeric], ids[numeric]))]
        concept, t, a, val = (array[ordered] for array in (ids, occurred, recorded, values))
        starts = np.r_[0, np.flatnonzero((np.diff(concept) != 0) | (np.diff(t) != 0) | (np.diff(a) != 0)) + 1]
        ends = np.r_[starts[1:] - 1, len(val) - 1]
        agreed = val[starts] == val[ends]
        concept, t, val = concept[ends], t[ends], val[ends]
        latest = np.r_[np.diff(concept) != 0, True] & agreed
        last[concept[latest]] = val[latest]
        per_time = np.r_[(np.diff(concept) != 0) | (np.diff(t) != 0), True] & agreed
        for i, (key, (low, high)) in enumerate(zip(rule_ids, RULES.values(), strict=True)):
            observed = val[per_time & (concept == key)]
            if len(observed):
                abnormal = observed <= low
                if high is not None:
                    abnormal |= observed >= high
                ratio[i] = abnormal.mean()
    return x, fields, pos, mask, last, ratio


def normalization(vocabulary, scaling):
    mean, sd = np.zeros(len(vocabulary)), np.full(len(vocabulary), np.nan)
    for name, index in vocabulary.items():
        if name in scaling:
            _, mean[index], sd[index] = scaling[name]
    return mean, sd


def normalize_input(x, fields, means, deviations):
    idx = x.astype(np.int64) - 2
    valid = (fields[:, 3] != 0) & np.isfinite(deviations[idx])
    fields[~valid, 2:4] = 0
    cols = idx[valid]
    fields[valid, 2] = np.clip((fields[valid, 2] - means[cols]) / deviations[cols], -20, 20)


def normalize_arrays(x, fields, last, ratio, means, deviations, rule_ids):
    normalize_input(x, fields, means, deviations)
    last[...] = np.clip((last - means) / deviations, -20, 20)
    for j, idx in enumerate(rule_ids):
        if idx < 0 or not np.isfinite(deviations[idx]):
            ratio[..., j] = np.nan


def build_sample(row, t, vocabulary, scaling):
    """Public raw-row adapter with the same clocks and labels as the source task."""
    times = np.asarray(row["occurred"], dtype=np.float64)
    available = np.asarray(row["recorded"], dtype=np.float64)
    values = np.asarray(row["values"], dtype=np.float32)
    concepts = np.asarray([vocabulary.get(k, -1) for k in row["concept"]], dtype=np.int32)
    keep = concepts >= 0
    rules = [vocabulary.get(k, -1) for k in RULES]
    data = raw_sample(times[keep], available[keep], concepts[keep], values[keep], row["observed_s"],
                      t, len(vocabulary), rules)
    normalize_arrays(data[0], data[1], data[4], data[5], *normalization(vocabulary, scaling), rules)
    return (*data, int(t))


class StayShard:
    """Compact per-stay event arrays; all eligible landmark windows are addressable."""

    def __init__(self, path, width, rule_ids, means, sds):
        with np.load(path, allow_pickle=False) as f:
            self.stays = f["stay_key"]
            self.observed = f["observed_s"]
            self.offsets = f["offsets"]
            self.events = tuple(f[k] for k in ("occurred", "recorded", "concept", "value"))
        self.width = width
        self.rule_ids = rule_ids
        self.means = means
        self.sds = sds

    def sample(self, i, hour):
        sl = slice(self.offsets[i], self.offsets[i+1])
        a = raw_sample(*(v[sl] for v in self.events), self.observed[i], hour, self.width, self.rule_ids)
        normalize_arrays(a[0], a[1], a[4], a[5], self.means, self.sds, self.rule_ids)
        return (*a, int(hour))


class PreparedData:
    def __init__(self, path):
        self.path = Path(path)
        manifest = self.path / "manifest.json"
        self.manifest_digest = digest(manifest)
        self.manifest = json.loads(manifest.read_bytes())
        m = self.manifest
        schema = (m.get("format"), m.get("landmarks"), m.get("lookback_h"),
                  m.get("horizon_h"), m.get("cap_h"), m.get("extraction_h"))
        if schema != ("rolling_source_events", list(LANDMARKS), LOOKBACK_H, HORIZON_H, CAP_H, EXTRACTION_H):
            raise ValueError("Prepared source has incompatible rolling time rules")
        self.vocabulary = m["vocabulary"]
        self.scaling = m["scaling"]
        vocab = {k:i for i,k in enumerate(self.vocabulary)}
        self.rule_ids = [vocab[k] for k in RULES]
        self.means, self.sds = normalization(vocab, self.scaling)
        expected = {f"{s}/{i:02}.npz" for s in ("train", "validation", "audit") for i in range(PARTS)}
        if set(m["files"]) != expected:
            raise ValueError("Incomplete prepared data manifest")
        for key in sorted(expected):
            if not key.startswith("audit/") and digest(self.path / key) != m["files"][key]:
                raise ValueError("Prepared training or validation shard digest mismatch")

    def iter_batches(self, split, epoch, seed, *, max_batch_size=16, max_padded_tokens=2048, singleton_above=768):
        if split not in ("train", "validation"):
            raise ValueError("This iterator supports training and validation")
        if min(max_batch_size, max_padded_tokens, singleton_above) < 1:
            raise ValueError("Batch size limits must be positive")
        epoch = epoch if split == "train" else 0
        order = np.random.default_rng(np.random.SeedSequence([seed, epoch]))
        for part in (order.permutation(PARTS) if split == "train" else range(PARTS)):
            shard = StayShard(self.path / split / f"{part:02}.npz", len(self.vocabulary),
                              self.rule_ids, self.means, self.sds)
            rng = np.random.default_rng(np.random.SeedSequence([seed, epoch, int(part)]))
            samples = []
            for i, end in enumerate(shard.observed):
                hour = int(rng.choice(eligible_hours(end)))
                sample = shard.sample(i, hour)
                if sample[3].any():
                    samples.append(sample)
            indices = rng.permutation(len(samples))
            for start in range(0, len(indices), 128):
                bucket = sorted((samples[i] for i in indices[start:start+128]), key=lambda x: len(x[0]))
                batch = []
                for sample in bucket:
                    length = len(sample[0])
                    if batch and (len(batch) >= max_batch_size or length > singleton_above
                                  or (length+1)*(len(batch)+1) > max_padded_tokens):
                        yield batch
                        batch = []
                    batch.append(sample)
                if batch:
                    yield batch


