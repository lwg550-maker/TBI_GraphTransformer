"""Apply the 60-minute rule to visible periodic vital signs only."""
import json
from pathlib import Path
import sys

import numpy as np
from numba import njit

PARENT = (Path(__file__).resolve().parents[1] / 'organ_gnn_aligned_600h_order_proxy/prepared')
PARENT_SHA = "d930acdc41e6e9abd61938e81243d0367222fb213342c24882ad3b046932c0ee"
sys.path.insert(0, str(PARENT / "code"))
from order_aligned_data import OrderProxyEicuData
from probe_sources import digest

INTERVAL = 3600
LOOKBACK = 72 * 3600


@njit
def mark_time(keep, t, a, codes, flags, index, left, clock):
    j = index
    while j >= left and t[j] == t[index]:
        if codes[j] == codes[index] and flags[j] & 1 and a[j] <= clock:
            keep[j - left] = True
        j -= 1


@njit
def select(t, a, codes, flags, left, right, clock, slots, channels):
    keep = np.zeros(right - left, dtype=np.bool_)
    anchor = np.full(channels, -1, dtype=np.int32)
    pending = np.full(channels, -1, dtype=np.int64)
    for i in range(left, right):
        if a[i] > clock:
            continue
        flag = flags[i]
        if flag != 1:
            keep[i - left] = True
        if not flag & 1:
            continue
        c = slots[codes[i]]
        now = t[i]
        if pending[c] >= 0 and now > anchor[c] + INTERVAL:
            mark_time(keep, t, a, codes, flags, pending[c], left, clock)
            anchor[c] = t[pending[c]]
            pending[c] = -1
        if anchor[c] < 0 or now == anchor[c] or now > anchor[c] + INTERVAL:
            anchor[c] = now
            keep[i - left] = True
        else:
            pending[c] = i
    for i in pending:
        if i >= 0:
            mark_time(keep, t, a, codes, flags, i, left, clock)
    return keep


def merged_events(shard, i, dropped, supplements):
    part = slice(shard.offsets[i], shard.offsets[i + 1])
    events = tuple(x[part] for x in (*shard.events, shard.periodic_flags))
    keep = ~dropped[events[2]]
    events = tuple(x[keep] for x in events)
    extra = supplements.get(int(shard.stays[i]))
    if extra is None:
        return events
    extra = (*extra, np.zeros(len(extra[0]), dtype=np.uint8))
    t, a, c, v, f = (np.concatenate([x, y]) for x, y in zip(events, extra, strict=True))
    order = np.lexsort((v, c, a, t))
    return tuple(x[order] for x in (t, a, c, v, f))


class PeriodicVitalData(OrderProxyEicuData):
    """Use frozen labels and thinning flags when constructing the input."""

    def __init__(self, root):
        super().__init__(PARENT)
        self.periodic_root = Path(root).resolve(strict=True)
        path = self.periodic_root / "manifest.json"
        manifest = json.loads(path.read_bytes())
        if (self.manifest_digest != PARENT_SHA or manifest["parent_sha256"] != PARENT_SHA
                or manifest["adapter_sha256"] != digest(Path(__file__))):
            raise ValueError("The frozen input or thinning adapter changed")
        self.periodic_files = manifest["flags"]
        if set(self.periodic_files) != {f"{s}/{p:02d}.npz" for s, p in self.parts}:
            raise ValueError("Incomplete provenance coverage")
        self.periodic_slots = np.full(len(self.vocabulary), -1, dtype=np.int16)
        for i, token in enumerate(manifest["sampled_concepts"]):
            self.periodic_slots[self.vocabulary.index(token)] = i
        self.periodic_channels = len(manifest["sampled_concepts"])
        self.manifest = {**self.manifest, "periodic_vital_thinning": manifest}
        self.manifest_digest = digest(path)

    def shard(self, split, part):
        shard = super().shard(split, part)
        rel = f"{split}/{part:02d}.npz"
        path = self.periodic_root / "flags" / rel
        if self.periodic_files[rel] != digest(path):
            raise ValueError(f"Provenance flags changed: {rel}")
        with np.load(path, allow_pickle=False) as f:
            count = len(shard.events[0])
            periodic = np.unpackbits(f["periodic"], count=count)
            protected = np.unpackbits(f["protected"], count=count)
            shard.periodic_flags = periodic | (protected << 1)
        return shard

    def sample_at(self, shard, i, hour, outcome):
        t, a, c, v, flags = merged_events(shard, i, self.dropped, self.supplements)
        ids, fields, positive, mask, numeric, ratio = self.original.raw_sample(
            t, a, c, v, shard.end[i], hour, len(self.vocabulary), self.rule_ids)
        clock = hour * 3600
        left, right = t.searchsorted(max(0, clock - LOOKBACK)), t.searchsorted(clock, side="right")
        keep = select(t, a, c, flags, left, right, clock, self.periodic_slots, self.periodic_channels)
        chosen = keep[a[left:right] <= clock]
        ids, fields = ids[chosen], fields[chosen]
        support = self.support.get(int(shard.hospitals[i]), self.no_support)
        mask &= support | (positive > 0)
        self.original.normalize_arrays(ids, fields, numeric, ratio, self.means, self.sds, self.rule_ids)
        known = np.isfinite(outcome)
        return ids, fields, positive, mask, numeric, ratio, hour, outcome if known else 0.0, known
