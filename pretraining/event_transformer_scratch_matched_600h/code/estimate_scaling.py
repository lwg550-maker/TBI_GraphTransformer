"""Fit source-style normalization on unique retained input events in eICU train."""
import argparse
import json
from pathlib import Path

import numpy as np
from numba import njit

from periodic_view import LOOKBACK, PeriodicVitalData, digest, merged_events, select

DATA = (Path(__file__).resolve().parents[2] / 'periodic_vitals_60min/prepared')
DATA_SHA = "285ec61fc1126d8d50ab580738cdba6b8c70112e39dcbeb87e85c8cfc6b98fef"


@njit
def accumulate(t, a, c, v, flags, hours, slots, channels, moments):
    retained = np.zeros(len(t), dtype=np.bool_)
    for hour in hours:
        clock = int(hour) * 3600
        left = np.searchsorted(t, max(0, clock - LOOKBACK))
        right = np.searchsorted(t, clock, side="right")
        retained[left:right] |= select(t, a, c, flags, left, right, clock, slots, channels)
    for i in range(len(t)):
        if retained[i] and np.isfinite(v[i]):
            k, x = c[i], np.float64(v[i])
            moments[k, 0] += 1
            delta = x - moments[k, 1]
            moments[k, 1] += delta / moments[k, 0]
            moments[k, 2] += delta * (x - moments[k, 1])
    return int(retained.sum())


def build(destination):
    data = PeriodicVitalData(DATA)
    if data.manifest_digest != DATA_SHA:
        raise ValueError("Unexpected source data digest")
    moments = np.zeros((len(data.vocabulary), 3), np.float64)
    windows = stays = selected = 0
    parts = {}
    for part in range(data.original.PARTS):
        shard = data.shard("train", part)
        windows += len(shard.hours)
        stays += len(shard.stays)
        observed = 0
        for i in range(len(shard.stays)):
            events = merged_events(shard, i, data.dropped, data.supplements)
            hours = shard.hours[shard.window_offsets[i]:shard.window_offsets[i + 1]]
            observed += accumulate(*events, hours, data.periodic_slots, data.periodic_channels, moments)
        selected += observed
        key = f"train/{part:02d}.npz"
        parts[key] = dict(base_sha256=data.base["files"][key], flags_sha256=data.periodic_files[key],
                          retained_unique_events=observed, stays=len(shard.stays), windows=len(shard.hours))
        print(f"Scaling train part {part + 1}/{data.original.PARTS}", flush=True)
    if (stays,windows)!=(142018,870278):
        raise ValueError("Unexpected training membership")
    stats = {k: [int(n), float(mean), max(float(np.sqrt(max(0, m2 / n))), 1e-6)]
             for k,(n,mean,m2) in zip(data.vocabulary, moments, strict=True) if n}
    result = dict(source_manifest_sha256=DATA_SHA, partition="train", stays=stays, candidate_windows=windows,
                  retained_unique_events=selected, finite_numeric_events=int(moments[:,0].sum()),
                  unit_of_count="each retained input row once per ICU stay across all eligible train landmarks",
                  formula="population standard deviation, floor 1e-6; original z-score and clip [-20, 20]",
                  scale=stats, train_shards=parts, builder_sha256=digest(Path(__file__)),
                  reader_sha256=digest(Path(__file__).with_name("periodic_view.py")))
    with destination.open("x", encoding="utf8") as handle:
        json.dump(result, handle, ensure_ascii=False, indent=2, allow_nan=False)
        handle.write("\n")
    print(json.dumps({"scaled_concepts":len(stats), "finite_numeric_events":result["finite_numeric_events"],
                      "retained_unique_events":selected, "scaling_sha256":digest(destination)}), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    build(parser.parse_args().output)
