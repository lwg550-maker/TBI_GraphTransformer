"""Recover continuous monitoring provenance and count thinned eICU inputs."""
import argparse
from collections import Counter
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from numba import njit

from periodic_view import LOOKBACK, PARENT, PARENT_SHA, OrderProxyEicuData, digest, select
from probe_sources import SOURCE

FAMILIES = ("periodic", "aperiodic", "nurse")
STAGES = ("eicu_raw_78h_manifest_sha256", "eicu_78_to_96h_manifest_sha256", "eicu_96_to_624h_manifest_sha256")
ROOTS = (SOURCE.parent / "raw78", PARENT.parents[1] / "source_delta/data/raw78",
         PARENT.parents[1] / "rolling_600h/source_delta/data/raw78")
SPLITS = ("train", "validation")


def save(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


@njit
def match(times, ready, codes, values, offsets, flags, stay_index, t, a, code, v, bit):
    missed = 0
    for row in range(len(t)):
        left, right = offsets[stay_index[row]], offsets[stay_index[row] + 1]
        i = left + np.searchsorted(times[left:right], t[row])
        found = False
        while i < right and times[i] == t[row]:
            if ready[i] == a[row] and codes[i] == code and values[i] == v[row]:
                flags[i] |= bit
                found = True
            i += 1
        missed += not found
    return missed


@njit
def counts(t, a, codes, flags, offsets, window_offsets, hours, dropped, slots, channels):
    result = np.zeros((len(hours), 4), np.int64)
    change = np.zeros((channels, 2), np.int64)
    for i in range(len(offsets) - 1):
        base, end = offsets[i], offsets[i + 1]
        ts = t[base:end]
        for row in range(window_offsets[i], window_offsets[i + 1]):
            clock = int(hours[row]) * 3600
            left = base + np.searchsorted(ts, max(0, clock - LOOKBACK))
            right = base + np.searchsorted(ts, clock, side="right")
            keep = select(t, a, codes, flags, left, right, clock, slots, channels)
            for index in range(left, right):
                code = codes[index]
                if a[index] > clock or dropped[code]:
                    continue
                accepted = int(keep[index - left])
                result[row, 0] += 1
                result[row, 1] += accepted
                if flags[index] & 1:
                    result[row, 2] += 1
                    result[row, 3] += accepted
                    change[slots[code], 0] += 1
                    change[slots[code], 1] += accepted
    return result, change


def raw_index(data):
    binding = data.base["data_binding"]
    out = {}
    for family in FAMILIES:
        out[family] = []
        for stage, root in zip(STAGES, ROOTS, strict=True):
            folder = root / family
            manifest = folder / "manifest.json"
            if digest(manifest) != binding[stage][family]:
                raise ValueError(f"Frozen raw receipt differs: {stage}/{family}")
            out[family].append((folder, json.loads(manifest.read_bytes())["files"]))
    return out


def read_raw(family, part, ids, index):
    columns = ["stay", "obs"]
    columns += {"periodic": ["temperature", "hr", "spo2", "rr", "sbp", "dbp", "map"],
                "aperiodic": ["sbp", "dbp", "map"],
                "nurse": ["available", "category", "label", "name", "raw_value"]}[family]
    files = []
    for root, manifest in index[family]:
        for name, receipt in manifest.items():
            if name.startswith(f"shard={part}/"):
                path = root / name
                if digest(path) != receipt["sha256"]:
                    raise ValueError(f"Frozen raw data changed: {path}")
                files.append(path)
    return pq.read_table(files, columns=columns, filters=[("stay", "in", ids.tolist())]).to_pandas()


def assign(table, family, shard, flags, lookup, old):
    if table.empty:
        return 0
    stay_index = pd.Series(np.arange(len(shard.stays), dtype=np.int32), index=shard.stays)
    positions = table.stay.map(stay_index)
    table = table[positions.notna()].copy()
    table["row"] = positions.dropna().astype("int32")
    if family == "nurse":
        groups = ((rows, old.NURSE[key], "raw_value", None)
                  for key, rows in table.groupby(["category", "label", "name"], observed=True, sort=False)
                  if key in old.NURSE and old.NURSE[key] in lookup)
    else:
        mapping = old.PERIODIC if family == "periodic" else old.APERIODIC
        limits = old.pressure_conflicts(table, Counter(), family)
        groups = ((table, concept, col, limits.get(col)) for col, concept in mapping.items() if concept in lookup)
    count = 0
    for rows, concept, column, conflict in groups:
        value = old.numbers(rows[column])
        if concept == "temperature_f":
            value = (value - 32) * 5 / 9
        keep = old.within(concept, value)
        if conflict is not None:
            keep &= ~conflict
        rows = rows[keep]
        t = rows.obs.to_numpy(np.int32) * 60
        a = old.visible(rows).to_numpy(np.int32) * 60
        indices = rows.row.to_numpy(np.int32)
        in_scope = (t >= 0) & (a <= np.minimum(shard.end[indices], 624 * 3600))
        count += match(*shard.events, shard.offsets, flags, indices[in_scope], t[in_scope], a[in_scope],
                       lookup[concept], value[keep].to_numpy(np.float32)[in_scope], 1 if family == "periodic" else 2)
    return count


def boundaries():
    cases = [
        ([0, 15, 50, 66, 110, 133, 160, 180], [0, 50, 110, 160, 180]),
        ([10, 40, 60, 70, 120, 180], [10, 70, 120, 180]),
        ([0, 60, 125, 145], [0, 60, 125, 145]),
    ]
    for times, expected in cases:
        t = np.array(times, np.int32) * 60
        c = np.zeros_like(t)
        f = np.ones(len(t), np.uint8)
        got = select(t, t, c, f, 0, len(t), 99999, np.array([0]), 1)
        assert (t[got] // 60).tolist() == expected
    t = np.array([0, 40, 50, 60]) * 60
    a = np.array([0, 40, 50, 75]) * 60
    got = select(t, a, np.zeros(4, np.int16), np.array([1, 3, 1, 1], np.uint8), 0, 4, 3600, np.array([0]), 1)
    assert got.tolist() == [True, True, True, False]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    boundaries()
    data = OrderProxyEicuData(PARENT)
    if data.manifest_digest != PARENT_SHA:
        raise ValueError("Unexpected order-proxy alignment")
    sys.path.insert(0, str(SOURCE.parent.parent))
    import eicu_events as old
    for name, expected in data.base["data_binding"]["original_eicu_mapping_code_sha256"].items():
        if digest(SOURCE.parent.parent / name) != expected:
            raise ValueError("Original eICU conversion code changed")
    lookup = {token.split(":")[1]: i for i, token in enumerate(data.vocabulary)
              if token.startswith("obs:") and token.count(":") == 2 and not token.startswith("obs:pupil_")}
    codes = [lookup[concept] for concept in old.PERIODIC.values() if concept in lookup]
    slots = np.full(len(data.vocabulary), -1, np.int16)
    slots[codes] = np.arange(len(codes))
    index = raw_index(data)
    out = args.output
    out.mkdir(parents=True, exist_ok=False)
    for split in SPLITS:
        (out / "flags" / split).mkdir(parents=True)
    files, unique = {}, {s: Counter() for s in SPLITS}
    totals, hours = {s: [] for s in SPLITS}, {s: [] for s in SPLITS}
    reduced = {s: np.zeros((len(codes), 2), np.int64) for s in SPLITS}
    for part in range(data.original.PARTS):
        shards = {s: data.shard(s, part) for s in SPLITS}
        flags = {s: np.zeros(len(shard.events[0]), np.uint8) for s, shard in shards.items()}
        stays = np.concatenate([shard.stays for shard in shards.values()])
        for family in FAMILIES:
            table = read_raw(family, part, stays, index)
            for split, shard in shards.items():
                if assign(table, family, shard, flags[split], lookup, old):
                    raise ValueError(f"Source provenance could not be matched: {family} {split} part {part}")
            del table
        for split, shard in shards.items():
            f = flags[split]
            keys = f"{split}/{part:02d}.npz"
            path = out / "flags" / keys
            np.savez_compressed(path, periodic=np.packbits(f & 1), protected=np.packbits((f & 2) > 0))
            files[keys] = digest(path)
            unique[split].update(frozen_events=len(f), periodic=int(np.count_nonzero(f & 1)),
                                 periodic_protected=int(np.count_nonzero(f == 3)))
            scores, changes = counts(*shard.events[:3], f, shard.offsets, shard.window_offsets,
                                     shard.hours, data.dropped, slots, len(codes))
            for i, stay in enumerate(shard.stays):
                extra = data.supplements.get(int(stay))
                if extra is None:
                    continue
                for row in range(shard.window_offsets[i], shard.window_offsets[i + 1]):
                    clock = int(shard.hours[row]) * 3600
                    n = np.count_nonzero((extra[0] >= max(0, clock - LOOKBACK)) & (extra[0] <= clock) & (extra[1] <= clock))
                    scores[row, :2] += n
            reduced[split] += changes
            totals[split].append(scores)
            hours[split].append(shard.hours)
        print(f"Verified and counted shard {part + 1}/{data.original.PARTS}", flush=True)

    report = {}
    for split in SPLITS:
        count = np.concatenate(totals[split])
        hh = np.concatenate(hours[split])
        labels = ("all_before", "all_after", "periodic_before", "periodic_after")
        report[split] = {
            "windows": len(count), "unique_source": dict(unique[split]),
            **dict(zip(labels, count.sum(axis=0).tolist(), strict=True)),
            "max_per_window_before": int(count[:, 0].max()), "max_per_window_after": int(count[:, 1].max()),
            "median_per_window_before": float(np.median(count[:, 0])), "median_per_window_after": float(np.median(count[:, 1])),
            "p95_per_window_before": float(np.quantile(count[:, 0], 0.95)), "p95_per_window_after": float(np.quantile(count[:, 1], 0.95)),
            "periodic_by_concept_before_after": {data.vocabulary[c]: r.tolist() for c, r in zip(codes, reduced[split], strict=True)},
            "by_hour": {int(h): dict(windows=int((hh == h).sum()), **dict(zip(labels, count[hh == h].sum(axis=0).tolist(), strict=True)))
                        for h in np.unique(hh)},
        }
        if not np.array_equal(count[:, 0] - count[:, 1], count[:, 2] - count[:, 3]):
            raise ValueError("A nonperiodic input changed")
    save(out / "coverage.json", report)
    save(out / "manifest.json", dict(format="eicu_periodic_vitals_view", parent_sha256=PARENT_SHA,
                                   sampled_concepts=[data.vocabulary[c] for c in codes],
                                   raw_source_manifest_sha256={s: {f: data.base["data_binding"][s][f] for f in FAMILIES}
                                                               for s in STAGES},
                                   interval_seconds=3600, lookback_hours=72,
                                   flags=files, adapter_sha256=digest(Path(__file__).with_name("periodic_view.py")),
                                   coverage_sha256=digest(out / "coverage.json")))
    print(json.dumps({s: {k: v for k, v in r.items() if k not in ("by_hour", "periodic_by_concept_before_after")}
                      for s, r in report.items()}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
