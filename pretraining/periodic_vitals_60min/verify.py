"""Check real labels, clock boundaries, protected events and the greedy selection."""
import argparse
import json
from pathlib import Path

import numpy as np

from periodic_view import INTERVAL, LOOKBACK, PARENT, OrderProxyEicuData, PeriodicVitalData, digest, merged_events, select
from prepare import boundaries


def expected(t, a, c, flags, clock):
    eligible = (t >= max(0, clock - LOOKBACK)) & (t <= clock) & (a <= clock)
    keep = eligible & (flags != 1)
    for code in np.unique(c[eligible & ((flags & 1) != 0)]):
        channel = eligible & (c == code) & ((flags & 1) != 0)
        times = np.unique(t[channel])
        picked, i = [times[0]], 0
        while i < len(times) - 1:
            edge = int(np.searchsorted(times, times[i] + INTERVAL, side="right")) - 1
            i = max(i + 1, edge)
            picked.append(times[i])
        keep |= channel & np.isin(t, picked)
    return keep


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prepared", type=Path)
    args = parser.parse_args()
    boundaries()
    data = PeriodicVitalData(args.prepared)
    old = OrderProxyEicuData(PARENT)
    manifest = data.manifest["periodic_vital_thinning"]
    assert digest(args.prepared / "coverage.json") == manifest["coverage_sha256"]
    assert all(digest(args.prepared / "flags" / path) == sha for path, sha in manifest["flags"].items())
    rng = np.random.default_rng(20260926)
    for _ in range(800):
        t = np.sort(rng.integers(0, 8 * 3600, 90))
        a = t + rng.integers(0, 3300, len(t))
        c = rng.integers(0, 3, len(t))
        flags = rng.integers(0, 4, len(t), dtype=np.uint8)
        clock = int(rng.integers(0, 9 * 3600))
        index = int(t.searchsorted(clock, side="right"))
        actual = select(t, a, c, flags, 0, index, clock, np.arange(3), 3)
        np.testing.assert_array_equal(actual, expected(t, a, c, flags, clock)[:index])
    examined = removed = 0
    for split in ("train", "validation"):
        for part in (0, 7, 16, 31):
            shard = data.shard(split, part)
            for i in rng.choice(len(shard.stays), 30, replace=False):
                row = int(rng.integers(shard.window_offsets[i], shard.window_offsets[i + 1]))
                previous, new = old.sample(shard, i, row), data.sample(shard, i, row)
                for left, right in zip(previous[2:], new[2:], strict=True):
                    np.testing.assert_array_equal(left, right)
                t, a, c, _, flags = merged_events(shard, i, data.dropped, data.supplements)
                clock = int(shard.hours[row]) * 3600
                keep = expected(t, a, c, flags, clock)
                visible = (t >= max(0, clock - LOOKBACK)) & (t <= clock) & (a <= clock)
                np.testing.assert_array_equal(new[0], previous[0][keep[visible]])
                np.testing.assert_array_equal(new[1], previous[1][keep[visible]])
                examined += 1
                removed += len(previous[0]) - len(new[0])
    assert removed > 0
    result = {"status": "passed", "flags_verified": len(manifest["flags"]), "randomized_cases": 800,
              "real_windows_checked": examined, "removed_events_in_real_checks": removed,
              "original_event_and_mortality_labels_equal": True, "both_input_clocks_and_protected_events_checked": True}
    (args.prepared / "verification.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
