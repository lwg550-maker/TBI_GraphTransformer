"""Select visible continuous monitoring measurements from a mapped ICU input."""
from bisect import bisect_right
from collections import defaultdict
from math import isfinite


def thin_events(events, hour, concepts):
    clock = hour * 3600
    start = max(0, clock - 72 * 3600)
    streams = defaultdict(list)
    retained = []
    for event in events:
        token = event["concept"]
        if token not in concepts:
            retained.append(event)
            continue
        t, a = event["occurred_s"], event["recorded_s"]
        if t is None or a is None or not isfinite(t) or not isfinite(a) or not start <= t <= clock or a > clock:
            continue
        source = event.get("source")
        if not isinstance(source, str) or not source:
            raise ValueError("Supply the source of each visible monitored concept when using --thin-periodic")
        if source == "vitalPeriodic":
            streams[token].append(event)
        else:
            retained.append(event)
    for readings in streams.values():
        times = sorted({e["occurred_s"] for e in readings})
        i, chosen = 0, {times[0]}
        while i + 1 < len(times):
            i = max(i + 1, bisect_right(times, times[i] + 3600) - 1)
            chosen.add(times[i])
        retained.extend(event for event in readings if event["occurred_s"] in chosen)
    return retained
