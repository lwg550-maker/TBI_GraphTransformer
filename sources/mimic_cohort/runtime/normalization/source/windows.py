"""Population-independent time rules, in seconds from ICU entry."""
from dataclasses import dataclass
from math import isfinite

HOUR = 3600
LOOKBACK = 72
CAP = 600
HORIZON = 6
LANDMARKS = (6, 12, 24, 36, 48, 60, 72, *range(84, CAP + 1, 12))


def landmark_hours(observed_s):
    return tuple(t for t in LANDMARKS if t * HOUR < observed_s)


def input_visible(occurred_s, recorded_s, t):
    return (
        recorded_s is not None
        and max(0, t - LOOKBACK) * HOUR <= occurred_s <= t * HOUR
        and recorded_s <= t * HOUR
    )


@dataclass(frozen=True)
class Targets:
    positive: tuple
    presence_mask: tuple
    values: tuple
    full_window: bool


def future_targets(events, t, observed_s, n_concepts):
    start = t * HOUR
    nominal_end = start + HORIZON * HOUR
    end = min(observed_s, nominal_end)
    full = observed_s >= nominal_end
    positive = [False] * n_concepts
    latest = [None] * n_concepts
    values = [None] * n_concepts
    for occurred, recorded, k, value in events:
        if recorded is None or not (start < occurred <= end and max(occurred, recorded) <= end):
            continue
        if occurred >= observed_s:
            continue
        positive[k] = True
        rank = (occurred, recorded)
        if value is not None and isfinite(value) and (latest[k] is None or rank >= latest[k]):
            values[k], latest[k] = float(value), rank
    return Targets(tuple(positive), tuple(flag or full for flag in positive), tuple(values), full)
