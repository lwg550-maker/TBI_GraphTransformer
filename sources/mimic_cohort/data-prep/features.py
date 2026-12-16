"""Build unscaled clinical and graph inputs from the cleaned event stream."""

from collections import defaultdict
from itertools import groupby
from math import fsum
from statistics import median
from typing import NamedTuple

import numpy as np


HOURS = (12, 24)
SECOND = 3600
CLINICAL_FIELDS = (
    "age_years", "sex", "gcs_motor", "gcs_eye", "gcs_motor_age_h",
    "sbp_mmhg", "heart_rate_bpm", "respiratory_rate_per_min", "spo2_pct",
    "hemoglobin_g_dl", "glucose_mg_dl", "sodium_meq_l", "creatinine_mg_dl",
    "sedation_12h", "invasive_ventilation_6h",
)
MEASUREMENTS = {
    "gcs_motor": ("obs:gcs_motor:score", 12),
    "gcs_eye": ("obs:gcs_eye:score", 12),
    "sbp_mmhg": ("obs:sbp:mmHg", 6),
    "heart_rate_bpm": ("obs:heart_rate:bpm", 6),
    "respiratory_rate_per_min": ("obs:respiratory_rate:/min", 6),
    "spo2_pct": ("obs:spo2:%", 6),
    "hemoglobin_g_dl": ("obs:hemoglobin:g/dL", 12),
    "glucose_mg_dl": ("obs:glucose:mg/dL", 12),
    "sodium_meq_l": ("obs:sodium:mEq/L", 12),
    "creatinine_mg_dl": ("obs:creatinine:mg/dL", 12),
}
GRAPH_MEDIANS = {"heart_rate", "map", "sbp", "spo2", "respiratory_rate_total"}


class Event(NamedTuple):
    concept: str
    occurred_s: float
    available_s: float
    value: float


class Rejection(NamedTuple):
    concept: str
    occurred_s: float
    available_s: float
    reason: str


def latest_measurement(events, rejected, lower, cutoff):
    """Choose by measurement time and then availability, skipping conflicted times."""
    values = defaultdict(set)
    for event in events:
        if lower <= event.occurred_s <= event.available_s <= cutoff:
            values[event.occurred_s, event.available_s].add(event.value)
    for row in rejected:
        if (row.reason == "time_matched_conflict"
                and lower <= row.occurred_s <= row.available_s <= cutoff):
            values.setdefault((row.occurred_s, row.available_s), set()).add(None)

    ordered = sorted(values, reverse=True)
    for measured, clocks in groupby(ordered, key=lambda pair: pair[0]):
        _, entry = next(clocks)
        candidates = values[measured, entry]
        if len(candidates) == 1 and None not in candidates:
            return measured, entry, candidates.pop()
    return None


def clinical_input(age, sex, events_by_concept, notes, hour, treatment):
    cutoff = hour * SECOND
    selected = {}
    values = dict.fromkeys(CLINICAL_FIELDS)
    values.update(age_years=age, sex=sex)
    for field, (concept, lookback) in MEASUREMENTS.items():
        chosen = latest_measurement(
            events_by_concept.get(concept, ()), (row for row in notes if row.concept == concept),
            cutoff - lookback * SECOND, cutoff,
        )
        if chosen:
            selected[field] = chosen
            values[field] = chosen[2]
    if "gcs_motor" in selected:
        values["gcs_motor_age_h"] = (cutoff - selected["gcs_motor"][0]) / SECOND
    values.update(treatment)
    return values, selected


def graph_input(events_by_concept, nodes, hour):
    """Match the source graph's last-time, median, and urine summaries."""
    graph = np.full((len(nodes), 2), np.nan, dtype=np.float64)
    for index, token in enumerate(nodes):
        events = events_by_concept.get(token, ())
        if not events:
            continue
        concept = token.split(":")[1]
        if concept == "urine_output":
            graph[index, 0] = fsum(event.value for event in events)
            continue
        last_time, last_entry = max((event.occurred_s, event.available_s) for event in events)
        graph[index, 0] = median([event.value for event in events
                                  if (event.occurred_s, event.available_s) == (last_time, last_entry)])
        if concept in GRAPH_MEDIANS:
            graph[index, 1] = median([event.value for event in events])
        elif concept == "gcs_motor":
            graph[index, 1] = (hour * SECOND - last_time) / SECOND
    return graph
