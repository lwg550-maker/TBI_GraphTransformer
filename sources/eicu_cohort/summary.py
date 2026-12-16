"""Unimputed M0 features and deterministic shared-event cleanup."""

from collections import defaultdict
from math import floor, fsum, isfinite
from statistics import fmean, median


SECOND = 3600
VITALS = {"heart_rate", "sbp", "dbp", "map", "respiratory_rate", "spo2", "temperature_c"}
GCS = {"gcs_eye", "gcs_verbal", "gcs_motor"}
RESP = {"fio2", "peep", "tidal_volume", "respiratory_rate_total"}
URINE = {"urine_output"}
SUFFIXES = {
    "vital": ("last", "last_hours_ago", "hourly_mean", "hourly_p10", "hourly_p90",
              "half_window_change", "missing", "change_missing"),
    "lab": ("last", "last_hours_ago", "missing"),
    "gcs": ("last", "minimum", "last_minus_first", "last_hours_ago", "missing", "change_missing"),
    "resp": ("last", "median", "last_hours_ago", "missing"),
    "urine": ("sum_ml", "missing"),
}


def concept_name(token):
    return token.split(":", 2)[1]


def feature_schema(tokens):
    by_name = {concept_name(token): token for token in tokens}
    lab = set(by_name) - VITALS - GCS - RESP - URINE
    groups = (("vital", VITALS), ("lab", lab), ("gcs", GCS), ("resp", RESP), ("urine", URINE))
    if len(tokens) != 40 or len(by_name) != 40 or len(lab) != 25:
        raise ValueError("Shared event list has the wrong M0 concept counts")
    features = [dict(name="age", group="demographics", missing_indicator=False),
                dict(name="sex", group="demographics", missing_indicator=False)]
    for group, names in groups:
        for name in sorted(names):
            for suffix in SUFFIXES[group]:
                features.append(dict(name=f"{name}_{suffix}", group=group, concept=by_name[name],
                                     missing_indicator=suffix.endswith("missing")))
    if len(features) != 169 or sum(row["missing_indicator"] for row in features) != 50:
        raise ValueError("M0 schema differs from the approved 169-column specification")
    return features


def cleaned_events(events, notes, hour):
    """Resolve tied dual-clock values after the source-specific normalization and deduplication."""
    clocks = defaultdict(lambda: defaultdict(dict))
    conflicts = defaultdict(set)
    cutoff = hour * SECOND
    for event in events:
        if not 0 <= event.occurred_s <= event.available_s <= cutoff or not isfinite(event.value):
            raise ValueError("Invalid value or dual clock in shared events")
        clocks[event.concept, event.occurred_s][event.available_s][event.value] = event
    for note in notes:
        if note.reason == "time_matched_conflict" and 0 <= note.occurred_s <= note.available_s <= cutoff:
            conflicts[note.concept, note.occurred_s].add(note.available_s)
    kept = []
    excluded = 0
    for key, revisions in clocks.items():
        conflict_times = conflicts[key] | {t for t, values in revisions.items() if len(values) > 1}
        latest = max(set(revisions) | conflict_times)
        for at, values in revisions.items():
            if latest in conflict_times or at in conflict_times:
                excluded += len(values)
            else:
                kept.append(next(iter(values.values())))
    return sorted(kept, key=lambda e: (e.occurred_s, e.available_s, e.concept, e.value)), excluded


def percentile(sorted_values, q):
    index = (len(sorted_values) - 1) * q
    lower = floor(index)
    weight = index - lower
    return (1 - weight) * sorted_values[lower] + weight * sorted_values[min(lower + 1, len(sorted_values) - 1)]


def vital_summary(series, hour):
    if not series:
        return (None, None, None, None, None, None, 1, 1), 0
    hourly = defaultdict(list)
    for event in series:
        bucket = min(int(event.occurred_s // SECOND), hour - 1)
        hourly[bucket].append(event.value)
    medians = {bucket: median(values) for bucket, values in hourly.items()}
    times = sorted(medians.values())
    before = [v for k, v in medians.items() if k < hour // 2]
    after = [v for k, v in medians.items() if k >= hour // 2]
    change = median(after) - median(before) if before and after else None
    last = series[-1]
    return (last.value, hour - last.occurred_s / SECOND, fmean(times), percentile(times, 0.1),
            percentile(times, 0.9), change, 0, int(change is None)), len(medians)


def gcs_summary(series, hour):
    if not series:
        return None, None, None, None, 1, 1
    # Records are sorted by occurrence and entry. The last available value
    # represents each assessment time when revisions share that time.
    assessments = {event.occurred_s: event.value for event in series}
    first, last = series[0].occurred_s, series[-1].occurred_s
    change = assessments[last] - assessments[first] if first != last else None
    return assessments[last], min(assessments.values()), change, hour - last / SECOND, 0, int(change is None)


def summarize(events, schema, age, sex, hour):
    by_concept = defaultdict(list)
    for event in events:
        by_concept[event.concept].append(event)
    features = {"age": age, "sex": sex}
    observed_hours = {}
    for row in schema[2:]:
        name = concept_name(row["concept"])
        if row["name"] in features:
            continue
        series = by_concept[row["concept"]]
        group = row["group"]
        last = series[-1].value if series else None
        ago = hour - series[-1].occurred_s / SECOND if series else None
        absent = int(not series)
        if group == "vital":
            values, observed_hours[row["concept"]] = vital_summary(series, hour)
        elif group == "lab":
            values = last, ago, absent
        elif group == "gcs":
            values = gcs_summary(series, hour)
        elif group == "resp":
            values = last, median(e.value for e in series) if series else None, ago, absent
        else:
            values = fsum(e.value for e in series) if series else None, absent
        features.update((f"{name}_{suffix}", value) for suffix, value in zip(SUFFIXES[group], values, strict=True))
    return features, observed_hours
