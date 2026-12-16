"""Build unimputed M0 features from a cleaned landmark event window."""

from collections import defaultdict
from math import fsum
from statistics import median

from summary import GCS, RESP, SECOND, URINE, VITALS, concept_name


MOTOR = "gcs_motor"
HISTORY = {"vital": "hourly_median", "lab": "median", "gcs": "minimum", "resp": "median"}
STATE = {"vital": "recent_last", "lab": "recent_last", "resp": "recent_last",
         "gcs": "first_0_6h", "urine": "sum_ml"}


def state_start(hour):
    return (hour - 12) * SECOND


def group_concepts(tokens):
    by_name = {concept_name(token): token for token in tokens}
    fixed = VITALS | GCS | RESP | URINE
    if len(tokens) != 40 or len(by_name) != 40 or not fixed <= by_name.keys():
        raise ValueError("Expected the 40 shared concepts and all fixed M0 groups")
    groups = {"vital": VITALS, "lab": by_name.keys() - fixed, "gcs": GCS,
              "resp": RESP, "urine": URINE}
    return {group: tuple(by_name[name] for name in sorted(names)) for group, names in groups.items()}


def columns(groups, include_recent_gcs=False, include_recent_motor_lag=False):
    def feature(group, token, suffix):
        return dict(name=f"{concept_name(token)}_{suffix}", group=group, concept=token,
                    missing_indicator=suffix == "missing")

    schema = [dict(name=name, group="demographics", missing_indicator=False) for name in ("age", "sex")]
    schema.extend(feature(group, token, STATE[group])
                  for group, tokens in groups.items() for token in tokens)
    for group, tokens in groups.items():
        for token in tokens:
            spec = feature(group, token, "missing")
            spec["indicates_missing"] = f"{concept_name(token)}_{STATE[group]}"
            schema.append(spec)
    schema.extend(feature(group, token, suffix) for group, suffix in HISTORY.items() for token in groups[group])
    motor = next(token for token in groups["gcs"] if concept_name(token) == MOTOR)
    schema.append(feature("gcs", motor, "first_0_6h_hours_ago"))
    if include_recent_gcs:
        for token in groups["gcs"]:
            recent = feature("gcs", token, "recent_last")
            missing = feature("gcs", token, "recent_missing")
            missing.update(missing_indicator=True, indicates_missing=recent["name"])
            schema.append(recent)
            if token == motor and include_recent_motor_lag:
                lag = feature("gcs", token, "recent_hours_ago")
                lag["unit"] = "hours"
                missing["also_indicates_missing"] = [lag["name"]]
                schema.append(lag)
            schema.append(missing)
    return schema


def vital_history(series, hour):
    hourly = defaultdict(list)
    for event in series:
        bucket = min(int(event["occurred_s"] // SECOND), hour - 1)
        hourly[bucket].append(event["value"])
    return median(median(values) for values in hourly.values())


def assessment_scores(series):
    # Keep the latest available score at each assessment time.
    versions = sorted(series, key=lambda e: e["recorded_s"])
    return {e["occurred_s"]: e["value"] for e in versions}


def summarize(events, groups, age, sex, hour, include_recent_gcs=False, include_recent_motor_lag=False):
    by_concept = defaultdict(list)
    for event in events:
        by_concept[event["concept"]].append(event)

    values = {"age": age, "sex": sex}
    for group, tokens in groups.items():
        for token in tokens:
            name = concept_name(token)
            series = by_concept[token]
            if group == "urine":
                values[f"{name}_sum_ml"] = fsum(e["value"] for e in series) if series else None
                values[f"{name}_missing"] = int(not series)
                continue

            history = None
            if group == "gcs":
                scores = assessment_scores(series)
                first_assessment = min((t for t in scores if t <= 6 * SECOND), default=None)
                current = scores.get(first_assessment)
                history = min(scores.values(), default=None)
                if include_recent_gcs:
                    latest = max((t for t in scores if t >= state_start(hour)), default=None)
                    values[f"{name}_recent_last"] = scores.get(latest)
                    values[f"{name}_recent_missing"] = int(latest is None)
                    if name == MOTOR and include_recent_motor_lag:
                        values[f"{name}_recent_hours_ago"] = (
                            None if latest is None else (hour * SECOND - latest) / SECOND
                        )
                if name == MOTOR:
                    values[f"{name}_first_0_6h_hours_ago"] = (
                        None if first_assessment is None else (hour * SECOND - first_assessment) / SECOND
                    )
            else:
                recent = (e for e in series if e["occurred_s"] >= state_start(hour))
                last = max(recent, key=lambda e: (e["occurred_s"], e["recorded_s"]), default=None)
                current = last["value"] if last is not None else None
            if series and group == "vital":
                history = vital_history(series, hour)
            elif series and group in ("lab", "resp"):
                history = median(e["value"] for e in series)
            values[f"{name}_{STATE[group]}"] = current
            values[f"{name}_missing"] = int(current is None)
            values[f"{name}_{HISTORY[group]}"] = history
    return values
