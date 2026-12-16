"""Check the clock, thinning, GCS source contrast and expansion of paired sequences."""
import math
from collections import Counter, defaultdict

import numpy as np

from common import json_lines, require

GCS = {"obs:gcs_eye:score": 4, "obs:gcs_verbal:score": 5, "obs:gcs_motor:score": 6}
MONITOR = {"obs:heart_rate:bpm", "obs:spo2:%", "obs:temperature_c:°C",
           "obs:sbp:mmHg", "obs:dbp:mmHg", "obs:map:mmHg"}


def item(e):
    return e["concept"], e["occurred_s"], e["recorded_s"], e["value"], e["source"]


def check_clock(e, hour):
    t, a = e["occurred_s"], e["recorded_s"]
    require(type(t) in (int, float) and type(a) in (int, float) and 0 <= t <= a <= hour*3600,
            f"Event not available by {hour}h")
    require(isinstance(e["source"], str) and e["source"], "Event missing source")


def shared_packets(path, expected_keys, hour, allowed, exclude_exam=False):
    windows, counts = {}, Counter()
    for p in json_lines(path):
        w, events = p["window_id"], p["events"]
        require(w in expected_keys and w not in windows and p["landmark_h"] == hour,
                f"Shared window/landmark mismatch in {path.name}")
        exact, values = set(), []
        for e in events:
            check_clock(e, hour)
            c, value, source = e["concept"], e["value"], e["source"]
            require(c in allowed and type(value) in (int, float) and math.isfinite(value),
                    "Unknown shared marker or nonfinite value")
            if c in GCS:
                require(value in range(1, GCS[c]+1), "Invalid GCS value in sequence")
            if source == "physicalExam":
                require(not exclude_exam and c in GCS and e["occurred_s"] == e["recorded_s"],
                        "Unexpected exam source or clock")
            if source == "vitalPeriodic":
                require(c in MONITOR, "Unsupported concept from continuous monitor")
            ev = item(e)
            require(ev[:3] not in exact, "Duplicate shared event clock")
            exact.add(ev[:3])
            values.append(ev)
            counts[source] += 1
        windows[w] = values
    require(windows.keys() == expected_keys, "Incomplete shared event windows")
    return windows, {"n_events": sum(counts.values()), "n_empty": sum(not e for e in windows.values()),
                     "source_counts": dict(sorted(counts.items()))}


def periodic_thin(events):
    groups = defaultdict(list)
    kept = []
    for e in events:
        if e[4] == "vitalPeriodic":
            groups[e[0]].append(e)
        else:
            kept.append(e)
    for group in groups.values():
        group.sort(key=lambda e: (e[1], e[2]))
        i = 0
        while i < len(group):
            kept.append(group[i])
            upper = i+1
            while upper < len(group) and group[upper][1] <= group[i][1]+3600:
                upper += 1
            i = max(i+1, upper-1)
    return kept


def audit_thinning(path, view, hour, exclude_exam, allowed):
    seen = set()
    counts = Counter()
    for p in json_lines(path):
        w = p["window_id"]
        require(w in view and w not in seen and p["landmark_h"] == hour, "Unthinned window mismatch")
        raw = []
        for e in p["events"]:
            check_clock(e, hour)
            require(e["concept"] in allowed and type(e["value"]) in (int, float) and
                    math.isfinite(e["value"]), "Invalid unthinned item")
            if exclude_exam:
                require(e["source"] != "physicalExam", "Exam event in raw nursing input")
            raw.append(item(e))
        require(len({e[:3] for e in raw}) == len(raw), "Duplicate unthinned event")
        reduced = periodic_thin(raw)
        require(len(reduced) == len(view[w]) and set(reduced) == set(view[w]),
                "Independent thinning differs from shared input")
        counts.update(n_raw=len(raw), n_shared=len(reduced), n_thinned_windows=len(raw) > len(reduced))
        seen.add(w)
    require(seen == view.keys(), "Incomplete unthinned window population")
    return dict(counts)


def audit_gcs_contrast(formal, nursing):
    require(formal.keys() == nursing.keys(), "GCS sensitivity cohorts differ")
    added, affected = 0, 0
    for w in formal:
        core = [e for e in formal[w] if e[4] != "physicalExam"]
        refs = nursing[w]
        require(len(core) == len(refs) and set(core) == set(refs),
                "Sensitivity differs beyond exam supplementation")
        exams = len(formal[w]) - len(core)
        affected += exams > 0
        added += exams
    return {"exam_shared_records": added, "exam_shared_windows": affected}


def audit_expanded(path, shared, allowed, ids, y, hospitals, outer_fold):
    seen, eligible = set(), set()
    there, counts = defaultdict(set), Counter()
    for p in json_lines(path):
        w = p["window_id"]
        require(w in shared and w not in seen and p["landmark_h"] == 24, "Expanded window mismatch")
        base, unique, extras = [], set(), []
        for e in p["events"]:
            value, c = item(e), e["concept"]
            require(value not in unique, "Duplicate expanded event")
            unique.add(value)
            if c in allowed:
                check_clock(e, 24)
                v = e["value"]
                quantitative = c in {"therapy:osmotherapy_any:dose:mL", "therapy:transfusion_any:dose:mL"}
                require((type(v) in (int, float) and math.isfinite(v) and v > 0) if quantitative else v is None,
                        "Unexpected expanded marker value")
                extras.append(value)
                counts[c] += 1
                there[c].add(w)
                eligible.add(w)
            else:
                base.append(value)
        require(len(base) == len(shared[w]) and set(base) == set(shared[w]),
                "Expanded does not reproduce the shared sequence")
        seen.add(w)
        # Only seven markers may differ. Save the complete extra-event identity to
        # verify strict equivalence of expansion between eICU GCS variants.
        p_extra = tuple(sorted(extras)) if extras else ()
        if w in eligible:
            yield w, p_extra
    require(seen == shared.keys(), "Incomplete expanded window population")
    n = np.asarray([w in eligible for w in ids])
    stats = {"n_events": sum(counts.values()), "n_with_record": int(n.sum()),
             "known_with_record": int(np.count_nonzero(n & np.isfinite(y))),
             "hospitals_with_record": len(np.unique(hospitals[n]))}
    markers = []
    for c in sorted(allowed):
        mask = np.asarray([w in there[c] for w in ids])
        known = mask & np.isfinite(y)
        row = {"token": c, "n_events": counts[c], "n_with_record": int(mask.sum()),
               "known_with_record": int(known.sum()), "deaths_with_record": int(np.count_nonzero(mask & (y == 1))),
               "hospitals_with_record": len(np.unique(hospitals[mask]))}
        if outer_fold is not None:
            row.update({f"outer_train_{j}_known": int(np.count_nonzero(known & (outer_fold != j)))
                        for j in range(1, 6)})
        markers.append(row)
    yield None, (stats, markers, n)


def checked_expansion(path, shared, allowed, ids, y, hospitals, outer_fold):
    result = dict(audit_expanded(path, shared, allowed, ids, y, hospitals, outer_fold))
    stats, markers, mask = result.pop(None)
    return stats, markers, mask, result
