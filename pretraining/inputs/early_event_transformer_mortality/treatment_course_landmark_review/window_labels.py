"""Pupil and ventilator labels from the already-frozen event clocks."""
import numpy as np


SECONDS = 3600
HORIZON_H = 24


def observed_labels(occurred, recorded, codes, landmark_s, observed_s, index):
    horizon = landmark_s + HORIZON_H * SECONDS
    end = min(horizon, observed_s)
    complete = observed_s >= horizon
    first, last = occurred.searchsorted((landmark_s, end), side="right")
    t = occurred[first:last]
    visible = (recorded[first:last] <= end) & (t < observed_s)
    t, c = t[visible], codes[first:last][visible]
    nonreactive = (index["obs:pupil_left:nonreactive"], index["obs:pupil_right:nonreactive"])
    reactive = (index["obs:pupil_left:reactive"], index["obs:pupil_right:reactive"])
    if np.isin(c, nonreactive).any():
        pupil = 1.0
    elif np.isin(c, reactive).any():
        pupil = 0.0
    else:
        pupil = 2.0 if complete else np.nan
    starts = t[c == index["procedure:invasive_ventilation_order:start"]]
    stops = t[c == index["procedure:invasive_ventilation_order:stop"]]
    # Only a strictly later start cancels a stop. A tie in event time
    # supplies no evidence of a restart after that stop.
    cancelled = len(starts) and len(stops) and starts[-1] > stops[-1]
    return {"pupil_reactivity": pupil,
            "invasive_ventilation_start": 1.0 if len(starts) else (0.0 if complete else np.nan),
            "invasive_ventilation_stop": 1.0 if len(stops) and not cancelled else (0.0 if complete else np.nan)}
