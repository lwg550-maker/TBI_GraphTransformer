"""Time contract shared by the extended eICU preparation and its loader."""
from pathlib import Path

from numpy import asarray

BASE_EICU = (Path(__file__).resolve().parents[1])
SOURCE_SPLITS = {"train": "pretrain_train", "validation": "pretrain_validation"}
CAP_H = 600
LOOKBACK_H = 72
HORIZON_H = 24
EXTRACTION_H = CAP_H + HORIZON_H
LANDMARK_DIVISOR = 600
PREVIOUS_EXTRACTION_H = 96
ROSTER_EXPORT_H = 78
MINUTES = 60
SECONDS = 3600
LANDMARKS = (6, *range(12, CAP_H + 1, 12))
CLOCKS = asarray(LANDMARKS, dtype="int64") * SECONDS


def eligible_hours(observed_s):
    return LANDMARKS[:CLOCKS.searchsorted(observed_s, side="left")]


def history_slice(occurred, clock):
    start = occurred.searchsorted(max(0, clock - LOOKBACK_H * SECONDS), side="left")
    end = occurred.searchsorted(clock, side="right")
    return slice(start, end)


def history_length(occurred, recorded, clock):
    return int((recorded[history_slice(occurred, clock)] <= clock).sum())
