"""Decode the published 5/4/4 hospital-level split layout."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.model_selection import StratifiedGroupKFold

from common import require


@dataclass(frozen=True)
class Split:
    column: str
    fold: int
    train: np.ndarray
    valid: np.ndarray


def generate_folds(y, hospitals, seed):
    """Generate group assignments in the caller's fixed patient order."""
    n = len(y)
    result = {}

    def assign(name, eligible, n_splits):
        col = np.zeros(n, dtype=np.int8)
        splitter = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
        for fold, (_, valid) in enumerate(
                splitter.split(eligible, y[eligible], groups=hospitals[eligible]), 1):
            col[eligible[valid]] = fold
        result[name] = col
        return col

    known_idx = np.flatnonzero(np.isfinite(y))
    outer = assign("outer_fold", known_idx, 5)
    for j in range(1, 6):
        outer_train = known_idx[outer[known_idx] != j]
        calibration = assign(f"o{j}_calibration_and_c", outer_train, 4)
        for k in range(1, 5):
            cal_train = outer_train[calibration[outer_train] != k]
            assign(f"o{j}_cal{k}_c", cal_train, 4)
    assign("deployment_c", known_idx, 4)
    return result


def validate_layout(y, hospitals, folds):
    """Reuse the column encoding to reconstruct all train and validation sets."""
    y = np.asarray(y, dtype=np.float64)
    n = len(y)
    require(y.shape == (n,) and np.asarray(hospitals).shape == (n,), "Bad outcome/group width")
    require(np.isin(y[~np.isnan(y)], (0, 1)).all(), "Unexpected outcome")
    known = ~np.isnan(y)
    splits = {}

    def check(column, scope, k):
        require(column in folds, f"Missing fold column: {column}")
        v = np.asarray(folds[column])
        require(v.shape == (n,) and np.array_equal(v > 0, scope) and
                set(np.unique(v[scope])) == set(range(1, k + 1)) and (v[~scope] == 0).all(),
                f"Wrong fold scope: {column}")
        require(not (scope & ~known).any(), f"Unknown outcome in {column}")
        group_to_fold = {}
        for group, fold in zip(hospitals[scope], v[scope], strict=True):
            require(group_to_fold.setdefault(group, fold) == fold, f"Hospital crosses folds: {column}")
        for fold in range(1, k + 1):
            tr = np.flatnonzero(scope & (v != fold))
            va = np.flatnonzero(scope & (v == fold))
            require(set(y[tr]) == set(y[va]) == {0, 1}, f"Missing outcome class: {column}.{fold}")
            splits[column, fold] = Split(column, fold, tr, va)
        return v

    outer = check("outer_fold", known, 5)
    for j in range(1, 6):
        outer_train = known & (outer != j)
        calibration = check(f"o{j}_calibration_and_c", outer_train, 4)
        for k in range(1, 5):
            check(f"o{j}_cal{k}_c", outer_train & (calibration != k), 4)
    check("deployment_c", known, 4)
    require(len(splits) == 109 and {column for column, _ in splits} == set(folds),
            "Incomplete or additional fold columns")
    return splits
