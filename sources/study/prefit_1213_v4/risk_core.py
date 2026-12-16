"""Fold-local risk-head and calibration routines. No clinical fit command."""
from __future__ import annotations

from dataclasses import dataclass
import warnings

import numpy as np
from scipy.optimize import brentq, minimize
from scipy.special import expit, logit
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression

from common import require
from split_layout import validate_layout


def checked_array(a, width):
    x = np.asarray(a, dtype=np.float64)
    require(x.ndim == 2 and x.shape[1] == width and not np.isinf(x).any(), "Invalid predictor matrix")
    return x


@dataclass(frozen=True)
class Transform:
    names: tuple[str, ...]
    raw_names: tuple[str, ...]
    median: np.ndarray
    mean: np.ndarray
    scale: np.ndarray

    def apply(self, x, names):
        require(tuple(names) == self.names, "Feature order differs")
        x = checked_array(x, len(self.names))
        raw, continuous = raw_columns(names, self.raw_names)
        check_raw_fields(x, names, raw)
        result = x.copy()
        v = x[:, continuous]
        result[:, continuous] = (np.where(np.isnan(v), self.median, v)-self.mean)/self.scale
        require(np.isfinite(result).all(), "Nonfinite transformed predictors")
        return result


def raw_columns(names, keep_raw):
    require(len(set(names)) == len(names) and set(keep_raw) <= set(names), "Invalid predictor order")
    raw = np.asarray([name in keep_raw for name in names], dtype=bool)
    return raw, ~raw


def check_raw_fields(x, names, raw):
    for idx in np.flatnonzero(raw):
        allowed = (-1, 0, 1) if names[idx] == "sex" else (0, 1)
        require(np.isin(x[:, idx], allowed).all(), f"Invalid encoded predictor: {names[idx]}")


def fit_transform(training, names, keep_raw):
    x = checked_array(training, len(names))
    require(len(x) > 0, "Empty training matrix")
    raw, continuous = raw_columns(names, keep_raw)
    check_raw_fields(x, names, raw)
    block = x[:, continuous]
    empty = np.isnan(block).all(axis=0)
    require(not empty.any(), f"No within-fold median: {np.asarray(names)[continuous][empty].tolist()}")
    med = np.nanmedian(block, axis=0)
    imputed = np.where(np.isnan(block), med, block)
    center = imputed.mean(axis=0)
    sd = imputed.std(axis=0, ddof=0)
    constant = np.ptp(imputed, axis=0) == 0
    center[constant] = med[constant]
    sd[constant] = 1.0
    require(np.isfinite(center).all() and np.isfinite(sd).all() and (sd > 0).all(),
            "Invalid within-fold scaling")
    return Transform(tuple(names), tuple(keep_raw), med, center, sd)


@dataclass(frozen=True)
class RiskHead:
    preprocessor: Transform
    c_value: float
    coefficient: np.ndarray
    intercept: float

    def logit(self, x, names):
        eta = self.preprocessor.apply(x, names) @ self.coefficient + self.intercept
        require(np.isfinite(eta).all(), "Nonfinite risk-head logits")
        return eta


def fit_head(x_train, y_train, names, keep_raw, c, config):
    require(c > 0 and len(x_train) == len(y_train) and set(y_train) == {0, 1},
            "Risk head requires training rows with both known outcome classes")
    scaler = fit_transform(x_train, names, keep_raw)
    reg = LogisticRegression(solver=config["solver"], C=float(c), l1_ratio=0.0,
                             max_iter=config["max_iter"], tol=config["tol"], fit_intercept=True)
    with warnings.catch_warnings():
        warnings.simplefilter("error", ConvergenceWarning)
        reg.fit(scaler.apply(x_train, names), y_train)
    require(np.isfinite(reg.coef_).all() and np.isfinite(reg.intercept_).all(),
            "Risk-head optimizer produced nonfinite coefficients")
    return RiskHead(scaler, float(c), reg.coef_[0].copy(), float(reg.intercept_[0]))


def fit_binomial_design(design, target):
    """Unpenalized binomial regression. Reject rank deficiency or nonconvergence."""
    x = np.asarray(design, dtype=np.float64)
    y = np.asarray(target, dtype=np.float64)
    if (x.ndim != 2 or y.shape != (len(x),) or set(y) != {0, 1}
            or not np.isfinite(x).all() or np.linalg.matrix_rank(x) != x.shape[1]):
        return None

    def loss(beta):
        eta = x @ beta
        value = np.mean(np.logaddexp(0.0, eta)-y*eta)
        gradient = x.T @ (expit(eta)-y)/len(y)
        return float(value), gradient

    start = np.zeros(x.shape[1], dtype=float)
    start[0] = logit(y.mean())
    fit = minimize(loss, start, jac=True, method="L-BFGS-B",
                   options={"maxiter": 2000, "ftol": 1e-14, "gtol": 1e-9})
    if not fit.success or not np.isfinite(fit.x).all() or not np.isfinite(fit.jac).all():
        return None
    if np.max(np.abs(fit.jac)) > 1e-6:
        return None
    return fit.x


def separated(raw, target):
    y0, y1 = raw[target == 0], raw[target == 1]
    return y0.max() <= y1.min() or y1.max() <= y0.min()


def offset_intercept(raw, rate):
    require(0 < rate < 1 and len(raw) and np.isfinite(raw).all(), "Bad fixed-slope calibration sample")
    margin = logit(rate)
    lo, hi = float(margin-np.max(raw)-1.0), float(margin-np.min(raw)+1.0)
    return float(brentq(lambda a: float(expit(raw+a).mean()-rate), lo, hi, xtol=1e-12))


def logistic_line(raw, target):
    """Free-intercept, free-slope calibration line. May return a negative slope."""
    raw, y = np.asarray(raw, dtype=float), np.asarray(target, dtype=float)
    require(raw.ndim == 1 and raw.shape == y.shape and np.isfinite(raw).all() and set(y) == {0, 1},
            "Two-class numeric calibration sample required")
    if raw.min() == raw.max():
        return None, "constant_logit"
    if separated(raw, y):
        return None, "separation"
    mean, sd = raw.mean(), raw.std(ddof=0)
    if not np.isfinite(sd) or sd <= 0:
        return None, "nonfinite_or_degenerate_scale"
    design = np.column_stack((np.ones(len(y)), (raw-mean)/sd))
    solution = fit_binomial_design(design, y)
    if solution is None:
        return None, "nonconvergence"
    slope = float(solution[1]/sd)
    intercept = float(solution[0]-slope*mean)
    if not np.isfinite([intercept, slope]).all():
        return None, "nonfinite_parameters"
    return (intercept, slope), None


@dataclass(frozen=True)
class Calibrator:
    method: str
    intercept: float
    slope: float
    reason: str | None
    rate: float

    def logit(self, raw):
        raw = np.asarray(raw, dtype=np.float64)
        require(np.isfinite(raw).all(), "Nonfinite uncalibrated logits")
        eta = self.intercept + self.slope*raw
        require(np.isfinite(eta).all(), "Nonfinite calibrated logits")
        return eta

    def probability(self, raw):
        return expit(self.logit(raw))


def fit_calibrator(raw, target):
    raw, y = np.asarray(raw, dtype=np.float64), np.asarray(target, dtype=np.float64)
    line, reason = logistic_line(raw, y)
    rate = float(y.mean())
    if reason == "constant_logit":
        return Calibrator("constant_probability", float(logit(rate)), 0.0, reason, rate)
    if line and line[1] > 0:
        return Calibrator("logistic", line[0], line[1], None, rate)
    return Calibrator("unit_slope", offset_intercept(raw, rate), 1.0,
                      reason or "nonpositive_slope", rate)


def tune_c(x, y, names, keep_raw, splits, column, config):
    tests = [s for (c, _), s in splits.items() if c == column]
    require(len(tests) == 4, f"C selection must use four folds: {column}")
    rows = np.concatenate([s.valid for s in tests])
    require(len(rows) == len(np.unique(rows)), "Rows repeated across C-selection folds")
    scores = {}
    for c in config["C"]:
        residuals = []
        for s in tests:
            head = fit_head(x[s.train], y[s.train], names, keep_raw, c, config)
            residuals.append((expit(head.logit(x[s.valid], names))-y[s.valid])**2)
        scores[c] = float(np.concatenate(residuals).mean())
    best = min(scores, key=lambda c: (scores[c], c))
    return best, scores


@dataclass(frozen=True)
class OuterResult:
    validation_indices: np.ndarray
    raw_logits: np.ndarray
    calibrated_probabilities: np.ndarray
    head: RiskHead
    calibrator: Calibrator
    calibration_indices: np.ndarray
    calibration_raw_logits: np.ndarray
    inner_c_values: tuple[float, ...]


def fit_outer_fold(x, y, names, keep_raw, splits, outer_fold, config):
    """Calibration uses OOF training logits from their own nested C searches."""
    outer = splits["outer_fold", outer_fold]
    cal_col = f"o{outer_fold}_calibration_and_c"
    cal_indices, cal_logits, chosen_c = [], [], []
    for k in range(1, 5):
        s = splits[cal_col, k]
        best, _ = tune_c(x, y, names, keep_raw, splits, f"o{outer_fold}_cal{k}_c", config)
        head = fit_head(x[s.train], y[s.train], names, keep_raw, best, config)
        cal_indices.append(s.valid)
        cal_logits.append(head.logit(x[s.valid], names))
        chosen_c.append(best)
    used, logodds = np.concatenate(cal_indices), np.concatenate(cal_logits)
    require(np.array_equal(np.sort(used), outer.train), "Calibration OOF scope mismatch")
    calibration = fit_calibrator(logodds, y[used])
    best, _ = tune_c(x, y, names, keep_raw, splits, cal_col, config)
    head = fit_head(x[outer.train], y[outer.train], names, keep_raw, best, config)
    raw = head.logit(x[outer.valid], names)
    return OuterResult(outer.valid, raw, calibration.probability(raw), head, calibration,
                       used, logodds, tuple(chosen_c))


def nested_oof(x, y, names, keep_raw, hospitals, assignments, config):
    y = np.asarray(y, dtype=float)
    checked_array(x, len(names))
    require(len(x) == len(y), "Prediction and outcome row counts differ")
    splits = validate_layout(y, hospitals, assignments)
    raw, calibrated = np.full(len(y), np.nan), np.full(len(y), np.nan)
    trace = []
    for j in range(1, 6):
        result = fit_outer_fold(x, y, names, keep_raw, splits, j, config)
        i = result.validation_indices
        require(np.isnan(raw[i]).all(), "Duplicate held-out prediction")
        raw[i] = result.raw_logits
        calibrated[i] = result.calibrated_probabilities
        trace.append(result)
    require(np.array_equal(np.isfinite(raw), np.isfinite(y)), "Incomplete/extra outer predictions")
    return raw, calibrated, trace


def fit_deployment(x, y, names, keep_raw, hospitals, assignments, outer_raw_logits, config):
    y = np.asarray(y, dtype=float)
    raw = np.asarray(outer_raw_logits, dtype=float)
    known = np.isfinite(y)
    require(raw.shape == y.shape and np.array_equal(np.isfinite(raw), known),
            "Deployment calibration needs raw OOF logits for all and only known outcomes")
    splits = validate_layout(y, hospitals, assignments)
    c, _ = tune_c(x, y, names, keep_raw, splits, "deployment_c", config)
    return fit_head(x[known], y[known], names, keep_raw, c, config), fit_calibrator(raw[known], y[known])
