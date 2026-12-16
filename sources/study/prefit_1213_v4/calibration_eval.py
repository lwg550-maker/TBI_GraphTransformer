"""Absolute-risk calibration, fixed-knot spline and stratified intervals."""
import numpy as np
from scipy.optimize import linprog
from scipy.special import expit, logit
from sklearn.metrics import roc_auc_score

from common import require
from evaluation import draw_rows, interval, metric_values
from risk_core import fit_binomial_design


def probability_logit(p):
    eps = np.finfo(float).eps
    return logit(np.clip(p, eps, 1-eps))


def spline_design(logits, knots):
    """Restricted cubic spline with three knots and linear tails."""
    scaled = (np.asarray(logits) - knots[1])/(knots[2]-knots[0])
    a, b, c = (knots-knots[1])/(knots[2]-knots[0])
    weight = (c-a)/(c-b)
    v = np.maximum(scaled[..., None]-np.array([a, b, c]), 0.0)
    nonlinear = v[..., 0]**3 - weight*v[..., 1]**3 + (weight-1)*v[..., 2]**3
    # The exact right tail is linear. Evaluating it directly avoids cancellation.
    nonlinear = np.where(scaled > c, (c-a)**3-weight*(c-b)**3 +
                         3*((c-a)**2-weight*(c-b)**2)*(scaled-c), nonlinear)
    return np.stack((np.ones_like(scaled), scaled, nonlinear), axis=-1)


def spline_fit(design, y):
    if len(np.unique(y)) < 2:
        return None, "one_outcome_class"
    center = design[:, 1:].mean(axis=0)
    spread = design[:, 1:].std(axis=0)
    if not np.isfinite(spread).all() or np.any(spread <= 0):
        return None, "singular_spline_design"
    x = np.column_stack((design[:, 0], (design[:, 1:]-center)/spread))
    if not np.isfinite(x).all() or np.linalg.matrix_rank(x) < x.shape[1]:
        return None, "singular_spline_design"
    # A nonzero signed margin with no negative margins detects complete
    # or quasi separation in the spline basis, which is not linear in logit.
    signed = np.unique((2*y[:, None]-1)*x, axis=0)
    lp = linprog(-signed.mean(axis=0), A_ub=-signed, b_ub=np.zeros(len(signed)),
                 bounds=[(-1, 1)]*x.shape[1], method="highs")
    if not lp.success:
        return None, "separation_check_failed"
    if -lp.fun > 1e-8:
        return None, "spline_separation"
    coef = fit_binomial_design(x, y)
    if coef is None:
        return None, "spline_nonconvergence"
    b = coef[1:]/spread
    scaled = np.r_[coef[0]-center@b, b]
    if not np.isfinite(scaled).all():
        return None, "nonfinite_spline_coefficients"
    return scaled, None


def local_support(y, p, settings):
    margin_low, margin_high = settings["local_neighbourhood"]
    near = (p >= margin_low) & (p <= margin_high)
    info = {"n": int(near.sum()), "deaths": int(y[near].sum())}
    if not len(y):
        return info, "no_evaluation_rows"
    bounds = np.quantile(p, settings["local_support_quantiles"], method="linear")
    if not bounds[0] <= settings["local_probability"] <= bounds[1]:
        return info, "target_outside_central_90_percent"
    if len(np.unique(y[near])) < 2:
        return info, "neighbourhood_lacks_both_outcomes"
    return info, None


def assess_bias(value, ci, tolerance, reason=None):
    """Classify a bias by its full-precision percentile interval."""
    require(tolerance > 0, "Invalid tolerance band")
    item = {"estimate": value, "ci": ci, "reason": reason}
    if value is None or ci is None:
        status = "unavailable"
        item["reason"] = reason or "interval_unavailable"
    else:
        require(np.isfinite([value, *ci]).all() and len(ci) == 2 and ci[0] <= ci[1],
                "Invalid calibration estimate or interval")
        low, high = ci
        if low > tolerance or high < -tolerance:
            status = "clear"
        elif low >= -tolerance and high <= tolerance:
            status = "within"
        else:
            status = "uncertain"
    return {**item, "status": status}


def profile(y, p, settings, bootstrap, fold=None, hospital=None):
    """Full precision performance on the caller's scored, known-outcome sample."""
    y, p = np.asarray(y, dtype=float), np.asarray(p, dtype=float)
    require(y.ndim == 1 and p.shape == y.shape and np.isin(y, (0, 1)).all()
            and np.isfinite(p).all() and ((p >= 0) & (p <= 1)).all(), "Invalid calibration sample")
    out = metric_values(y, p)
    n_boot = bootstrap["replicates"]
    local_pt = settings["local_probability"]
    neighbour, support_reason = local_support(y, p, settings)
    target = probability_logit(local_pt)
    reason = "no_evaluation_rows"
    knots = curve_grid = curve_values = design = grid_design = target_design = None
    local = None
    if len(p):
        z = probability_logit(p)
        knots = np.quantile(z, settings["spline_knot_quantiles"], method="linear")
        reason = "coincident_knots"
        if np.all(np.diff(knots) > 0):
            design = spline_design(z, knots)
            coef, reason = spline_fit(design, y)
            if coef is not None:
                curve_grid = np.linspace(p.min(), p.max(), 51)
                grid_design = spline_design(probability_logit(curve_grid), knots)
                target_design = spline_design(target, knots)
                curve_values = expit(grid_design@coef)
                if support_reason is None:
                    local = float(expit(target_design@coef)-local_pt)
    draws = {k: [] for k in ("brier", "auroc", "calibration_bias", "local", "curve")}
    for idx in draw_rows(len(y), bootstrap, fold, hospital):
        obs, risk = y[idx], p[idx]
        draws["brier"].append(np.mean((risk-obs)**2))
        draws["calibration_bias"].append(obs.mean()-risk.mean())
        if out["auroc"] is not None and np.any(obs == 1) and np.any(obs == 0):
            draws["auroc"].append(roc_auc_score(obs, risk))
        if grid_design is not None:
            fitted, _ = spline_fit(design[idx], obs)
            if fitted is not None:
                draws["curve"].append(expit(grid_design@fitted))
                if local is not None and local_support(obs, risk, settings)[1] is None:
                    draws["local"].append(float(expit(target_design@fitted)-local_pt))
    ci = {k: interval(values, n_boot) for k, values in draws.items()}
    overall_state = assess_bias(out["calibration_bias"], ci["calibration_bias"]["ci"],
                                settings["overall_tolerance"], "no_evaluation_rows" if not len(y) else None)
    local_state = assess_bias(local, ci["local"]["ci"], settings["local_tolerance"], reason or support_reason)
    return {**out, "n": len(y), "deaths": int(y.sum()),
            "brier_interval": ci["brier"], "auroc_interval": ci["auroc"],
            "overall": {**overall_state, "valid_replicates": ci["calibration_bias"]["valid_replicates"]},
            "local": {**local_state, **neighbour, "target": local_pt,
                      "valid_replicates": ci["local"]["valid_replicates"]},
            "spline": {"knots": knots.tolist() if knots is not None else None, "reason": reason,
                       "grid": curve_grid.tolist() if curve_grid is not None else None,
                       "estimated_risk": curve_values.tolist() if curve_values is not None else None,
                       **ci["curve"]}}
