"""Patient alignment, paired Brier comparisons, cluster draws and fixed-Q denominators."""
import numpy as np
from sklearn.metrics import roc_auc_score
from scipy.special import logit

from common import require
from risk_core import logistic_line, offset_intercept


def aligned(keys, probabilities):
    require(len(keys) == len(set(keys)), "Duplicate cohort key")
    require(set(probabilities) <= set(keys), "Prediction contains an out-of-cohort patient")
    x = np.asarray([probabilities.get(k, np.nan) for k in keys], dtype=np.float64)
    require(not np.isinf(x).any() and ((x[np.isfinite(x)] >= 0) & (x[np.isfinite(x)] <= 1)).all(),
            "Invalid probability")
    return x


def known_labels(outcome, n):
    y = np.asarray(outcome, dtype=np.float64)
    require(y.shape == (n,) and np.isin(y[~np.isnan(y)], (0, 1)).all(), "Invalid evaluation outcomes")
    return y


def metric_values(y, p):
    if not len(y):
        return {"brier": None, "auroc": None, "calibration_bias": None,
                "calibration_intercept": None, "calibration_slope": None}
    result = {"brier": float(np.mean((p-y)**2)),
              "calibration_bias": float(y.mean()-p.mean()),
              "auroc": None, "calibration_intercept": None, "calibration_slope": None}
    if set(y) == {0, 1}:
        result["auroc"] = float(roc_auc_score(y, p))
        # Calibration assessment uses calibrated logits. Exact 0 or 1 can arise
        # from floating-point rounding, so clip only for logit conversion.
        epsilon = np.finfo(np.float64).eps
        raw = logit(np.clip(p, epsilon, 1-epsilon))
        result["calibration_intercept"] = offset_intercept(raw, y.mean())
        line, reason = logistic_line(raw, y)
        if line:
            result["calibration_slope"] = line[1]
        else:
            result["calibration_slope_unavailable"] = reason
    return result


def coverage(y, p):
    eligible = len(y)
    valid = np.isfinite(p)
    known = np.isfinite(y)
    return {"eligible": eligible, "scored": int(valid.sum()),
            "eligible_known_outcomes": int(known.sum()), "scored_known_outcomes": int((valid & known).sum()),
            "scored_unknown_outcomes": int((valid & ~known).sum()),
            "score_fraction": float(valid.sum()/eligible) if eligible else None}


def paired_brier(keys, outcome, candidate, reference):
    y = known_labels(outcome, len(keys))
    p, q = aligned(keys, candidate), aligned(keys, reference)
    paired = np.flatnonzero(np.isfinite(y) & np.isfinite(p) & np.isfinite(q))
    case = y[paired]
    pred, comp = p[paired], q[paired]
    diff = (pred-case)**2-(comp-case)**2
    summary = {"n": len(paired), "deaths": int(case.sum()), "delta_brier": float(diff.mean()) if len(diff) else None,
               "candidate_coverage": coverage(y, p), "reference_coverage": coverage(y, q),
               "candidate_on_pair": metric_values(case, pred), "reference_on_pair": metric_values(case, comp)}
    return summary, paired, diff


def bootstrap_brier(differences, replicates, seed, fold=None, hospital=None):
    """Use paired patient or within-fold hospital draws on matched cases."""
    d = np.asarray(differences, dtype=np.float64)
    require(d.ndim == 1 and np.isfinite(d).all() and replicates > 0, "Invalid paired loss sample")
    rng = np.random.default_rng(seed)
    if len(d) == 0:
        return {"ci": None, "valid_replicates": 0, "requested_replicates": replicates}
    samples = []
    if fold is None and hospital is None:
        for _ in range(replicates):
            samples.append(float(d[rng.integers(len(d), size=len(d))].mean()))
    else:
        f, g = np.asarray(fold), np.asarray(hospital)
        require(f.shape == g.shape == d.shape and not np.any(f <= 0), "Invalid hospital strata")
        require(all(np.count_nonzero([np.any((f == j) & (g == h)) for j in np.unique(f)]) == 1
                    for h in np.unique(g)), "A hospital occurs in several outer test folds")
        group_arrays = []
        for j in np.unique(f):
            ids = np.unique(g[f == j])
            group_arrays.append((np.array([d[(f == j) & (g == h)].sum() for h in ids]),
                                 np.array([np.count_nonzero((f == j) & (g == h)) for h in ids])))
        for _ in range(replicates):
            total, denominator = 0.0, 0
            for sums, sizes in group_arrays:
                indices = rng.integers(len(sums), size=len(sums))
                total += sums[indices].sum()
                denominator += sizes[indices].sum()
            samples.append(float(total/denominator))
    return {"ci": np.quantile(samples, (0.025, 0.975), method="linear").tolist(),
            "valid_replicates": len(samples), "requested_replicates": replicates}


def q_cutpoints(probabilities):
    p = np.asarray(probabilities, dtype=np.float64)
    require(p.ndim == 1 and len(p) and np.isfinite(p).all() and ((p >= 0) & (p <= 1)).all(),
            "Q cutpoints require probability for every eligible development window")
    return np.quantile(p, (0.25, 0.5, 0.75), method="linear")


def assign_q(p, cutpoints):
    p, cut = np.asarray(p, dtype=float), np.asarray(cutpoints, dtype=float)
    require(cut.shape == (3,) and np.isfinite(cut).all() and
            (np.diff(cut) >= 0).all() and ((cut >= 0) & (cut <= 1)).all(), "Invalid Q cutpoints")
    scored = np.isfinite(p)
    require(p.ndim == 1 and not np.isinf(p).any() and
            ((p[scored] >= 0) & (p[scored] <= 1)).all(), "Invalid risk probabilities")
    group = np.zeros(len(p), dtype=np.uint8)
    group[scored] = np.searchsorted(cut, p[scored], side="left")+1
    return group


def fixed_q_report(keys, outcome, risk, cutpoints):
    y = known_labels(outcome, len(keys))
    p = aligned(keys, risk)
    groups = assign_q(p, cutpoints)
    counts = []
    for j in (1, 2, 3, 4):
        mask = groups == j
        complete = mask & np.isfinite(y)
        counts.append({"q": j, "scored": int(mask.sum()), "known": int(complete.sum()),
                       "unknown": int(np.count_nonzero(mask & np.isnan(y))),
                       "deaths": int(np.count_nonzero(complete & (y == 1))),
                       "mean_predicted_risk_known": float(p[complete].mean()) if complete.any() else None,
                       "observed_risk": float(y[complete].mean()) if complete.any() else None})
    score_count, deaths = np.count_nonzero(groups), int(np.nansum(y))
    return {"groups": counts, "coverage": coverage(y, p),
            "q4_scored_share": counts[-1]["scored"]/score_count if score_count else None,
            "q4_death_coverage": counts[-1]["deaths"]/deaths if deaths else None,
            "all_eligible_known_deaths": deaths}


def draw_rows(n, settings, fold=None, hospital=None):
    """Rows in each shared patient or hospital-stratified bootstrap draw."""
    require(settings["replicates"] > 0 and (fold is None) == (hospital is None),
            "Invalid bootstrap settings")
    if not n:
        return
    rng = np.random.default_rng(settings["seed"])
    if fold is None:
        for _ in range(settings["replicates"]):
            yield rng.integers(n, size=n)
        return
    f, g = np.asarray(fold), np.asarray(hospital)
    require(f.shape == g.shape == (n,) and (f > 0).all(), "Invalid hospital bootstrap strata")
    membership = {}
    for site, block in zip(g, f, strict=True):
        require(membership.setdefault(site, block) == block, "A hospital occurs in multiple folds")
    clusters = [[np.flatnonzero((f == block) & (g == site)) for site in np.unique(g[f == block])]
                for block in np.unique(f)]
    for _ in range(settings["replicates"]):
        yield np.concatenate([sites[i] for sites in clusters for i in rng.integers(len(sites), size=len(sites))])


def interval(samples, requested):
    values = np.asarray(samples, dtype=float)
    return {"ci": (np.quantile(values, (0.025, 0.975), axis=0, method="linear").tolist()
                   if len(values) >= 2 else None),
            "valid_replicates": len(values), "requested_replicates": requested}


def subset_groups(fold, hospital, idx, n):
    require((fold is None) == (hospital is None), "Both fold and hospital are required")
    if fold is None:
        return None, None
    f, g = np.asarray(fold), np.asarray(hospital)
    require(f.shape == g.shape == (n,), "Invalid cohort bootstrap index")
    return f[idx], g[idx]
