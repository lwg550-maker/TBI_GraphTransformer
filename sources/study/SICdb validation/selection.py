"""The prespecified eICU 24-hour advancement and final model ordering."""
from random import Random

import numpy as np

from calibration_eval import profile
from common import require
from evaluation import aligned, bootstrap_brier, coverage, known_labels, subset_groups

M0 = "M0/shared"
ENCODERS = ("M1", "M2", "M3")
SHARED = (M0, *(model+"/shared" for model in ENCODERS))


def advancement_decision(delta_brier, candidate, baseline, rules):
    for metrics in (candidate, baseline):
        require(metrics["overall"]["status"] != "unavailable",
                "Overall calibration requires diagnosis before advancement")
    require(delta_brier is not None and np.isfinite(delta_brier), "No valid paired Brier estimate")
    comparable, deteriorated = [], []
    for field in ("overall", "local"):
        c, b = candidate[field], baseline[field]
        if c["status"] == "unavailable" or b["status"] == "unavailable":
            continue
        comparable.append(field)
        if c["status"] == "clear" and abs(c["estimate"]) > abs(b["estimate"]):
            deteriorated.append(field)
    return {"advances": delta_brier <= rules["brier_delta_max"] and not deteriorated,
            "delta_brier": delta_brier, "threshold": rules["brier_delta_max"],
            "comparable_calibration": comparable, "clear_calibration_deterioration": deteriorated,
            "calibration_on_pair": {metric: {"candidate": candidate[metric], "M0": baseline[metric]}
                                    for metric in ("overall", "local")}}


def common_profiles(keys, outcomes, probabilities, rules, bootstrap, fold=None, hospital=None):
    """All candidates use the same scored known-outcome patients for final ranking."""
    y = known_labels(outcomes, len(keys))
    pred = {name: aligned(keys, p) for name, p in probabilities.items()}
    complete = np.isfinite(y)
    for p in pred.values():
        complete &= np.isfinite(p)
    q = y[complete]
    f, h = subset_groups(fold, hospital, complete, len(y))
    return {"n": len(q), "deaths": int(q.sum()), "missing_from_common_known": int(np.isfinite(y).sum()-len(q)),
            "coverage": {name: coverage(y, p) for name, p in pred.items()},
            "common_profile": {name: profile(q, p[complete], rules, bootstrap, f, h)
                               for name, p in pred.items()}}


def compare_pair(keys, outcomes, candidate, reference, bootstrap, fold=None, hospital=None):
    y = known_labels(outcomes, len(keys))
    a, b = aligned(keys, candidate), aligned(keys, reference)
    ok = np.isfinite(y) & np.isfinite(a) & np.isfinite(b)
    q = y[ok]
    f, h = subset_groups(fold, hospital, ok, len(y))
    diff = (a[ok]-q)**2 - (b[ok]-q)**2
    out = {"n": len(q), "deaths": int(q.sum()), "delta_brier": float(diff.mean()) if len(diff) else None,
           "candidate_coverage": coverage(y, a), "reference_coverage": coverage(y, b),
           "brier_interval": bootstrap_brier(diff, bootstrap["replicates"], bootstrap["seed"], f, h)}
    return out, ok, q, a[ok], b[ok], f, h


def first_round(keys, outcomes, predictions, policy, fold, hospital):
    require(set(predictions) == set(SHARED), "Round one requires the four shared-input candidates")
    rules, bootstrap = policy["advancement"], policy["bootstrap"]
    report = common_profiles(keys, outcomes, predictions, rules, bootstrap, fold, hospital)
    profiles = report["common_profile"]
    paired, decisions, promoted = {}, {}, []
    for encoder in ENCODERS:
        model = encoder+"/shared"
        paired[model], mask, y, p, p0, f, h = compare_pair(
            keys, outcomes, predictions[model], predictions[M0], bootstrap, fold, hospital)
        if int(mask.sum()) == report["n"]:
            c, b = profiles[model], profiles[M0]
        else:
            c, b = profile(y, p, rules, bootstrap, f, h), profile(y, p0, rules, bootstrap, f, h)
        decisions[model] = advancement_decision(paired[model]["delta_brier"], c, b, rules)
        if decisions[model]["advances"]:
            promoted.append(encoder)
    paired["M3/shared-M1/shared"] = compare_pair(keys, outcomes, predictions["M3/shared"],
                                                predictions["M1/shared"], bootstrap, fold, hospital)[0]
    final = select_primary({M0: profiles[M0]}, (), policy["selection"]) if not promoted else None
    return {**report, "paired": paired, "advancement": decisions, "promoted": promoted, "final": final}


def finalists(promoted):
    require(len(set(promoted)) == len(promoted) and set(promoted) <= set(ENCODERS),
            "Unknown or duplicate promoted encoder")
    return [M0, *(m+"/"+kind for m in sorted(promoted) for kind in ("shared", "expanded"))]


def select_primary(profiles, promoted, settings):
    """Resolve a final common-sample ranking, retaining the lottery trace."""
    require(set(profiles) == set(finalists(promoted)), "Final comparison roster does not match advancement")
    require(settings["method"] == "same_eicu_oof_patients" and
            settings["tie_method"] == "python_random_choice_sorted_ids" and
            settings["fallback"] == "prefer_local_only_then_minimum_absolute_bias_then_brier_then_auroc",
            "Unknown model-selection rule")
    profiles = {name: profiles[name] for name in sorted(profiles)}
    unresolved = [name for name, info in profiles.items() if info["overall"]["status"] == "unavailable"]
    require(not unresolved, f"Diagnose unavailable overall calibration before ranking: {unresolved}")

    def miscalibrated(name):
        return [key for key in ("overall", "local") if profiles[name][key]["status"] == "clear"]

    trace = []
    draw = None
    if not promoted:
        pool = [M0]
        branch = "no_encoder_advances"
    else:
        def measured(name, rule):
            info = profiles[name]
            if rule == "brier_min":
                return info["brier"]
            if rule == "auroc_max":
                return -info["auroc"] if info["auroc"] is not None else None
            if rule == "abs_overall_min":
                return abs(info["overall"]["estimate"])
            if rule == "abs_local_min_if_all_estimable":
                return abs(info["local"]["estimate"])
            raise ValueError(f"Unknown ranking criterion: {rule}")

        pool = [name for name in profiles if not miscalibrated(name)]
        if pool:
            branch = "calibration_eligible"
            criteria = settings["normal_ties"]
        else:
            pool = [name for name in profiles if profiles[name]["overall"]["status"] != "clear"]
            if pool:
                branch = "all_clear_prefer_local_only"
                criteria = ("abs_local_min_if_all_estimable", "brier_min", "auroc_max")
            else:
                branch = "all_clear_on_overall"
                pool = list(profiles)
                criteria = ("abs_overall_min", "brier_min", "auroc_max")
        trace.append({"criterion": branch, "remaining": list(pool)})
        for rule in criteria:
            if len(pool) == 1:
                break
            if rule == "abs_local_min_if_all_estimable" and any(
                    profiles[name]["local"]["status"] == "unavailable" for name in pool):
                trace.append({"criterion": rule, "skipped": "local_unavailable", "remaining": list(pool)})
                continue
            v = {name: measured(name, rule) for name in pool}
            require(all(x is not None and np.isfinite(x) for x in v.values()),
                    f"Ranking criterion unavailable: {rule}")
            best = min(v.values())
            pool = [name for name in pool if v[name] == best]
            trace.append({"criterion": rule, "ranking_values": v, "remaining": list(pool)})
    if len(pool) > 1:
        names = sorted(pool)
        chosen = Random(settings["tie_seed"]).choice(names)
        draw = {"candidates": names, "selected": chosen, "seed": settings["tie_seed"],
                "method": settings["tie_method"]}
    else:
        chosen = pool[0]
    return {"selected": chosen, "branch": branch, "calibration_limitation": miscalibrated(chosen),
            "eligible_finalists": sorted(profiles), "ranking_trace": trace, "performance_tie": draw}


def second_round(keys, outcomes, predictions, promoted, policy, fold, hospital):
    require(promoted and set(predictions) == set(finalists(promoted)), "Invalid second-round roster")
    boot = policy["bootstrap"]
    report = common_profiles(keys, outcomes, predictions, policy["advancement"], boot, fold, hospital)
    paired = {}
    for model in promoted:
        for a, b in ((model+"/expanded", model+"/shared"), (model+"/shared", M0), (model+"/expanded", M0)):
            paired[a+"-"+b] = compare_pair(keys, outcomes, predictions[a], predictions[b],
                                          boot, fold, hospital)[0]
    final = select_primary(report["common_profile"], promoted, policy["selection"])
    return {**report, "paired": paired, "final": final}
