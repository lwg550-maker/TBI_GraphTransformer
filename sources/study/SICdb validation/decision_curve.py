"""Exploratory decision curves with a common scored denominator."""
import numpy as np

from common import require
from evaluation import aligned, coverage, draw_rows, interval, known_labels, subset_groups
from selection import M0


def compute_dca(keys, outcomes, scores, primary, settings, database, hour, fold=None, hospital=None):
    need = [primary] if primary == M0 else [primary, M0]
    require(set(need) <= set(scores), "Missing a declared DCA strategy")
    require(database in {"eicu", "mimic", "sicdb"} and hour in {12, 24} and settings["rule"] == "at_or_above",
            "Unknown decision-curve analysis scope")
    require((database == "eicu" and fold is not None and hospital is not None) or
            (database in ("mimic","sicdb") and fold is None and hospital is None), "Incorrect DCA bootstrap scope")
    grid = list(range(settings["threshold_start_pct"], settings["threshold_end_pct"]+1, settings["step_pct"]))
    report = settings["report_pct"]
    require(grid and len(set(report)) == len(report) and set(report) <= set(grid) and 0 < grid[0] <= grid[-1] < 100,
            "Invalid DCA threshold grid")
    pt = np.asarray(grid, dtype=float)/100
    odds = pt/(1-pt)

    y = known_labels(outcomes, len(keys))
    p = {m: aligned(keys, scores[m]) for m in need}
    ok = np.isfinite(y)
    for risk in p.values():
        ok &= np.isfinite(risk)
    yy = y[ok]
    counts = {"n": len(yy), "deaths": int(yy.sum()),
              "coverage": {m: coverage(y, risk) for m, risk in p.items()}}
    boot = settings["bootstrap"]
    meta = {"database": database, "hour": hour, "primary": primary, "threshold_pct": grid,
            "status": "ok" if len(yy) else "unavailable", "position": settings["position"],
            "bootstrap": {"seed": boot["seed"], "replicates": boot["replicates"],
                          "unit": "hospital_within_outer_fold" if database == "eicu" else "patient"},
            **counts}
    if not len(yy):
        return {**meta, "reason": "no_common_scored_known_outcomes", "curves": None,
                "representative": None, "valid_replicates": 0}
    select = np.asarray([grid.index(t) for t in report])
    f, h = subset_groups(fold, hospital, ok, len(y))
    risk_benefit = yy[:, None] - (1-yy[:, None])*odds[None, :]
    individual = {m: (risk[ok, None] >= pt[None, :])*risk_benefit for m, risk in p.items()}

    def differences(values):
        return {primary+"-"+ref: values[primary]-values[ref] for ref in (*need[1:], "treat_all", "treat_none")}

    pi = yy.mean()
    curves = {m: value.mean(axis=0) for m, value in individual.items()}
    curves.update(treat_all=pi-(1-pi)*odds, treat_none=np.zeros_like(pt))
    deltas = differences(curves)
    selected_odds = odds[select]
    selected = {m: value[:, select] for m, value in individual.items()}
    reps = {m: [] for m in (*curves, *deltas)}
    for idx in draw_rows(len(yy), boot, f, h):
        actual = yy[idx].mean()
        nb = {m: value[idx].mean(axis=0) for m, value in selected.items()}
        nb.update(treat_all=actual-(1-actual)*selected_odds, treat_none=np.zeros(len(select)))
        for name, value in {**nb, **differences(nb)}.items():
            reps[name].append(value)
    targets = {m: {"nb": value[select].tolist(), **interval(reps[m], boot["replicates"])}
               for m, value in {**curves, **deltas}.items()}
    return {**meta, "valid_replicates": len(reps[primary]),
            "curves": {m: value.tolist() for m, value in curves.items()},
            "net_benefit_differences": {m: value.tolist() for m, value in deltas.items()},
            "representative": {"threshold_pct": report, "values": targets}}
