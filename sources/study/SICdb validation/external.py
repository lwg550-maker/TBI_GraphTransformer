import numpy as np
from evaluation import aligned, fixed_q_report, interval, draw_rows
from calibration_eval import profile, probability_logit
from selection import M0, compare_pair
from risk_core import offset_intercept,logistic_line
from common import require
def external_performance(keys, outcomes, scores, record, policy, score_failures=None):
    y = np.asarray(outcomes, dtype=float)
    primary = record["primary"]
    require(set(scores) == set(record["validation_roster"]), "Wrong external validation roster")
    boot, calibration = policy["bootstrap"], policy["advancement"]
    risk = {name: aligned(keys, values) for name, values in scores.items()}
    metrics = {}
    for m, p in risk.items():
        evaluated = np.isfinite(y) & np.isfinite(p)
        metrics[m] = profile(y[evaluated], p[evaluated], calibration, boot)
        metrics[m]["score_failure"] = (score_failures or {}).get(m)
        metrics[m]["n_scored"] = int(np.isfinite(p).sum())
        metrics[m]["score_fraction"] = float(np.isfinite(p).mean()) if len(p) else None
    pairs = {}
    if primary != M0:
        if len(scores) == 3:
            shared, expanded = primary.split("/", 1)[0]+"/shared", primary.split("/", 1)[0]+"/expanded"
            contrasts = ((expanded, shared), (shared, M0), (expanded, M0))
        else:
            contrasts = ((primary, M0),)
        for a, b in contrasts:
            pairs[a+"-"+b] = compare_pair(keys, y, scores[a], scores[b], boot)[0]
    cuts = record["Q_cutpoints"]
    q = fixed_q_report(keys, y, scores[primary], cuts)
    q_cases = {"share": [], "death_coverage": [], **{f"observed_q{j}": [] for j in (1, 2, 3, 4)}}
    for idx in draw_rows(len(y), boot):
        # Bootstrap row identities are new positions, so repeated patients are retained.
        r = fixed_q_report(range(len(idx)), y[idx], dict(enumerate(risk[primary][idx])), cuts)
        for k, v in {"share": r["q4_scored_share"], "death_coverage": r["q4_death_coverage"],
                     **{f"observed_q{v['q']}": v["observed_risk"] for v in r["groups"]}}.items():
            if v is not None:
                q_cases[k].append(v)
    return {"models": metrics, "paired": pairs, "fixed_q": q,
            "q_intervals": {k: interval(v, boot["replicates"]) for k, v in q_cases.items()}}
