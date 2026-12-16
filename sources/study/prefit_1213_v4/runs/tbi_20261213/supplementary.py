"""Planned analyses on the same released cohorts and locked models.

Run from sources/study with Python -I -B -X utf8. Results stay in this run.
"""
import argparse
import csv
from collections import Counter, defaultdict
from io import StringIO
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).absolute().parents[2]))
from fit_entry import (
    clinical_context, compare_pair, development_arrays, extension_receipt,
    fit_oof, load_stage, matrix_for, prediction_map, run_file, same_development_cohort,
    save_stage, selected_24, validate_oof, verified_joint_lock,
)
from common import (
    digest, json_lines, local, no_links, output, publish_bytes, read_json, require, table,
)
from prepared import load_matrix
from calibration_eval import probability_logit, profile, spline_design
from evaluation import assign_q, draw_rows, fixed_q_report, interval
from model_lock import score_locked
from risk_core import (
    fit_binomial_design, fit_head, fit_transform, logistic_line, offset_intercept, tune_c,
)
from selection import M0
from split_layout import validate_layout

import numpy as np
from scipy.special import expit
from scipy.stats import t as student_t
from sklearn.metrics import roc_auc_score

RUN = Path(__file__).parent.name


def write_csv(name, fields, rows):
    buffer = StringIO(newline="")
    writer = csv.DictWriter(buffer, fields, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    publish_bytes(output(f"runs/{RUN}/{name}"), buffer.getvalue().encode("utf-8-sig"))


def profile_options(policy):
    return policy["advancement"], policy["bootstrap"]


def internal_result(hour, provenance):
    return selected_24(RUN, provenance)[0] if hour == 24 else load_stage(RUN, "fit12.json", provenance)


def save_supplement(name, result, provenance):
    result["program_sha256"] = digest(Path(__file__).absolute())
    result["joint_lock_sha256"] = digest(local(run_file(RUN, "model_lock.json")))
    save_stage(RUN, name, result, provenance)


def calibration_line_intervals(y, risk, bootstrap, fold=None, hospitals=None):
    intercept, slope = [], []
    raw = probability_logit(risk)
    for i in draw_rows(len(y), bootstrap, fold, hospitals):
        if np.unique(y[i]).size != 2:
            continue
        intercept.append(offset_intercept(raw[i], y[i].mean()))
        line, _ = logistic_line(raw[i], y[i])
        if line is not None:
            slope.append(line[1])
    return {
        "intercept": interval(intercept, bootstrap["replicates"]),
        "slope": interval(slope, bootstrap["replicates"]),
    }


def gcs_sensitivity(meta, policy, provenance, lock):
    result = {}
    for hour in (24, 12):
        primary = lock["landmarks"][str(hour)]["primary"]
        earlier = internal_result(hour, provenance)
        oof = dict(earlier["oof"])
        if hour == 24:
            oof.update(load_stage(RUN, "round1.json", provenance)["oof"])
        source = extension_receipt(RUN, primary) if hour == 12 else None
        baseline = load_matrix("eicu", hour, M0)
        windows = baseline.window_ids
        y, hospitals, assignments = development_arrays(baseline)
        fold = assignments["outer_fold"]
        known = np.isfinite(y)
        result[str(hour)] = {}
        for model, formal in oof.items():
            ref = matrix_for(meta, RUN, "eicu", hour, model, ext=source, primary=primary)
            validate_oof(formal, ref)
            nursing = matrix_for(meta, RUN, "eicu", hour, model, "nursing_only", source, primary)
            same_development_cohort(ref, nursing)
            other = fit_oof(nursing, policy)
            validate_oof(other, nursing)
            predictors = prediction_map({"formal": formal, "nursing_only": other})
            other_risk = np.asarray(other["calibrated_probability"], dtype=float)[known]
            formal_risk = np.asarray(formal["calibrated_probability"], dtype=float)[known]
            paired = compare_pair(windows, y, predictors["formal"], predictors["nursing_only"],
                                  policy["bootstrap"], fold, hospitals)[0]
            result[str(hour)][model] = {
                "paired_formal_minus_nursing": paired,
                "formal": profile(y[known], formal_risk, *profile_options(policy), fold[known], hospitals[known]),
                "nursing_only": profile(y[known], other_risk, *profile_options(policy), fold[known], hospitals[known]),
                "nursing_only_oof": other,
            }
            print(f"GCS sensitivity {hour}h {model} done", flush=True)
    save_supplement("gcs_sensitivity.json", result, provenance)


def small_logistic(x, y):
    fit = fit_binomial_design(x, y)
    require(fit is not None, "Unpenalized second-level model could not be estimated")
    return fit


def graph_score(meta, policy, provenance):
    transformer = load_matrix("eicu", 24, "M1/shared")
    gnn = load_matrix("eicu", 24, "M2/shared")
    same_development_cohort(transformer, gnn)
    graph = gnn.x[:, 7:]
    graph_cols = gnn.columns[7:]
    y, sites, assignments = development_arrays(transformer)
    splits = validate_layout(y, sites, assignments)
    config = policy["risk_head"]
    x, cols, raw = transformer.x, transformer.columns, transformer.keep_raw
    scores = {name: np.full(len(y), np.nan) for name in ("r1", "rG", "baseline", "increment")}
    trace = []
    for fold in range(1, 6):
        prefix = f"o{fold}_calibration_and_c"
        outer = splits["outer_fold", fold]
        train_indices, time_logits, graph_logits, pairs = [], [], [], []
        for inner in range(1, 5):
            inner_train = splits[prefix, inner]
            tune = f"o{fold}_cal{inner}_c"
            c_time, _ = tune_c(x, y, cols, raw, splits, tune, config)
            c_graph, _ = tune_c(graph, y, graph_cols, (), splits, tune, config)
            tr, va = inner_train.train, inner_train.valid
            time_logits.append(fit_head(x[tr], y[tr], cols, raw, c_time, config).logit(x[va], cols))
            graph_logits.append(fit_head(graph[tr], y[tr], graph_cols, (), c_graph, config).logit(graph[va], graph_cols))
            train_indices.extend(va)
            pairs.append({"inner_fold": inner, "C_m1": c_time, "C_graph": c_graph})
        np.testing.assert_array_equal(np.sort(train_indices), outer.train)
        inner_y = y[train_indices]
        r1, rg = np.concatenate(time_logits), np.concatenate(graph_logits)
        mu_g, sd_g = float(rg.mean()), float(rg.std())
        mu_1, sd_1 = float(r1.mean()), float(r1.std())
        # Scaling r1 for numerical conditioning represents the same linear term.
        r1_variable = bool(sd_1 > 0)
        x0 = np.column_stack((np.ones(len(r1)), (r1-mu_1)/sd_1)) if r1_variable else np.ones((len(r1), 1))
        coef0 = small_logistic(x0, inner_y)
        coef1 = small_logistic(np.column_stack((x0, (rg-mu_g)/sd_g)), inner_y) if sd_g > 0 else None
        c_time, _ = tune_c(x, y, cols, raw, splits, prefix, config)
        c_graph, _ = tune_c(graph, y, graph_cols, (), splits, prefix, config)
        tr, va = outer.train, outer.valid
        time_pred = fit_head(x[tr], y[tr], cols, raw, c_time, config).logit(x[va], cols)
        graph_pred = fit_head(graph[tr], y[tr], graph_cols, (), c_graph, config).logit(graph[va], graph_cols)
        x0test = np.column_stack((np.ones(len(va)), (time_pred-mu_1)/sd_1)) if r1_variable else np.ones((len(va), 1))
        scores["r1"][va], scores["rG"][va] = time_pred, graph_pred
        scores["baseline"][va] = expit(x0test @ coef0)
        scores["increment"][va] = (expit(np.column_stack((x0test, (graph_pred-mu_g)/sd_g)) @ coef1)
                                   if coef1 is not None else scores["baseline"][va])
        trace.append({"fold": fold, "n_train": len(tr), "n_valid": len(va), "deaths_valid": int(y[va].sum()),
                      "beta": float(coef1[-1]) if coef1 is not None else None,
                      "conditional_or": float(np.exp(coef1[-1])) if coef1 is not None else None,
                      "graph_mu": mu_g, "graph_sigma": sd_g, "status": "ok" if sd_g > 0 else "constant_graph_score",
                      "m1_mu": mu_1, "m1_sigma": sd_1, "baseline_coef": coef0.tolist(),
                      "increment_coef": coef1.tolist() if coef1 is not None else None,
                      "C_m1": c_time, "C_graph": c_graph, "inner": pairs})
        print(f"Graph risk score outer fold {fold}/5 done", flush=True)
    known = np.isfinite(y)
    r1_published = load_stage(RUN, "round1.json", provenance)["oof"]["M1/shared"]["raw_logit"]
    np.testing.assert_allclose(scores["r1"], np.asarray(r1_published, dtype=float), rtol=1e-12, atol=1e-12)
    for s in scores.values():
        np.testing.assert_array_equal(np.isfinite(s), known)
    fold = assignments["outer_fold"]
    yy, f, h = y[known], fold[known], sites[known]
    graph_risk = scores["rG"][known]
    draws = [roc_auc_score(yy[rows], graph_risk[rows]) for rows in draw_rows(len(yy), policy["bootstrap"], f, h)
             if np.unique(yy[rows]).size == 2]
    result = {
        "n": len(yy), "deaths": int(yy.sum()),
        "rG_auroc": float(roc_auc_score(yy, graph_risk)),
        "rG_auroc_interval": interval(draws, policy["bootstrap"]["replicates"]),
        "fold_parameters": trace,
    }
    views = {k: dict(zip(transformer.window_ids[known].tolist(), scores[k][known].tolist(), strict=True))
             for k in ("baseline", "increment")}
    for name in views:
        result[name] = profile(yy, scores[name][known], *profile_options(policy), f, h)
    result["increment_minus_baseline"] = compare_pair(transformer.window_ids, y, views["increment"], views["baseline"],
                                                     policy["bootstrap"], fold, sites)[0]
    result["predictions"] = [{"window_id": str(key), **{k: float(v[i]) for k, v in scores.items()}}
                             for i, key in enumerate(transformer.window_ids) if known[i]]
    save_supplement("graph_score.json", result, provenance)


def sandwich_column(x, y, sites, last):
    coef = fit_binomial_design(x, y)
    if coef is None:
        return None, None
    probs = expit(x @ coef)
    try:
        bread = np.linalg.inv(x.T @ (x * (probs*(1-probs))[:, None]))
    except np.linalg.LinAlgError:
        return None, None
    groups = np.unique(sites)
    group_score = np.array([(y[sites == g]-probs[sites == g]) @ x[sites == g] for g in groups])
    adjustment = (len(groups)/(len(groups)-1)) * ((len(y)-1)/(len(y)-x.shape[1]))
    variance = adjustment * float(np.sum((group_score @ bread[:, last])**2))
    if not np.isfinite(variance) or variance <= 0:
        return coef, None
    return coef, np.sqrt(variance)


def bh_adjust(records, p_key, q_key):
    for row in records:
        row[q_key] = None
    available = sorted([row for row in records if row[p_key] is not None], key=lambda row: row[p_key])
    q = 1.
    for i in range(len(available)-1, -1, -1):
        q = min(q, available[i][p_key]*len(available)/(i+1))
        available[i][q_key] = q


def transformer_dimensions(meta, policy, provenance):
    prepared = load_matrix("eicu", 24, "M1/shared")
    y, sites, _ = development_arrays(prepared)
    known = np.isfinite(y)
    y, sites = y[known], sites[known]
    baseline_cols = prepared.columns[:7]
    baseline = prepared.x[known, :7]
    transform = fit_transform(baseline, baseline_cols, prepared.keep_raw)
    baseline = transform.apply(baseline, baseline_cols)
    fixed = np.column_stack((np.ones(len(y)), baseline[:, np.ptp(baseline, axis=0) > 0]))
    df = len(np.unique(sites))-1
    critical = student_t.ppf(.975, df)
    results = []
    for col, raw in zip(prepared.columns[7:], prepared.x[known, 7:].T, strict=True):
        row = {"dimension": col, "n": len(y), "deaths": int(y.sum()), "training_sd": float(raw.std()),
               **dict.fromkeys(("linear_or", "linear_ci_low", "linear_ci_high", "linear_p", "nonlinear_p",
                                "raw_p10", "raw_p50", "raw_p90", "risk_at_p10", "risk_at_p50", "risk_at_p90"))}
        if row["training_sd"] == 0:
            results.append({**row, "linear_status": "constant", "nonlinear_status": "constant"})
            continue
        z = (raw - raw.mean()) / row["training_sd"]
        linear, se = sandwich_column(np.column_stack((fixed, z)), y, sites, -1)
        row["linear_status"] = "ok" if se is not None else "unavailable"
        if se is not None:
            beta = linear[-1]
            row.update(linear_or=float(np.exp(beta)), linear_ci_low=float(np.exp(beta-critical*se)),
                       linear_ci_high=float(np.exp(beta+critical*se)),
                       linear_p=float(2*student_t.sf(abs(beta/se), df)))
        knots = np.quantile(z, [.1,.5,.9])
        for q, value in zip(("raw_p10", "raw_p50", "raw_p90"), np.quantile(raw, [.1,.5,.9]), strict=True):
            row[q] = float(value)
        row["nonlinear_status"] = "coincident_knots"
        if np.all(np.diff(knots) > 0):
            basis = spline_design(z, knots)[:, 1:]
            center, scale = basis.mean(axis=0), basis.std(axis=0)
            if np.all(scale > 0):
                design = np.column_stack((fixed, (basis-center)/scale))
                coef, se = sandwich_column(design, y, sites, -1)
                row["nonlinear_status"] = "ok" if se is not None else "unavailable"
                if se is not None:
                    row["nonlinear_p"] = float(2*student_t.sf(abs(coef[-1]/se), df))
                    grid = (spline_design(knots, knots)[:, 1:]-center)/scale
                    for q, basis_row in zip(("risk_at_p10", "risk_at_p50", "risk_at_p90"), grid, strict=True):
                        row[q] = float(expit(fixed @ coef[:-2] + basis_row @ coef[-2:]).mean())
        results.append(row)
    bh_adjust(results, "linear_p", "linear_bh_q")
    bh_adjust(results, "nonlinear_p", "nonlinear_bh_q")
    write_csv("transformer_dimensions.csv", list(results[0]), results)
    save_supplement("transformer_dimensions.json", {
        "model": "M1/shared", "n": len(y), "hospitals": df+1,
        "method": "exploratory_7_baseline_adjusted_single_dimension_logistic",
        "interval": "hospital_cluster_sandwich_t", "multiplicity": "BH within each set of 128 tests",
        "nonlinearity": "three_knot_RCS_10_50_90_conditional_1_df_Wald",
        "standardized_risk": "empirical common-baseline covariate distribution",
        "results": results,
    }, provenance)


def external_scores(meta, policy, provenance, lock, lock_record, hour):
    roster = lock_record["validation_roster"]
    extension = extension_receipt(RUN, lock_record["primary"]) if hour == 12 else None
    windows = load_matrix("mimic", hour, M0).window_ids
    stay = {}
    official = load_stage(RUN, f"mimic_{hour}h.json", provenance)
    for name in roster:
        if official["models"][name]["score_failure"] is not None:
            stay[name] = np.full(len(windows), np.nan)
            continue
        features = matrix_for(meta, RUN, "mimic", hour, name, ext=extension, primary=lock_record["primary"])
        np.testing.assert_array_equal(windows, features.window_ids)
        stay[name] = score_locked(lock, provenance, "clinical", meta["feature_order"],
                                  policy["inheritance"], hour, name, features)
    _, labels = table(local(meta["mimic_outcomes_for_post_lock_validation"]["path"]))
    y = np.asarray([float(labels[w]["hospital_death"] or "nan") for w in windows])
    for name, risk in stay.items():
        mask = np.isfinite(y) & np.isfinite(risk)
        model_rec = official["models"][name]
        require(int(mask.sum()) == model_rec["n"] and int(y[mask].sum()) == model_rec["deaths"],
                "Number scored or known does not match validation receipt")
        if mask.any():
            np.testing.assert_allclose(np.mean((risk[mask]-y[mask])**2), model_rec["brier"], atol=1e-15)
            np.testing.assert_allclose(roc_auc_score(y[mask], risk[mask]), model_rec["auroc"], atol=1e-15)
    return windows, y, stay, official


def q_statistics(keys, y, risk, cuts, bootstrap, fold=None, sites=None):
    q = fixed_q_report(keys, y, dict(zip(keys, risk, strict=True)), cuts)
    groups = assign_q(risk, cuts)
    samples = defaultdict(list)
    for idx in draw_rows(len(y), bootstrap, fold, sites):
        subset, yy = groups[idx], y[idx]
        scored, deaths = np.count_nonzero(subset), np.count_nonzero(yy == 1)
        if scored:
            samples["share"].append(float(np.count_nonzero(subset == 4)/scored))
        if deaths:
            samples["death_coverage"].append(float(np.count_nonzero((subset == 4) & (yy == 1))/deaths))
        for j in (1,2,3,4):
            mask = (subset == j) & np.isfinite(yy)
            if mask.any():
                samples[f"observed_q{j}"].append(float(yy[mask].mean()))
    q["intervals"] = {k: interval(samples[k], bootstrap["replicates"])
                      for k in ["share","death_coverage",*(f"observed_q{j}" for j in range(1, 5))]}
    return q


def pooled_subgroups(keys, y, scores, indices, contrasts, boot, fold=None, sites=None):
    results = {}
    for name, mask in indices.items():
        w = keys[mask]
        yy = y[mask]
        fold_i, sites_i = (None, None) if fold is None else (fold[mask], sites[mask])
        pool = {k: dict(zip(w.tolist(), v[mask].tolist(), strict=True)) for k, v in scores.items()}
        results[name] = {
            "eligible": int(mask.sum()), "known": int(np.isfinite(yy).sum()), "deaths": int(np.nansum(yy)),
            "paired": {a+"-"+b: compare_pair(w, yy, pool[a], pool[b], boot, fold_i, sites_i)[0]
                       for a, b in contrasts},
        }
    return results


def extension_mask(meta, db, windows, tokens):
    path = meta["events_by_landmark"][db]["24"]["formal"]["expanded_candidate"]
    cover = {row["window_id"]: any(e["concept"] in tokens for e in row["events"])
             for row in json_lines(local(path))}
    require(set(windows) == cover.keys(), "Expansion population mismatch")
    return np.asarray([cover[w] for w in windows])


def validation_supplements(meta, policy, provenance, lock, body):
    _, cohort = table(local("gcs_1213/cohort/mimic_cohort.csv"))
    eligible_icu_units = {
        "Cardiac Vascular Intensive Care Unit (CVICU)", "Coronary Care Unit (CCU)",
        "Intensive Care Unit (ICU)", "Medical Intensive Care Unit (MICU)",
        "Medical/Surgical Intensive Care Unit (MICU/SICU)", "Neuro Surgical Intensive Care Unit (Neuro SICU)",
        "Surgical Intensive Care Unit (SICU)", "Trauma SICU (TSICU)",
    }
    boot = policy["bootstrap"]
    tokens = set(policy["expanded_markers"])
    expansions = load_stage(RUN, "round1.json", provenance)["report"]["promoted"]
    result = {}
    for hour in (24, 12):
        record = body["landmarks"][str(hour)]
        primary = record["primary"]
        cuts = record["Q_cutpoints"]
        windows, y, risks, official = external_scores(meta, policy, provenance, lock, record, hour)
        primary_risk = risks[primary]
        qq = assign_q(primary_risk, cuts)
        np.testing.assert_array_equal([np.count_nonzero(qq == j) for j in range(1,5)],
                                      [g["scored"] for g in official["fixed_q"]["groups"]])
        write_csv(f"mimic_{hour}h_predictions.csv", ["window_id", *risks, "main_q"], (
            {"window_id": w, **{k: float(v[i]) if np.isfinite(v[i]) else "" for k, v in risks.items()},
             "main_q": int(qq[i]) if qq[i] else ""}
            for i, w in enumerate(windows)))
        primary_internal = internal_result(hour, provenance)
        reference = load_matrix("eicu", hour, M0)
        ey, sites, assignments = development_arrays(reference)
        fold = assignments["outer_fold"]
        e_risk = np.asarray(primary_internal["oof"][primary]["calibrated_probability"], dtype=float)
        known = np.isfinite(ey) & np.isfinite(e_risk)
        q = q_statistics(reference.window_ids[known], ey[known], e_risk[known], cuts, boot, fold[known], sites[known])
        deploy_risk = record["models"][primary]["payload"]["all_eligible_probability"]
        q["deployment_reference_group_counts"] = np.bincount(assign_q(deploy_risk, cuts), minlength=5)[1:].tolist()
        entry = result[str(hour)] = {"eicu_oof_fixed_q": q, "mimic_line_intervals": {}, "eicu_line_intervals": {}}
        for name, risk in risks.items():
            paired = np.isfinite(y) & np.isfinite(risk)
            entry["mimic_line_intervals"][name] = calibration_line_intervals(y[paired], risk[paired], boot)
        oof = dict(primary_internal["oof"])
        if hour == 24:
            oof.update(load_stage(RUN,"round1.json",provenance)["oof"])
        for name, row in oof.items():
            prob = np.asarray(row["calibrated_probability"], dtype=float)
            pair = np.isfinite(ey) & np.isfinite(prob)
            entry["eicu_line_intervals"][name] = calibration_line_intervals(ey[pair], prob[pair], boot, fold[pair], sites[pair])
        if hour == 24:
            pairs = [tuple(label.split("-")) for label in official["paired"]]
            entry["external_pair_halfwidth_approximation"] = {}
            for a, b in pairs:
                mask = np.isfinite(y) & np.isfinite(risks[a]) & np.isfinite(risks[b])
                loss = (risks[a][mask]-y[mask])**2-(risks[b][mask]-y[mask])**2
                if len(loss) >= 2:
                    entry["external_pair_halfwidth_approximation"][a+"-"+b] = float(1.96*loss.std(ddof=1)/np.sqrt(len(loss)))
            physical = np.asarray([cohort[w]["landmark_unit"] in eligible_icu_units for w in windows])
            require(int(physical.sum()) == 2232, "Physical-ICU subset differs from plan")
            entry["mimic_physical_ICU"] = pooled_subgroups(windows,y,risks,{"physical_icu":physical},pairs,boot)["physical_icu"]
            entry["mimic_physical_ICU"]["calibration"] = {}
            for name, risk in risks.items():
                pair = physical & np.isfinite(risk) & np.isfinite(y)
                entry["mimic_physical_ICU"]["calibration"][name] = profile(y[pair], risk[pair], *profile_options(policy))
            if expansions:
                has_ext = extension_mask(meta, "eicu", reference.window_ids, tokens)
                expanded_pairs = [(kind+"/expanded",kind+"/shared") for kind in expansions]
                probs = {k: np.asarray(v["calibrated_probability"], dtype=float) for k,v in oof.items()}
                entry["eicu_expansion_coverage_subgroups"] = pooled_subgroups(
                    reference.window_ids, ey, probs, {"has_event":has_ext, "no_event":~has_ext},
                    expanded_pairs, boot, fold, sites)
                if primary != M0:
                    has_ext = extension_mask(meta,"mimic",windows,tokens)
                    name = primary.split("/")[0]
                    entry["mimic_expansion_coverage_subgroups"] = pooled_subgroups(
                        windows,y,risks,{"has_event":has_ext,"no_event":~has_ext},[(name+"/expanded",name+"/shared")],boot)
        print(f"{hour}h locked score replay, Q and calibration interval checks done", flush=True)
    save_supplement("validation_supplements.json", result, provenance)


def coverage_summary(meta, policy, provenance):
    by_hospital = []
    events_table = []
    statuses, case_mix = {}, {}
    source = read_json(local(meta["source"]["path"]))
    for db in ("eicu", "mimic"):
        _, cohort = table(local(source["dataset"][db]["cohort"]))
        _, outcome = table(local(source["dataset"][db]["outcomes"]))
        statuses[db] = {}
        case_mix[db] = {}
        for hour in (24, 12):
            base = load_matrix(db, hour, M0)
            age = base.x[:, base.columns.index("age")]
            estimates = {
                "n": len(age),
                "age_median_q25_q75": np.quantile(age,[.5,.25,.75]).tolist(),
                "sex": dict(Counter(cohort[w]["sex_status"] for w in base.window_ids)),
            }
            for concept in ("gcs_motor_recent_last", "gcs_eye_recent_last", "gcs_motor_recent_hours_ago"):
                values = base.x[:, base.columns.index(concept)]
                valid = values[np.isfinite(values)]
                estimates[concept] = {"n": len(valid), "median_q25_q75": np.quantile(valid,[.5,.25,.75]).tolist()}
            case_mix[db][str(hour)] = estimates
            location = meta["events_by_landmark"][db][str(hour)]
            for variant, spec in location.items():
                partitions = defaultdict(Counter)
                patient_coverage = Counter()
                event_counts = Counter()
                concept_coverage = defaultdict(Counter)
                by_unit = Counter()
                for row in json_lines(local(spec["shared"])):
                    window = row["window_id"]
                    info = cohort[window]
                    y = outcome[window]["hospital_death"]
                    hospital = info["hospital_id"] if db == "eicu" else info["era"]
                    group = partitions[hospital]
                    group["patients"] += 1
                    group["known"] += bool(y)
                    group["deaths"] += y == "1"
                    group["events"] += len(row["events"])
                    group["empty"] += not row["events"]
                    concepts = {e["concept"] for e in row["events"]}
                    patient_coverage.update(concepts)
                    concept_coverage[hospital].update(concepts)
                    event_counts.update(e["concept"] for e in row["events"])
                    by_unit[hospital,info["landmark_unit"]] += 1
                expected = policy["expected"][db][str(hour)]
                require(sum(g["patients"] for g in partitions.values()) == expected["n"], "Coverage population differs")
                status = {"population":expected["n"], "empty":sum(g["empty"] for g in partitions.values()),
                          "events":sum(event_counts.values()), "units": [{"group":h,"unit":u,"n":n} for (h,u),n in sorted(by_unit.items())]}
                statuses[db].setdefault(str(hour), {})[variant] = status
                for h, group in sorted(partitions.items()):
                    for outcome_field in ("patients","known","deaths","events","empty"):
                        group.setdefault(outcome_field, 0)
                    by_hospital.append({"database":db,"hours":hour,"variant":variant,"group":h,**group,
                                        "concepts_observed":len(concept_coverage[h])})
                    for concept in sorted(event_counts):
                        events_table.append({"database":db,"hours":hour,"variant":variant,"group":h,
                                             "concept":concept,"available":concept_coverage[h][concept],
                                             "eligible":group["patients"]})
                for concept in sorted(event_counts):
                    events_table.append({"database":db,"hours":hour,"variant":variant,"group":"all",
                                         "concept":concept,"available":patient_coverage[concept],"eligible":expected["n"]})
    write_csv("group_coverage.csv",list(by_hospital[0]),by_hospital)
    write_csv("concept_coverage.csv",list(events_table[0]),events_table)
    coverage_path = no_links(Path.cwd().parent/"mimic_cohort"/"physical_icu_landmarks_run_01"/"mimic"/"medication_coverage.csv")
    medicine = defaultdict(Counter)
    with coverage_path.open(encoding="utf-8-sig", newline="") as handle:
        for r in csv.DictReader(handle):
            medicine[(r["landmark_h"],r["variable"])][r["status"]] += int(r["patients"])
    medication = [{"hour":int(h),"variable":v,"confirmed_positive":g["1"],"confirmed_negative":g["0"],
                   "unknown":g["unknown"]} for (h,v),g in sorted(medicine.items())]
    for g in medication:
        require(sum(g[k] for k in ("confirmed_positive","confirmed_negative","unknown")) ==
                policy["expected"]["mimic"][str(g["hour"])]["n"], "Medication coverage cohort differs")
    save_supplement("coverage.json", {"cohort_input":statuses,"case_mix":case_mix,"mimic_medication":medication,
                                       "mimic_medication_source_sha256":digest(coverage_path)}, provenance)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("section", choices=("gcs", "graph", "transformer", "validation", "coverage"))
    stage = parser.parse_args().section
    meta, policy, provenance = clinical_context()
    lock, body = verified_joint_lock(RUN, meta, policy, provenance)
    if stage == "gcs":
        gcs_sensitivity(meta, policy, provenance, body)
    elif stage == "graph":
        graph_score(meta, policy, provenance)
    elif stage == "transformer":
        transformer_dimensions(meta, policy, provenance)
    elif stage == "validation":
        validation_supplements(meta, policy, provenance, lock, body)
    else:
        coverage_summary(meta, policy, provenance)
    print(f"Completed {stage}", flush=True)


if __name__ == "__main__":
    main()
