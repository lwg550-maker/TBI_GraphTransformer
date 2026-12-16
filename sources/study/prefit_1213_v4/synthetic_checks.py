"""Verify the planned statistical path on generated data only."""
from __future__ import annotations

from pathlib import Path
import json
import subprocess
import sys
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).absolute().parent))
from common import digest, json_bytes, local, output, publish_bytes, read_json, require, setup

setup()

import numpy as np

from evaluation import assign_q, bootstrap_brier, fixed_q_report, paired_brier, q_cutpoints
from risk_core import (fit_calibrator, fit_deployment, fit_outer_fold, fit_transform, nested_oof,
                       tune_c)
from split_layout import generate_folds, validate_layout
from prepared import checked_policy, code_hashes, digest as accepted_digest
from regression_checks import check_events, check_index
from synthetic_protocol import check_conditional, check_dca, check_lock, check_pipeline, check_selection, check_spline


def expect_failure(fn, check):
    try:
        fn()
    except ValueError:
        return
    raise AssertionError("Fixture should have been rejected: "+check)


def check_transform():
    columns = ("age", "sex", "item", "item_missing", "constant")
    train = np.asarray([[40, -1, 1, 0, 4], [44, 0, 3, 0, 4], [48, 1, np.nan, 1, 4]])
    raw = ("sex", "item_missing")
    fitted = fit_transform(train, columns, raw)
    np.testing.assert_array_equal(fitted.median, [44, 2, 4])
    np.testing.assert_allclose(fitted.mean, [44, 2, 4])
    np.testing.assert_allclose(fitted.scale, [np.sqrt(32/3), np.sqrt(2/3), 1])
    validation = np.asarray([[70, -1, np.nan, 1, np.nan], [90, 1, 10, 0, 4]])
    transformed = fitted.apply(validation, columns)
    np.testing.assert_array_equal(transformed[:, [1, 3, 4]], [[-1, 1, 0], [1, 0, 0]])
    require(transformed[0, 2] == 0 and transformed[1, 2] > 5, "Validation changed imputation")
    expect_failure(lambda: fitted.apply(validation, columns[::-1]), "feature order")
    bad = train.copy()
    bad[:, 2] = np.nan
    expect_failure(lambda: fit_transform(bad, columns, raw), "entire predictor absent in training")
    bad = train.copy()
    bad[0, 1] = 4
    expect_failure(lambda: fit_transform(bad, columns, raw), "invalid sex coding")
    return ["fold_median_and_population_sd", "unchanged_binary_and_sex", "constant_column",
            "reject_all_missing_training_column", "reject_invalid_encoded_field", "reject_reordered_columns"]


def check_calibration():
    raw = np.arange(-3., 7.)
    y = np.asarray([0, 0, 0, 1, 0, 1, 1, 0, 1, 1], dtype=np.float64)
    cal = fit_calibrator(raw, y)
    require(cal.method == "logistic" and cal.slope > 0, "Expected free positive calibration slope")
    np.testing.assert_allclose(cal.probability(raw).mean(), y.mean(), atol=1e-8)
    cases = [
        ("constant_logit", np.full(len(y), 1.25), y, "constant_probability"),
        ("nonpositive_slope", raw, 1-y, "unit_slope"),
        ("separation", np.asarray([-2., -1., 1., 2., 3.]), np.asarray([0, 0, 1, 1, 1.]), "unit_slope"),
        ("separation", np.asarray([-2., 0., 0., 2.]), np.asarray([0, 0, 1, 1.]), "unit_slope"),
    ]
    for reason, r, target, method in cases:
        c = fit_calibrator(r, target)
        require(c.method == method and c.reason == reason, f"Wrong calibration fallback: {reason}")
        np.testing.assert_allclose(c.probability(r).mean(), target.mean(), atol=1e-10)
    with patch("risk_core.fit_binomial_design", return_value=None):
        c = fit_calibrator(raw, y)
        require(c.method == "unit_slope" and c.reason == "nonconvergence", "Optimizer-failure handling")
        np.testing.assert_allclose(c.probability(raw).mean(), y.mean(), atol=1e-10)
    with patch("risk_core.fit_binomial_design", return_value=np.array([np.nan, 0.])):
        c = fit_calibrator(raw, y)
        require(c.method == "unit_slope" and c.reason == "nonfinite_parameters", "Invalid estimates fallback")
    return ["positive_logistic_calibration", "constant_logit", "nonpositive_slope",
            "complete_separation", "quasi_separation", "nonconvergence", "nonfinite_parameter_fallback"]


def synthetic_matrix(names, missing_indicators, seed):
    """Artificial stand-ins for the verified feature schema, with 30 synthetic hospitals."""
    rng = np.random.default_rng(seed)
    groups = np.repeat(np.arange(30, dtype=np.int64)+100, 8)
    y = np.tile(np.array([0, 1, 0, 0, 1, 0, 1, 0], dtype=np.float64), 30)
    y[[4, 16, 27, 55, 82, 133, 171, 204, 228]] = np.nan
    widths = len(names)
    x = rng.standard_normal((len(y), widths))
    x[:, 0] = 60 + 6*x[:, 0] + 7*np.nan_to_num(y, nan=0.5)
    for j, name in enumerate(names):
        if name == "sex":
            x[:, j] = rng.choice((-1, 0, 1), size=len(y))
        elif name in missing_indicators:
            x[:, j] = rng.choice((0, 1), size=len(y), p=(0.8, 0.2))
        elif name != "age":
            x[rng.random(len(y)) < 0.04, j] = np.nan
    return x, y, groups


def exercise_nested(names, missing, policy):
    x, y, groups = synthetic_matrix(names, missing, 1929)
    raw_fields = tuple(c for c in names if c == "sex" or c in missing)
    folds = generate_folds(y, groups, policy["folds"]["seed"])
    opts = policy["risk_head"]
    raw, probs, trace = nested_oof(x, y, names, raw_fields, groups, folds, opts)
    expected = np.isfinite(y)
    np.testing.assert_array_equal(np.isfinite(probs), expected)
    np.testing.assert_array_equal(np.isfinite(raw), expected)
    require(((probs[expected] > 0) & (probs[expected] < 1)).all(), "Invalid synthetic OOF probabilities")
    require(all(len(t.inner_c_values) == 4 and len(t.calibration_indices) > len(t.validation_indices) for t in trace),
            "Missing inner calibration or tuning folds")

    layout = validate_layout(y, groups, folds)
    tr0 = trace[0]
    outer = layout["outer_fold", 1]
    np.testing.assert_array_equal(np.sort(tr0.calibration_indices), outer.train)
    require(not set(groups[outer.valid]).intersection(groups[tr0.calibration_indices]), "Held-out hospital in calibration")
    changed = x.copy()
    changed[outer.valid, 0] += 10_000
    reversed_test_outcomes = y.copy()
    reversed_test_outcomes[outer.valid] = 1 - y[outer.valid]
    replay = fit_outer_fold(changed, reversed_test_outcomes, names, raw_fields, layout, 1, opts)
    np.testing.assert_array_equal(tr0.calibration_raw_logits, replay.calibration_raw_logits)
    np.testing.assert_array_equal(tr0.head.coefficient, replay.head.coefficient)
    require(tr0.calibrator == replay.calibrator and tr0.head.c_value == replay.head.c_value,
            "Held-out data changed the inner fit")
    require(np.any(tr0.raw_logits != replay.raw_logits), "Sentinel did not affect the held-out predictions")

    mutated = dict(folds)
    mutated["outer_fold"] = folds["outer_fold"].copy()
    mutated["outer_fold"][np.flatnonzero(~expected)[0]] = 1
    expect_failure(lambda: validate_layout(y, groups, mutated), "unknown outcome assigned a fold")
    mutated = dict(folds)
    mutated["o1_cal1_c"] = folds["o1_cal1_c"].copy()
    mutated["o1_cal1_c"][outer.valid[0]] = 2
    expect_failure(lambda: validate_layout(y, groups, mutated), "outer test in a deeper fold")
    head, cal = fit_deployment(x, y, names, raw_fields, groups, folds, raw, opts)
    require(cal == fit_calibrator(raw[expected], y[expected]), "Deployment calibration source mismatch")
    np.testing.assert_array_equal(np.isfinite(cal.probability(head.logit(x, names))), np.ones(len(y), dtype=bool))

    # Independent tie check: make every predictor constant to get the same Brier for all C.
    flat = np.zeros((len(y), 2))
    chosen, loss = tune_c(flat, y, ("a", "b"), (), layout, "deployment_c", opts)
    require(len(set(loss.values())) == 1 and chosen == min(opts["C"]), "C tie does not choose the smaller C")
    return (x, y, head, cal), ["five_outer_predictions_only_known_outcomes", "four_inner_calibration_folds",
                              "four_tuning_folds_per_calibration_complement", "held_out_hospital_perturbation",
                              "reject_unknown_in_fold", "reject_outer_hospital_in_nested_tuning",
                              "deployment_calibrator_uses_raw_oof_logits", "C_tie_uses_smaller_C"]


def check_denominators(policy):
    keys = ("a", "b", "c", "d", "e", "f")
    y = np.asarray([0, 1, 1, np.nan, 0, np.nan])
    a = {"a": 0.15, "b": 0.75, "d": 0.80, "e": 0.10}
    b = {"a": 0.25, "b": 0.60, "c": 0.70}
    paired, idx, d = paired_brier(keys, y, a, b)
    expected = np.asarray([.15**2-.25**2, .25**2-.4**2])
    np.testing.assert_array_equal(idx, [0, 1])
    np.testing.assert_allclose(d, expected)
    require(paired["n"] == 2 and paired["deaths"] == 1 and paired["candidate_coverage"]["scored_unknown_outcomes"] == 1,
            "Incorrect pairing or scoring denominator")
    failed, _, _ = paired_brier(keys, y, {}, b)
    require(failed["n"] == 0 and failed["delta_brier"] is None and
            failed["candidate_coverage"]["score_fraction"] == 0, "Failed model handling")
    args = policy["bootstrap"]
    draws = bootstrap_brier(np.array([-.05, -.05, -.05, -.05, -.05]), args["replicates"], args["seed"],
                           np.asarray([1, 1, 1, 1, 2]), np.asarray([11, 11, 12, 12, 13]))
    np.testing.assert_allclose(draws["ci"], [-.05, -.05])
    require(draws["valid_replicates"] == 2000, "Missing hospital bootstrap draws")
    # Unequal hospital sizes, no separate resampling of the two arms.
    diff, fold, hospital = np.array([0., 1., 1., -1., -.5]), np.array([1, 1, 1, 1, 2]), np.array([1, 2, 2, 2, 3])
    r = np.random.default_rng(args["seed"])
    baseline = []
    for _ in range(args["replicates"]):
        x0 = r.integers(2, size=2)
        r.integers(1, size=1)
        draw = np.r_[np.concatenate([diff[hospital == i+1] for i in x0]), diff[hospital == 3]]
        baseline.append(draw.mean())
    a_ci = bootstrap_brier(diff, args["replicates"], args["seed"], fold, hospital)
    np.testing.assert_allclose(a_ci["ci"], np.quantile(baseline, [.025, .975], method="linear"))
    indiv = bootstrap_brier(d, args["replicates"], args["seed"])
    require(indiv["valid_replicates"] == 2000, "Patient bootstrap omitted draws")
    r = fixed_q_report(keys, y, a, [.1, .3, .7])
    require(r["q4_scored_share"] == 0.5 and r["q4_death_coverage"] == 0.5 and r["all_eligible_known_deaths"] == 2,
            "Q4 screening and death denominators mixed")
    np.testing.assert_array_equal(assign_q([.20, .21, np.nan], [.2, .2, .2]), [1, 4, 0])
    np.testing.assert_allclose(q_cutpoints([0., 1.]), [.25, .5, .75])
    return ["paired_loss_only_same_scored_known_patients", "missing_scores_and_unknown_outcomes",
            "zero_coverage_entire_failed_model", "patient_bootstrap", "within_outer_fold_hospital_bootstrap",
            "q_linear_interpolation", "q_tie_lower_and_empty_bins", "q_death_denominator_includes_unscored"]


def run():
    policy = checked_policy()
    policy_path = local("prefit_1213_v4/policy.json")
    receipt_path = local("prefit_1213_v4/checks/data_receipt.json")
    receipt = read_json(receipt_path)
    require(receipt["status"] == "PASS" and receipt["policy_sha256"] == digest(policy_path),
            "No matched data readiness receipt")
    provenance = {"plan_sha256": policy["plan"]["sha256"], "source_sha256": policy["source"]["sha256"],
                  "fit_input_sha256": digest(receipt_path), "rules_sha256": digest(policy_path)}
    code = code_hashes()
    missing = set(receipt["missing_indicators"])
    order = receipt["feature_order"]
    sections = {}
    sections["preprocessing_and_probability_calibration"] = check_transform() + check_calibration()
    fixture, sections["nested_risk_head"] = exercise_nested(order["M2"], missing, policy)
    exercise_nested(order["M0"], missing, policy)
    sections["nested_risk_head"].append("129_column_nested_summary_route")
    print("135- and 129-column nested routes passed with full C grid", flush=True)
    sections["denominators_and_q"] = check_denominators(policy)
    sections["advancement_and_selection"] = check_selection(policy)
    sections["spline_and_calibration_evaluation"] = check_spline(policy)
    print("Advancement, final sorting and calibration diagnostics passed", flush=True)
    sections["inherited_joint_lock"] = check_lock(policy, order, missing, provenance)
    sections["conditional_inputs"] = check_conditional(policy, order, missing, provenance)
    sections["regression_index"] = check_index()
    sections["regression_12h"] = check_events()
    sections["decision_curve"], demo = check_dca(policy)
    print("Inherited rosters, conditional input and DCA checks passed", flush=True)
    sections["stage_integration"] = check_pipeline(policy, order, missing, provenance)
    require(code == code_hashes(), "Code changed during acceptance")
    smoke = {}
    for kind in ("M1", "M2", "M3"):
        command = [sys.executable, "-I", "-B", "-X", "utf8", "prefit_1213_v4/synthetic_protocol.py", kind]
        child = subprocess.run(command, check=True, capture_output=True, text=True, encoding="utf-8")
        smoke[kind] = json.loads(child.stdout)
    sections["frozen_encoder_smoke"] = [f"{kind}_package_12h_24h_and_empty_window" for kind in smoke]
    with patch("prepared.digest", side_effect=lambda path: "0"*64 if path.name == policy["plan"]["path"]
               else accepted_digest(path)):
        expect_failure(checked_policy, "changed research plan SHA-256")
    from contextlib import redirect_stderr
    from io import StringIO
    from fit_entry import main as fit_main
    with patch("sys.argv", ["fit_entry.py", "round1", "--run-id", "fixture"]), \
            patch("fit_entry.clinical_context", side_effect=AssertionError("Clinical gate was bypassed")), \
            redirect_stderr(StringIO()):
        try:
            fit_main()
        except SystemExit as error:
            require(error.code == 2, "Explicit start gate should reject the request")
        else:
            raise AssertionError("Missing explicit start confirmation was accepted")
    sections["version_binding"] = ["fitting_entry_rejects_wrong_plan_sha256",
                                   "fitting_entry_waits_for_explicit_start"]
    print("Three frozen encoders replayed synthetic shared, extended and empty windows", flush=True)
    tests = [name for group in sections.values() for name in group]
    require(len(tests) == len(set(tests)), "Duplicate case")
    report = {"status": "PASS", "data_scope": "generated samples only", "plan": policy["plan"],
              "source": policy["source"], "policy_sha256": digest(policy_path),
              "code_sha256": code, "data_receipt_sha256": digest(receipt_path),
              "real_feature_matrices_loaded": False, "real_outcomes_loaded": False,
              "synthetic_window_count": len(fixture[1]), "synthetic_hospitals": 30,
              "n_checks": len(tests), "tests": tests, "sections": sections, "manual_dca_at_20_pct": demo, "frozen_encoder_smoke": smoke,
              "real_model_lock_created": False}
    publish_bytes(output("checks/synthetic_acceptance.json"), json_bytes(report))
    print(f"PASS {len(tests)} synthetic acceptance checks", flush=True)


if __name__ == "__main__":
    run()
