"""Generated fixtures for selection, timepoint inheritance and decision curves."""
from copy import deepcopy
import json
import sys
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory

sys.path.insert(0, str(Path(__file__).absolute().parent))

import numpy as np

from calibration_eval import assess_bias, profile
from check_tables import BASE
from common import OUT, digest, require
from conditional_inputs import file_stamp, make_12h_sequences, requires_12h_expansion
from decision_curve import compute_dca
from fit_entry import evaluate_12h, evaluate_expanded_candidates, evaluate_first_round, deployment
from frozen_inputs import embed_packets, encoding_context, load_embedding
from model_input import PreparedInput, input_stamp
from model_lock import (deployment_record, lock_two_landmarks, score_locked, sha_body,
                        validation_rosters, verify_lock)
from risk_core import Calibrator, RiskHead, fit_transform
from selection import M0, SHARED, advancement_decision, first_round, select_primary
from split_layout import generate_folds


def reject(fn, name):
    try:
        fn()
    except ValueError:
        return
    raise AssertionError("Expected rejection: "+name)


def estimate(point, status="within"):
    return {"estimate": point, "status": status}


def metrics(brier=.10, auc=.70, overall=0.01, local=0.02, s_overall="within", s_local="within"):
    return {"brier": brier, "auroc": auc, "overall": estimate(overall, s_overall),
            "local": estimate(local, s_local)}


def check_selection(policy):
    rules, choice = policy["advancement"], policy["selection"]
    for tol in (.03, .05):
        require(assess_bias(tol, [tol, tol], tol)["status"] == "within", "Tolerance includes boundary")
        require(assess_bias(tol, [tol, tol+.01], tol)["status"] == "uncertain", "Touching upper band")
        require(assess_bias(-tol, [-tol-.01, -tol], tol)["status"] == "uncertain", "Touching lower band")
        require(assess_bias(.10, [tol+.001, .11], tol)["status"] == "clear", "Clearly positive bias")
        require(assess_bias(-.10, [-.11, -tol-.001], tol)["status"] == "clear", "Clearly negative bias")
        require(assess_bias(None, None, tol)["status"] == "unavailable", "Unestimable bias")
    reference = metrics()
    require(advancement_decision(-.002, reference, reference, rules)["advances"], "Equality at advancement")
    require(not advancement_decision(np.nextafter(-.002, 0), reference, reference, rules)["advances"],
            "Full-precision cutoff")
    worse = metrics(overall=.04, s_overall="clear")
    require(advancement_decision(-.05, worse, reference, rules)["clear_calibration_deterioration"] == ["overall"],
            "Clear overall deterioration")
    near = metrics(local=.09, s_local="clear")
    require(advancement_decision(-.05, near, reference, rules)["clear_calibration_deterioration"] == ["local"],
            "Clear local deterioration")
    unobserved = metrics(local=None, s_local="unavailable")
    require(advancement_decision(-.05, near, unobserved, rules)["advances"], "Absent comparator local calibration")
    tied_clear = metrics(overall=-.04, s_overall="clear")
    require(advancement_decision(-.05, worse, tied_clear, rules)["advances"], "No larger absolute bias")
    reject(lambda: advancement_decision(-.05, metrics(overall=None, s_overall="unavailable"), reference, rules),
           "Unestimable overall advance")

    a, b = "M1/shared", "M1/expanded"
    def rank(c0, c1, c2):
        return select_primary({M0: c0, a: c1, b: c2}, ("M1",), choice)

    require(rank(reference, metrics(.05, overall=.05, s_overall="clear"),
                 metrics(.08))["selected"] == b, "Calibration before Brier")
    require(rank(reference, metrics(.09999), metrics(.09998))["selected"] == b, "Unrounded Brier")
    require(rank(reference, metrics(auc=.700001), metrics(auc=.700002))["selected"] == b, "AUROC tie break")
    require(rank(reference, metrics(overall=.001), metrics(overall=-.002))["selected"] == a, "Overall tie break")
    require(rank(reference, metrics(local=-.001), metrics(local=.002))["selected"] == a, "Local tie break")
    local_missing = rank(reference, metrics(local=.001), unobserved)
    require(len(local_missing["performance_tie"]["candidates"]) == 3, "A missing local estimate cannot break a tie")
    tied = rank(reference, reference, reference)
    ordered = sorted((M0, a, b))
    chosen = Random(20261207).choice(ordered)
    require(tied["performance_tie"]["candidates"] == ordered and tied["selected"] == chosen and
            tied == select_primary({b: reference, a: reference, M0: reference}, ("M1",), choice),
            "Deterministic lottery uses sorted IDs")
    fallback = rank(metrics(.03, overall=.04, s_overall="clear"),
                    metrics(.12, local=.065, s_local="clear"),
                    metrics(.08, local=-.075, s_local="clear"))
    require(fallback["selected"] == a and fallback["calibration_limitation"] == ["local"]
            and fallback["branch"] == "all_clear_prefer_local_only", "Only local miscalibration has priority")
    fallback = rank(metrics(.02, overall=.08, s_overall="clear"),
                    metrics(.20, overall=-.04, s_overall="clear"),
                    metrics(.06, overall=.06, s_overall="clear"))
    require(fallback["selected"] == a and fallback["branch"] == "all_clear_on_overall", "Minimum overall bias")
    fallback = rank(metrics(.09, overall=.04, s_overall="clear"),
                    metrics(.08, auc=.71, overall=-.04, s_overall="clear"),
                    metrics(.08, auc=.72, overall=.04, s_overall="clear"))
    require(fallback["selected"] == b, "All-miscalibrated Brier and AUROC tie breaks")
    c = metrics(overall=.04, s_overall="clear")
    require(rank(c, c, c)["performance_tie"]["selected"] == chosen, "Miscalibrated lottery")
    require(select_primary({M0: c}, (), choice)["calibration_limitation"] == ["overall"],
            "No advancement retains miscalibrated M0 with the limitation")
    reject(lambda: rank(reference, metrics(overall=None, s_overall="unavailable"), reference),
           "Unestimable overall rank")

    # Repeated predictions have broad uncertainty to prevent a test of discrimination
    # from also becoming a selection test of markedly different calibration.
    short = deepcopy(policy)
    short["bootstrap"]["replicates"] = 32
    y = np.tile([0., 1., 0., 1.], 10)
    keys = tuple(f"s{i}" for i in range(len(y)))
    f, h = np.repeat([1, 2], 20), np.repeat(np.arange(10), 4)
    baseline, better = .5*np.ones(len(y)), np.where(y == 1, .51, .49)
    for n in (0, 1, 3):
        predictions = {m: dict(zip(keys, better if 0 < i <= n else baseline, strict=True))
                       for i, m in enumerate(SHARED)}
        report = first_round(keys, y, predictions, short, f, h)
        require(report["promoted"] == [f"M{i}" for i in range(1, n+1)], "Wrong real first-round branch")
        require((report["final"] is None) == (n > 0), "No-advancement final state")
    return ["calibration_bands_inclusive_and_external_to_band", "overall_calibration_unavailable",
            "exact_advance_boundary", "reject_next_float_above_advancement_cut",
            "clear_relative_overall_and_local_deterioration", "local_requires_both_estimates",
            "equal_absolute_bias_is_not_regression", "calibration_precedes_brier", "full_precision_brier_sort",
            "auroc_breaks_brier_tie", "overall_abs_bias_breaks_metric_tie", "local_abs_bias_breaks_tie",
            "local_is_optional_when_a_tied_candidate_lacks_it", "reproducible_sorted_lottery",
            "all_clear_prefer_local_only", "all_clear_minimize_overall_bias",
            "all_clear_follow_brier_auroc_then_lottery", "miscalibrated_m0_no_advancers",
            "zero_single_and_multiple_advancements"]


def check_spline(policy):
    boot = {"replicates": 80, "seed": policy["bootstrap"]["seed"]}
    cfg = policy["advancement"]
    p = np.repeat(np.linspace(.065, .375, 21), 8)
    y = np.tile([0., 1., 0., 0., 0., 1., 0., 0.], 21)
    f, h = np.repeat([1, 2, 3], 56), np.repeat(np.arange(21), 8)
    a = profile(y, p, cfg, boot, f, h)
    np.testing.assert_allclose(a["local"]["estimate"], .05, atol=1e-6)
    np.testing.assert_allclose(a["local"]["ci"], [.05, .05], atol=1e-6)
    require(a["local"]["n"] > 0 and a["local"]["deaths"] > 0 and
            a["spline"]["valid_replicates"] == boot["replicates"] and
            len(a["spline"]["ci"][0]) == 51, "Spline interval or support was lost")
    c = profile(y, np.full_like(p, .2), cfg, boot)
    require(c["local"]["status"] == "unavailable" and c["spline"]["reason"] == "coincident_knots",
            "Coincident knots were passed")
    far = profile(y, .4+.2*p, cfg, boot)
    require(far["local"]["reason"] == "target_outside_central_90_percent", "Local tail extrapolation")
    lost = y.copy()
    lost[(p >= .175) & (p <= .225)] = 0
    require(profile(lost, p, cfg, boot)["local"]["reason"] == "neighbourhood_lacks_both_outcomes",
            "Estimate with unsupported local outcome class")
    sep = profile((p >= .20).astype(float), p, cfg, boot)
    require(sep["spline"]["reason"] == "spline_separation" and sep["local"]["status"] == "unavailable",
            "Separated spline was accepted")
    empty = profile(np.array([]), np.array([]), cfg, boot)
    require(empty["overall"]["status"] == empty["local"]["status"] == "unavailable",
            "Empty evaluation should be unavailable")
    return ["rcs_20_percent_supported", "fixed_knot_cluster_bootstrap_pointwise_ci",
            "reject_coincident_spline_knots", "reject_target_outside_central_90_percent",
            "reject_target_neighbourhood_without_both_outcomes", "spline_separation_rejected",
            "empty_calibration_evaluation"]


def check_dca(policy):
    cfg = policy["dca"]
    primary = "M1/shared"
    keys, y = list("ABCD"), [1., 1., 0., 0.]
    scores = {primary: dict(zip(keys, [.8, .2, .4, .1], strict=True)),
              M0: dict(zip(keys, [.8, .19, .4, .1], strict=True))}
    result = compute_dca(keys, y, scores, primary, cfg, "mimic", 24)
    expected = {primary: .4375, M0: .1875, "treat_all": .375, "treat_none": 0}
    k = result["threshold_pct"].index(20)
    for name, value in expected.items():
        require(result["curves"][name][k] == value, f"Incorrect hand-checked NB for {name}")
    require(result["net_benefit_differences"][primary+"-"+M0][k] == .25
            and result["threshold_pct"] == list(range(5, 31))
            and result["representative"]["threshold_pct"] == [5, 10, 15, 20, 25, 30],
            "Incorrect thresholds or paired difference")
    with_missing = {m: {**v, "E": .8, "F": .7} for m, v in scores.items()}
    with_missing[M0].pop("F")
    paired = compute_dca([*keys, "E", "F"], [*y, np.nan, 1], with_missing, primary, cfg, "mimic", 12)
    require(paired["n"] == 4 and paired["deaths"] == 2 and paired["curves"] == result["curves"],
            "Unknown outcome or failed score changed common denominators")
    no_pair = compute_dca(keys, y, {primary: scores[primary], M0: {}}, primary, cfg, "mimic", 12)
    require(no_pair["status"] == "unavailable" and no_pair["n"] == 0 and
            no_pair["valid_replicates"] == 0, "Empty common DCA sample")
    only = compute_dca(keys, y, {M0: scores[M0]}, M0, cfg, "mimic", 12)
    require(set(only["curves"]) == {M0, "treat_all", "treat_none"}, "DCA for sole M0")
    rng = np.random.default_rng(cfg["bootstrap"]["seed"])
    diffs, all_curves = [], []
    for _ in range(cfg["bootstrap"]["replicates"]):
        draw = rng.integers(4, size=4)
        diff = np.mean(np.array([0., 1., 0., 0.])[draw])
        prevalence = np.mean(np.asarray(y)[draw])
        diffs.append(diff)
        all_curves.append(prevalence-(1-prevalence)*.25)
    at20 = result["representative"]["threshold_pct"].index(20)
    for series, values in ((primary+"-"+M0, diffs), ("treat_all", all_curves)):
        band = result["representative"]["values"][series]
        np.testing.assert_allclose([x[at20] for x in band["ci"]], np.quantile(values, [.025, .975]))
        require(band["valid_replicates"] == 2000, "DCA bootstrap omitted draws")
    inside = compute_dca(keys, y, scores, primary, cfg, "eicu", 24, [1, 1, 1, 2], [11, 11, 12, 13])
    rng = np.random.default_rng(cfg["bootstrap"]["seed"])
    arr, cluster_all = [], []
    for _ in range(cfg["bootstrap"]["replicates"]):
        cluster = ([0, 1], [2])
        sampled = rng.integers(2, size=2)
        rng.integers(1, size=1)
        idx = [j for site in sampled for j in cluster[site]] + [3]
        arr.append(np.mean(np.array([0, 1, 0, 0])[idx]))
        rate = np.mean(np.array(y)[idx])
        cluster_all.append(rate-(1-rate)*.25)
    for name, raw in ((primary+"-"+M0, arr), ("treat_all", cluster_all)):
        actual = inside["representative"]["values"][name]["ci"]
        np.testing.assert_allclose([x[at20] for x in actual], np.quantile(raw, [.025, .975]))
    reject(lambda: compute_dca(keys, y, scores, primary, cfg, "eicu", 24, [1, 1, 1, 2], [11, 12, 13, 11]),
           "A hospital crosses eICU folds")
    return ["dca_four_row_manual_nbs", "dca_inclusive_threshold", "dca_known_scored_denominator",
            "dca_empty_sample", "dca_m0_only", "dca_patient_bootstrap_pair_indices",
            "dca_within_fold_hospital_bootstrap_pair_indices", "dca_treat_all_reestimates_prevalence",
            "dca_rejects_hospital_crossing_folds"], {**expected, "primary_minus_M0": .25}

def synthetic_input(order, missing, source, hour, model, database="eicu",
                    n_sites=30, signal=0, with_folds=False):
    kind, version = model.split("/")
    cols = tuple(order[kind])
    raw = tuple(n for n in cols if n == "sex" or n in missing)
    n = n_sites*8
    y = np.tile(np.array([0., 0., 1., 0., 1., 0., 1., np.nan]), n_sites)
    x = np.zeros((n, len(cols)))
    x[:, cols.index("age")] = 60 + np.random.default_rng(79+hour).normal(size=n)
    g = np.repeat(np.arange(n_sites)+100, 8)
    if signal:
        x[:, len(BASE)] = signal*np.nan_to_num(y, nan=.5) + np.random.default_rng(6+hour).normal(size=n)
    keys = np.asarray([f"syn_{database}_{hour}_{i}" for i in range(n)])
    folds = generate_folds(y, g, 20261206) if with_folds else {}
    index = {"y": y, "hospital_id": g, **folds} if database == "eicu" else {}
    events = sha_body([database, hour, version])
    encoder = sha_body(kind) if kind != "M0" else None
    vectors = sha_body([database, hour, model]) if encoder else None
    stamp = input_stamp(database, hour, model, "formal", keys, source, events,
                        sha_body([database, hour]), encoder, vectors)
    role = "development" if database == "eicu" else "external_validation"
    return PreparedInput(keys, x, cols, raw, index, role, stamp).checked(database, hour, model, "formal")


def check_lock(policy, order, flags, provenance):
    source, inherit = provenance["source_sha256"], policy["inheritance"]
    choices = (M0, "M1/shared", "M2/shared", "M3/shared", "M1/expanded", "M2/expanded", "M3/expanded")
    records = {}
    for primary in choices:
        roster = validation_rosters(primary, inherit)
        expected12 = [M0] if primary == M0 else [primary, M0]
        expected24 = [M0] if primary == M0 else [
            primary, primary.split("/")[0]+("/expanded" if primary.endswith("/shared") else "/shared"), M0]
        require(roster == {24: expected24, 12: expected12}, "Inherited model roster")
        require(requires_12h_expansion(primary) == primary.endswith("/expanded"), "Conditional input trigger")
        specs, scoring = {}, {}
        for h, models in roster.items():
            parts, contracts = {}, {}
            for m in models:
                sample = synthetic_input(order, flags, source, h, m, n_sites=3 if h == 12 else 4)
                external = synthetic_input(order, flags, source, h, m, "mimic", n_sites=2)
                transform = fit_transform(sample.x, sample.columns, sample.keep_raw)
                weight = np.zeros(len(sample.columns))
                weight[0] = .2
                head = RiskHead(transform, .01, weight, -1.0+h/20)
                cal = Calibrator("logistic", -h/10, .8, None, .5)
                parts[m] = deployment_record(sample, head, cal, "synthetic_only")
                contracts[m] = {k: external.stamp[k] for k in
                                ("hour", "model", "source_sha256", "events_sha256", "encoder_sha256")}
                scoring[h, m] = external, cal.probability(head.logit(external.x, external.columns))
            specs[h] = {"primary": primary, "models": parts, "external_inputs": contracts,
                        "calibration_limitation": ["overall"] if h == 24 else []}
        pack = lock_two_landmarks(specs, provenance, "synthetic_only", order, inherit)
        lock = verify_lock(pack, provenance, "synthetic_only", order, inherit)
        for h in (12, 24):
            rec = lock["landmarks"][str(h)]
            p, expected = scoring[h, primary]
            np.testing.assert_array_equal(score_locked(pack, provenance, "synthetic_only", order,
                                                       inherit, h, primary, p), expected)
            probs = rec["models"][primary]["payload"]["all_eligible_probability"]
            require(rec["n_development_unknown"] == (3 if h == 12 else 4), "Unknown excluded from Q reference")
            np.testing.assert_array_equal(rec["Q_cutpoints"], np.quantile(probs, [.25, .5, .75], method="linear"))
        require(lock["landmarks"]["24"]["Q_cutpoints"] != lock["landmarks"]["12"]["Q_cutpoints"],
                "Landmarks received the same Q reference")
        records[primary] = specs, pack, scoring
    specs, pack, scoring = records["M1/expanded"]

    def bad_spec(edit, name):
        changed = deepcopy(specs)
        edit(changed)
        reject(lambda: lock_two_landmarks(changed, provenance, "synthetic_only", order, inherit), name)

    bad_spec(lambda z: z[12].update(primary="M2/expanded"), "different 12h encoder")
    bad_spec(lambda z: z[12].update(primary="M1/shared"), "shared-version substitution")
    bad_spec(lambda z: z[12].update(primary=M0), "M0 substitution")
    bad_spec(lambda z: z[12]["models"].update({"M3/expanded": z[12]["models"]["M1/expanded"]}), "extra encoder")
    bad_spec(lambda z: z[12]["models"].pop(M0), "no M0 reference")
    bad_spec(lambda z: z[24]["models"].pop("M1/shared"), "no 24h alternate")
    bad_spec(lambda z: z[12]["models"].update({"M1/expanded": z[24]["models"]["M1/expanded"]}), "wrong landmark fit")
    bad_spec(lambda z: z[12]["models"]["M1/expanded"]["payload"]["parameters"].update(
        calibration=z[24]["models"]["M1/expanded"]["payload"]["parameters"]["calibration"]), "wrong calibrator")
    p = scoring[12, "M1/expanded"][0]

    def predict(packed, data=p, m="M1/expanded", scope="synthetic_only"):
        return score_locked(packed, provenance, scope, order, inherit, 12, m, data)

    partial = deepcopy(pack)
    partial["payload"]["landmarks"].pop("12")
    partial["sha256_payload"] = sha_body(partial["payload"])
    reject(lambda: predict(partial), "single-landmark lock")
    reject(lambda: predict(pack, scope="clinical"), "synthetic lock in clinical mode")
    edited = deepcopy(pack)
    edited["payload"]["landmarks"]["12"]["Q_cutpoints"] = edited["payload"]["landmarks"]["24"]["Q_cutpoints"]
    reject(lambda: predict(edited), "tampered lock")
    edited["sha256_payload"] = sha_body(edited["payload"])
    reject(lambda: predict(edited), "repacked 24h Q in 12h envelope")
    reject(lambda: predict(pack, scoring[24, "M1/expanded"][0]), "wrong external landmark")
    shared12 = synthetic_input(order, flags, source, 12, "M1/shared", "mimic", n_sites=2)
    require(shared12.x.shape == p.x.shape, "Version fixture must be same shape")
    reject(lambda: predict(pack, shared12), "same width wrong version")
    reject(lambda: predict(pack, shared12, m="M1/shared"), "unlisted 12h model")
    reject(lambda: verify_lock(pack, {**provenance, "source_sha256": "0"*64}, "synthetic_only", order, inherit),
           "different release")
    return [*(f"valid_inheritance_{m.replace('/', '_')}" for m in choices), "portable_prediction_roundtrip",
            "q_uses_all_eligible_windows_each_landmark", "reject_different_12h_encoder",
            "reject_shared_or_m0_fallback_from_expanded", "reject_extra_12h_encoder", "reject_missing_m0_reference",
            "reject_absent_24h_counterpart", "reject_wrong_landmark_head", "reject_wrong_landmark_calibrator",
            "reject_wrong_landmark_q_even_after_repacking", "reject_wrong_landmark_external_data",
            "reject_equally_wide_shared_when_locked_expanded", "reject_unlocked_candidate",
            "reject_external_start_without_joint_lock", "reject_synthetic_for_clinical_scoring",
            "reject_changed_source_provenance"]

def check_conditional(policy, order, flags, provenance):
    token = "therapy:transfusion_any:dose:mL"
    mapping = {m: {"eicu_source": "intakeOutput", "mimic_source": "inputevents"} for m in policy["expanded_markers"]}
    for db, src in (("eicu", "intakeOutput"), ("mimic", "inputevents")):
        valid = {"concept": token, "occurred_s": 43200, "recorded_s": 43200, "value": 10, "unit": "mL",
                 "source": src, "execution_supported": True, "record_id": "test0", "product": "FFP"}
        events = [{"concept": "obs:gcs_motor:score", "occurred_s": 3600,
                   "recorded_s": 3660, "value": 6, "source": "nurseCharting"}]
        raw = {
            "with": {"window_id": "with", "landmark_h": 12, "admission_key": "stay0",
                     "eligible_intervals_s": [[0, 10_000], [20_000, 50_000]],
                     "candidates": [valid, {**valid, "record_id": "duplicate"},
                                    {**valid, "record_id": "late", "recorded_s": 43201},
                                    {**valid, "record_id": "gap", "occurred_s": 12500},
                                    {**valid, "record_id": "wrong_unit", "unit": "L"},
                                    {**valid, "record_id": "excl_mode", "concept": "obs:ventilator_mode:controlled_assist"},
                                    {**valid, "record_id": "excl_dose", "concept": "therapy:antiepileptic_any:dose:mg"},
                                    {**valid, "record_id": "excl_rate", "concept": "therapy:sedative:rate:mg/h"},
                                    {**valid, "record_id": "unsupported", "execution_supported": False}]},
            "empty": {"window_id": "empty", "landmark_h": 12, "admission_key": "stay1",
                      "eligible_intervals_s": [[0, 43201]], "candidates": []}}
        shared = {"formal": {w: {"window_id": w, "landmark_h": 12, "events": events} for w in raw}}
        if db == "eicu":
            shared["nursing_only"] = deepcopy(shared["formal"])
        cohort = {w: {"landmark_h": "12", "admission_key": row["admission_key"], "hospital_id": "syn_site"}
                  for w, row in raw.items()}
        sequences, counts, trace = make_12h_sequences(db, shared, raw, cohort, mapping)
        require(counts["n_windows"] == 2 and counts["n_with_record"] == 1 and counts["marks"][token]["records"] == 1
                and counts["hospitals_with_record"] == 1 and len(trace) == 1, "Miscounted 12h coverage")
        require(counts["rules"] == {"deduplicated": 1, "eligible_events": 1, "excluded_clock_or_interval": 2,
                                    "excluded_not_in_frozen_mapping": 3, "excluded_source_or_execution": 1,
                                    "excluded_unit_or_value": 1}, "Wrong clock, unit or excluded-marker checks")
        for variant, packets in sequences.items():
            require(packets[0]["events"][:1] == events and packets[1] == shared[variant]["empty"],
                    "Shared events or patient without extensions did not survive")
        bad = deepcopy(raw)
        bad["with"]["landmark_h"] = 24
        reject(lambda: make_12h_sequences(db, shared, bad, cohort, mapping), "reuse 24h cohort or candidates")
        bad = deepcopy(raw)
        bad["with"]["admission_key"] = "different_stay"
        reject(lambda: make_12h_sequences(db, shared, bad, cohort, mapping), "wrong index stay")

    with TemporaryDirectory(prefix="synthetic_inputs_", dir=OUT) as temp:
        folder = Path(temp)
        b = synthetic_input(order, flags, provenance["source_sha256"], 12, M0, n_sites=2)
        vectors, events = folder/"vectors.npz", folder/"events.jsonl"
        events.write_bytes(b"")
        np.savez_compressed(vectors, window_id=b.window_ids, embedding=np.zeros((len(b.window_ids), 128)))
        fake = {"source": {"sha256": provenance["source_sha256"]}, "frozen": {"M3": "test_zip"},
                "source_linked_sha256": {"test_zip": sha_body("M3")}}
        ctx = encoding_context("eicu", 12, "M3/expanded", "formal", b,
                               file_stamp(events.relative_to(OUT.parent).as_posix()), fake)
        receipt = {"context": ctx, "status": "PASS", "vector": file_stamp(vectors.relative_to(OUT.parent).as_posix()),
                   "embedding_dimensions": 128, "feature_columns": 135, "n": len(b.window_ids),
                   "max_replay_abs_diff": 0.}
        matrix = load_embedding(ctx, receipt, b, order["M3"])
        require(matrix.x.shape == (len(b.window_ids), 135) and matrix.stamp["model"] == "M3/expanded",
                "135-column version/shape interface")
        reject(lambda: load_embedding({**ctx, "model": "M3/shared"}, receipt, b, order["M3"]),
               "same width but wrong version")
        with vectors.open("ab") as f:
            f.write(b"modified synthetic vector")
        reject(lambda: load_embedding(ctx, receipt, b, order["M3"]), "changed vector SHA-256")
    return ["conditional_12h_both_databases_independent_riskset", "conditional_12h_no_24h_slice",
            "conditional_12h_reject_wrong_stay", "conditional_12h_inclusive_landmark",
            "conditional_12h_clock_source_unit_exclusions", "conditional_12h_no_extra_patient_retained",
            "conditional_vector_128_and_matrix_135", "conditional_vector_sha_and_version_bound"]


def check_pipeline(policy, order, flags, provenance):
    # The branch integration exercise keeps the whole fold hierarchy and
    # uses one C and 20 draws. Full settings are tested separately.
    fast = deepcopy(policy)
    fast["bootstrap"]["replicates"] = 20
    fast["risk_head"]["C"] = [.1]
    source = provenance["source_sha256"]
    initial = evaluate_first_round({
        m: synthetic_input(order, flags, source, 24, m, signal=2 if m == "M1/shared" else 0, with_folds=True)
        for m in SHARED}, fast)
    require(initial["report"]["promoted"] == ["M1"], "Pipeline fixture needs one advancing encoder")
    base = synthetic_input(order, flags, source, 24, M0, with_folds=True)
    expanded = synthetic_input(order, flags, source, 24, "M1/expanded", signal=5, with_folds=True)
    further = evaluate_expanded_candidates(base, initial, {"M1/expanded": expanded}, fast)
    chosen = further["report"]["final"]["selected"]
    require(chosen == "M1/expanded", f"Expected the higher-quality synthetic expanded input, got {chosen}")
    roster = validation_rosters(chosen, policy["inheritance"])[12]
    inputs = {m: synthetic_input(order, flags, source, 12, m, signal=4 if m != M0 else 0,
                                 n_sites=31, with_folds=True) for m in roster}
    earlier = evaluate_12h(inputs, chosen, fast)
    require(list(earlier["oof"]) == roster and earlier["primary"] == chosen
            and len(earlier["oof"][chosen]["windows"]) == 248, "12h did not use its own risk set and inherited roster")
    fitted = deployment(inputs[chosen], earlier["oof"][chosen], fast, "synthetic_only")
    require(fitted["payload"]["input"]["hour"] == 12 and fitted["payload"]["n_eligible"] == 248,
            "Deployment fit is from the wrong timepoint")
    return ["first_round_entry_full_nested_route_on_generated_data",
            "round_two_entry_expanded_only_for_promoted_on_generated_data",
            "inherited_12h_independent_nested_and_deployment_on_generated_data"]

def smoke_encoder(model):
    require(model in ("M1", "M2", "M3"), "Invalid synthetic encoder selection")
    token = "therapy:transfusion_any:dose:mL"
    rows = [dict(concept=token, occurred_s=20000, recorded_s=20060, value=v, unit="mL",
                 source="inputevents", execution_supported=True, record_id=product, product=product)
            for product, v in (("FFP",80), ("Platelets",80), ("pRBCs",110))]
    built, _, trace = make_12h_sequences(
        "mimic", {"formal":{"s":dict(window_id="s", landmark_h=12, events=[])}},
        {"s":dict(window_id="s", landmark_h=12, admission_key="a",
                  eligible_intervals_s=[[0,50000]], candidates=rows)},
        {"s":dict(landmark_h="12", admission_key="a", hospital_id="test")},
        {token:{"mimic_source":"inputevents"}})
    require(len(trace) == 2 and sum(len(t["component_records"]) for t in trace) == 3,
            "Blood component provenance or frozen tuple differs")
    samples = {
        "empty_12h": {"landmark_h": 12, "events": []},
        "shared_12h": {"landmark_h": 12, "events": [
            {"concept": "obs:gcs_motor:score", "occurred_s": 3600, "recorded_s": 3660, "value": 5}]},
        "expanded_12h": {"landmark_h": 12, "events": [
            {"concept": "obs:gcs_motor:score", "occurred_s": 3600, "recorded_s": 3660, "value": 5},
            {"concept": "therapy:osmotherapy_any:dose:mL", "occurred_s": 42500,
             "recorded_s": 43200, "value": 100}]},
        "concurrent_products_12h": built["formal"][0],
        "expanded_24h": {"landmark_h": 24, "events": [
            {"concept": "procedure:intubation", "occurred_s": 50400, "recorded_s": 51000, "value": None}]},
    }
    packets = {w: {**p, "window_id": w} for w, p in samples.items()}
    data, difference = embed_packets(model, packets)
    require(all(data[w].shape == (128,) and np.isfinite(data[w]).all() for w in samples),
            "Bad frozen encoder synthetic output")
    return {"model": model, "cases": list(samples), "embedding_width": 128, "max_replay_abs_diff": difference}


if __name__ == "__main__":
    require(len(sys.argv) == 2, "Provide the frozen package ID for a generated-only smoke test")
    print(json.dumps(smoke_encoder(sys.argv[1])))
