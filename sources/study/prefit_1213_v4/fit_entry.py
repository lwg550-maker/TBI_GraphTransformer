"""Verified fitting entry for the 24h selection and the inherited 12h model."""
from __future__ import annotations

import argparse
from pathlib import Path
import re
import sys

sys.path.insert(0, str(Path(__file__).absolute().parent))
from common import digest, json_bytes, local, output, publish_bytes, read_json, require, setup, table

setup()

import numpy as np

from calibration_eval import profile
from conditional_inputs import checked_file, event_for, external_contract, materialize_12h, requires_12h_expansion
from decision_curve import compute_dca
from evaluation import aligned, fixed_q_report, interval, draw_rows
from frozen_inputs import FrozenScoringError, encoding_context, generate_embeddings, load_embedding
from model_input import model_parts
from model_lock import (deployment_record, lock_two_landmarks, score_locked, sha_body,
                        validation_rosters, verify_lock)
from prepared import ENTRY, POLICY, checked_policy, load_matrix, verify_index
from risk_core import fit_deployment, nested_oof
from selection import (M0, SHARED, compare_pair, common_profiles, finalists, first_round, second_round)


def clinical_context():
    manifest = verify_index()
    policy = checked_policy()
    provenance = {"plan_sha256": policy["plan"]["sha256"], "source_sha256": policy["source"]["sha256"],
                  "fit_input_sha256": digest(local(ENTRY)), "rules_sha256": digest(local(POLICY))}
    require(provenance["rules_sha256"] == manifest["policy_sha256"], "Fit rule digest differs")
    return manifest, policy, provenance


def same_development_cohort(base, p):
    np.testing.assert_array_equal(base.window_ids, p.window_ids)
    require(set(base.index) == set(p.index), "Candidate index fields differ")
    for k in base.index:
        np.testing.assert_array_equal(base.index[k], p.index[k])


def development_arrays(p):
    index = p.index
    assignments = {k: v for k, v in index.items() if
                   k in ("outer_fold", "deployment_c") or re.fullmatch(r"o[1-5]_(?:calibration_and_c|cal[1-4]_c)", k)}
    return index["y"], index["hospital_id"], assignments


def fit_oof(p, policy):
    scope = p.stamp
    p.checked("eicu", scope["hour"], scope["model"], scope["variant"])
    y, sites, folds = development_arrays(p)
    raw, risk, trace = nested_oof(p.x, y, p.columns, p.keep_raw, sites, folds, policy["risk_head"])

    def encode(a):
        return [float(x) if np.isfinite(x) else None for x in a]
    return {"input": dict(scope), "windows": p.window_ids.tolist(),
            "raw_logit": encode(raw), "calibrated_probability": encode(risk),
            "outer_calibration": [{"fold": j, "C": r.head.c_value, "inner_c_values": list(r.inner_c_values),
                                   "method": r.calibrator.method, "reason": r.calibrator.reason,
                                   "intercept": r.calibrator.intercept, "slope": r.calibrator.slope}
                                  for j, r in enumerate(trace, 1)]}


def validate_oof(result, prepared):
    require(result["input"] == prepared.stamp and result["windows"] == prepared.window_ids.tolist(),
            "OOF scores were generated for a different version or population")
    y = prepared.index["y"]
    for name in ("raw_logit", "calibrated_probability"):
        x = np.asarray(result[name], dtype=float)
        require(x.shape == y.shape and not np.isinf(x).any() and
                np.array_equal(np.isfinite(x), np.isfinite(y)), "Invalid OOF prediction coverage")
        if name == "calibrated_probability":
            require(((x[np.isfinite(x)] >= 0) & (x[np.isfinite(x)] <= 1)).all(), "Invalid OOF probabilities")


def prediction_map(results):
    return {m: dict(zip(r["windows"], (np.nan if p is None else p for p in r["calibrated_probability"]),
                        strict=True)) for m, r in results.items()}


def evaluate_first_round(inputs, policy):
    require(set(inputs) == set(SHARED), "Wrong 24h first-round matrices")
    base = inputs[M0].checked("eicu", 24, M0, "formal")
    results = {}
    for model in SHARED:
        p = inputs[model].checked("eicu", 24, model, "formal")
        same_development_cohort(base, p)
        results[model] = fit_oof(p, policy)
    y, hospitals, folds = development_arrays(base)
    report = first_round(base.window_ids, y, prediction_map(results), policy, folds["outer_fold"], hospitals)
    return {"hour": 24, "oof": results, "report": report}


def evaluate_expanded_candidates(base, initial, inputs, policy):
    base.checked("eicu", 24, M0, "formal")
    validate_oof(initial["oof"][M0], base)
    promoted = initial["report"]["promoted"]
    require(promoted and set(inputs) == {m+"/expanded" for m in promoted}, "Wrong expanded predictor roster")
    results = {m: r for m, r in initial["oof"].items() if m in finalists(promoted)}
    for model, p in inputs.items():
        p.checked("eicu", 24, model, "formal")
        same_development_cohort(base, p)
        results[model] = fit_oof(p, policy)
    y, sites, folds = development_arrays(base)
    report = second_round(base.window_ids, y, prediction_map(results), promoted, policy, folds["outer_fold"], sites)
    return {"hour": 24, "oof": results, "report": report}


def evaluate_12h(inputs, primary_24, policy):
    roster = validation_rosters(primary_24, policy["inheritance"])[12]
    require(set(inputs) == set(roster), "Wrong inherited 12h predictor roster")
    base = inputs[M0].checked("eicu", 12, M0, "formal")
    results = {}
    for model in roster:
        p = inputs[model].checked("eicu", 12, model, "formal")
        same_development_cohort(base, p)
        results[model] = fit_oof(p, policy)
    y, sites, folds = development_arrays(base)
    predicted = prediction_map(results)
    report = common_profiles(base.window_ids, y, predicted, policy["advancement"], policy["bootstrap"],
                             folds["outer_fold"], sites)
    paired = (compare_pair(base.window_ids, y, predicted[primary_24], predicted[M0],
                           policy["bootstrap"], folds["outer_fold"], sites)[0] if primary_24 != M0 else None)
    return {"hour": 12, "primary": primary_24, "oof": results, "report": report, "vs_M0": paired}


def deployment(p, oof, policy, scope):
    validate_oof(oof, p)
    y, sites, folds = development_arrays(p)
    raw = np.asarray(oof["raw_logit"], dtype=float)
    head, calibrator = fit_deployment(p.x, y, p.columns, p.keep_raw, sites, folds, raw, policy["risk_head"])
    return deployment_record(p, head, calibrator, scope)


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


def run_file(run, filename):
    return f"prefit_1213_v4/runs/{run}/{filename}"


def save_stage(run, filename, result, provenance):
    body = {"scope": "clinical", "provenance": provenance, "result": result}
    published = {"payload": body, "sha256_payload": sha_body(body)}
    publish_bytes(output(f"runs/{run}/{filename}"), json_bytes(published))


def load_stage(run, filename, provenance):
    stage = read_json(local(run_file(run, filename)))
    body = stage["payload"]
    require(stage["sha256_payload"] == sha_body(body) and body["scope"] == "clinical"
            and body["provenance"] == provenance, "Generated stage was for another protocol or run scope")
    return body["result"]


def selected_24(run, provenance):
    initial = load_stage(run, "round1.json", provenance)
    if initial["report"]["promoted"]:
        final_stage = load_stage(run, "round2.json", provenance)
        require(final_stage["initial_sha256"] == digest(local(run_file(run, "round1.json"))),
                "Second round was for a different advancement result")
    else:
        final_stage = initial
    return final_stage, final_stage["report"]["final"]


def extension_receipt(run, primary):
    path = run_file(run, "extension12/receipt.json")
    return read_json(local(path)) if requires_12h_expansion(primary) else None


def vector_name(db, hour, model, variant):
    return f"vectors/{db}/{hour}h/{model.replace('/', '_')}_{variant}"


def vector_context(meta, db, hour, model, variant, ext=None, primary=None):
    base = load_matrix(db, hour, M0, variant)
    events = event_for(meta, hour, db, model, variant, ext, primary)
    return base, encoding_context(db, hour, model, variant, base, events, meta)


def matrix_for(meta, run, db, hour, model, variant="formal", ext=None, primary=None):
    if model == M0 or (db == "eicu" and model_parts(model)[1] == "shared"):
        return load_matrix(db, hour, model, variant)
    baseline, context = vector_context(meta, db, hour, model, variant, ext, primary)
    name = vector_name(db, hour, model, variant)
    receipt = read_json(local(run_file(run, name+".json")))
    return load_embedding(context, receipt, baseline, meta["feature_order"][model_parts(model)[0]])


def joint_lock(run, manifests, policy, provenance):
    full_24, selected = selected_24(run, provenance)
    primary = selected["selected"]
    local_12 = load_stage(run, "fit12.json", provenance)
    require(local_12["primary"] == primary and
            local_12["selected24_sha256"] == digest(local(run_file(run, "round2.json" if len(
                selected["eligible_finalists"]) > 1 else "round1.json"))), "12h fit is for another 24h choice")
    ext = extension_receipt(run, primary)
    rosters = validation_rosters(primary, policy["inheritance"])
    specs = {}
    for h, stage in ((24, full_24), (12, local_12)):
        chosen = stage["report"]["common_profile"][primary]
        problems = [k for k in ("overall", "local") if chosen[k]["status"] == "clear"]
        specs[h] = {"primary": primary, "calibration_limitation": problems, "external_inputs": {}, "models": {}}
        for model in rosters[h]:
            p = matrix_for(manifests, run, "eicu", h, model, ext=ext, primary=primary)
            specs[h]["models"][model] = deployment(p, stage["oof"][model], policy, "clinical")
            specs[h]["external_inputs"][model] = external_contract(manifests, h, model, ext, primary)
    return lock_two_landmarks(specs, provenance, "clinical", manifests["feature_order"], policy["inheritance"])


def verified_joint_lock(run, meta, policy, provenance):
    pack = read_json(local(run_file(run, "model_lock.json")))
    body = verify_lock(pack, provenance, "clinical", meta["feature_order"], policy["inheritance"])
    return pack, body

def encode_from_stage(args, manifest, policy, provenance):
    run, model = args.run_id, args.model
    hours, database = args.hour, args.database
    require(args.variant == "formal" or database == "eicu", "MIMIC uses the formal input")
    kind, version = model_parts(model)
    require(kind != "M0", "M0 uses its accepted structured summary")
    if database == "mimic":
        _, verified = verified_joint_lock(run, manifest, policy, provenance)
        rec = verified["landmarks"][str(hours)]
        require(model in rec["validation_roster"], "MIMIC vector is outside the frozen validation list")
        primary = rec["primary"]
    elif hours == 24:
        initial = load_stage(run, "round1.json", provenance)
        require(version == "expanded" and kind in initial["report"]["promoted"], "Encoder did not advance")
        primary = None
    else:
        _, final = selected_24(run, provenance)
        primary = final["selected"]
        require(version == "expanded" and primary == model, "12h vector must be the inherited expanded primary")
    ext = extension_receipt(run, primary) if hours == 12 and version == "expanded" else None
    baseline, context = vector_context(manifest, database, hours, model, args.variant, ext, primary)
    if database == "mimic":
        expected = rec["external_inputs"][model]
        require(context["event_file"]["sha256"] == expected["events_sha256"] and
                context["encoder_sha256"] == expected["encoder_sha256"], "Frozen event/encoder lock differs")
    f = f"runs/{run}/"+vector_name(database, hours, model, args.variant)
    try:
        generate_embeddings(context, baseline, f)
    except FrozenScoringError as error:
        if database != "mimic":
            raise
        evidence = {"status": "SCORE_FAILED", "context": context, "reason": str(error)}
        publish_bytes(output(f+".scoring_failure.json"), json_bytes(evidence))
        print(f"Recorded unavailable MIMIC scoring for {hours}h {model}", flush=True)


def evaluate_mimic_stage(run, manifest, policy, provenance, hour):
    lock, body = verified_joint_lock(run, manifest, policy, provenance)
    rec = body["landmarks"][str(hour)]
    primary = rec["primary"]
    ext = extension_receipt(run, primary) if hour == 12 else None
    baseline = load_matrix("mimic", hour, M0)
    windows = baseline.window_ids
    values, failures = {}, {}
    for model in rec["validation_roster"]:
        stem = run_file(run, vector_name("mimic", hour, model, "formal"))
        failed = local(stem+".scoring_failure.json", exists=False)
        if model != M0 and failed.is_file() and not local(stem+".json", exists=False).is_file():
            _, context = vector_context(manifest, "mimic", hour, model, "formal", ext, primary)
            receipt = read_json(failed)
            expected = rec["external_inputs"][model]
            require(receipt["status"] == "SCORE_FAILED" and receipt["context"] == context and
                    expected["events_sha256"] == context["event_file"]["sha256"] and
                    expected["encoder_sha256"] == context["encoder_sha256"],
                    "Wrong scoring-failure evidence")
            values[model], failures[model] = {}, receipt["reason"]
            continue
        p = matrix_for(manifest, run, "mimic", hour, model, ext=ext, primary=primary)
        np.testing.assert_array_equal(windows, p.window_ids)
        try:
            with np.errstate(over="raise", invalid="raise"):
                risk = score_locked(lock, provenance, "clinical", manifest["feature_order"],
                                    policy["inheritance"], hour, model, p)
        except FloatingPointError as error:
            values[model], failures[model] = {}, type(error).__name__
        else:
            values[model] = dict(zip(windows.tolist(), risk.tolist(), strict=True))
    # External outcomes are read only after joint lock and applying locked forecasts.
    _, outcomes = table(checked_file(manifest["mimic_outcomes_for_post_lock_validation"]))
    known = np.asarray([float(outcomes[w]["hospital_death"]) if outcomes[w]["hospital_death"] else np.nan
                        for w in windows], dtype=float)
    result = external_performance(windows, known, values, rec, policy, failures)
    result["decision_curve"] = compute_dca(windows, known, values, primary, policy["dca"], "mimic", hour)
    result["calibration_limitation_in_development"] = rec["calibration_limitation"]
    save_stage(run, f"mimic_{hour}h.json", result, provenance)


def eicu_dca_stage(run, manifest, policy, provenance, hour):
    _, body = verified_joint_lock(run, manifest, policy, provenance)
    primary = body["landmarks"][str(hour)]["primary"]
    stage = selected_24(run, provenance)[0] if hour == 24 else load_stage(run, "fit12.json", provenance)
    baseline = load_matrix("eicu", hour, M0)
    y, hospital, folds = development_arrays(baseline)
    result = compute_dca(baseline.window_ids, y, prediction_map(stage["oof"]), primary, policy["dca"],
                         "eicu", hour, folds["outer_fold"], hospital)
    save_stage(run, f"eicu_{hour}h_dca.json", result, provenance)


def readiness():
    manifest, policy, provenance = clinical_context()
    base = load_matrix("eicu", 24, M0)
    for model in SHARED[1:]:
        same_development_cohort(base, load_matrix("eicu", 24, model))
    y, hospitals, folds = development_arrays(base)
    from split_layout import validate_layout
    verified = validate_layout(y, hospitals, folds)
    require(int(np.isfinite(y).sum()) == policy["expected"]["eicu"]["24"]["known"], "Wrong first-round cohort")
    return {"state": "READY_FOR_FIRST_ROUND", "clinical_fit_run": False, "provenance": provenance,
            "synthetic_checks": manifest["synthetic_check_count"], "24h_development_folds_checked": len(verified)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("check", help="Verify the plan, frozen inputs and first-round readiness without fitting")
    for name in ("round1", "encode", "round2", "assemble12", "fit12", "lock", "mimic", "eicu-dca"):
        command = sub.add_parser(name)
        command.add_argument("--run-id", required=True)
        command.add_argument("--start-confirmed", action="store_true")
        if name in ("encode", "mimic", "eicu-dca"):
            command.add_argument("--hour", type=int, required=True, choices=(12, 24))
        if name == "encode":
            command.add_argument("--database", choices=("eicu", "mimic"), required=True)
            command.add_argument("--variant", choices=("formal", "nursing_only"), default="formal")
            command.add_argument("--model", required=True)
        if name == "assemble12":
            command.add_argument("--eicu-candidates", required=True)
            command.add_argument("--mimic-candidates", required=True)
    args = parser.parse_args()
    if args.command == "check":
        print(json_bytes(readiness()).decode("utf-8"), end="")
        return
    if not args.start_confirmed:
        parser.error("Real patient analysis requires the operator's explicit start confirmation")
    require(re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}", args.run_id) is not None, "Invalid run ID")
    run = args.run_id
    manifest, policy, provenance = clinical_context()
    if args.command == "round1":
        result = evaluate_first_round({m: load_matrix("eicu", 24, m) for m in SHARED}, policy)
        save_stage(run, "round1.json", result, provenance)
    elif args.command == "encode":
        encode_from_stage(args, manifest, policy, provenance)
    elif args.command == "round2":
        initial = load_stage(run, "round1.json", provenance)
        promoted = initial["report"]["promoted"]
        require(promoted, "No encoder advanced to round two")
        expanded = {f"{m}/expanded": matrix_for(manifest, run, "eicu", 24, f"{m}/expanded") for m in promoted}
        result = evaluate_expanded_candidates(load_matrix("eicu", 24, M0), initial, expanded, policy)
        result["initial_sha256"] = digest(local(run_file(run, "round1.json")))
        save_stage(run, "round2.json", result, provenance)
    elif args.command == "assemble12":
        _, selected = selected_24(run, provenance)
        materialize_12h(selected["selected"], manifest, {"eicu": args.eicu_candidates, "mimic": args.mimic_candidates}, run)
    elif args.command == "fit12":
        _, final = selected_24(run, provenance)
        primary = final["selected"]
        ext = extension_receipt(run, primary)
        if ext is not None:
            event_for(manifest, 12, "mimic", primary, "formal", ext, primary)
            matrix_for(manifest, run, "eicu", 12, primary, "nursing_only", ext, primary)
        models = validation_rosters(primary, policy["inheritance"])[12]
        inputs = {name: matrix_for(manifest, run, "eicu", 12, name, ext=ext, primary=primary) for name in models}
        fit = evaluate_12h(inputs, primary, policy)
        stage = "round1.json" if len(final["eligible_finalists"]) == 1 else "round2.json"
        fit["selected24_sha256"] = digest(local(run_file(run, stage)))
        save_stage(run, "fit12.json", fit, provenance)
    elif args.command == "lock":
        locked = joint_lock(run, manifest, policy, provenance)
        verify_lock(locked, provenance, "clinical", manifest["feature_order"], policy["inheritance"])
        publish_bytes(output(f"runs/{run}/model_lock.json"), json_bytes(locked))
    elif args.command == "mimic":
        evaluate_mimic_stage(run, manifest, policy, provenance, args.hour)
    else:
        eicu_dca_stage(run, manifest, policy, provenance, args.hour)
    print(f"Completed {args.command}: {run}", flush=True)


if __name__ == "__main__":
    main()
