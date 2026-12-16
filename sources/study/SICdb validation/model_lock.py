"""Separate deployment fits, inherited model rosters and a joint evaluation lock."""
from dataclasses import asdict
import hashlib
import json

import numpy as np

from common import require
from evaluation import q_cutpoints
from model_input import is_sha, model_parts, verify_stamp
from risk_core import Calibrator, RiskHead, Transform
from selection import M0


def validation_rosters(primary_24, inheritance):
    model, version = model_parts(primary_24)
    require(inheritance == {"from_hours": 24, "to_hours": 12, "input_versions": ["shared", "expanded"]},
            "Unexpected inheritance rule")
    if model == "M0":
        return {24: [M0], 12: [M0]}
    other = "expanded" if version == "shared" else "shared"
    return {24: [primary_24, model+"/"+other, M0], 12: [primary_24, M0]}


def head_parameters(head, cal):
    s = head.preprocessor
    return {"columns": list(s.names), "kept_unscaled": list(s.raw_names),
            "training_median": s.median.tolist(), "training_mean": s.mean.tolist(),
            "training_sd": s.scale.tolist(), "C": head.c_value,
            "coefficient": head.coefficient.tolist(), "risk_intercept": head.intercept,
            "calibration": asdict(cal)}


def numeric_vector(a, size, label):
    a = np.asarray(a, dtype=np.float64)
    require(a.shape == (size,) and np.isfinite(a).all(), f"Invalid locked {label}")
    return a


def restore_model(body):
    cols, raw = tuple(body["columns"]), tuple(body["kept_unscaled"])
    require(len(cols) > 0 and len(set(cols)) == len(cols) and
            len(set(raw)) == len(raw) and set(raw) <= set(cols), "Invalid locked feature names")
    d = len(cols)-len(raw)
    median = numeric_vector(body["training_median"], d, "median")
    mean = numeric_vector(body["training_mean"], d, "mean")
    sd = numeric_vector(body["training_sd"], d, "scale")
    coef = numeric_vector(body["coefficient"], len(cols), "coefficient")
    require((sd > 0).all() and np.isfinite(body["risk_intercept"]) and
            np.isfinite(body["C"]) and body["C"] > 0, "Invalid locked head")
    cal = Calibrator(**body["calibration"])
    methods = {"logistic", "unit_slope", "constant_probability"}
    require(cal.method in methods and np.isfinite([cal.intercept, cal.slope, cal.rate]).all()
            and 0 < cal.rate < 1, "Invalid locked calibration")
    require((cal.slope > 0 and cal.reason is None) if cal.method == "logistic"
            else (cal.slope == (1.0 if cal.method == "unit_slope" else 0.0)
                  and isinstance(cal.reason, str) and bool(cal.reason)),
            "Locked calibration violates its declared fitting rule")
    return RiskHead(Transform(cols, raw, median, mean, sd), body["C"], coef, body["risk_intercept"]), cal


def sha_body(body):
    payload = json.dumps(body, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def provenance_digests(provenance):
    required = {"plan_sha256", "source_sha256", "fit_input_sha256", "rules_sha256"}
    require(required == provenance.keys() and all(is_sha(v) for v in provenance.values()),
            "Incomplete lock provenance digests")


def deployment_record(prepared, head, cal, scope):
    stamp = prepared.stamp
    p = prepared.checked("eicu", stamp["hour"], stamp["model"], stamp["variant"])
    y = np.asarray(p.index["y"], dtype=float)
    require(np.isin(y[~np.isnan(y)], (0, 1)).all(), "Invalid development outcomes")
    probability = cal.probability(head.logit(p.x, p.columns))
    body = {"scope": scope, "input": dict(stamp), "parameters": head_parameters(head, cal),
            "n_eligible": len(y), "n_unknown": int(np.isnan(y).sum()),
            "all_eligible_probability": probability.tolist()}
    return {"payload": body, "sha256_payload": sha_body(body)}


def verify_deployment(record, provenance, scope, feature_order, hour, model, variant="formal"):
    body = record["payload"]
    require(record["sha256_payload"] == sha_body(body) and body["scope"] == scope,
            "Misbound deployment parameters or calibration")
    stamp = body["input"]
    verify_stamp(stamp, "eicu", hour, model, variant)
    require(stamp["source_sha256"] == provenance["source_sha256"], "Wrong fit input source")
    cols = feature_order[model_parts(model)[0]]
    require(body["parameters"]["columns"] == list(cols), "Locked feature order differs")
    p = np.asarray(body["all_eligible_probability"], dtype=float)
    require(p.shape == (body["n_eligible"],) and 0 <= body["n_unknown"] < len(p)
            and np.isfinite(p).all() and ((p >= 0) & (p <= 1)).all(),
            "Incomplete full development probability reference")
    restore_model(body["parameters"])
    return body


def verify_external_inputs(contracts, roster, models, hour, provenance):
    require(set(contracts) == set(roster), f"External frozen inputs incomplete at {hour}h")
    for m, contract in contracts.items():
        require(contract["hour"] == hour and contract["model"] == m and
                contract["source_sha256"] == provenance["source_sha256"] and is_sha(contract["events_sha256"]) and
                contract["encoder_sha256"] == models[m]["payload"]["input"]["encoder_sha256"],
                "External input fails to match database release, landmark, version or encoder")


def lock_two_landmarks(landmarks, provenance, scope, feature_order, inheritance):
    """Seal independently refitted heads and derive Q from each local deployment fit."""
    require(set(landmarks) == {12, 24}, "The two landmarks must lock together")
    require(scope in {"synthetic_only", "clinical"}, "Invalid lock scope")
    provenance_digests(provenance)
    primary = landmarks[24]["primary"]
    roster = validation_rosters(primary, inheritance)
    body = {"lock_schema": 2, "scope": scope, "provenance": dict(provenance), "landmarks": {}}
    for h in (24, 12):
        info = landmarks[h]
        require(info["primary"] == primary and set(info["models"]) == set(roster[h]),
                f"Wrong inherited primary or candidate roster at {h}h")
        models = {m: info["models"][m] for m in roster[h]}
        for m, item in models.items():
            verify_deployment(item, provenance, scope, feature_order, h, m)
        verify_external_inputs(info["external_inputs"], roster[h], models, h, provenance)
        reference = models[primary]["payload"]
        body["landmarks"][str(h)] = {"primary": primary, "validation_roster": roster[h], "models": models,
                                      "external_inputs": info["external_inputs"],
                                      "calibration_limitation": info["calibration_limitation"],
                                      "n_development_eligible": reference["n_eligible"],
                                      "n_development_unknown": reference["n_unknown"],
                                      "Q_cutpoints": q_cutpoints(reference["all_eligible_probability"]).tolist()}
    return {"payload": body, "sha256_payload": sha_body(body)}


def verify_lock(lock, provenance, scope, feature_order, inheritance):
    require(set(lock) == {"payload", "sha256_payload"} and
            sha_body(lock["payload"]) == lock["sha256_payload"], "Edited or incomplete model lock")
    data = lock["payload"]
    provenance_digests(provenance)
    require(data["lock_schema"] == 2 and data["scope"] == scope
            and data["provenance"] == provenance, "Model lock provenance or scope differs")
    require(set(data["landmarks"]) == {"12", "24"}, "Incomplete two-landmark lock")
    primary = data["landmarks"]["24"]["primary"]
    roster = validation_rosters(primary, inheritance)
    for h in (24, 12):
        rec = data["landmarks"][str(h)]
        require(rec["primary"] == primary and rec["validation_roster"] == roster[h] and
                set(rec["models"]) == set(roster[h]), "Bad inherited lock model roster")
        for m, model in rec["models"].items():
            verify_deployment(model, provenance, scope, feature_order, h, m)
        verify_external_inputs(rec["external_inputs"], roster[h], rec["models"], h, provenance)
        ref = rec["models"][primary]["payload"]
        q = q_cutpoints(ref["all_eligible_probability"])
        require(rec["n_development_eligible"] == ref["n_eligible"] and
                rec["n_development_unknown"] == ref["n_unknown"] and
                np.array_equal(rec["Q_cutpoints"], q),
                "Q reference came from the wrong deployment fit or population")
    return data


def score_locked(lock, provenance, scope, feature_order, inheritance, hour, model, prepared):
    """Apply only the jointly locked model to its matched MIMIC feature version."""
    record = verify_lock(lock, provenance, scope, feature_order, inheritance)["landmarks"][str(hour)]
    require(model in record["validation_roster"], "Model is outside the locked validation list")
    p = prepared.checked("mimic", hour, model, "formal")
    require(all(p.stamp[k] == v for k, v in record["external_inputs"][model].items()),
            "MIMIC event or frozen encoder version differs from lock")
    head, calibration = restore_model(record["models"][model]["payload"]["parameters"])
    return calibration.probability(head.logit(p.x, p.columns))
