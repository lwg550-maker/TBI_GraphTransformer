"""Exercise the original statistical routines using generated hospitals and outcomes."""
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile

HERE = Path(__file__).resolve().parent
STUDY = HERE / "sources/study"
ANALYSIS = STUDY / "prefit_1213_v4"


def main():
    if not __debug__:
        raise RuntimeError("Run Python with assertions enabled")
    os.chdir(STUDY)
    sys.path.insert(0, str(ANALYSIS))
    import synthetic_checks as t
    policy = json.loads((ANALYSIS / "policy.json").read_bytes())
    order = json.loads((STUDY / "feature_order.json").read_bytes())
    schema = json.loads((STUDY / "SICdb validation/schema.json").read_bytes())
    flags = {f["name"] for f in schema if f["missing_indicator"]}
    provenance = {key+"_sha256": hashlib.sha256(("generated-" + key).encode()).hexdigest()
                  for key in ["plan", "source", "fit_input", "rules"]}
    groups = {}
    groups["preprocessing"] = t.check_transform() + t.check_calibration()
    groups["denominators"] = t.check_denominators(policy)
    groups["selection"] = t.check_selection(policy)
    groups["spline"] = t.check_spline(policy)
    groups["lock"] = t.check_lock(policy, order, flags, provenance)
    groups["conditional"] = t.check_conditional(policy, order, flags, provenance)
    groups["index"] = t.check_index()
    groups["events"] = t.check_events()
    groups["dca"], _ = t.check_dca(policy)
    print({k:len(v) for k,v in groups.items()}, flush=True)
    groups["pipeline"] = t.check_pipeline(policy, order, flags, provenance)
    for name in ("M0","M2"):
        _,groups[name] = t.exercise_nested(order[name], flags, policy)
        print("Full penalty grid passed for", name, flush=True)
    print("PASS. Synthetic statistical checks:", sum(map(len, groups.values())))


if __name__ == "__main__":
    main()

