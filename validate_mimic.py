"""Evaluate locked MIMIC-IV predictions in a private working environment.

One CSV per landmark, original patient order, one row per eligible patient.
Outputs aggregate results to standard output. Never include identifiers in the CSV.
"""
import argparse
import csv
import json
import math
import os
from pathlib import Path
import random
import sys

ROOT = Path(__file__).resolve().parent
STUDY = ROOT / "sources/study"
ANALYSIS = STUDY / "prefit_1213_v4"
sys.path.insert(0, str(ROOT))
import score


def demo(n=180):
    rng = random.Random(84)
    def logistic(x):
        return 1/(1+math.exp(-x))
    for i in range(n):
        v = rng.gauss(-1.8, 1)
        yield {"hospital_death": str(int(rng.random()<logistic(v))),
               "M0/shared": logistic(v+rng.gauss(0,.6)),
               "M3/shared": logistic(v+rng.gauss(0,.3)),
               "M3/expanded": logistic(v+rng.gauss(0,.4))}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--hour", required=True, type=int, choices=[12,24])
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument("--predictions", type=Path)
    group.add_argument("--demo", action="store_true", help="Simulated illustration with arbitrary cutoffs")
    p.add_argument("--parameters", type=Path, help="Supplementary Data 1 for the locked cutoffs")
    args = p.parse_args()
    models = ["M0/shared","M3/shared"] + (["M3/expanded"] if args.hour==24 else [])
    if args.demo:
        if args.parameters:
            p.error("The synthetic demonstration takes no model files")
        rows = list(demo())
        cuts = [.05,.10,.20]
    else:
        if not args.parameters:
            p.error("Provide --parameters with the predictions")
        cuts = score.parameters(args.parameters)[str(args.hour)]["M3_shared_Q"]
        with args.predictions.open(encoding="utf-8-sig", newline="") as stream:
            reader = csv.DictReader(stream)
            score.require(sorted(reader.fieldnames or [])==sorted(["hospital_death",*models]),
                          "Supply only hospital_death and the required prediction columns")
            rows = list(reader)
    keys = list(range(len(rows)))
    score.require(len(rows)>0, "Empty input")
    y = []
    scores = {m:{} for m in models}
    for i,r in enumerate(rows):
        score.require(None not in r and None not in r.values(), "Wrong number of columns")
        status = r["hospital_death"]
        score.require(status in ("0","1",""), "Invalid outcome")
        y.append(float(status) if status else math.nan)
        for m in models:
            if r[m]!="":
                val = float(r[m])
                score.require(0<=val<=1, "Expected a probability in [0,1]")
                scores[m][i] = val
    os.chdir(STUDY)
    sys.path.insert(0,str(ANALYSIS))
    from fit_entry import external_performance, compute_dca
    policy = json.loads((ANALYSIS / "policy.json").read_bytes())
    record = {"primary":"M3/shared", "Q_cutpoints":cuts,"validation_roster":models}
    report = external_performance(keys,y,scores,record,policy)
    report["decision_curve"] = compute_dca(keys,y,scores,record["primary"],policy["dca"],"mimic",args.hour)
    report["input"] = "synthetic, arbitrary cutoffs" if args.demo else "supplied predictions, locked cutoffs"
    report["landmark_h"] = args.hour
    print(json.dumps(report, allow_nan=False, indent=2))


if __name__=="__main__":
    main()
