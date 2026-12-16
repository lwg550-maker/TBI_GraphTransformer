"""Known-answer tests. With no arguments, only the Python standard library is used."""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import score


def read(filename):
    return json.loads((ROOT / "examples" / filename).read_bytes())


def rejects(fn):
    try:
        fn()
    except ValueError:
        return
    raise AssertionError("Invalid data accepted")


def match(a, b, tol=1e-6):
    if abs(a-b) > tol or not score.number(a):
        raise AssertionError((a, b))


def main():
    if not __debug__:
        raise RuntimeError("Run without -O")
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--parameters", type=Path)
    ap.add_argument("--checkpoint", type=Path)
    args = ap.parse_args()
    if args.checkpoint and not args.parameters:
        ap.error("Provide --parameters with --checkpoint")
    assert len(score.SHARED)==40 and len(score.LABELS)==47
    assert len(score.BASE)==7 and len(score.ORDER["M3"])==135
    cuts = [.10,.20,.30]
    assert [score.group(x,cuts) for x in [0,.1,.2,.3,.3000001,1]] == [1,1,2,3,4,4]
    assert score.group(.2,[.2,.2,.2])==1
    assert score.group(.21,[.2,.2,.2])==4
    proof = read("expected.json")
    pars = score.parameters(args.parameters) if args.parameters else None
    embed = score.encoder(args.checkpoint) if args.checkpoint else None
    for h in (12,24):
        case = read(f"window_{h}h.json")
        gold = proof[str(h)]
        row, enc = score.features(case)
        assert len(row)==129 and len(enc["events"])==3
        base = [row[k] for k in score.BASE]
        assert base==[60,0,4,6,0,3,0]
        assert row["gcs_motor_first_0_6h"]==(4 if h==12 else None)
        empty = dict(case, events=[])
        row, seq = score.features(empty)
        assert [row[k] for k in score.BASE]==[60,0,None,None,1,None,1]
        assert not seq["events"]
        e = case["events"][0]
        for bad in (dict(value=0), dict(value=1.5), dict(value=7), dict(value=None),
                    dict(recorded_s=h*3600+1), dict(occurred_s=-1), dict(unit="mmHg"),
                    dict(recorded_s=1), dict(source="")):
            rejects(lambda: score.features(dict(case, events=[dict(e,**bad)])))
        rejects(lambda: score.features(dict(case, events=[e,e])))
        end = dict(e, occurred_s=h*3600, recorded_s=h*3600)
        assert score.features(dict(case,events=[end]))[0][score.BASE[3]]==0
        events = [dict(case["events"][2],source="vitalPeriodic",occurred_s=t,recorded_s=t)
                  for t in (0,1800,3600,5400,7200)]
        assert [v["occurred_s"] for v in score.features(dict(case,events=events))[1]["events"]]==[0,3600,7200]
        if pars:
            m0 = score.risk(case,pars)
            assert set(m0)=={"landmark_h","M0/shared"}
            match(m0["M0/shared"],gold["M0/shared"],1e-10)
            block = pars[str(h)]["models"]["M3/shared"]
            trial = score.probability(block,base+[0.]*128,score.ORDER["M3"])
            match(trial,gold["head_only_zero_vector"],1e-10)
            rejects(lambda: score.probability(block,base+[None]*128,score.ORDER["M3"]))
        if embed:
            actual = score.risk(case,pars,embed)
            match(actual["M3/shared"],gold["M3/shared"])
            assert actual["M3_shared_Q"]==gold["M3_shared_Q"]
            assert actual["encoder_events"]==gold["encoder_events"]
            assert score.number(score.risk(empty,pars,embed)["M3/shared"])
    case = read("window_24h_expanded.json")
    rejects(lambda: score.features(case))
    rejects(lambda: score.features(dict(case,landmark_h=12,events=[]),True))
    if embed:
        out = score.risk(case,pars,embed,True)
        assert "M3_shared_Q" not in out
        match(out["M3/expanded"],proof["24"]["M3/expanded"])
        match(out["M0/shared"],proof["24"]["M0/shared"],1e-10)
    print("PASS: shared inputs, time rules, missingness, thinning, Q boundaries")
    print("Supplementary Data 1 + fixed heads:", "PASS" if pars else "not tested")
    print("M3 checkpoint + event-to-risk scoring:", "PASS" if embed else "not tested")


if __name__ == "__main__":
    main()
