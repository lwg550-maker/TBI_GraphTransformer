"""Verify the 600h eICU data, source partitions and temporal boundaries."""
import argparse
import csv
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

from dataset import RollingData, fields_at, shard_rng
from prepare_eicu import (MASK_ALWAYS, MIMIC, REVIEW, SOURCE, SPLIT,
                          digest, json_read, json_write, merge_scales)
from rolling_schedule import (CAP_H, EXTRACTION_H, HORIZON_H, LANDMARKS, LOOKBACK_H,
                              MINUTES, SECONDS)

DURATION = "vasopressor_continuation_hours"
THERAPY_OR_START = ("transfusion_new_start", "osmotherapy_new_start", "vasopressor_new_start",
                    "invasive_ventilation_start")


class Summary:
    def __init__(self, width):
        self.windows = self.supervised = self.short = 0
        self.valid = np.zeros(width, dtype=np.int64)
        self.positive = self.valid.copy()
        self.valid_short = self.valid.copy()
        self.pupils = np.zeros(3, dtype=np.int64)
        self.by_landmark = np.zeros(CAP_H + 1, dtype=np.int64)

    def update(self, labels, hours, short, pupil_col):
        available = np.isfinite(labels)
        self.windows += len(labels)
        self.supervised += int(available.any(axis=1).sum())
        self.short += int(short.sum())
        self.valid += available.sum(axis=0)
        self.positive += (labels == 1).sum(axis=0)
        self.valid_short += available[short].sum(axis=0)
        pupils = labels[available[:, pupil_col], pupil_col]
        self.pupils += np.bincount(pupils.astype(np.int64), minlength=3)
        self.by_landmark += np.bincount(hours, minlength=CAP_H + 1)

    def verify_coverage(self, name, rows):
        for i, row in enumerate(rows):
            assert int(row[name+"_windows"]) == self.windows
            assert int(row[name+"_valid"]) == self.valid[i]
            assert int(row[name+"_masked"]) == self.windows-self.valid[i]
            assert int(row[name+"_short_valid"]) == self.valid_short[i]
            if row[name+"_positive"]:
                assert int(row[name+"_positive"]) == self.positive[i]


def verify_boundaries(data, index, observed_labels):
    clock = CAP_H * SECONDS
    lookback = clock - LOOKBACK_H * SECONDS
    horizon = EXTRACTION_H * SECONDS
    occurred = np.asarray([lookback-1, lookback, clock-180, clock, clock+1, horizon, horizon+1])
    recorded = np.asarray([lookback-1, lookback+1, clock+1, clock, clock+1, horizon, horizon+1])
    codes = np.full(len(occurred), index["obs:pupil_left:reactive"], dtype=np.int16)
    codes[-2:] = index["obs:pupil_left:nonreactive"]
    ids, fields = fields_at(occurred, recorded, codes, np.full(len(codes), np.nan),
                            clock, data.means, data.sds)
    assert len(ids) == 2
    np.testing.assert_allclose(fields[:, 0], [1., 0.])
    selected = observed_labels(occurred, recorded, codes, clock, horizon+2, index)
    assert selected["pupil_reactivity"] == 1
    # The 624h event is unavailable until after the prediction window here.
    recorded[-2] += 1
    restricted = observed_labels(occurred, recorded, codes, clock, horizon+2, index)
    assert restricted["pupil_reactivity"] == 0
    # The source-order proxies must retain minute-scale behavior after 96h.
    from order_labels import first_actual, labels as order_labels
    late_hours = order_labels([
        ("vasopressor", "norepinephrine", 596*MINUTES, 595*MINUTES, 608*MINUTES),
        ("vasopressor", "norepinephrine", 607*MINUTES, 608*MINUTES, 625*MINUTES),
        ("vasopressor", "vasopressin", 599*MINUTES, 599*MINUTES, 612*MINUTES),
    ], CAP_H*MINUTES, (EXTRACTION_H+1)*MINUTES, {"vasopressor"})
    assert late_hours[DURATION] == HORIZON_H and late_hours["vasopressor_new_start"] == 0
    assert first_actual((EXTRACTION_H*MINUTES, EXTRACTION_H*MINUTES),
                        CAP_H*MINUTES, (EXTRACTION_H+1)*MINUTES) == 1


def audit(root, source, mimic):
    data = RollingData(root/"private_rolling")
    m = data.manifest
    reference = mimic/REVIEW
    base = json_read(reference/"private_early/manifest.json")
    common = ("vocabulary", "targets", "lookback_h", "horizon_h",
              "landmark_divisor", "fixed_validation_seed", "target_definition_sha256")
    if (any(m[name] != base[name] for name in common)
            or m["target_definition_sha256"] != digest(root/"targets.json")):
        raise ValueError("MIMIC and eICU label definitions differ")
    sys.path.insert(0,str(reference))
    from window_labels import observed_labels
    vocab = {name:i for i,name in enumerate(m["vocabulary"])}
    verify_boundaries(data, vocab, observed_labels)
    roster_path = source/"data/landmarks_v1/roster.parquet"
    if digest(roster_path) != m["data_binding"]["eicu_frozen_roster_sha256"]:
        raise ValueError("Frozen eICU roster differs")
    roster = pd.read_parquet(roster_path, columns=["stay","split","person_id","unit_end","hospital_end","shard"])
    if not roster.groupby("person_id").split.nunique().eq(1).all():
        raise ValueError("A patient crosses frozen partitions")
    keys = {r["key"]:i for i,r in enumerate(m["targets"])}
    with (root/"reports/coverage.csv").open(encoding="utf-8-sig",newline="") as stream:
        covered = list(csv.DictReader(stream))
    assert list(keys) == [row["key"] for row in covered]
    by_hour = pd.read_csv(root/"reports/landmark_coverage.csv")
    assert tuple(by_hour.landmark_h) == LANDMARKS
    results = {}
    epoch_zero = Summary(len(keys))
    for split, scope in SPLIT.items():
        summary = Summary(len(keys))
        maximum = (0,None)
        by_end = np.zeros(len(LANDMARKS), np.int64)
        at_last = {"short":0,"full":0,"supervised":0}
        late_replayed = 0
        for rel in sorted(n for n in m["files"] if n.startswith(split+"/")):
            part = int(Path(rel).stem)
            members = roster[roster.shard.eq(part) & roster.split.eq(scope)].sort_values("stay")
            with np.load(data.prepared/rel,allow_pickle=False) as shard:
                t, u, c, v = (shard[k] for k in ("occurred","recorded","concept","value"))
                assert np.all((t >= 0) & (t <= u) & (u <= EXTRACTION_H*SECONDS))
                assert np.all((c >= 0) & (c < len(vocab))) and not np.isinf(v).any()
                observed = shard["observed_s"]
                np.testing.assert_array_equal(observed, members[["unit_end","hospital_end"]].min(axis=1)*MINUTES)
                np.testing.assert_array_equal(shard["stay_key"], ["eicu:"+str(stay) for stay in members.stay])
                labels, hours, windows, held, events = (
                    shard[k] for k in ("labels","hours","window_offsets","held_index","offsets")
                )
                assert hours.dtype == np.dtype("uint16")
                assert labels.shape == (len(hours),len(keys)) and not np.isinf(labels).any()
                assert len(events) == len(windows) == len(observed)+1
                assert events[-1] == len(t) and windows[-1] == len(labels)
                assert np.all(np.diff(windows) >= 1)
                departures = np.repeat(observed,np.diff(windows))
                assert np.all(hours.astype("int64")*SECONDS < departures)
                short = (hours.astype("int64")+HORIZON_H)*SECONDS > departures
                for family in THERAPY_OR_START:
                    assert not (labels[short,keys[family]] == 0).any(), family
                pupils = labels[:,keys["pupil_reactivity"]]
                assert not (pupils[short] == 2).any() and np.isin(pupils[np.isfinite(pupils)],(0,1,2)).all()
                duration = labels[:,keys[DURATION]]
                assert not ((duration < 0) | (duration > HORIZON_H)).any()
                assert all(not np.isfinite(labels[:,keys[k]]).any() for k in MASK_ALWAYS)
                summary.update(labels,hours,short,keys["pupil_reactivity"])
                last_landmark = hours == CAP_H
                at_last["short"] += int((short & last_landmark).sum())
                at_last["full"] += int((~short & last_landmark).sum())
                at_last["supervised"] += int(np.isfinite(labels[last_landmark]).any(axis=1).sum())
                rng = shard_rng(m["fixed_validation_seed"],0,part)
                sampled = []
                for i,end in enumerate(observed):
                    eligible = tuple(h for h in LANDMARKS if h*SECONDS < end)
                    left,right = windows[i:i+2]
                    pick = int(rng.choice(len(eligible)))
                    by_end[:len(eligible)] += 1
                    if split == "validation":
                        assert right-left == 1 and hours[left] == eligible[pick]
                        assert tuple(held[i]) == (left,len(eligible))
                    else:
                        assert tuple(hours[left:right]) == eligible
                        sampled.append(left+pick)
                    sl = slice(events[i],events[i+1])
                    seq, stamp = t[sl],u[sl]
                    assert not np.any(np.diff(seq) < 0) and not np.any(stamp > end)
                    for row in range(left,right):
                        h = int(hours[row])
                        clock = h*SECONDS
                        lower = seq.searchsorted(clock-LOOKBACK_H*SECONDS)
                        upper = seq.searchsorted(clock,side="right")
                        active = int((stamp[lower:upper] <= clock).sum())
                        if active > maximum[0]:
                            maximum = (active,{"shard":rel,"stay_index":i,"label_row":row,"landmark_h":h})
                        if h == CAP_H or (split == "validation" and i % 23 == 0):
                            expected = observed_labels(seq,stamp,c[sl],clock,end,vocab)
                            for name,val in expected.items():
                                if name not in MASK_ALWAYS:
                                    assert np.array_equal(labels[row,keys[name]], val,equal_nan=True)
                            ids,fields = fields_at(seq,stamp,c[sl],v[sl],clock,data.means,data.sds)
                            assert len(ids) == active and np.isfinite(fields).all()
                            assert not len(ids) or (fields[:,:2].min() >= 0 and fields[:,:2].max() <= 1)
                            if h == CAP_H:
                                late_replayed += 1
                if split == "train":
                    epoch_zero.update(labels[sampled],hours[sampled],short[sampled],keys["pupil_reactivity"])
        summary.verify_coverage(split,covered)
        fixed_column = "train_candidates" if split == "train" else "validation_fixed"
        np.testing.assert_array_equal(summary.by_landmark[list(LANDMARKS)],by_hour[fixed_column])
        if split == "validation":
            np.testing.assert_array_equal(by_end,by_hour["validation_candidates"])
        assert maximum[0] == m["max_input_events"][split]
        results[split] = {
            "stays":int(roster.split.eq(scope).sum()),
            "patients":int(roster.loc[roster.split.eq(scope),"person_id"].nunique()),
            "windows":summary.windows,"supervised_windows":summary.supervised,"short_windows":summary.short,
            "windows_after_72h":int(summary.by_landmark[73:].sum()),
            "last_landmark_windows":int(summary.by_landmark[CAP_H]),
            "eligible_stays_at_last_landmark":int(by_end[-1]),
            "last_landmark_replayed":late_replayed,"last_landmark":at_last,
            "pupil_classes":summary.pupils.tolist(),"max_input_events":maximum[0],
            "longest_location":maximum[1],"mortality_valid":int(summary.valid[keys["hospital_mortality"]]),
            "mortality_positive":int(summary.positive[keys["hospital_mortality"]]),
        }
    epoch_zero.verify_coverage("train_epoch0",covered)
    np.testing.assert_array_equal(epoch_zero.by_landmark[list(LANDMARKS)],by_hour.train_epoch0)
    return {"status":"passed","prepared_manifest_sha256":data.manifest_digest,"shards":len(m["files"]),
            "targets":len(keys),"landmarks":len(LANDMARKS),"latest_landmark_h":CAP_H,
            "latest_event_h":EXTRACTION_H,"lookback_h":LOOKBACK_H,
            "boundary_cases_passed":True,"epoch0_replayed_windows":epoch_zero.windows,
            "results":results}


def save_joint_scaling(mimic_prepared, eicu_prepared, path):
    mm, ee = (RollingData(prepared) for prepared in (mimic_prepared,eicu_prepared))
    keys = ("vocabulary","targets","landmarks","lookback_h","horizon_h",
            "extraction_h","landmark_divisor","target_definition_sha256")
    if mm.manifest.get("source") == "eicu" or any(mm.manifest[k] != ee.manifest[k] for k in keys):
        raise ValueError("Shared scaling needs the matching 600h MIMIC dataset")
    manifests = [mm.manifest,ee.manifest]
    json_write(path, {
        "data_manifests_sha256":{"mimic":mm.manifest_digest,"eicu":ee.manifest_digest},
        "fit_partitions":["mimic/train","eicu/train"],
        "scalar_order":["count","mean","population_sd"],
        "input_scaling":merge_scales(manifests,"input_scaling"),
        "target_scaling":merge_scales(manifests,"target_scaling"),
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,required=True)
    parser.add_argument("--source",type=Path,default=SOURCE)
    parser.add_argument("--mimic",type=Path,default=MIMIC)
    parser.add_argument("--report",type=Path)
    parser.add_argument("--joint-scaling",type=Path)
    parser.add_argument("--mimic-prepared",type=Path)
    args = parser.parse_args()
    if bool(args.joint_scaling) != bool(args.mimic_prepared):
        parser.error("--joint-scaling and --mimic-prepared must be supplied together")
    result = audit(args.root,args.source,args.mimic)
    if args.report:
        json_write(args.report,result)
    if args.joint_scaling:
        save_joint_scaling(args.mimic_prepared,args.root/"private_rolling",args.joint_scaling)
    print(json.dumps(result,indent=2,ensure_ascii=False))


if __name__=="__main__":
    main()
