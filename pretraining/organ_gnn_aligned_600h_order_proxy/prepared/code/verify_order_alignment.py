"""Audit the order proofs and check the existing GNN around actual confirmation times."""
import argparse
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch

from build_alignment import save_json
from build_order_alignment import BOUNDARY_FILE, COURSE_FILE
from order_aligned_data import PARENT, OrderProxyEicuData
from order_proxy import Order, interval_proof, qualify
from verify_alignment import check_batch, latest_landmark, read_model


def verify_proofs(root):
    orders = pq.read_table(root / "eligible_medication_orders.parquet").to_pylist()
    indexed = {}
    for row in orders:
        # The extraction hash binds the original drug names. Recheck retained
        # qualifying fields, including the numeric evidence, independently.
        name = "sodium chloride 3%" if row["agent"] == "hypertonic_saline_3_percent" else row["agent"].replace("_", " ")
        _, decision = qualify(name, row["available_min"], row["start_min"], row["stop_min"], row["cancelled"], row["route"],
                              row["frequency"], row["prn"], row["dosage"], 624 * 60)
        if decision != (row["family"], row["agent"], row["continuous_evidence"]):
            raise ValueError("A retained order failed its positive continuous IV evidence requirement")
        identity = (row["stay"], row["family"], row["agent"])
        order = Order(row["start_min"], row["stop_min"], row["available_min"], row["order_id"])
        indexed[row["order_id"]] = identity, order
    courses = pq.read_table(root / COURSE_FILE).to_pylist()
    boundaries = pq.read_table(root / BOUNDARY_FILE).to_pylist()
    for row in courses + boundaries:
        identity = (row["stay"], row["family"], row["agent"])
        proof = [indexed[key] for key in row["proof_order_ids"]]
        if any(key != identity for key, _ in proof):
            raise ValueError("A course proof contains a different stay or drug")
        first_hour = interval_proof(row["first_60_min"] - 60, row["first_60_min"], [o for _, o in proof])
        if (first_hour is None or first_hour[0] != row["last_required_order_min"] or
                row["C_order_min"] != max(row["first_60_min"], row["last_required_order_min"])):
            raise ValueError("A stored C_order disagrees with its first-hour coverage proof")
        if "action" not in row:
            if row["effective_end_min"] < row["first_60_min"] or "positive_rate_points_for_review" not in row:
                raise ValueError("A reviewed course is outside its observation interval")
            continue
        if row["action"] == "start":
            if row["available_min"] != row["C_order_min"] or row["occurred_min"] != row["first_60_min"] - 60:
                raise ValueError("A start token reached the model before its confirmation")
        else:
            closing = [indexed[key] for key in row["closure_order_ids"]]
            if any(key != identity for key, _ in closing):
                raise ValueError("The closure proof contains a different stay or drug")
            last = interval_proof(row["first_60_min"] - 60, row["occurred_min"], [o for _, o in closing])
            if (last is None or last[0] != row["closure_latest_order_min"] or
                    row["available_min"] != max(row["C_order_min"], row["occurred_min"], last[0])):
                raise ValueError("A stopping token lacks timely contiguous order evidence")
    old = pq.read_table(PARENT / "supplement.parquet")
    merged = pq.read_table(root / "supplement.parquet")
    if not old.equals(merged.slice(0, old.num_rows)):
        raise ValueError("The earlier airway and measured I&O supplement was changed")
    return boundaries, {"verified_orders": len(orders), "verified_intervals": len(courses),
                        "verified_boundary_proofs": len(boundaries), "original_events_retained": old.num_rows,
                        "with_positive_rate_corroboration": sum(r["positive_rate_points_for_review"] > 0 for r in courses)}


def check_real_clock(data, model, boundaries):
    lookup = {name: i for i, name in enumerate(data.vocabulary)}
    schedule = np.array(data.base["landmarks"], dtype=np.int64) * 60
    location = {int(row.stay): (part, i, min(row.unit_end, row.hospital_end))
                for (split, part), frame in data.parts.items() if split == "train"
                for i, row in enumerate(frame.itertuples(index=False))}
    first_record = {}
    starts = [row for row in boundaries if row["action"] == "start" and row["model_concept"] is not None
              and row["split"] == "train"]
    for row in starts:
        key = (row["stay"], row["model_concept"], row["occurred_min"])
        first_record[key] = min(first_record.get(key, row["available_min"]), row["available_min"])
    results, verified_families = [], set()
    for row in starts:
        if row["family"] in verified_families:
            continue
        occurred, ready = row["occurred_min"], row["C_order_min"]
        if ready != first_record[(row["stay"], row["model_concept"], occurred)]:
            continue
        part, i, end = location[row["stay"]]
        candidates = schedule[(schedule >= occurred) & (schedule < end)
                              & (schedule - occurred <= data.original.LOOKBACK_H * 60)]
        earlier = candidates[candidates < ready]
        later = candidates[candidates >= ready]
        if not len(earlier) or not len(later):
            continue
        b, a = int(earlier[-1] // 60), int(later[0] // 60)
        shard = data.shard("train", part)
        start = shard.window_offsets[i]
        before, after = (data.sample(shard, i, start + data.base["landmarks"].index(hour)) for hour in (b, a))
        code = lookup[row["model_concept"]] + 2
        for hour, sample, expected in ((b, before, False), (a, after, True)):
            offset = (hour * 60 - occurred) / (data.original.LOOKBACK_H * 60)
            found = ((sample[0] == code) & np.isclose(sample[1][:, 0], offset, rtol=0.0, atol=1e-7)).any()
            if found != expected:
                raise ValueError("An order event violated a real GNN landmark's availability cutoff")
            if any(data.dropped[idx] for idx in np.unique(sample[0] - 2)
                   if data.vocabulary[idx] in data.manifest["drop_from_base"]
                   and not data.vocabulary[idx].endswith((":start", ":stop"))):
                raise ValueError("An auxiliary-only infusion point reached model input")
        metrics = check_batch(data, model, [before, after])
        results.append({"concept": row["model_concept"], "before_h": b, "after_h": a,
                        "minutes_from_start_to_C_order": ready - occurred, "embedding_shape": metrics["embedding_shape"]})
        verified_families.add(row["family"])
    if not any(item["concept"] == "therapy:vasopressor_any:start" for item in results):
        raise ValueError("No real vasopressor confirmation crossing was verified")
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepared", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(2)
    data = OrderProxyEicuData(args.prepared)
    model = read_model(data)
    boundaries, proof = verify_proofs(data.path)
    eval_batch = next(data.iter_batches("validation", 0, data.manifest["fixed_validation_seed"]))
    result = {"status": "passed", "manifest_sha256": data.manifest_digest, "proof_checks": proof,
              "actual_landmark_crossings": check_real_clock(data, model, boundaries),
              "fixed_validation_batch": check_batch(data, model, eval_batch),
              "last_landmark": check_batch(data, model, [latest_landmark(data)])}
    if args.output:
        save_json(args.output, result)
    print(json.dumps(result, ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    main()
