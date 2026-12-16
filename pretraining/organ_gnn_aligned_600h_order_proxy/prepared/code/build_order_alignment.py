"""Build the ordered medication reference, then validate a separate GNN data view."""
import argparse
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from aligned_data import BASE, BASE_SHA, load_base, load_original_data, load_supplements
from build_alignment import audit, read_checkpoint_contract, save_json
from extract_supplement import SCHEMA as EVENT_SCHEMA
from order_aligned_data import ORDER_FORMAT, PARENT, PARENT_SHA, dropped_from_base
from order_proxy import FAMILIES, Order, asof_boundaries, classify_agent, final_courses
from probe_sources import SOURCE, digest, frozen_roster


COURSE_FILE = "medication_order_intervals.parquet"
BOUNDARY_FILE = "medication_order_boundaries.parquet"
BASIC = [("stay", pa.int32()), ("split", pa.string()), ("family", pa.string()), ("agent", pa.string())]
CONFIRM = [("first_60_min", pa.int32()), ("last_required_order_min", pa.int32()),
           ("C_order_min", pa.int32()), ("proof_order_ids", pa.list_(pa.int32()))]
COURSE_SCHEMA = pa.schema(BASIC + CONFIRM + [
    ("start_min", pa.int32()), ("stop_min", pa.int32()), ("effective_end_min", pa.int32()),
    ("order_ids", pa.list_(pa.int32())), ("stop_observed_in_scope", pa.bool_()),
    ("positive_rate_points_for_review", pa.int32()), ("rate_points_at_or_before_C_for_review", pa.int32()),
])
BOUNDARY_SCHEMA = pa.schema(BASIC + CONFIRM + [
    ("action", pa.string()), ("occurred_min", pa.int32()), ("available_min", pa.int32()),
    ("closure_latest_order_min", pa.int32()), ("closure_order_ids", pa.list_(pa.int32())),
    ("model_concept", pa.string()),
])


def positive_rate_points(by_stay):
    """Read the prior infusion charts for corroboration. This cannot alter GNN events."""
    eicu = BASE.parent.parent
    references = [SOURCE.parent / "raw78/infusion"]
    references.extend(folder / tail for folder in (eicu, BASE.parent)
                      for tail in ("source_delta/data/raw78/infusion", "source_osmotherapy/data/raw78/infusion"))
    points = defaultdict(set)
    names, manifests = {}, {}
    for path in references:
        index = path / "manifest.json"
        manifests[str(index)] = digest(index)
        receipt = json.loads(index.read_bytes())
        for relative, info in receipt["files"].items():
            part = int(relative.split("/")[0].split("=")[-1])
            if part not in by_stay:
                continue
            src = path / relative
            if digest(src) != info["sha256"]:
                raise ValueError("A reviewed infusion chart file changed")
            matches = pq.read_table(src, columns=["stay", "obs", "name", "drug_rate", "volume_rate"],
                                    filters=[("stay", "in", list(by_stay[part]))]).to_pylist()
            for row in matches:
                raw = row["name"]
                if raw not in names:
                    names[raw] = classify_agent(raw)
                found = names[raw]
                if found is None or found[1] not in by_stay[part][row["stay"]]:
                    continue
                positive = False
                for value in (row["drug_rate"], row["volume_rate"]):
                    try:
                        number = float(str(value).replace(",", "").strip())
                    except ValueError:
                        continue
                    positive |= 0 < number < float("inf")
                if positive:
                    points[(row["stay"], found[1])].add(int(row["obs"]))
    return points, manifests


def build_courses(path, roster, vocabulary):
    receipt = json.loads((path / "order_extraction.json").read_bytes())
    source = path / "eligible_medication_orders.parquet"
    if (digest(source) != receipt["orders_sha256"] or receipt["eicu_base_manifest_sha256"] != BASE_SHA
            or receipt["rules_code_sha256"] != digest(Path(__file__).with_name("order_proxy.py"))):
        raise ValueError("The accepted order extraction does not match the reviewed rules")
    columns = ["stay", "order_id", "family", "agent", "start_min", "stop_min", "available_min"]
    rows = pq.read_table(source, columns=columns).to_pandas()
    if rows.order_id.duplicated().any() or len(rows) != receipt["eligible_orders"] or rows.empty:
        raise ValueError("The accepted orders are incomplete or duplicate")
    selected = roster.set_index("stay")
    wanted = set(vocabulary)
    courses, edges, tokens = [], [], set()
    stay_agents = defaultdict(lambda: defaultdict(set))
    groups = rows.groupby(["stay", "family", "agent"], sort=True)
    for (stay, family, agent), group in groups:
        if stay not in selected.index or agent not in FAMILIES[family]:
            raise ValueError("Unexpected cohort or drug in accepted orders")
        person = selected.loc[stay]
        end = int(person.through)
        split = {"pretrain_train": "train", "pretrain_validation": "validation"}[person.split]
        orders = [Order(int(start), int(stop), int(known), int(order_id)) for start, stop, known, order_id in
                  group[["start_min", "stop_min", "available_min", "order_id"]].itertuples(index=False, name=None)]
        origin = {"stay": int(stay), "split": split, "family": family, "agent": agent}
        resolved = list(final_courses(orders, end))
        if resolved:
            courses.extend({**origin, **course} for course in resolved)
            stay_agents[int(person.shard)][int(stay)].add(agent)
        for edge in asof_boundaries(orders, end):
            concept = f"therapy:{family}:{edge['action']}"
            meaningful = concept in wanted
            edges.append({**origin, **edge, "model_concept": concept if meaningful else None})
            if meaningful:
                tokens.add((int(stay), concept, edge["occurred_min"] * 60, edge["available_min"] * 60, None))
    if not courses or not edges or not tokens:
        raise ValueError("Qualified orders yielded no usable course evidence")
    print(f"Reconstructed {len(courses)} courses and {len(tokens)} unique GNN boundaries.", flush=True)
    # Resolve the model event set before examining any single-point rates.
    points, inputs = positive_rate_points(stay_agents)
    for course in courses:
        hits = [minute for minute in points.get((course["stay"], course["agent"]), ())
                if course["start_min"] <= minute < course["effective_end_min"]]
        course["positive_rate_points_for_review"] = len(hits)
        course["rate_points_at_or_before_C_for_review"] = sum(t <= course["C_order_min"] for t in hits)
    return courses, edges, tokens, inputs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepared", type=Path, required=True)
    args = parser.parse_args()
    root = args.prepared.resolve(strict=True)
    if (root == PARENT.resolve() or root == BASE.resolve() or (root / "manifest.json").exists()):
        raise ValueError("Build into a new independent eICU order directory")
    source_manifest = PARENT / "manifest.json"
    if digest(source_manifest) != PARENT_SHA:
        raise ValueError("The previously delivered eICU data changed")
    previous = json.loads(source_manifest.read_bytes())
    prior_table = PARENT / "supplement.parquet"
    if digest(prior_table) != previous["supplement_sha256"]:
        raise ValueError("The previous supplemental events changed")
    original = load_original_data()
    base = load_base(original)
    contract, _ = read_checkpoint_contract()
    vocabulary = contract["vocabulary"]
    if vocabulary != base["vocabulary"] or vocabulary != previous["vocabulary"]:
        raise ValueError("The prior GNN and eICU vocabularies differ")
    roster = frozen_roster()
    courses, edges, tokens, infusion_manifests = build_courses(root, roster, vocabulary)
    pq.write_table(pa.Table.from_pylist(courses, schema=COURSE_SCHEMA), root / COURSE_FILE, compression="zstd")
    pq.write_table(pa.Table.from_pylist(edges, schema=BOUNDARY_SCHEMA), root / BOUNDARY_FILE, compression="zstd")
    trace = [dict(zip(EVENT_SCHEMA.names, item, strict=True))
             for item in sorted(tokens, key=lambda x: (x[0], x[2], x[3], x[1]))]
    original_events = pq.read_table(prior_table, schema=EVENT_SCHEMA)
    table = pa.concat_tables([original_events, pa.Table.from_pylist(trace, schema=EVENT_SCHEMA)])
    supplementary = root / "supplement.parquet"
    pq.write_table(table, supplementary, compression="zstd")
    metadata = {"prior_supplement_sha256": digest(prior_table), "prior_supplement_rows": original_events.num_rows,
                "unique_order_events": len(tokens), "review_reference_rows": len(courses),
                "boundary_detail_rows": len(edges), "infusion_raw_manifests_for_review": infusion_manifests,
                "infusion_rate_used_for_order_confirmation": False,
                "C_order_rule": "max(first_60_min, last_required_order_min)", "sha256": digest(supplementary)}
    save_json(root / "supplement_manifest.json", metadata)
    _, dataframe = load_supplements(supplementary, roster, vocabulary)
    exclusions = dropped_from_base(vocabulary)
    summary, support, counts = audit(base, roster, original, vocabulary, dataframe, np.isin(vocabulary, exclusions))
    if summary != previous["cohort"]:
        raise ValueError("The frozen cohort, outcome counts or landmarks changed")
    report = Counter((row["split"], row["family"]) for row in courses)
    review = Counter((row["split"], row["family"]) for row in courses if row["positive_rate_points_for_review"] > 0)
    with (root / "order_coverage.csv").open("x", newline="", encoding="utf-8-sig") as out:
        writer = csv.writer(out)
        writer.writerow(["split", "family", "confirmed_intervals", "with_positive_rate_points_for_review"])
        writer.writerows((*key, count, review[key]) for key, count in sorted(report.items()))
    with (root / "concept_coverage.csv").open("x", newline="", encoding="utf-8-sig") as out:
        writer = csv.DictWriter(out, fieldnames=list(counts[0]))
        writer.writeheader()
        writer.writerows(counts)
    files = ("eligible_medication_orders.parquet", "order_extraction.json", COURSE_FILE, BOUNDARY_FILE,
             "supplement.parquet", "supplement_manifest.json", "order_coverage.csv", "concept_coverage.csv")
    save_json(root / "manifest.json", {
        **previous, "format": ORDER_FORMAT, "parent_alignment_sha256": PARENT_SHA,
        "supplement_sha256": digest(supplementary), "supplement_metadata_sha256": digest(root / "supplement_manifest.json"),
        "concept_coverage_sha256": digest(root / "concept_coverage.csv"),
        "data_loader_sha256": digest(Path(__file__).with_name("order_aligned_data.py")),
        "drop_from_base": exclusions, "order_artifact_sha256": {name: digest(root / name) for name in files},
        "train_recorded_concepts_by_hospital": support,
    })
    print(json.dumps({"cohort_verified": True, "order_events": len(tokens), "intervals": len(courses),
                      "with_positive_rate_point": sum(review.values()), "manifest_sha256": digest(root / "manifest.json")},
                     ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
