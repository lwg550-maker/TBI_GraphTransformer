"""Build and verify independently extracted 12h extension inputs after selection."""
from collections import Counter, defaultdict
from math import isfinite
import json

from check_events import check_clock, item
from common import digest, json_bytes, json_lines, local, output, publish_bytes, read_json, require, table
from model_input import model_parts


def requires_12h_expansion(primary):
    return model_parts(primary)[1] == "expanded"


TRANSFUSION = "therapy:transfusion_any:dose:mL"
PRODUCTS = {
    "prbcs": "packed_red_blood_cells",
    "packed_red_blood_cells": "packed_red_blood_cells",
    "ffp": "fresh_frozen_plasma",
    "fresh_frozen_plasma": "fresh_frozen_plasma",
    "platelets": "platelets",
}


def covered(t, intervals):
    return any(start <= t < end for start, end in intervals)


def validate_intervals(raw):
    """Require actual ward end times, never ends clipped to the landmark."""
    require(isinstance(raw, list) and raw and all(isinstance(pair, list) and len(pair) == 2 and
            all(type(v) in (int, float) and isfinite(v) for v in pair) and pair[0] < pair[1]
            for pair in raw), "Invalid eligible ICU intervals")
    require(covered(12*3600, raw), "No eligible ICU care at 12h")
    return raw


def make_12h_sequences(database, shared_by_variant, candidates, cohort, mapping):
    """Assemble from 12h normalized source extraction and ICU interval evidence."""
    variants = ("formal", "nursing_only") if database == "eicu" else ("formal",)
    require(database in {"eicu", "mimic"} and set(shared_by_variant) == set(variants), "Invalid sequence variants")
    require(cohort and set(candidates) == set(cohort), "Independent 12h candidate population differs")
    periods, extras, stats, tracking = {}, {}, Counter(), []
    present, sites = defaultdict(set), defaultdict(set)
    has_record = set()
    site_key = "hospital_id"
    for w, original in candidates.items():
        index = cohort[w]
        require(index["landmark_h"] == "12" and original["landmark_h"] == 12
                and original["admission_key"] == index["admission_key"]
                and original["window_id"] == w, "Candidate source is from a different landmark or stay")
        periods[w] = validate_intervals(original["eligible_intervals_s"])
        selected, conflicts = {}, set()
        product_by_id = {}
        for row in original["candidates"]:
            token = row["concept"]
            if token not in mapping:
                stats["excluded_not_in_frozen_mapping"] += 1
                continue
            expected_source = mapping[token][database+"_source"]
            if (row["source"] != expected_source or not isinstance(row["record_id"], str)
                    or not row["record_id"] or row["execution_supported"] is not True):
                stats["excluded_source_or_execution"] += 1
                continue
            occurred, recorded = row["occurred_s"], row["recorded_s"]
            if not all(type(v) in (int, float) and isfinite(v) for v in (occurred, recorded)) or not (
                    0 <= occurred <= recorded <= 12*3600 and covered(occurred, periods[w])):
                stats["excluded_clock_or_interval"] += 1
                continue
            quantitative = token.endswith(":mL")
            value = row["value"]
            valid = (row["unit"] == "mL" and type(value) in (int, float) and isfinite(value) and value > 0
                     if quantitative else row["unit"] is None and value is None)
            if not valid:
                stats["excluded_unit_or_value"] += 1
                continue
            cleaned = {k: row[k] for k in ("concept", "occurred_s", "recorded_s", "value", "source")}
            # Normalize product before merging records. Product is trace metadata,
            # never a new feature or an extra field in the frozen event.
            product = ""
            if token == TRANSFUSION:
                label = row.get("product")
                require(isinstance(label, str) and label.strip().casefold() in PRODUCTS,
                        "Missing or unsupported blood product in transfusion candidate")
                product = PRODUCTS[label.strip().casefold()]
                require(product_by_id.setdefault(row["record_id"], product) == product,
                        "Conflicting blood products for one source record")
            key = (token, occurred, recorded, product)
            if key not in selected:
                selected[key] = cleaned, [row["record_id"]]
            elif selected[key][0] == cleaned:
                selected[key][1].append(row["record_id"])
                stats["deduplicated"] += 1
            else:
                conflicts.add(key)
                stats["excluded_conflicting_values"] += 1
        # Each frozen make_window uses set((t, rec, token, value)). Keep all
        # distinct source components in the trace even for identical tuples.
        visible = {}
        for key, (event, records) in sorted(selected.items()):
            if key in conflicts:
                continue
            identity = item(event)
            if identity in visible:
                stats["coincident_components_one_frozen_tuple"] += 1
            trace = visible.setdefault(identity, {"window_id": w, **event, "raw_record_ids": []})
            trace["raw_record_ids"] = sorted(set(trace["raw_record_ids"]).union(records))
            if event["concept"] == TRANSFUSION:
                trace.setdefault("component_records", {})[key[3]] = sorted(set(records))
        extras[w] = []
        for trace in visible.values():
            token = trace["concept"]
            present[token].add(w)
            sites[token].add(index[site_key])
            has_record.add(w)
            stats["eligible_events"] += 1
            tracking.append(trace)
            extras[w].append({k: trace[k] for k in ("concept","occurred_s","recorded_s","value","source")})
    sequences = {}
    for variant in variants:
        packets = shared_by_variant[variant]
        require(packets.keys() == cohort.keys(), "Shared input is from a different 12h risk set")
        out = []
        for w, packet in packets.items():
            require(packet["landmark_h"] == 12 and packet["window_id"] == w, "Wrong shared landmark")
            require(all(e["concept"] not in mapping for e in packet["events"]), "Extension leaked into shared events")
            for e in packet["events"]:
                check_clock(e, 12)
            out.append({**packet, "events": packet["events"]+extras[w]})
        sequences[variant] = out
    by_mark = Counter(e["concept"] for values in extras.values() for e in values)
    stats = {"n_windows": len(cohort), "n_with_record": len(has_record),
             "hospitals_with_record": len({cohort[w][site_key] for w in has_record}), "rules": dict(sorted(stats.items())),
             "marks": {name: {"records": by_mark[name], "patients": len(present[name]), "hospitals": len(sites[name])}
                       for name in sorted(mapping)}}
    return sequences, stats, tracking


def packet_map(path):
    result = {}
    for p in json_lines(path):
        w = p["window_id"]
        require(w not in result, "Duplicate candidate or event window")
        result[w] = p
    return result


def file_stamp(path):
    return {"path": path, "sha256": digest(local(path))}


def checked_file(stamp):
    path = local(stamp["path"])
    require(digest(path) == stamp["sha256"], f"Wrong file version: {stamp['path']}")
    return path


def write_packets(relative_path, rows):
    payload = "".join(json.dumps(row, ensure_ascii=False, allow_nan=False, separators=(",", ":"))+"\n"
                      for row in rows).encode("utf-8")
    publish_bytes(output(relative_path), payload)


def materialize_12h(primary, manifest, candidate_receipts, run_id):
    """Accept chart-source extracts for each 12h risk set and publish qualified sequences."""
    require(requires_12h_expansion(primary) and set(candidate_receipts) == {"eicu", "mimic"},
            "12h extension needs the selected expanded model and two independent source receipts")
    release = read_json(local(manifest["source"]["path"]))
    mapping_file = "gcs_1213/expanded_mapping.json"
    mapping_sha = manifest["source_linked_sha256"][mapping_file]
    mapping = read_json(local(mapping_file))
    result = {"schema": 1, "primary": primary, "source": manifest["source"],
              "mapping_sha256": mapping_sha, "hour": 12, "databases": {}}
    for database in ("eicu", "mimic"):
        receipt_path = candidate_receipts[database]
        evidence = file_stamp(receipt_path)
        receipt = read_json(checked_file(evidence))
        cohort_path = release["dataset"][database]["cohort"]
        require(receipt["schema"] == 1 and receipt["database"] == database and receipt["hour"] == 12
                and receipt["construction"] == "independent_raw_candidates_on_12h_risk_set"
                and receipt["cohort_sha256"] == manifest["source_linked_sha256"][cohort_path]
                and receipt["mapping_sha256"] == mapping_sha and receipt["raw_source_files"],
                "Wrong independent 12h candidate receipt")
        for stamp in receipt["raw_source_files"]:
            checked_file(stamp)
        _, all_rows = table(local(cohort_path))
        cohort = {w: row for w, row in all_rows.items() if row["landmark_h"] == "12"}
        raw = packet_map(checked_file(receipt["candidate_windows"]))
        specs = manifest["events_by_landmark"][database]["12"]
        shared = {v: packet_map(local(spec["shared"])) for v, spec in specs.items()}
        sequences, stats, trace = make_12h_sequences(database, shared, raw, cohort, mapping)
        paths = {}
        for variant, packets in sequences.items():
            rel = f"runs/{run_id}/extension12/{database}_{variant}.jsonl"
            write_packets(rel, packets)
            paths[variant] = file_stamp("prefit_1213_v4/"+rel)
        trace_rel = f"runs/{run_id}/extension12/{database}_trace.jsonl"
        write_packets(trace_rel, trace)
        result["databases"][database] = {"candidate_receipt": evidence, "expanded": paths, "coverage": stats,
                                        "trace": file_stamp("prefit_1213_v4/"+trace_rel)}
    path = f"runs/{run_id}/extension12/receipt.json"
    publish_bytes(output(path), json_bytes(result))
    return result


def event_for(manifest, hour, database, model, variant, extension=None, primary=None):
    kind, version = model_parts(model)
    spec = manifest["events_by_landmark"][database][str(hour)][variant]
    if version == "expanded" and hour == 12:
        mapping = manifest["source_linked_sha256"]["gcs_1213/expanded_mapping.json"]
        require(extension is not None and extension["hour"] == 12 and extension["source"] == manifest["source"]
                and primary == model == extension["primary"] and extension["mapping_sha256"] == mapping
                and set(extension["databases"]) == {"eicu", "mimic"},
                "12h extension is not bound to the inherited primary and both risk sets")
        stamp = extension["databases"][database]["expanded"][variant]
    else:
        path = spec["shared" if version == "shared" else "expanded_candidate"]
        stamp = {"path": path, "sha256": manifest["source_linked_sha256"][path]}
    checked_file(stamp)
    return stamp


def external_contract(manifest, hour, model, extension=None, primary=None):
    kind, _ = model_parts(model)
    stamp = event_for(manifest, hour, "mimic", model, "formal", extension, primary)
    return {"hour": hour, "model": model, "source_sha256": manifest["source"]["sha256"],
            "events_sha256": stamp["sha256"],
            "encoder_sha256": None if kind == "M0" else manifest["source_linked_sha256"][manifest["frozen"][kind]]}
