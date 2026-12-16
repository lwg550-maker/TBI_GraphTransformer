"""Targeted pre-fit regression checks. All clinical examples are synthetic."""
import sys
from copy import deepcopy
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).absolute().parent))
from common import local, read_json, require, setup
setup()

import prepared
from conditional_inputs import make_12h_sequences


def rejects(call, label):
    try:
        call()
    except ValueError:
        return
    raise AssertionError("Expected rejection: " + label)


def check_index():
    # Exercise the same comparison used by the live reader, without fitting
    # or loading real outcome or feature arrays.
    expected = {
        "missing_indicator_names": ["missing"],
        "clinical_baseline": ["age", "sex"],
        "events_by_landmark": {"eicu": {"24": {"formal": {
            "shared": "shared.jsonl", "expanded_candidate": "expanded.jsonl"}}}},
        "source_linked_sha256": {"shared.jsonl": "a", "expanded.jsonl": "b"},
        "frozen": {"M1": "A.zip", "M2": "B.zip"},
        "sha256": {"index.npz": "c"},
    }
    return check_mutations(expected, lambda data: prepared.compare_index(data, expected))


def check_mutations(expected, validate):
    validate(deepcopy(expected))
    tests = []
    for field, value in [
        ("missing_indicator_names", []), ("clinical_baseline", []),
        ("source_linked_sha256", {}), ("sha256", {}), ("frozen", {})]:
        altered = deepcopy(expected)
        altered[field] = value
        rejects(lambda: validate(altered), field)
        tests.append("reject_changed_" + field)
    altered = deepcopy(expected)
    view = altered["events_by_landmark"]["eicu"]["24"]["formal"]
    view["expanded_candidate"] = view["shared"]
    rejects(lambda: validate(altered), "shared input reused as expanded")
    tests.append("reject_shared_as_expanded")
    return tests


def check_published():
    # Post-publication only. Inject changes in memory while retaining the true
    # disk digest, so the independent content comparison must catch them.
    entry = local(prepared.ENTRY)
    original = prepared.verify_index()

    def validate(candidate):
        with patch("prepared.read_json", side_effect=lambda path: candidate if path == entry else read_json(path)):
            prepared.verify_index()

    tests = check_mutations(original, validate)
    with patch("prepared.digest", side_effect=lambda path: "0"*64 if path == entry else original_digest(path)):
        rejects(prepared.verify_index, "published SHA-256")
    return tests + ["reject_changed_manifest_digest"]


original_digest = prepared.digest


def check_events():
    tests = []
    token = "therapy:transfusion_any:dose:mL"
    mapping = read_json(local("gcs_1213/expanded_mapping.json"))
    for db in ("eicu", "mimic"):
        cohort = {"s": dict(landmark_h="12", admission_key="a", hospital_id="h")}
        shared = {"formal": {"s": dict(landmark_h=12, window_id="s", events=[])}}
        if db == "eicu":
            shared["nursing_only"] = deepcopy(shared["formal"])

        def row(key, t=300, value=80, product="pRBCs", recorded=None):
            return dict(concept=token, source=mapping[token][db+"_source"], record_id=key,
                        product=product, execution_supported=True, value=value, unit="mL",
                        occurred_s=t, recorded_s=t if recorded is None else recorded)

        def assemble(rows, intervals=None):
            inputs = {"s": dict(landmark_h=12, window_id="s", admission_key="a",
                                eligible_intervals_s=intervals if intervals is not None else [[0, 50000]],
                                candidates=rows)}
            seq, stats, trace = make_12h_sequences(db, shared, inputs, cohort, mapping)
            events = seq["formal"][0]["events"]
            require(len(events) == len(trace) == stats["marks"][token]["records"], "Counts disagree")
            require(all(view[0]["events"] == events for view in seq.values()), "GCS variants differ")
            require(all(set(e) == {"concept","source","occurred_s","recorded_s","value"} for e in events),
                    "Trace fields leaked into the encoder")
            return events, stats["rules"], trace

        times = [0, 9999, 10000, 10001, 20000, 43200, 43201]
        events, rules, _ = assemble([row(str(t), t) for t in times], [[0,10000],[20000,50000]])
        require([e["occurred_s"] for e in events] == [0,9999,20000,43200] and
                rules["excluded_clock_or_interval"] == 3, "Interval endpoint or gap retained")
        tests.append(db+"_half_open_gap_and_inclusive_landmark")
        for name, intervals in [
            ("end_at_landmark", [[0,43200]]), ("zero_length", [[0,50000],[10,10]]),
            ("reversed", [[0,50000],[10,9]]), ("uncovered_landmark", [[0,43199],[43201,50000]])]:
            rejects(lambda: assemble([], intervals), name)
            tests.append(db+"_reject_"+name)
        events, _, _ = assemble([row("a",43200)], [[0,43200],[43200,50000]])
        require(len(events) == 1, "Adjacent unit did not cover landmark")
        tests.append(db+"_adjacent_unit_at_landmark")
        events, _, _ = assemble([row("a",9999, recorded=43200), row("b",9998, recorded=43201)],
                                [[0,10000],[20000,50000]])
        require(len(events) == 1 and events[0]["occurred_s"] == 9999, "Wrong recording cutoff")
        tests.append(db+"_recorded_at_landmark")

        cells = [row("a"), row("b",product="FFP",value=110), row("c",product="Platelets",value=90)]
        events, _, trace = assemble(cells)
        require(sorted(e["value"] for e in events) == [80,90,110] and
                {k for t in trace for k in t["component_records"]} == {"packed_red_blood_cells","fresh_frozen_plasma","platelets"}
                and sorted(t["raw_record_ids"] for t in trace) == [["a"],["b"],["c"]], "Component lost")
        require(assemble(cells[::-1]) == assemble(cells), "Input order changed output")
        tests.append(db+"_three_concurrent_blood_components")
        events, rules, trace = assemble([row("a"), row("b",product="FFP")])
        require(len(events) == 1 and events[0]["value"] == 80 and
                rules["coincident_components_one_frozen_tuple"] == 1 and
                trace[0]["component_records"] == {"packed_red_blood_cells":["a"],"fresh_frozen_plasma":["b"]},
                "Equal independent volumes must share one frozen tuple and retain both source records")
        tests.append(db+"_equal_volumes_different_components")
        events, rules, trace = assemble([row("b"),row("a",product="packed_red_blood_cells")])
        require(len(events) == 1 and rules["deduplicated"] == 1 and trace[0]["raw_record_ids"] == ["a","b"],
                "Exact repeat or alias")
        tests.append(db+"_same_product_duplicate_and_trace")
        events, rules, trace = assemble([*cells[:2], row("d",value=130)])
        require([x["value"] for x in events] == [110] and trace[0]["raw_record_ids"] == ["b"]
                and rules["excluded_conflicting_values"] > 0, "Wrong conflict scope")
        tests.append(db+"_conflict_limited_to_one_component")
        for name, candidate in [("absent",row("a")), ("unknown",row("b",product="unknown"))]:
            if name == "absent":
                candidate.pop("product")
            rejects(lambda: assemble([candidate]), name)
            tests.append(db+"_reject_"+name+"_product")
        rejects(lambda: assemble([row("a"),row("a",product="FFP")]), "one source row reclassified")
        tests.append(db+"_reject_contradictory_product_for_one_id")
    return tests


if __name__ == "__main__":
    tests = check_events() + check_index()
    print("PASS", len(tests), "synthetic regression tests", flush=True)
    if sys.argv[1:] == ["--published"]:
        print("PASS", len(check_published()), "published reader negative tests")

