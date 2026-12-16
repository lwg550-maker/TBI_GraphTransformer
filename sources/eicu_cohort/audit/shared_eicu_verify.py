"""Recheck the two eICU landmark windows with shared source restrictions; only aggregates leave memory."""
import argparse
import csv
import hashlib
import math
from collections import Counter, defaultdict
from dataclasses import replace
from decimal import Decimal, InvalidOperation
from itertools import groupby

from psycopg.rows import dict_row

from eicu_events import (AIRWAY, EXTRA_NURSE_CATEGORY, EXTRA_NURSE_FIELD, EXTRA_NURSE_GCS,
                         EXTRA_NURSE_LABELS, GCS_UNASSESSABLE, OLD_MAPPING, QUERIES,
                         Event, Mapping, _deduplicate, extended_nurse_query, is_extra_nurse_row)
from run_audit import DB_HELPER, HERE, SOURCE_ROOT, make_connector, read_cohort, read_frozen_config, write_csv


HOURS = (12, 24)
RESULTS = HERE / "results"
FROZEN_CATALOG = "175e1ee29365b7a2d9bdeb32d1dbd85983c77cdaf381f9c69a6c7ca5ea728580"
MODE_LABELS = {"mechanical ventilator mode", "ventilator support mode", "ventilator mode",
               "ventilation mode", "mode of ventilation", "mode"}
ASSIST_MODES = {"ac/cmv", "a/c", "assist control", "assist/control", "assist-control", "ac/vc",
                "vc/ac", "vc-ac", "ac/pc", "pc/ac", "a/c volume", "a/c pressure"}
SCOPE = """WITH scope AS (
  SELECT * FROM unnest(%(stays)s::int[], %(through)s::int[], %(people)s::int[]) AS p(stay,through,person)
) """


def source_queries(nurse_extended=False):
    queries = {k: QUERIES[k].replace("SELECT p.stay,", "SELECT p.person, p.stay,")
               for k in ("ventilation", "nurse", "lab", "respiratory", "io")}
    if nurse_extended:
        queries["nurse"] = extended_nurse_query().replace("SELECT p.stay,", "SELECT p.person, p.stay,")
    expr = "(x.respcharttypecat || '|' || x.respchartvaluelabel)=ANY(%(respiratory)s::text[])"
    queries["respiratory"] = queries["respiratory"].replace(expr, "(" + expr + """
        OR x.respchartvaluelabel ILIKE '%%mode%%'
        OR lower(btrim(x.respchartvalue))=ANY(%(mode_values)s::text[]))""")
    return queries


def scope(patients):
    person, begin, through = {}, {}, {}
    for index, patient in enumerate(patients):
        horizon = max(patient["_eligible_hours"]) * 3600
        for sid, start, end in zip(patient["episode_stay_ids"], patient["episode_start_s"],
                                   patient["episode_end_s"], strict=True):
            if start > horizon:
                continue
            if sid in person or end < start:
                raise ValueError("Repeated or invalid episode segment")
            person[sid] = index
            begin[sid] = start
            through[sid] = (min(end, horizon) - start) // 60
    return begin, dict(stays=list(person), people=list(person.values()), through=list(through.values()))


def gcs_marks(rows, mapping, nurse_extended=False):
    marks = defaultdict(set)
    for r in rows:
        if nurse_extended and is_extra_nurse_row(r) and r["label"] in EXTRA_NURSE_GCS:
            if GCS_UNASSESSABLE.search(r["raw_value"] or ""):
                marks[r["stay"], r["obs"], r["available"]].add(EXTRA_NURSE_GCS[r["label"]][0])
            continue
        if r["label"] == "Glasgow coma score" and GCS_UNASSESSABLE.search(r["raw_value"] or ""):
            name = r["name"]
            if name in mapping.old["gcs"] or name in ("GCS Total", "Total", "Glasgow coma score"):
                key = (r["stay"], r["obs"], r["available"])
                marks[key].add(name if name in mapping.old["gcs"] else "total")
                if nurse_extended and name in mapping.old["gcs"]:
                    marks[key].add(mapping.old["gcs"][name][0])
    return marks


def source_key(src, r):
    if src == "lab":
        return (src, r["name"], str(r["lab_type"]), r["system_unit"] or "", r["interface_unit"] or "")
    if src == "nurse":
        return (src, "|".join(r[k] or "" for k in ("category", "label", "name")), "", "", "")
    return (src, r["name"], "", "", "")


def mapped(src, r, start, mapping, marks, airways):
    label = r["name"]
    if src == "io" and label.rsplit("|", 1)[-1].casefold() in {"unmeasured voids", "or urine"}:
        yield Event("output", mapping.token("urine_output"), start + r["obs"]*60,
                    None if r["available"] is None else start + r["available"]*60, rejection="unmeasured_or_operating_room")
        return
    if src == "respiratory":
        picklist = label.split("|")[-1].casefold()
        raw = (r["raw_value"] or "").strip().casefold()
        if picklist in MODE_LABELS or label not in mapping.old["respiratory"]:
            mode = mapping.normalize_ventilator_mode(raw)
            if raw in ASSIST_MODES:
                mode = "controlled_assist"
            accepted = picklist in MODE_LABELS and mode == "controlled_assist"
            yield Event("respiratory", "obs:ventilator_mode:controlled_assist", start+r["obs"]*60,
                        None if r["available"] is None else start+r["available"]*60,
                        rejection="" if accepted else "label_or_mode_not_controlled_assist")
            return
        if mapping.old["respiratory"][label] == "tidal_volume" and label != "respFlowSettings|Tidal Volume (set)":
            yield Event("respiratory", mapping.token("tidal_volume"), start+r["obs"]*60,
                        None if r["available"] is None else start+r["available"]*60, rejection="not_set_tidal_volume")
            return
    yield from mapping.from_row(src, r, start, marks, airways)


def precision_half(raw, fahrenheit):
    try:
        value = Decimal(str(raw).strip())
        if not value.is_finite():
            return None
        quantum = 10.0 ** value.as_tuple().exponent
    except (ValueError, OverflowError, InvalidOperation):
        return None
    return quantum / (3.6 if fahrenheit else 2)


def at_landmark(staged, stats, on_conflict=None):
    others, urine, temperatures = [], defaultdict(list), defaultdict(list)
    for event, detail in staged:
        if event.family == "output":
            urine[event.occurrence].append(event)
        elif event.concept.startswith("obs:temperature_"):
            temperatures[event.occurrence].append((event, detail))
        else:
            others.append(event)
    for group in urine.values():
        # Distinct volumes at a common minute can be a correction, overlapping
        # channels, or independent devices. Their additivity is unverified.
        if len({e.value for e in group}) != 1:
            stats["urine_conflict_minutes"] += 1
            continue
        others.append(min(group, key=lambda e: e.available))
        stats["urine_duplicate_rows_removed"] += len(group) - 1
    for group in temperatures.values():
        fahrenheit = [e.concept.startswith("obs:temperature_f:") for e, _ in group]
        if any(fahrenheit) and not all(fahrenheit):
            stats["temperature_paired_minutes"] += 1
        bounds = []
        for (e, raw), use_f in zip(group, fahrenheit, strict=True):
            half = precision_half(raw, use_f)
            if half is not None:
                bounds.append((e.value-half, e.value+half))
        if len(bounds) != len(group) or max(low for low, _ in bounds) > min(high for _, high in bounds) + 1e-8:
            stats["temperature_conflict_or_unknown_precision_minutes"] += 1
            continue
        chosen = min((e for e, _ in group), key=lambda e: (":temperature_f:" in e.concept, e.available, e.value))
        others.append(replace(chosen, concept=chosen.concept.replace(":temperature_f:", ":temperature_c:")))
        stats["temperature_duplicate_rows_removed"] += len(group) - 1
    return _deduplicate(others, on_conflict)[0]


def old_candidates():
    with (RESULTS / "eicu_event_coverage.csv").open(encoding="utf-8-sig", newline="") as handle:
        keys = {r["concept"] for r in csv.DictReader(handle) if r["level"] == "concept"
                and r["landmark_h"] == "24" and r["scope"] == "overall" and r["mapping_set"] == "strict"
                and r["event_family"] != "pupils" and int(r["retained_patients"]) > 0}
    if len(keys) != 43:
        raise ValueError("Expected 43 pre-review candidate concepts")
    return keys


def iter_events(patients, connection, mapping, candidates, source_counts, diagnostics, note=None,
                *, nurse_extended=False, selected_sources=None, on_nurse_row=None):
    """Yield each retained event for the audited patient and landmark."""
    start, params = scope(patients)
    for key in ("respiratory", "labs"):
        params[key] = list(mapping.old[key])
    params["io_paths"] = [k for k,v in mapping.old["io_paths"].items() if v == "urine_output"]
    from tbi_event_features.categorical import VENTILATOR_MODE_MAP
    params["mode_values"] = sorted(ASSIST_MODES | {k for k,v in VENTILATOR_MODE_MAP.items() if v == "controlled_assist"})
    airways = defaultdict(list)
    if nurse_extended:
        params.update(extra_nurse_category=EXTRA_NURSE_CATEGORY, extra_nurse_field=EXTRA_NURSE_FIELD,
                      extra_nurse_labels=EXTRA_NURSE_LABELS)
    for src, query in source_queries(nurse_extended).items():
        if selected_sources is not None and src not in selected_sources:
            continue
        print("read", src, flush=True)
        with connection.cursor(name="shared_" + src, row_factory=dict_row) as cursor:
            cursor.itersize = 12000
            cursor.execute(SCOPE + query + " ORDER BY p.person", params)
            for person, stream in groupby(cursor, key=lambda r: r["person"]):
                rows = list(stream)
                hours = patients[person]["_eligible_hours"]
                if src == "ventilation":
                    for r in rows:
                        end = r["stop"]
                        if (r["airway"] in AIRWAY and r["start"] is not None and r["available"] is not None
                                and 0 <= r["start"] <= r["available"]):
                            airways[r["stay"]].append((r["available"], r["start"],
                                                       end if end is not None and end > r["start"] else math.inf))
                    continue
                marks = gcs_marks(rows, mapping, nurse_extended) if src == "nurse" else {}
                if note is not None:
                    for (stay, obs, entry), entries in marks.items():
                        if entry is None:
                            continue
                        occurred, available = start[stay] + obs*60, start[stay] + entry*60
                        for h in hours:
                            if not 0 <= occurred <= available <= h*3600:
                                continue
                            for entry_name in entries:
                                component = mapping.old["gcs"].get(entry_name, (entry_name,))
                                token = "gcs_total" if entry_name == "total" else mapping.token(component[0])
                                note(patients[person]["patient_id"], h, token, occurred, available,
                                     "gcs_unassessable")
                staged = defaultdict(list)
                for r in rows:
                    if src == "nurse" and on_nurse_row is not None and is_extra_nurse_row(r):
                        on_nurse_row(person, start[r["stay"]], hours, r)
                    for e in mapped(src, r, start[r["stay"]], mapping, marks, airways):
                        if e.concept not in candidates:
                            continue
                        for h in hours:
                            limit = h * 3600
                            if e.occurrence > limit:
                                continue
                            reason = e.rejection
                            if e.available is None or not 0 <= e.occurrence <= e.available <= limit:
                                reason = "unavailable_by_landmark_or_invalid_clock"
                            elif e.proxy:
                                reason = "proxy_excluded"
                            sig = source_key(src, r)
                            source_counts[(h,e.concept,*sig,reason or "accepted_before_deduplication")] += 1
                            if not reason:
                                staged[h].append((e, r.get("raw_value")))
                for h, events in staged.items():
                    def conflict(event):
                        note(patients[person]["patient_id"], h, event.concept,
                             event.occurrence, event.available, "time_matched_conflict")

                    for event in at_landmark(events, diagnostics[h], conflict if note else None):
                        yield person, h, event


def audit(patients, connection, mapping, candidates):
    patient_counts = defaultdict(Counter)
    source_counts, diagnostics = Counter(), defaultdict(Counter)
    for person, hour, event in iter_events(patients, connection, mapping, candidates, source_counts, diagnostics):
        patient_counts[(person, hour)][event.concept] += 1
    return patient_counts, source_counts, diagnostics


def coverage(patients, counts, candidates, included):
    for h in HOURS:
        people = [i for i,p in enumerate(patients) if h in p["_eligible_hours"]]
        for token in [*sorted(candidates), ""]:
            n_events = {}
            for i in people:
                n = counts[(i,h)][token] if token else sum(v for k,v in counts[(i,h)].items() if k in included)
                if n:
                    n_events[i] = n
            yield dict(landmark_h=h, level="concept" if token else "all_shared", concept=token,
                       in_shared_set=int(token in included) if token else "",
                       eligible_patients=len(people), patients_with_event=len(n_events), retained_events=sum(n_events.values()),
                       known_outcome_eligible=sum(patients[i]["outcome"] is not None for i in people),
                       known_outcome_with_event=sum(patients[i]["outcome"] is not None for i in n_events),
                       deaths_with_event=sum(patients[i]["outcome"] == 1 for i in n_events),
                       hospitals_with_event=len({patients[i]["hospital_id"] for i in n_events}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exclude-token", action="append", default=[], help="Exclude a candidate from all_shared only.")
    args = parser.parse_args()
    candidates = old_candidates()
    if set(args.exclude_token) - candidates:
        raise ValueError("Unknown exclusions")
    if hashlib.sha256(OLD_MAPPING.read_bytes()).hexdigest() != FROZEN_CATALOG:
        raise ValueError("Source mapping changed")
    config = read_frozen_config(HERE.parent / "MIMIC_NTBI_Transformer.zip")
    mapping = Mapping(config, SOURCE_ROOT)
    connect = make_connector(DB_HELPER)
    patients = []
    for p in read_cohort(connect, "eicu"):
        p["_eligible_hours"] = [h for h in p["_eligible_hours"] if h in HOURS]
        if p["_eligible_hours"]:
            patients.append(p)
    with connect("eicu") as con:
        counts, sources, diagnostics = audit(patients, con, mapping, candidates)
    from shared_semantics import semantic_rows
    decisions = semantic_rows()
    if {row["concept"] for row in decisions} != candidates:
        raise ValueError("Semantic crosswalk differs from original candidate set")
    included = {row["concept"] for row in decisions if row["use_in_shared"]} - set(args.exclude_token)
    rows = list(coverage(patients, counts, candidates, included))
    write_csv(RESULTS / "shared_eicu_coverage.csv",rows)
    names = ["landmark_h","concept","source","label","lab_type","system_unit","interface_unit","mapping_stage"]
    write_csv(RESULTS / "shared_eicu_sources.csv",
              [dict(zip(names,k,strict=True), rows=n) for k,n in sorted(sources.items())])
    write_csv(RESULTS / "shared_eicu_quality.csv",
              [dict(landmark_h=h,metric=k,count=n) for h,c in sorted(diagnostics.items()) for k,n in sorted(c.items())])
    for r in rows:
        if r["level"] == "all_shared":
            print(r,flush=True)


if __name__ == "__main__":
    main()
