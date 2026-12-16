"""Reuse the verified event normalizers on the newly defined monitoring windows."""

import csv
import hashlib
import json
from collections import Counter, defaultdict
from itertools import groupby
from operator import itemgetter
from zipfile import ZipFile

from psycopg.rows import dict_row

import shared_mimic_events as mimic
from eicu_events import Mapping, OLD_MAPPING
from features import Event, Rejection
from run_audit import SOURCE_ROOT
from shared_eicu_verify import FROZEN_CATALOG, iter_events as iter_eicu_events
from treatment import (Evidence, MIMIC_SCOPE, PARALYTICS, SEDATIVES, _administered_emar,
                       _agent, _clean, _mimic_scope, _positive, _rows)


INPUT_PACKAGES = ("Transformer.zip", "GNN.zip", "Graph Transformer.zip")


def input_contract(project):
    path = project / "audit" / "results" / "shared_concept_crosswalk.csv"
    with path.open(encoding="utf-8-sig", newline="") as handle:
        crosswalk = list(csv.DictReader(handle))
    shared = {row["shared_token"] for row in crosswalk if row["use_in_shared"] == "True"}
    if len(shared) != 40:
        raise ValueError("Expected the 40 approved shared event concepts")
    sources = {}
    configs = []
    membership = set()
    for name in INPUT_PACKAGES:
        with ZipFile(project / "encoders" / name) as bundle:
            release = json.loads(bundle.read("release.json"))
            weight_hash = hashlib.sha256(bundle.read("encoder.pt")).hexdigest()
            table = list(csv.DictReader(bundle.read("assets/event_dictionary.csv").decode("utf-8-sig").splitlines()))
            manifest_name = next(x for x in bundle.namelist() if x.endswith("/membership_manifest.json"))
            membership.add(json.loads(bundle.read(manifest_name))["files"]["stays.npz"])
        config = dict(vocabulary=[row["concept"] for row in table],
                      scaling={row["concept"]: (float(row["training_mean"]), float(row["training_sd"]))
                               for row in table if row["training_mean"] and row["training_sd"]})
        if (not shared <= set(config["scaling"]) or weight_hash != release["encoder_sha256"]
                or release["embedding_width"] != 128):
            raise ValueError(f"Frozen package does not match the shared event contract: {name}")
        configs.append(config)
        sources[name] = dict(encoder_sha256=weight_hash, epoch=release["selected_epoch"], width=128)
    if len(membership) != 1 or any(c != configs[0] for c in configs):
        raise ValueError("Frozen packages have inconsistent source membership or vocabulary scaling")
    return shared, configs[0], membership.pop(), sources, hashlib.sha256(path.read_bytes()).hexdigest()


def chart_query(table):
    if table == "labevents":
        return mimic._query(table)
    if table not in {"chartevents", "outputevents"}:
        raise ValueError("Unknown event table")
    numeric = "value" if table == "outputevents" else "valuenum"
    # The entire input window is covered by verified continuous care. Use the
    # admission and occurrence clock so a linked stay ending early cannot hide
    # observations in a later qualifying unit on the same admission.
    return mimic.SCOPE + f"""
        SELECT p.id,p.t0,x.obs,x.entry,x.itemid,x.valuenum,x.value,x.unit,NULL::jsonb AS specs
        FROM scope p CROSS JOIN LATERAL (
            SELECT v.charttime AS obs, CASE WHEN isfinite(v.storetime) THEN v.storetime END AS entry,
                   v.itemid, v.{numeric} AS valuenum, v.value::text AS value, v.valueuom AS unit
            FROM mimiciv_icu.{table} v
            WHERE v.charttime BETWEEN p.t0 AND p.hi AND v.subject_id=p.id AND v.hadm_id=p.adm
              AND v.itemid=ANY(%(items)s::int[])
            OFFSET 0
        ) x ORDER BY p.id
    """


def fetch_mimic(connection, patients, shared):
    dictionary = mimic.read_dictionary(connection, shared | {mimic.FAHRENHEIT})
    print(f"MIMIC live dictionaries verified for {len(dictionary)} raw items", flush=True)
    by_key = defaultdict(list)
    notes = defaultdict(list)
    diagnostics = Counter()
    for offset in range(0, len(patients), 256):
        batch = patients[offset:offset + 256]
        people = {p["patient_id"]: p for p in batch}
        params = _mimic_scope(batch)
        params.update(marker=mimic.SPECIMEN_ID, gas=[row["itemid"] for row in dictionary
                      if row["concept"].split(":")[1] in mimic.GASES])
        for table in ("labevents", "chartevents", "outputevents"):
            specs = {row["itemid"]: row for row in dictionary if row["source_table"] == table}
            with connection.cursor(name=f"continuous_{table}_{offset}", row_factory=dict_row) as cur:
                cur.itersize = 12000
                cur.execute(chart_query(table), dict(params, items=list(specs)))
                for person, source_rows in groupby(cur, key=itemgetter("id")):
                    normalized = [mimic._prepare(row, specs[row["itemid"]]) for row in source_rows]
                    for hour in people[person]["_eligible_hours"]:
                        def note(person_id, h, token, occurred, available, reason):
                            notes[person_id, h].append(Rejection(token, occurred, available, reason))

                        for person_id, h, token, t, a, value in mimic._events_at(normalized, hour, diagnostics, note):
                            if token in shared:
                                by_key[person_id, h].append(Event(token, t, a, value))
        print(f"MIMIC event windows queried for {offset + len(batch)}/{len(patients)} patients", flush=True)
    return by_key, notes, dictionary, diagnostics


def fetch_eicu(connection, patients, shared, config):
    if hashlib.sha256(OLD_MAPPING.read_bytes()).hexdigest() != FROZEN_CATALOG:
        raise ValueError("eICU mapping differs from the audited catalogue")
    mapping = Mapping(config, SOURCE_ROOT)
    by_key = defaultdict(list)
    notes = defaultdict(list)
    source_counts = Counter()
    diagnostics = defaultdict(Counter)

    def note(person, hour, token, occurred, available, reason):
        notes[person, hour].append(Rejection(token, occurred, available, reason))

    for person, hour, row in iter_eicu_events(patients, connection, mapping, shared | {mimic.FAHRENHEIT},
                                              source_counts, diagnostics, note):
        if row.concept in shared:
            key = patients[person]["patient_id"], hour
            by_key[key].append(Event(row.concept, row.occurrence, row.available, row.value))
    return by_key, notes, source_counts, diagnostics


def medications(connection, patients):
    """Retrieve the approved MIMIC sensitivity records, separately from predictors."""
    pattern = "|".join((*SEDATIVES, *PARALYTICS, "cis[- ]?atracurium"))
    dictionary = _rows(connection, """
        SELECT itemid,label,linksto,unitname FROM mimiciv_icu.d_items
        WHERE linksto='inputevents' AND label ~* %(pattern)s ORDER BY itemid
    """, {"pattern": pattern})
    drugs = {row["itemid"]: _agent(row["label"]) for row in dictionary}
    if not set(SEDATIVES) <= {a for a, _ in drugs.values()}:
        raise ValueError("MIMIC medication dictionary lacks an approved sedative")
    params = _mimic_scope(patients)
    source = defaultdict(set)
    counts = Counter()
    rows = _rows(connection, MIMIC_SCOPE + """
        SELECT p.id, extract(epoch FROM x.starttime-p.t0)::float8 AS start_s,
               extract(epoch FROM x.endtime-p.t0)::float8 AS end_s,
               extract(epoch FROM x.storetime-p.t0)::float8 AS entry_s,
               x.itemid, x.amount, x.rate, x.statusdescription AS status
        FROM scope p JOIN mimiciv_icu.inputevents x ON x.subject_id=p.id AND x.hadm_id=p.adm
        WHERE x.itemid=ANY(%(items)s) AND x.starttime<=p.hi AND x.endtime>=p.t0
          AND x.starttime<=x.storetime AND x.storetime BETWEEN p.t0 AND p.hi
    """, dict(params, items=list(drugs)))
    for row in rows:
        agent, kind = drugs[row["itemid"]]
        counts["inputevents", agent] += 1
        if _clean(row["status"]) not in {"finishedrunning", "changedose/rate", "paused", "stopped", "bolus"}:
            continue
        if not _positive(row["amount"]):
            continue
        start, entry = row["start_s"], row["entry_s"]
        end = min(entry, row["end_s"]) if _positive(row["rate"]) else start
        if end >= max(start, 0):
            source[row["id"]].add(Evidence(kind, 1, start, end, entry, f"inputevents:{agent}"))
    administrations = _rows(connection, MIMIC_SCOPE + """
        SELECT p.id, extract(epoch FROM x.charttime-p.t0)::float8 AS at_s,
               extract(epoch FROM x.storetime-p.t0)::float8 AS entry_s,
               x.medication, x.event_txt AS status, d.route, d.complete_dose_not_given AS dose_not_given,
               coalesce(nullif(d.dose_given,''),d.product_amount_given) AS amount, d.infusion_rate AS rate
        FROM scope p JOIN mimiciv_hosp.emar x ON x.subject_id=p.id AND x.hadm_id=p.adm
        JOIN mimiciv_hosp.emar_detail d USING (subject_id,emar_id,emar_seq)
        WHERE x.medication ~* %(pattern)s AND x.charttime BETWEEN p.t0 AND p.hi
          AND x.storetime BETWEEN x.charttime AND p.hi
    """, dict(params, pattern=pattern + "|diprivan|versed|precedex|nimbex|zemuron|norcuron|anectine|pavulon"))
    for row in administrations:
        agent, kind = _agent(row["medication"])
        if agent:
            counts["emar", agent] += 1
            if _administered_emar(row):
                source[row["id"]].add(Evidence(kind, 1, row["at_s"], row["at_s"], row["entry_s"], f"emar:{agent}"))
    return source, dictionary, counts
