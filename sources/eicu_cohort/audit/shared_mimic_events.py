"""MIMIC-IV v3.1 shared-event audit. Patient-level values are yielded in memory only."""

from collections import Counter, defaultdict
from decimal import Decimal, InvalidOperation
from functools import lru_cache
from itertools import groupby
from math import isclose, isfinite
from operator import itemgetter
import re
import sys

from psycopg.rows import dict_row

from run_audit import SOURCE_ROOT


@lru_cache(maxsize=1)
def _source():
    # Reuse the bound source registry and exact numeric/categorical transformations.
    sys.path.insert(0, str(SOURCE_ROOT.parent / "reference/src"))
    try:
        from tbi_event_features.registry import CONCEPT_SPECS
        from tbi_event_features.events import RawEvent, build_event_token, build_categorical_token
    finally:
        sys.path.pop(0)
    return CONCEPT_SPECS, RawEvent, build_event_token, build_categorical_token


# Labels confirmed against the live d_items / d_labitems lookup. Keep these IDs
# visible in the dictionary and diagnostic counts even when they cannot contribute.
EXCLUDED = {
    51739: "total_co2_not_bicarbonate_label",
    224700: "total_peep_not_set_peep",
    224685: "observed_not_set_tidal_volume",
    224686: "spontaneous_not_set_tidal_volume",
    226566: "urine_mixed_with_irrigant",
    226627: "operating_room_urine",
    226631: "recovery_room_urine",
}
GASES = {"ph", "pao2", "paco2"}
SPECIMEN_ID = 52033
FAHRENHEIT = "obs:temperature_f:°C"
CELSIUS = "obs:temperature_c:°C"
NONTESTABLE = re.compile(r"unable|unassess|not assess|not test|unobtain|unable|intubat|ett|sedat|paraly|trach", re.I)


def read_dictionary(connection, concepts):
    """Return raw registry IDs plus live dictionary labels and strict semantic restrictions."""
    tokens = {token.split(":")[1]: token for token in concepts}
    specs = [s for s in _source()[0] if s.concept in tokens]
    by_item = {(s.source_table, i): tokens[s.concept] for s in specs for i in s.itemids}
    if set(by_item.values()) != set(concepts):
        raise ValueError("Candidate token missing from the source concept registry")
    ids = sorted({i for _, i in by_item})
    with connection.cursor(row_factory=dict_row) as cursor:
        cursor.execute("""
            SELECT linksto AS source_table, itemid, label, unitname AS unit,
                   NULL::text AS fluid, category FROM mimiciv_icu.d_items WHERE itemid=ANY(%s)
            UNION ALL
            SELECT 'labevents',itemid,label,NULL,fluid,category FROM mimiciv_hosp.d_labitems WHERE itemid=ANY(%s)
            ORDER BY source_table,itemid
        """, (ids, ids))
        rows = cursor.fetchall()
        if {(r["source_table"], r["itemid"]) for r in rows} != by_item.keys():
            raise ValueError("Frozen source item does not exist in the expected live table")
        cursor.execute("SELECT label,fluid,category FROM mimiciv_hosp.d_labitems WHERE itemid=%s", (SPECIMEN_ID,))
        if cursor.fetchone() != dict(label="Specimen Type", fluid="Blood", category="Blood Gas"):
            raise ValueError("Blood gas specimen-type dictionary changed")
    for r in rows:
        r["concept"] = by_item[r["source_table"], r["itemid"]]
        r["restriction"] = EXCLUDED.get(r["itemid"], "")
        if r["source_table"] == "labevents" and r["fluid"] != "Blood":
            raise ValueError("Blood specimen dictionary mismatch")
    return rows


SCOPE = """
WITH scope AS MATERIALIZED (
    SELECT id,adm,idx,t0,t0+make_interval(hours=>n) AS hi
    FROM unnest(%(ids)s::int[],%(adms)s::int[],%(stays)s::int[],%(t0)s::timestamp[],
                %(hours)s::int[]) AS t(id,adm,idx,t0,n)
)
"""


def _query(table):
    if table not in {"labevents", "chartevents", "outputevents"}:
        raise ValueError("Unknown event source")
    if table == "labevents":
        # Fetch specimen annotations for the exact sample and person. A tag with
        # missing hadm can corroborate a sample on the index admission; a tag
        # carrying a different admission cannot. Expose both clocks for each tag.
        return SCOPE + """
            SELECT p.id, p.t0, x.charttime AS obs, CASE WHEN isfinite(x.storetime) THEN x.storetime END AS entry,
                   x.itemid,x.valuenum,x.value,x.valueuom AS unit, m.specs
            FROM scope p JOIN mimiciv_hosp.labevents x ON x.subject_id=p.id AND x.hadm_id=p.adm
              AND x.charttime BETWEEN p.t0 AND p.hi AND x.itemid=ANY(%(items)s::int[])
            LEFT JOIN LATERAL (
              SELECT jsonb_agg(jsonb_build_array(s.value,extract(epoch FROM s.charttime-p.t0),
                                                extract(epoch FROM s.storetime-p.t0))) AS specs
              FROM mimiciv_hosp.labevents s
              WHERE x.itemid=ANY(%(gas)s::int[]) AND s.specimen_id=x.specimen_id
                AND s.subject_id=x.subject_id AND (s.hadm_id IS NULL OR s.hadm_id=x.hadm_id)
                AND s.itemid=%(marker)s AND s.charttime BETWEEN p.t0 AND p.hi
                AND s.storetime BETWEEN s.charttime AND p.hi
            ) m ON true
            ORDER BY p.id
        """
    num = "x.value" if table == "outputevents" else "x.valuenum"
    fields = f"""p.id,p.t0,x.charttime AS obs, CASE WHEN isfinite(x.storetime) THEN x.storetime END AS entry,
              x.itemid,{num} AS valuenum,x.value::text AS value,x.valueuom AS unit,NULL::jsonb AS specs"""
    # Enumerate all canonical stays that overlap the already verified continuous
    # ICU episode. Admissions with no canonical stay at the index instant also
    # receive a hadm + subject + actual episode-time lookup. Only unlinked rows
    # or rows with no canonical stay entry can enter via the latter path.
    return SCOPE + f"""
        SELECT {fields}
        FROM scope p JOIN mimiciv_icu.icustays st ON st.subject_id=p.id AND st.hadm_id=p.adm
          AND st.intime<=p.hi AND st.outtime>p.t0
        JOIN mimiciv_icu.{table} x ON x.stay_id=st.stay_id AND x.subject_id=p.id AND x.hadm_id=p.adm
          AND x.charttime BETWEEN p.t0 AND p.hi AND x.charttime>=st.intime AND x.charttime<st.outtime
          AND x.itemid=ANY(%(items)s::int[])
        UNION ALL
        SELECT {fields} FROM scope p JOIN mimiciv_icu.{table} x
          ON x.subject_id=p.id AND x.hadm_id=p.adm AND x.charttime BETWEEN p.t0 AND p.hi
          AND x.itemid=ANY(%(items)s::int[])
        WHERE p.idx IS NULL AND NOT EXISTS (SELECT FROM mimiciv_icu.icustays st WHERE st.stay_id=x.stay_id)
        ORDER BY id
    """


def _number(raw):
    try:
        val = float(raw)
    except (TypeError, ValueError):
        return None
    return val if isfinite(val) else None


def _temp_halfwidth(raw, fahrenheit):
    try:
        value = Decimal(str(raw).strip())
        if not value.is_finite():
            return None
        resolution = 10.0 ** value.as_tuple().exponent
    except (InvalidOperation, ValueError, OverflowError):
        return None
    return resolution * 0.5 / (1.8 if fahrenheit else 1.0)


def _numeric_semantics(name, row):
    raw = (row["value"] or "").strip()
    numeric = _number(row["valuenum"])
    unit = (row["unit"] or "").strip().lower()
    if name.startswith("gcs_"):
        if NONTESTABLE.search(raw):
            return "gcs_explicitly_untestable"
        if numeric is None or not numeric.is_integer():
            return "gcs_missing_or_noninteger"
        if name == "gcs_motor" and numeric == 1 and raw.casefold() not in {"no response", "no movement"}:
            return "motor_m1_no_response_not_documented"
    if name.startswith("temperature_"):
        expected = "f" if name.endswith("_f") else "c"
        if unit.replace("°", "") != expected:
            return "temperature_unit_unverified"
    if name == "urine_output" and unit != "ml":
        return "urine_unit_unverified"
    if name.startswith("respiratory_rate") and unit != "insp/min":
        return "respiratory_rate_unit_unverified"
    if name == "fio2":
        if unit not in {"", "none", "%"} or (unit == "%" and numeric is not None and numeric <= 1):
            return "fio2_unit_unverified"
    return ""


def _prepare(row, spec):
    token = spec["concept"]
    name = token.split(":")[1]
    r = row.copy()
    r.update(concept=token, name=name, family=spec["source_table"],
             t=(row["obs"]-row["t0"]).total_seconds(),
             a=(row["entry"]-row["t0"]).total_seconds() if row["entry"] else None,
             reason=spec["restriction"], v=None)
    if r["reason"] or r["a"] is None or r["a"] < r["t"]:
        return r
    if name != "ventilator_mode":
        r["reason"] = _numeric_semantics(name, r)
    if not r["reason"] and spec["source_table"] == "labevents":
        raw = (r["value"] or "").strip()
        num, txt = _number(r["valuenum"]), _number(raw)
        # In v3.1 a deidentified display field may be exactly "___" while
        # valuenum retains its separate structured measurement. The source
        # encoder consumes that numeric field. Inequalities, actual numeric
        # disagreement and other unsupported display strings remain ineligible.
        if raw not in {"", "___"} and num is not None and (
            txt is None or not isclose(txt, num, abs_tol=5e-5, rel_tol=1e-8)
        ):
            r["reason"] = "lab_text_numeric_discordant_or_qualified"
    if r["reason"]:
        return r
    _, raw_event, numeric, categorical = _source()
    iscat = name == "ventilator_mode"
    event = raw_event(source_table=spec["source_table"], concept=name, itemid=r["itemid"],
                      effective_time=r["obs"], available_time=r["entry"],
                      value=r["value"] if iscat else r["valuenum"], unit=r["unit"] or "")
    normalized = (categorical if iscat else numeric)(event, landmark=r["entry"])
    if normalized is None:
        r["reason"] = "source_value_or_unit_rejected"
    elif iscat and normalized.value != token.split(":")[2]:
        r["reason"] = "other_mode_state"
    elif not iscat:
        if normalized.unit != token.split(":")[2]:
            raise ValueError("Canonical unit drift")
        r["v"] = float(normalized.value)
    return r


def _bloodgas_entry(row, cutoff):
    tags = [(str(tag).strip().upper().rstrip("."), entry)
            for tag, obs, entry in (row["specs"] or [])
            if tag and 0 <= obs <= entry <= cutoff]
    if not tags or any(tag not in {"ART", "ARTERIAL"} for tag, entry in tags):
        return None
    return max(row["a"], min(entry for tag, entry in tags))


def _group_key(r):
    name = r["name"]
    if name.startswith("temperature_"):
        return ("temperature", r["t"])
    if name == "urine_output":
        # The table does not delineate collection intervals across drainage
        # routes. Collapse same-occurrence duplicate volumes and reject
        # disagreeing ones, including possibly independent simultaneous drains.
        return (name, r["t"])
    if name.startswith("gcs_") or r["family"] == "labevents":
        return (name, r["t"], r["a"])
    return (name, r["t"], r["a"], r["v"])


def _choose(group):
    first = group[0]
    if first["name"].startswith("temperature_"):
        # Values sharing a clinical timestamp but entered after the landmark have
        # already been removed. Reconcile C/F only within reported raw precision.
        by_unit = defaultdict(list)
        for r in group:
            by_unit[r["concept"]].append(r)
        if any(len({r["v"] for r in same}) != 1 for same in by_unit.values()):
            return None, "temperature_same_unit_conflict"
        if len(by_unit) == 2:
            bounds = []
            for r in group:
                halfwidth = _temp_halfwidth(r["value"], r["concept"] == FAHRENHEIT)
                if halfwidth is None:
                    return None, "temperature_precision_unknown"
                bounds.append((r["v"] - halfwidth, r["v"] + halfwidth))
            if max(lower for lower, _ in bounds) > min(upper for _, upper in bounds) + 1e-8:
                return None, "temperature_unit_pair_conflict"
        return min(by_unit.get(CELSIUS, group), key=itemgetter("a", "itemid")), ""
    if first["family"] == "labevents" or first["name"].startswith("gcs_") or first["name"] == "urine_output":
        vals = [r["v"] for r in group]
        tol = 5e-5 if first["family"] == "labevents" else 0
        if max(vals) - min(vals) > tol:
            return None, "time_matched_conflict"
    return min(group, key=lambda r: (r["a"], r["itemid"], r["v"] or 0)), ""


def _events_at(rows, hour, diag, note=None):
    limit = 3600*hour
    groups = defaultdict(list)
    blocked_gcs = {(r["name"], r["t"], r["a"]) for r in rows
                   if r["reason"] == "gcs_explicitly_untestable" and r["a"] is not None and r["a"] <= limit}

    def count(r, reason):
        diag[hour, r["concept"], r["itemid"], r["unit"] or "", reason] += 1

    for original in rows:
        r = original
        if r["t"] > limit:
            continue
        error = r["reason"]
        if r["a"] is None:
            error = "missing_storetime"
        elif r["a"] < r["t"]:
            error = "store_before_occurrence"
        elif r["a"] > limit:
            error = "not_yet_stored"
        elif (r["name"], r["t"], r["a"]) in blocked_gcs:
            error = "gcs_explicitly_untestable"
        if not error and r["name"] in GASES:
            entry = _bloodgas_entry(r, limit)
            if entry is None:
                error = "arterial_specimen_not_confirmed_by_landmark"
            else:
                r = dict(r, a=entry)
        if error:
            count(r, error)
            if note is not None and error == "gcs_explicitly_untestable":
                note(r["id"], hour, r["concept"], r["t"], r["a"], error)
        else:
            groups[_group_key(r)].append(r)
    for group in groups.values():
        best, reason = _choose(group)
        for r in group:
            count(r, reason or ("retained" if r is best else "duplicate"))
        if note is not None and reason == "time_matched_conflict":
            r = group[0]
            note(r["id"], hour, r["concept"], r["t"], r["a"], reason)
        if best is not None:
            token = CELSIUS if best["concept"] == FAHRENHEIT else best["concept"]
            yield best["id"], hour, token, best["t"], best["a"], best["v"]


def iter_events(connection, patients, concepts, dictionary=None, diagnostics=None, note=None):
    """Yield patient_id, landmark_h, token, occurrence_s, available_s, value (None for state)."""
    lookup = dictionary if dictionary is not None else read_dictionary(connection, concepts)
    diag = diagnostics if diagnostics is not None else Counter()
    persons = {p["patient_id"]: p for p in patients if {12, 24}.intersection(p["_eligible_hours"])}
    params = dict(ids=list(persons), adms=[], stays=[], t0=[], hours=[], marker=SPECIMEN_ID,
                  gas=[s["itemid"] for s in lookup if s["concept"].split(":")[1] in GASES])
    for p in persons.values():
        params["adms"].append(p["admission_id"])
        params["stays"].append(p["index_stay_id"])
        params["t0"].append(p["index_icu_start"])
        params["hours"].append(max({12, 24}.intersection(p["_eligible_hours"])))
    for table in ("labevents", "chartevents", "outputevents"):
        specs = {s["itemid"]: s for s in lookup if s["source_table"] == table}
        if not specs:
            continue
        with connection.cursor(name=f"shared_{table}", row_factory=dict_row) as cursor:
            cursor.itersize = 12000
            cursor.execute(_query(table), dict(params, items=list(specs)))
            for person, group in groupby(cursor, key=itemgetter("id")):
                records = [_prepare(row, specs[row["itemid"]]) for row in group]
                for hour in (12, 24):
                    if hour in persons[person]["_eligible_hours"]:
                        yield from _events_at(records, hour, diag, note)
