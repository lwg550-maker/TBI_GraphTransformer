"""Extract treatment evidence that was observable by each prediction time."""

import math
import re
from collections import Counter, defaultdict
from typing import NamedTuple

from psycopg.rows import dict_row

from features import SECOND
from shared_eicu_verify import SCOPE as EICU_SCOPE, scope as eicu_scope
from shared_mimic_events import SCOPE as MIMIC_SCOPE, _source


SEDATIVES = {
    "propofol": r"\b(?:propofol|diprivan)\b",
    "midazolam": r"\b(?:midazolam|versed)\b",
    "dexmedetomidine": r"\b(?:dexmedetomidine|precedex)\b",
}
PARALYTICS = {
    "cisatracurium": r"\b(?:cis[- ]?atracurium|nimbex)\b",
    "rocuronium": r"\b(?:rocuronium|zemuron)\b",
    "vecuronium": r"\b(?:vecuronium|norcuron)\b",
    "succinylcholine": r"\b(?:succinylcholine|anectine)\b",
    "pancuronium": r"\b(?:pancuronium|pavulon)\b",
}
INVASIVE_AIRWAYS = {
    "oral ett", "nasal ett", "double-lumen tube", "endotracheal tube", "endotracheal",
    "tracheostomy", "tracheostomy tube", "tracheal tube", "cricothyrotomy",
}


class Evidence(NamedTuple):
    kind: str
    state: int
    start_s: float
    end_s: float
    available_s: float
    source: str


def assess(evidence, kind, lower, cutoff, available_by=None):
    """Return 1 for observed exposure, 0 for documented full negative coverage."""
    available_by = cutoff if available_by is None else available_by
    items = [r for r in evidence if r.kind == kind and r.available_s <= available_by]
    positive = [r for r in items if r.state == 1 and (
        lower <= r.start_s <= cutoff
        or (r.start_s < lower and r.end_s > lower)
    )]
    if positive:
        return 1, "|".join(sorted({r.source for r in positive}))
    through = lower
    negative_sources = set()
    for record in sorted((r for r in items if r.state == 0), key=lambda r: r.start_s):
        if record.start_s <= through <= record.end_s:
            through = record.end_s
            negative_sources.add(record.source)
            if through >= cutoff:
                return 0, "|".join(sorted(negative_sources))
    return None, ""


def exposures(evidence, hour):
    cutoff = hour * SECOND
    return {
        "sedation_12h": assess(evidence, "sedative", cutoff - 12 * SECOND, cutoff),
        "invasive_ventilation_6h": assess(evidence, "ventilation", cutoff - 6 * SECOND, cutoff),
    }


def _agent(label):
    for name, pattern in SEDATIVES.items() | PARALYTICS.items():
        if re.search(pattern, label or "", re.I):
            return name, "sedative" if name in SEDATIVES else "paralytic"
    return None, None


def _number(value):
    try:
        result = float(value)
    except (ValueError, TypeError):
        return None
    return result if math.isfinite(result) else None


def _positive(value):
    result = _number(value)
    return result is not None and result > 0


def _clean(value):
    return (value or "").strip().casefold()


def _administered_emar(row):
    status, route = _clean(row["status"]), _clean(row["route"])
    intravenous = route in {"iv", "intravenous", "iv push", "iv drip", "iv piggyback"}
    if _clean(row["dose_not_given"]) in {"yes", "y"}:
        return False
    if status == "administered bolus from iv drip":
        return _positive(row["amount"])
    if status == "administered":
        return intravenous and _positive(row["amount"])
    return status in {"started", "restarted", "delayed started", "infusion reconciliation", "confirmed"} \
        and _positive(row["rate"])


def _rows(connection, query, params):
    with connection.cursor(row_factory=dict_row) as cursor:
        cursor.execute(query, params)
        return cursor.fetchall()


def _mimic_scope(patients):
    return {
        "ids": [p["patient_id"] for p in patients],
        "adms": [p["admission_id"] for p in patients],
        "stays": [p["index_stay_id"] for p in patients],
        "t0": [p["index_icu_start"] for p in patients],
        "hours": [max(p["_eligible_hours"]) for p in patients],
    }


def mimic_evidence(connection, patients):
    params = _mimic_scope(patients)
    requested = ("Invasive Ventilation", "Non-invasive Ventilation", "Airway Type",
                 "O2 Delivery Device(s)", "Ventilator Mode", "Ventilator Mode (Hamilton)")
    drug_pattern = "|".join((*SEDATIVES, *PARALYTICS, "cis[- ]?atracurium"))
    lookup = _rows(connection, """
        SELECT itemid, label, linksto, unitname
        FROM mimiciv_icu.d_items
        WHERE (linksto='inputevents' AND label ~* %(pattern)s)
           OR (linksto IN ('chartevents','procedureevents') AND label=ANY(%(labels)s))
        ORDER BY linksto,itemid
    """, {"pattern": drug_pattern, "labels": list(requested)})
    drugs = {r["itemid"]: _agent(r["label"]) for r in lookup if r["linksto"] == "inputevents"}
    kinds = {r["itemid"]: r["label"] for r in lookup if r["linksto"] != "inputevents"}
    if set(kinds.values()) != set(requested) or not set(SEDATIVES) <= {a for a, _ in drugs.values()}:
        raise ValueError("Live MIMIC treatment dictionary does not match the intended concepts")

    evidence = defaultdict(set)
    counts = Counter()
    medications = _rows(connection, MIMIC_SCOPE + """
        SELECT p.id, extract(epoch FROM x.starttime-p.t0)::float8 AS start_s,
               extract(epoch FROM x.endtime-p.t0)::float8 AS end_s,
               extract(epoch FROM x.storetime-p.t0)::float8 AS entry_s,
               x.itemid, x.amount, x.rate, x.statusdescription AS status
        FROM scope p JOIN mimiciv_icu.inputevents x ON x.subject_id=p.id AND x.hadm_id=p.adm
        WHERE x.itemid=ANY(%(items)s) AND x.starttime<=p.hi AND x.endtime>=p.t0
          AND x.starttime<=x.storetime AND x.storetime BETWEEN p.t0 AND p.hi
    """, dict(params, items=list(drugs)))
    actual_statuses = {"finishedrunning", "changedose/rate", "paused", "stopped", "bolus"}
    for row in medications:
        agent, kind = drugs[row["itemid"]]
        counts["inputevents_rows", agent] += 1
        if _clean(row["status"]) not in actual_statuses or not _positive(row["amount"]):
            continue
        start, entry = row["start_s"], row["entry_s"]
        end = min(entry, row["end_s"]) if _positive(row["rate"]) else start
        if end >= start and end >= 0:
            evidence[row["id"]].add(Evidence(kind, 1, start, end, entry, f"inputevents:{agent}"))

    emar_pattern = drug_pattern + "|diprivan|versed|precedex|nimbex|zemuron|norcuron|anectine|pavulon"
    administrations = _rows(connection, MIMIC_SCOPE + """
        SELECT p.id, extract(epoch FROM x.charttime-p.t0)::float8 AS at_s,
               extract(epoch FROM x.storetime-p.t0)::float8 AS entry_s,
               x.medication, x.event_txt AS status, d.route, d.complete_dose_not_given AS dose_not_given,
               coalesce(nullif(d.dose_given,''),d.product_amount_given) AS amount, d.infusion_rate AS rate
        FROM scope p JOIN mimiciv_hosp.emar x ON x.subject_id=p.id AND x.hadm_id=p.adm
        JOIN mimiciv_hosp.emar_detail d USING (subject_id,emar_id,emar_seq)
        WHERE x.medication ~* %(pattern)s AND x.charttime BETWEEN p.t0 AND p.hi
          AND x.storetime BETWEEN x.charttime AND p.hi
    """, dict(params, pattern=emar_pattern))
    for row in administrations:
        agent, kind = _agent(row["medication"])
        if not agent:
            continue
        counts["emar_detail_rows", agent] += 1
        if _administered_emar(row):
            evidence[row["id"]].add(Evidence(kind, 1, row["at_s"], row["at_s"], row["entry_s"], f"emar:{agent}"))

    procedures = _rows(connection, MIMIC_SCOPE + """
        SELECT p.id, extract(epoch FROM x.starttime-p.t0)::float8 AS start_s,
               extract(epoch FROM x.endtime-p.t0)::float8 AS end_s,
               extract(epoch FROM x.storetime-p.t0)::float8 AS entry_s,
               x.itemid, x.statusdescription AS status
        FROM scope p JOIN mimiciv_icu.procedureevents x ON x.subject_id=p.id AND x.hadm_id=p.adm
        WHERE x.itemid=ANY(%(items)s) AND x.starttime<=p.hi AND x.endtime>=p.t0
          AND x.starttime<=x.storetime AND x.storetime BETWEEN p.t0 AND p.hi
    """, dict(params, items=[r["itemid"] for r in lookup if r["linksto"] == "procedureevents"]))
    for row in procedures:
        counts["procedureevents_rows", kinds[row["itemid"]]] += 1
        if _clean(row["status"]) not in {"finishedrunning", "stopped"}:
            continue
        start, end, entry = row["start_s"], row["end_s"], row["entry_s"]
        if start < end and min(end, entry) >= 0:
            invasive = int(kinds[row["itemid"]] == "Invasive Ventilation")
            evidence[row["id"]].add(Evidence("ventilation", invasive, start, min(end, entry), entry,
                                             f"procedureevents:{kinds[row['itemid']]}"))

    respiratory = _rows(connection, MIMIC_SCOPE + """
        SELECT p.id, extract(epoch FROM x.charttime-p.t0)::float8 AS at_s,
               extract(epoch FROM x.storetime-p.t0)::float8 AS entry_s, x.itemid, x.value
        FROM scope p JOIN mimiciv_icu.chartevents x ON x.subject_id=p.id AND x.hadm_id=p.adm
        WHERE x.itemid=ANY(%(items)s) AND x.charttime BETWEEN p.t0 AND p.hi
          AND x.storetime BETWEEN x.charttime AND p.hi
    """, dict(params, items=[r["itemid"] for r in lookup if r["linksto"] == "chartevents"]))
    _source()  # Open the same frozen MIMIC codebook as the shared-event audit.
    from tbi_event_features.categorical import normalize_ventilator_mode
    grouped = defaultdict(list)
    for row in respiratory:
        grouped[row["id"], row["at_s"]].append(row)
    for (person, at), rows in grouped.items():
        routes = [r for r in rows if kinds[r["itemid"]] in {"Airway Type", "O2 Delivery Device(s)"}]
        airway = [r["entry_s"] for r in routes if _clean(r["value"]) in INVASIVE_AIRWAYS]
        mode = [r["entry_s"] for r in rows if kinds[r["itemid"]].startswith("Ventilator Mode")
                and normalize_ventilator_mode(r["value"]) not in {None, "standby", "noninvasive"}]
        if airway and mode:
            evidence[person].add(Evidence("ventilation", 1, at, at, max(min(airway), min(mode)),
                                          "chartevents:airway_and_active_mode"))
    return evidence, lookup, counts


def eicu_evidence(connection, patients):
    offsets, params = eicu_scope(patients)
    pattern = "|".join((*SEDATIVES, "diprivan", "versed", "precedex"))
    evidence = defaultdict(set)
    counts = Counter()
    infusions = _rows(connection, EICU_SCOPE + """
        SELECT p.person,p.stay,x.infusionoffset AS entry,x.drugname AS label,
               x.drugrate,x.infusionrate
        FROM scope p JOIN public.infusiondrug x ON x.patientunitstayid=p.stay
        WHERE x.infusionoffset BETWEEN 0 AND p.through AND x.drugname ~* %(pattern)s
    """, dict(params, pattern=pattern))
    for row in infusions:
        agent, kind = _agent(row["label"])
        if agent not in SEDATIVES:
            continue
        counts["infusiondrug_rows", row["label"].strip()] += 1
        rates = [_number(row[field]) for field in ("drugrate", "infusionrate")]
        rates = [rate for rate in rates if rate is not None]
        if not rates or min(rates) <= 0:
            continue
        at = offsets[row["stay"]] + row["entry"] * 60
        patient = patients[row["person"]]["patient_id"]
        evidence[patient].add(Evidence(kind, 1, at, at, at, f"infusiondrug:{agent}"))

    care = _rows(connection, EICU_SCOPE + """
        SELECT p.person,p.stay,x.respcarestatusoffset AS entry,x.airwaytype AS airway,
               x.ventstartoffset AS start_min,x.ventendoffset AS end_min
        FROM scope p JOIN public.respiratorycare x ON x.patientunitstayid=p.stay
        WHERE x.respcarestatusoffset BETWEEN 0 AND p.through
    """, params)
    chart = _rows(connection, EICU_SCOPE + """
        SELECT p.stay,x.respchartoffset AS obs,x.respchartentryoffset AS entry,
               x.respchartvaluelabel AS label,x.respchartvalue AS value
        FROM scope p JOIN public.respiratorycharting x ON x.patientunitstayid=p.stay
        WHERE x.respchartoffset BETWEEN 0 AND p.through
          AND x.respchartentryoffset BETWEEN x.respchartoffset AND p.through
          AND x.respchartvaluelabel IN ('RT Vent On/Off','Exhaled TV (machine)','Exhaled MV')
    """, params)
    active = defaultdict(list)
    for row in chart:
        running = (_clean(row["value"]) in {"start", "continued", "on"} if row["label"] == "RT Vent On/Off"
                   else _positive(row["value"]))
        if running:
            active[row["stay"], row["obs"]].append(row["entry"])
    for row in care:
        airway = _clean(row["airway"])
        counts["respiratorycare_rows", airway or "(empty)"] += 1
        if airway not in INVASIVE_AIRWAYS:
            continue
        person = patients[row["person"]]["patient_id"]
        offset = offsets[row["stay"]]
        start, stop, entry = row["start_min"], row["end_min"], row["entry"]
        # A closed episode or a documented non-default start supports exposure.
        if start is not None and stop is not None and start < stop <= entry:
            evidence[person].add(Evidence("ventilation", 1, offset+60*start, offset+60*stop,
                                          offset+60*entry, "respiratorycare:completed_invasive_interval"))
        elif start is not None and 0 < start <= entry:
            evidence[person].add(Evidence("ventilation", 1, offset+60*start, offset+60*start,
                                          offset+60*entry, "respiratorycare:invasive_start"))
        observed_active = active.get((row["stay"], entry), ())
        if observed_active and (stop is None or start is None or stop <= start or stop > entry):
            evidence[person].add(Evidence("ventilation", 1, offset+60*entry, offset+60*entry,
                                          offset+60*max(entry, min(observed_active)),
                                          "respiratorycare_and_respiratorycharting:airway_and_active_support"))
    return evidence, [], counts
