"""Read-only eICU coverage of the frozen MIMIC 128-dimensional encoder vocabulary."""

import csv
import json
import math
import os
import re
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

from psycopg.rows import dict_row


OLD_MAPPING = Path(os.environ.get("GNNT_EICU_MAPPING", Path(__file__).resolve().parents[1] / "runtime/eicu_mapping.json"))
HOURS = (6, 12, 24, 48)
FAMILIES = ("vitals", "laboratory", "gcs", "pupils", "respiratory", "output", "therapy", "procedure")
SCOPE = """
WITH scope AS (
  SELECT * FROM unnest(%(stays)s::int[], %(through)s::int[]) AS p(stay, through)
)
"""

# Through is the end of the relevant part of the unit stay on its own clock.
# Fetch by occurrence, so late or invalid recording clocks remain auditable.
# In telemetry each nonempty measurement field is a separate candidate; CSV
# candidate rows count candidate events, not physical rows of source tables.
QUERIES = {
    "lab": """
        SELECT p.stay, x.labresultoffset AS obs, x.labresultrevisedoffset AS available,
               lower(btrim(x.labname)) AS name, x.labtypeid AS lab_type,
               x.labresult AS value, x.labresulttext AS raw_value,
               x.labmeasurenamesystem AS system_unit, x.labmeasurenameinterface AS interface_unit
        FROM scope p JOIN public.lab x ON x.patientunitstayid=p.stay
        WHERE x.labresultoffset BETWEEN 0 AND p.through
          AND lower(btrim(x.labname))=ANY(%(labs)s::text[])
    """,
    "nurse": """
        SELECT p.stay, x.nursingchartoffset AS obs, x.nursingchartentryoffset AS available,
               x.nursingchartcelltypecat AS category, x.nursingchartcelltypevallabel AS label,
               x.nursingchartcelltypevalname AS name, x.nursingchartvalue AS raw_value
        FROM scope p JOIN public.nursecharting x ON x.patientunitstayid=p.stay
        WHERE x.nursingchartoffset BETWEEN 0 AND p.through AND (
          (x.nursingchartcelltypecat='Vital Signs' AND x.nursingchartcelltypevallabel IN
            ('Heart Rate','Respiratory Rate','O2 Saturation','Invasive BP','Non-Invasive BP','Temperature'))
          OR (x.nursingchartcelltypecat='Other Vital Signs and Infusions'
              AND x.nursingchartcelltypevallabel='Arterial Line MAP (mmHg)')
          OR (x.nursingchartcelltypecat='Scores' AND x.nursingchartcelltypevallabel='Glasgow coma score')
        )
    """,
    "pupils": """
        SELECT p.stay, x.nurseassessoffset AS obs, x.nurseassessentryoffset AS available,
               lower(x.cellattribute) AS side, x.cellattributevalue AS raw_value
        FROM scope p JOIN public.nurseassessment x ON x.patientunitstayid=p.stay
        WHERE x.nurseassessoffset BETWEEN 0 AND p.through
          AND x.celllabel='Pupils' AND x.cellattribute IN ('Left','Right')
    """,
    "respiratory": """
        SELECT p.stay, x.respchartoffset AS obs, x.respchartentryoffset AS available,
               x.respcharttypecat || '|' || x.respchartvaluelabel AS name, x.respchartvalue AS raw_value
        FROM scope p JOIN public.respiratorycharting x ON x.patientunitstayid=p.stay
        WHERE x.respchartoffset BETWEEN 0 AND p.through
          AND (x.respcharttypecat || '|' || x.respchartvaluelabel)=ANY(%(respiratory)s::text[])
    """,
    "io": """
        SELECT p.stay, x.intakeoutputoffset AS obs, x.intakeoutputentryoffset AS available,
               x.cellpath AS name, x.cellvaluenumeric AS value
        FROM scope p JOIN public.intakeoutput x ON x.patientunitstayid=p.stay
        WHERE x.intakeoutputoffset BETWEEN 0 AND p.through AND x.cellpath=ANY(%(io_paths)s::text[])
    """,
    "infusion": """
        SELECT p.stay, x.infusionoffset AS obs, x.infusionoffset AS available,
               x.drugname AS name, x.drugrate AS value, x.infusionrate AS volume_rate,
               x.patientweight AS weight
        FROM scope p JOIN public.infusiondrug x ON x.patientunitstayid=p.stay
        WHERE x.infusionoffset BETWEEN 0 AND p.through AND x.drugname=ANY(%(infusions)s::text[])
    """,
    "ventilation": """
        SELECT p.stay, x.respcarestatusoffset AS available, x.airwaytype AS airway,
               x.ventstartoffset AS start, x.ventendoffset AS stop, p.through
        FROM scope p JOIN public.respiratorycare x ON x.patientunitstayid=p.stay
        WHERE x.airwaytype IN ('Oral ETT','Nasal ETT','Tracheostomy','Double-Lumen Tube','Cricothyrotomy')
          AND (x.respcarestatusoffset BETWEEN 0 AND p.through OR x.ventstartoffset BETWEEN 0 AND p.through
               OR x.ventendoffset BETWEEN 1 AND p.through)
    """,
    "periodic": """
        SELECT p.stay, x.observationoffset AS obs, x.observationoffset AS available,
               x.temperature, x.heartrate, x.sao2, x.respiration,
               x.systemicsystolic AS sbp, x.systemicdiastolic AS dbp, x.systemicmean AS map
        FROM scope p JOIN public.vitalperiodic x ON x.patientunitstayid=p.stay
        WHERE x.observationoffset BETWEEN 0 AND p.through
          AND num_nonnulls(x.temperature,x.heartrate,x.sao2,x.respiration,
                           x.systemicsystolic,x.systemicdiastolic,x.systemicmean)>0
    """,
    "aperiodic": """
        SELECT p.stay, x.observationoffset AS obs, x.observationoffset AS available,
               x.noninvasivesystolic AS sbp, x.noninvasivediastolic AS dbp, x.noninvasivemean AS map
        FROM scope p JOIN public.vitalaperiodic x ON x.patientunitstayid=p.stay
        WHERE x.observationoffset BETWEEN 0 AND p.through
          AND num_nonnulls(x.noninvasivesystolic,x.noninvasivediastolic,x.noninvasivemean)>0
    """,
}

VITAL_FIELDS = {
    "temperature": "temperature_c", "heartrate": "heart_rate", "sao2": "spo2",
    "respiration": "respiratory_rate", "sbp": "sbp", "dbp": "dbp", "map": "map",
}
EXTRA_NURSE_CATEGORY = "Other Vital Signs and Infusions"
EXTRA_NURSE_FIELD = "Value"
EXTRA_NURSE_VITALS = {"Pulse": "heart_rate", "SpO2": "spo2", "MAP (mmHg)": "map"}
EXTRA_NURSE_GCS = {
    "Eye Opening": ("gcs_eye", "e"),
    "Best Verbal Response": ("gcs_verbal", "v"),
    "Best Motor Response": ("gcs_motor", "m"),
}
EXTRA_NURSE_LABELS = sorted(EXTRA_NURSE_VITALS.keys() | EXTRA_NURSE_GCS.keys())


def is_extra_nurse_row(row):
    return (row["category"], row["name"]) == (EXTRA_NURSE_CATEGORY, EXTRA_NURSE_FIELD) and row["label"] in EXTRA_NURSE_LABELS


def extended_nurse_query():
    query = QUERIES["nurse"].rstrip()
    return query[:-1] + """
          OR (x.nursingchartcelltypecat=%(extra_nurse_category)s
              AND x.nursingchartcelltypevalname=%(extra_nurse_field)s
              AND x.nursingchartcelltypevallabel=ANY(%(extra_nurse_labels)s::text[]))
        )
    """


GCS_RESPONSE_TEXT = {
    "gcs_eye": {
        "none": 1, "no eye opening": 1, "to pain": 2, "to pressure": 2,
        "to voice": 3, "to sound": 3, "spontaneous": 4, "spontaneously": 4,
    },
    "gcs_verbal": {
        "none": 1, "no verbal response": 1, "incomprehensible speech": 2,
        "incomprehensible sounds": 2, "inappropriate words": 3, "confused": 4, "oriented": 5,
    },
    "gcs_motor": {
        "none": 1, "no motor response": 1, "extension to pain": 2, "flexion to pain": 3,
        "withdraws from pain": 4, "localizes pain": 5, "localizes to noxious stimuli": 5,
        "obeys commands": 6, "obeys simple commands": 6,
    },
}
GCS_CODED_RESPONSE = re.compile(r"([1-6])\s*-->\s*\(([evm])([1-6])\)\s*(.+)", re.I)


def extra_gcs_value(raw, name, letter):
    text = " ".join((raw or "").casefold().split())
    value = _number(text)
    if value is not None:
        return value, "" if value.is_integer() else "gcs_noninteger"
    values = GCS_RESPONSE_TEXT[name]
    coded = GCS_CODED_RESPONSE.fullmatch(text)
    if coded:
        prefix, component, score, wording = coded.groups()
        if prefix == score and component == letter and values.get(wording) == int(score):
            return float(score), ""
        return None, "gcs_text_integer_conflict_or_unmapped"
    if text in values:
        return float(values[text]), ""
    return None, "gcs_text_unmapped"
PUPIL_STATES = {
    "react to light": "reactive", "reactive": "reactive", "brisk": "reactive", "sluggish": "reactive",
    "non-reactive to light": "nonreactive", "non-reactive": "nonreactive",
    "nonreactive": "nonreactive", "fixed": "nonreactive",
}
VENT_MODES = {
    "ac/cmv": "controlled_assist", "a/c": "controlled_assist", "apv": "controlled_assist",
    "spontaneous": "spontaneous_support", "ps": "spontaneous_support", "simv": "mixed_support",
    "simv+": "mixed_support", "pressure control": "controlled_assist",
}
AIRWAY = {"Oral ETT", "Nasal ETT", "Double-Lumen Tube"}
GCS_UNASSESSABLE = re.compile(r"unable to score|not (?:assessed|test(?:able|ed))|intubat|ett|sedat|paraly", re.I)
RATE_UNIT = re.compile(r"(mcg|mg|g|units|ml)/(kg/)?(min|hour)")
MASS = {"mcg": 1.0, "mg": 1_000.0, "g": 1_000_000.0}

# Conservative exploratory plausibility screen reused from the local eICU mapping audit.
# Values are in each agent's canonical hourly unit, as specified by the source contract.
RATE_MAX = {
    "cisatracurium": 3, "dexmedetomidine": 5, "dopamine": 6000, "epinephrine": 600,
    "fentanyl": 2000, "midazolam": 250, "norepinephrine": 600, "phenylephrine": 3000,
    "propofol": 12000, "rocuronium": 3600, "vasopressin": 30,
}


@dataclass(frozen=True, slots=True)
class Event:
    family: str
    concept: str
    occurrence: int
    available: int | None
    value: float | None = None
    proxy: bool = False
    rejection: str = ""


def _number(value):
    try:
        result = float(value)
    except (ValueError, TypeError):
        return None
    return result if math.isfinite(result) else None


def _unit(value):
    return re.sub(r"\s+", "", (value or "").casefold()).replace("µ", "u").replace("μ", "u")


@lru_cache(maxsize=None)
def _lab_factor(name, expected, raw):
    if raw == expected:
        return 1.0
    equivalents = {
        "meq/l": {"mmol/l"}, "iu/l": {"u/l", "units/l", "unit/l"},
        "s": {"sec", "seconds", "secs"}, "mmhg": {"mm(hg)", "torr"},
        "k/ul": {"k/mcl", "k/mm3", "10e3/ul", "10^3/ul", "x1000"},
        "ratio": {"none"}, "ph": {"units", "phunits"}, "g/dl": {"gm/dl"},
    }
    if raw in equivalents.get(expected, set()):
        return 1.0
    conversions = {
        ("creatinine", "umol/l"): 1 / 88.4, ("glucose", "mmol/l"): 18.0156,
        ("albumin", "g/l"): 0.1, ("hemoglobin", "g/l"): 0.1, ("lactate", "mg/dl"): 1 / 9.008,
    }
    return conversions.get((name, raw))


@lru_cache(maxsize=None)
def _rate_factor(label, target_unit):
    pieces = re.findall(r"\(([^()]*)\)", label)
    raw = _unit(pieces[-1]) if pieces else ""
    raw = re.sub(r"/hr$", "/hour", raw).replace("unit/", "units/").replace("ug/", "mcg/")
    source, target = RATE_UNIT.fullmatch(raw), RATE_UNIT.fullmatch(target_unit.casefold())
    if not source or not target:
        return None, "infusion_unit_unverified"
    if source[2] != target[2]:
        return None, "infusion_weight_dimension_mismatch"
    if source[1] == target[1]:
        mass_factor = 1.0
    elif source[1] in MASS and target[1] in MASS:
        mass_factor = MASS[source[1]] / MASS[target[1]]
    else:
        return None, "infusion_unit_unverified"
    return mass_factor * (60 if source[3] == "min" else 1), ""


class Mapping:
    def __init__(self, config, source_root):
        self.old = json.loads(OLD_MAPPING.read_text(encoding="utf-8"))
        reference = Path(source_root).parent / "reference"
        sys.path.insert(0, str(reference / "src"))
        try:
            from tbi_event_features.categorical import normalize_ventilator_mode
            from tbi_event_features.contracts import normalize_respiratory_rate
            from tbi_event_features.numeric import RULES
            from tbi_event_features.registry import lookup_concept
        finally:
            sys.path.pop(0)
        self.normalize_ventilator_mode = normalize_ventilator_mode
        self.normalize_respiratory_rate = normalize_respiratory_rate
        self.rules = RULES
        self.vocab = set(config["vocabulary"])
        self.units = {token.split(":", 2)[1]: token.split(":", 2)[2] for token in self.vocab
                      if token.startswith("obs:") and token in config["scaling"]}
        self.lab_names = {name for name, _ in self.old["labs"].values()}
        rates = defaultdict(set)
        with (reference / "contracts" / "TREATMENT_AGENT_CONTRACTS.csv").open(encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f):
                if row["action"] == "rate-update":
                    spec = lookup_concept("inputevents", int(row["itemid"]))
                    if spec:
                        unit = row["canonical_unit"]
                        rates[row["agent_or_product_key"]].add((f"therapy:{spec.concept}:rate:{unit.removesuffix('/hour')}", unit))
        self.rates = {agent: values.pop() for agent, values in rates.items() if len(values) == 1}

    def token(self, name):
        return f"obs:{name}:{self.units[name]}"

    def family(self, token):
        category, name, *_ = token.split(":")
        if category in ("procedure", "therapy"):
            return category
        if name in self.lab_names:
            return "laboratory"
        if name.startswith("gcs_"):
            return "gcs"
        if name.startswith("pupil_"):
            return "pupils"
        if name == "urine_output":
            return "output"
        if name in self.old["respiratory"].values():
            return "respiratory"
        return "vitals"

    def allowed(self, name, value):
        if value is None:
            return False
        if name.startswith("respiratory_rate"):
            return self.normalize_respiratory_rate(value, spontaneous=name.endswith("_spontaneous")) is not None
        rule = self.rules.get(name)
        if rule:
            lower = value >= rule.lower if rule.lower_inclusive else value > rule.lower
            upper = value <= rule.upper if rule.upper_inclusive else value < rule.upper
            return lower and upper
        if name.startswith("temperature_"):
            return 25 <= value <= 45
        if name == "fio2":
            return 20 <= value <= 100
        if name == "urine_output":
            return value >= 0
        raise ValueError(f"No numeric rule for {name}")

    def numeric(self, name, value, obs, available, proxy=False, rejection=""):
        token = self.token(name)
        if not rejection and not self.allowed(name, value):
            rejection = "invalid_numeric_value" if value is None else "numeric_value_out_of_range"
        return Event(self.family(token), token, obs, available, value, proxy, rejection)

    def lab(self, row, obs, available):
        name, expected_type = self.old["labs"][row["name"]]
        raw = (row["raw_value"] or "").strip()
        text_value = _number(raw)
        value = _number(row["value"])
        units = {_unit(row["system_unit"]), _unit(row["interface_unit"])} - {""}
        factors = {_lab_factor(name, _unit(self.units[name]), unit) for unit in units}
        if not units and name in ("ph", "inr"):
            factors = {1.0}
        if row["lab_type"] != expected_type:
            return self.numeric(name, None, obs, available, rejection="lab_type_or_specimen_not_verified")
        if len(factors) != 1 or None in factors:
            return self.numeric(name, None, obs, available, rejection="lab_unit_missing_or_conflicting")
        if value is not None and raw and (text_value is None or not math.isclose(value, text_value, abs_tol=5e-5, rel_tol=1e-8)):
            return self.numeric(name, None, obs, available, rejection="lab_text_numeric_conflict")
        value = value if value is not None else text_value
        return self.numeric(name, value * next(iter(factors)) if value is not None else None, obs, available)

    def possibilities(self):
        strict = {self.token(name) for name in self.lab_names | set(self.old["nurse"].values())
                  | {name for name, _ in self.old["gcs"].values()} | {"urine_output"}}
        strict.update(self.token(name) for label, name in self.old["respiratory"].items()
                      if name != "ventilator_mode" and not label.endswith("|PEEP/CPAP"))
        strict.update(k for k in self.vocab if k.startswith(("obs:pupil_", "obs:ventilator_mode:")))
        proxy = {self.token(name) for name in set(VITAL_FIELDS.values()) | {"peep"}}
        proxy.update(k for k, _ in self.rates.values())
        proxy.update({"therapy:transfusion_any:dose:mL", "procedure:invasive_ventilation_order:start",
                      "procedure:invasive_ventilation_order:stop"})
        return strict, proxy

    def from_row(self, source, row, offset, unassessable, airways):
        if source == "ventilation":
            for action in ("start", "stop"):
                minute = row[action]
                if minute is None or not 0 <= minute <= row["through"]:
                    continue
                token = f"procedure:invasive_ventilation_order:{action}"
                bad_stop = action == "stop" and (minute == 0 or row["start"] is None or minute <= row["start"])
                entry = None if row["available"] is None else offset + row["available"] * 60
                yield Event("procedure", token, offset + minute * 60, entry,
                            proxy=True, rejection="ventilation_stop_not_verified" if bad_stop else "")
            return

        obs = offset + row["obs"] * 60
        available = None if row["available"] is None else offset + row["available"] * 60
        if source == "lab":
            yield self.lab(row, obs, available)
        elif source == "nurse":
            name = self.old["nurse"].get("|".join(row[field] or "" for field in ("category", "label", "name")))
            component = self.old["gcs"].get(row["name"]) if row["label"] == "Glasgow coma score" else None
            value = _number(row["raw_value"])
            rejection = ""
            extra = is_extra_nurse_row(row)
            if extra and row["label"] in EXTRA_NURSE_GCS:
                component = EXTRA_NURSE_GCS[row["label"]]
                value, rejection = extra_gcs_value(row["raw_value"], *component)
            elif extra:
                name = EXTRA_NURSE_VITALS[row["label"]]
                if name == "spo2":
                    value = _number((row["raw_value"] or "").strip().removesuffix("%").strip())
            if component:
                name = component[0]
                key = (row["stay"], row["obs"], row["available"])
                marks = unassessable.get(key, set())
                if row["name"] in marks or "total" in marks or name in marks or (
                        extra and GCS_UNASSESSABLE.search(row["raw_value"] or "")):
                    rejection = "gcs_unassessable"
                elif value is not None and not value.is_integer():
                    rejection = "gcs_noninteger"
                elif name == "gcs_verbal" and value == 1 and row["available"] is not None and any(
                    entry <= row["available"] and start <= row["obs"] < end
                    for entry, start, end in airways.get(row["stay"], [])
                ):
                    rejection = "gcs_verbal_airway"
            if name:
                if name == "temperature_f" and value is not None:
                    value = (value - 32) * 5 / 9
                yield self.numeric(name, value, obs, available, rejection=rejection)
            elif row["label"] != "Glasgow coma score":
                yield Event("vitals", "", obs, available, rejection="chart_label_unmapped")
        elif source == "pupils":
            state = PUPIL_STATES.get((row["raw_value"] or "").strip().casefold())
            token = f"obs:pupil_{row['side']}:{state}" if state else ""
            yield Event("pupils", token, obs, available, rejection="pupil_state_unmapped" if not state else "")
        elif source == "respiratory":
            name = self.old["respiratory"][row["name"]]
            raw = (row["raw_value"] or "").strip()
            if name == "ventilator_mode":
                mode = self.normalize_ventilator_mode(raw) or VENT_MODES.get(raw.casefold())
                token = f"obs:ventilator_mode:{mode}" if mode else ""
                yield Event("respiratory", token, obs, available,
                            rejection="ventilator_mode_unmapped" if not mode else "")
            else:
                value = _number(raw.removesuffix("%").strip())
                percent = raw.endswith("%") or bool(re.search(r"%|percentage", row["name"], re.I))
                rejection = ""
                if name == "fio2" and value is not None and 0.2 <= value <= 1:
                    if percent:
                        rejection = "fio2_fraction_in_percent_channel"
                    else:
                        value *= 100
                yield self.numeric(name, value, obs, available, proxy=row["name"].endswith("|PEEP/CPAP"),
                                   rejection=rejection)
        elif source == "io":
            value = _number(row["value"])
            if self.old["io_paths"][row["name"]] == "urine_output":
                yield self.numeric("urine_output", value, obs, available)
            else:
                yield Event("therapy", "therapy:transfusion_any:dose:mL", obs, available, value, proxy=True,
                            rejection="invalid_transfusion_volume" if value is None or value <= 0 else "")
        elif source == "infusion":
            agent = self.old["infusions"][row["name"]]
            target = self.rates.get(agent)
            if target is None:
                yield Event("therapy", "", obs, available, proxy=True, rejection="no_matching_frozen_rate")
                return
            token, unit = target
            factor, rejection = _rate_factor(row["name"], unit)
            value = _number(row["value"])
            if not rejection and (value is None or value <= 0):
                rejection = "no_positive_documented_drug_rate"
            if not rejection and "/kg/" in unit:
                weight = _number(row["weight"])
                if weight is None or not 25 <= weight <= 350:
                    rejection = "infusion_weight_unverified"
            if not rejection:
                value *= factor
                if not math.isfinite(value) or value > RATE_MAX.get(agent, math.inf):
                    rejection = "infusion_rate_out_of_range"
            yield Event("therapy", token, obs, available, value, proxy=True, rejection=rejection)
        else:
            sbp, dbp, mean = (_number(row.get(field)) for field in ("sbp", "dbp", "map"))
            reversed_pressure = sbp is not None and dbp is not None and sbp < dbp
            inconsistent_mean = (sbp is not None and dbp is not None and mean is not None
                                 and not dbp - 2 <= mean <= sbp + 2)
            for field, name in VITAL_FIELDS.items():
                if row.get(field) is None:
                    continue
                invalid_pressure = (field in ("sbp", "dbp", "map") and reversed_pressure
                                    or field == "map" and inconsistent_mean)
                yield self.numeric(name, _number(row[field]), obs, available, proxy=True,
                                   rejection="inconsistent_monitor_pressure" if invalid_pressure else "")


def _batch_events(connection, patients, mapping):
    stays = {}
    for i, patient in enumerate(patients):
        ids = patient["episode_stay_ids"]
        begins = patient["episode_start_s"]
        ends = patient["episode_end_s"]
        if not ids or not len(ids) == len(begins) == len(ends) or begins[0] != 0:
            raise ValueError("Invalid eICU ICU episode segments")
        horizon = max(patient["_eligible_hours"]) * 3600
        for stay, begin, end in zip(ids, begins, ends, strict=True):
            if begin > horizon:
                continue
            if stay in stays or begin > end or begin < 0:
                raise ValueError("Duplicate or invalid eICU stay in episode scope")
            stays[stay] = (i, begin, (min(horizon, end) - begin) // 60)
    params = dict(stays=list(stays), through=[s[2] for s in stays.values()])
    for group in ("labs", "respiratory", "io_paths", "infusions"):
        params[group] = list(mapping.old[group])
    events = [[] for _ in patients]
    airways = defaultdict(list)
    unassessable = defaultdict(set)
    for source in ("ventilation", "nurse", "lab", "pupils", "respiratory", "io", "infusion", "periodic", "aperiodic"):
        with connection.cursor(name=f"coverage_{source}", row_factory=dict_row) as cursor:
            cursor.itersize = 4000
            cursor.execute(SCOPE + QUERIES[source], params)
            # Examine GCS textual annotations before accepting numeric components.
            rows = cursor
            if source == "nurse":
                rows = list(cursor)
                for row in rows:
                    if row["label"] != "Glasgow coma score" or not GCS_UNASSESSABLE.search(row["raw_value"] or ""):
                        continue
                    name = row["name"]
                    if name in mapping.old["gcs"] or name in ("GCS Total", "Total", "Glasgow coma score"):
                        key = (row["stay"], row["obs"], row["available"])
                        unassessable[key].add(name if name in mapping.old["gcs"] else "total")
            for row in rows:
                if source == "ventilation" and row["airway"] in AIRWAY and row["start"] is not None:
                    start, end, entered = row["start"], row["stop"], row["available"]
                    if entered is not None and 0 <= start <= entered:
                        airways[row["stay"]].append((entered, start, end if end is not None and end > start else math.inf))
                person, offset, _ = stays[row["stay"]]
                events[person].extend(mapping.from_row(source, row, offset, unassessable, airways))
    return events


def _deduplicate(events, on_conflict=None):
    final = {}
    conflicts = defaultdict(list)
    for event in events:
        if event.family in ("laboratory", "gcs", "pupils"):
            key = (event.concept.rsplit(":", 1)[0], event.occurrence, event.available)
            conflicts[key].append(event)
            continue
        if event.family == "procedure" and event.proxy:
            # Respiratory care can repeatedly chart the same intervention time.
            key = (event.concept, event.occurrence)
            if key not in final or event.available < final[key].available:
                final[key] = event
            continue
        key = (event.concept, event.occurrence, event.available, event.value)
        if key not in final or final[key].proxy:
            final[key] = event

    reasons = Counter()
    for key, group in conflicts.items():
        if group[0].family == "pupils":
            conflict = len({e.concept for e in group}) > 1
            first = group[0]
        else:
            first = min(group, key=lambda e: e.value)
            tolerance = 5e-5 if first.family == "laboratory" else 0
            conflict = max(e.value for e in group) - first.value > tolerance
        if conflict:
            reasons[(first.family, "same_clock_conflicting_measurements")] += len(group)
            if on_conflict is not None:
                on_conflict(first)
        else:
            final[key] = first
    return list(final.values()), reasons


@dataclass
class Counts:
    patients: list = field(default_factory=lambda: [0] * 5)
    rows: list = field(default_factory=lambda: [0] * 4)
    histogram: Counter = field(default_factory=Counter)

    def add(self, current):
        for stage, count in enumerate(current[:4]):
            self.rows[stage] += count
        for stage, count in enumerate(current):
            self.patients[stage] += bool(count)
        if current[3]:
            self.histogram[current[3]] += 1


def _event_groups(event):
    groups = [("all", "", ""), ("family", event.family, "")]
    if event.concept:
        groups.append(("concept", event.family, event.concept))
    return groups


def _evaluate(events, h, mapping, include_proxy):
    cutoff = h * 3600
    counts = defaultdict(lambda: [0] * 5)
    reasons = Counter()
    mappable = []
    for event in events:
        if event.occurrence > cutoff or event.proxy and not include_proxy:
            continue
        groups = _event_groups(event)
        for group in groups:
            counts[group][0] += 1
        if event.available is None or event.available < event.occurrence or event.available > cutoff:
            if event.available is None:
                reason = "missing_entry_time"
            elif event.available < event.occurrence:
                reason = "entry_before_occurrence"
            else:
                reason = "available_after_landmark"
            reasons[(event.family, reason)] += 1
            continue
        for group in groups:
            counts[group][1] += 1
        if event.rejection or event.concept not in mapping.vocab:
            reasons[(event.family, event.rejection or "outside_frozen_vocabulary")] += 1
            continue
        for group in groups:
            counts[group][2] += 1
        mappable.append(event)

    final, conflicts = _deduplicate(mappable)
    reasons.update(conflicts)
    for event in final:
        for group in _event_groups(event):
            counts[group][3] += 1
            counts[group][4] += event.value is not None
    for family, n in Counter(e.family for e in mappable).items():
        n -= counts[("family", family, "")][3] + conflicts[(family, "same_clock_conflicting_measurements")]
        if n:
            if n < 0:
                raise ValueError("Invalid eICU event retention accounting")
            reasons[(family, "duplicate_or_repeated_charting")] += n
    return counts, reasons


def _quantile(histogram, population, p):
    if not population:
        return None
    rank = (population - 1) * p
    a, b = math.floor(rank), math.ceil(rank)
    at = population - sum(histogram.values())
    low = 0 if a < at else None
    high = 0 if b < at else None
    for value, size in sorted(histogram.items()):
        at += size
        if low is None and a < at:
            low = value
        if high is None and b < at:
            high = value
            break
    return round(low + (rank - a) * (high - low), 5)


def _coverage_row(scope, hospital, h, mode, group, count, eligible, strict, proxy):
    level, family, concept = group
    status = ""
    if level == "concept":
        if concept in strict:
            status = "strict_mapping_defined"
        elif concept in proxy:
            status = "proxy_only"
        else:
            status = "no_verified_source_mapping"
    raw, clock, mapped, retained, numeric = count.patients
    return {
        "scope": scope, "hospital_id": hospital, "landmark_h": h, "level": level,
        "event_family": family, "concept": concept, "mapping_set": mode, "mapping_status": status,
        "eligible_patients": eligible, "raw_candidate_patients": raw, "valid_clock_patients": clock,
        "mappable_patients": mapped, "retained_patients": retained, "patients_with_numeric_events": numeric,
        "raw_candidate_rows": count.rows[0], "valid_clock_rows": count.rows[1], "mappable_rows": count.rows[2],
        "retained_events": count.rows[3], "retained_patient_pct": round(100 * retained / eligible, 5) if eligible else None,
        "empty_prefix_patients": eligible - retained,
        "retained_events_p50": _quantile(count.histogram, eligible, 0.5),
        "retained_events_p95": _quantile(count.histogram, eligible, 0.95),
    }


def audit_events(connect, patients, config, source_root):
    """Return aggregate coverage rows. Patient identities and event values stay in memory."""
    mapping = Mapping(config, source_root)
    stats = defaultdict(Counts)
    eligibility = Counter()
    rejections = Counter()
    with connect("eicu") as connection:
        with connection.cursor() as cursor:
            cursor.execute("SELECT current_database(), current_setting('transaction_read_only')")
            if cursor.fetchone() != ("eicu", "on"):
                raise RuntimeError("eICU coverage requires the expected read-only local database")
        for batch_start in range(0, len(patients), 125):
            batch = patients[batch_start:batch_start + 125]
            for patient, events in zip(batch, _batch_events(connection, batch, mapping), strict=True):
                for h in patient["_eligible_hours"]:
                    hospital = patient["hospital_id"]
                    eligibility[(h, "overall", "")] += 1
                    eligibility[(h, "hospital", hospital)] += 1
                    for mode, include_proxy in (("strict", False), ("including_proxy", True)):
                        current, reasons = _evaluate(events, h, mapping, include_proxy)
                        for group, counts in current.items():
                            stats[(h, mode, "overall", "", group)].add(counts)
                            if group[0] != "concept":
                                stats[(h, mode, "hospital", hospital, group)].add(counts)
                        for (family, reason), n in reasons.items():
                            rejections[(h, mode, family, reason)] += n

    strict, proxy = mapping.possibilities()
    overall_groups = [("all", "", ""), *(("family", fam, "") for fam in FAMILIES)]
    concepts = [("concept", mapping.family(token), token) for token in sorted(mapping.vocab)]
    for h in HOURS:
        hospitals = sorted(hospital for hour, scope, hospital in eligibility if hour == h and scope == "hospital")
        for mode in ("strict", "including_proxy"):
            for scope, hospital, groups in [("overall", "", overall_groups + concepts),
                                            *(("hospital", site, overall_groups) for site in hospitals)]:
                eligible = eligibility[(h, scope, hospital)]
                for group in groups:
                    count = stats.get((h, mode, scope, hospital, group), Counts())
                    yield _coverage_row(scope, hospital, h, mode, group, count, eligible, strict, proxy)
    for (h, mode, family, reason), n in sorted(rejections.items()):
        yield {"scope": "overall", "hospital_id": "", "landmark_h": h, "level": "rejection",
               "event_family": family, "concept": "", "mapping_set": mode,
               "eligible_patients": eligibility[(h, "overall", "")], "reason": reason, "rejected_rows": n}
