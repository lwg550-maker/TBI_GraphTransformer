
"""Explicit mapping from the locally verified eICU table vocabulary to the source encoder's concepts."""
import re
from collections import defaultdict
import pandas as pd
from prepare_landmarks import ROOT, DATA, digest, write_json
from tbi_event_features.treatment_contract import TREATMENT_AGENT_CONTRACT_ROWS

LABS = {
    "creatinine": ("creatinine", 1), "bun": ("bun", 1), "glucose": ("glucose", 1),
    "sodium": ("sodium", 1), "potassium": ("potassium", 1), "chloride": ("chloride", 1),
    "bicarbonate": ("bicarbonate", 1), "calcium": ("calcium", 1), "magnesium": ("magnesium", 1),
    "phosphate": ("phosphate", 1), "anion gap": ("anion_gap", 1),
    "albumin": ("albumin", 1), "total bilirubin": ("bilirubin_total", 1),
    "ast (sgot)": ("ast", 1), "alt (sgpt)": ("alt", 1), "lactate": ("lactate", 1),
    "hct": ("hematocrit", 3), "hgb": ("hemoglobin", 3), "platelets x 1000": ("platelet", 3),
    "wbc x 1000": ("wbc", 3), "ptt": ("aptt", 3), "pt - inr": ("inr", 3),
    "pao2": ("pao2", 7), "paco2": ("paco2", 7), "ph": ("ph", 7)
}
PERIODIC = {"temperature": "temperature_c", "hr": "heart_rate", "spo2": "spo2", "rr": "respiratory_rate",
            "sbp": "sbp", "dbp": "dbp", "map": "map"}
APERIODIC = {"sbp": "sbp", "dbp": "dbp", "map": "map"}
NURSE = {
    ("Vital Signs", "Heart Rate", "Heart Rate"): "heart_rate",
    ("Vital Signs", "Respiratory Rate", "Respiratory Rate"): "respiratory_rate",
    ("Vital Signs", "O2 Saturation", "O2 Saturation"): "spo2",
    ("Other Vital Signs and Infusions", "Arterial Line MAP (mmHg)", "Value"): "map",
    ("Vital Signs", "Temperature", "Temperature (C)"): "temperature_c",
    ("Vital Signs", "Temperature", "Temperature (F)"): "temperature_f",
    **{("Vital Signs", method, method + " " + kind): key
       for method in ("Invasive BP", "Non-Invasive BP")
       for kind, key in (("Systolic", "sbp"), ("Diastolic", "dbp"), ("Mean", "map"))}
}
GCS = {"Eyes": ("gcs_eye", 4), "Verbal": ("gcs_verbal", 5), "Motor": ("gcs_motor", 6)}
RESP = {
    ("respFlowSettings", "FiO2"): "fio2",
    ("respFlowCareData", "FiO2"): "fio2",
    ("respFlowCareData", "FIO2 (%)"): "fio2",
    ("respFlowCareData", "Set Fraction of Inspired Oxygen (FIO2)"): "fio2",
    ("respFlowCareData", "O2 Percentage"): "fio2",
    ("respFlowSettings", "PEEP"): "peep",
    ("respFlowSettings", "PEEP/CPAP"): "peep",
    ("respFlowSettings", "Tidal Volume (set)"): "tidal_volume",
    ("respFlowPtVentData", "Exhaled TV (machine)"): "tidal_volume",
    ("respFlowPtVentData", "Exhaled TV (patient)"): "tidal_volume",
    ("respFlowCareData", "Tidal Volume Observed (VT)"): "tidal_volume",
    ("respFlowCareData", "Exhaled Vt"): "tidal_volume",
    ("respFlowPtVentData", "Total RR"): "respiratory_rate_total",
    ("respFlowCareData", "Resp Rate Total"): "respiratory_rate_total",
    ("respFlowCareData", "RR Spont"): "respiratory_rate_spontaneous",
    ("respFlowCareData", "Adult Con Pt/Vent Spont Rate"): "respiratory_rate_spontaneous",
    ("respFlowCareData", "Mechanical Ventilator Mode"): "ventilator_mode",
    ("respFlowCareData", "Ventilator Support Mode"): "ventilator_mode",
}
RATES = {r.agent_or_product_key: r.canonical_unit for r in TREATMENT_AGENT_CONTRACT_ROWS if r.action == "rate-update"}
AGENTS = {r.agent_or_product_key for r in TREATMENT_AGENT_CONTRACT_ROWS}
ALIASES = {"levophed":"norepinephrine", "neosynephrine":"phenylephrine", "neo-synephrine":"phenylephrine",
           "precedex":"dexmedetomidine", "diprivan":"propofol", "versed":"midazolam", "sublimaze":"fentanyl",
           "nimbex":"cisatracurium", "zemuron":"rocuronium", "norcuron":"vecuronium", "ativan":"lorazepam",
           "hydromorphone":"hydromorphone", "dilaudid":"hydromorphone"}

def mapped_agents(name):
    key = name.casefold()
    hits = {agent for agent in AGENTS if re.search(r"\b" + re.escape(agent) + r"\b", key)}
    hits.update(agent for alias, agent in ALIASES.items() if re.search(r"\b" + re.escape(alias) + r"\b", key))
    return next(iter(hits)) if len(hits) == 1 else None

def io_concept(path, label):
    location, what = path.casefold(), label.casefold().strip()
    if "|output (ml)|" in location:
        if re.search(r"stool|fecal|count|occurrence|incontinen|irrigat|total|residual", what):
            return None
        if re.search(r"urine|urinary|foley|nephrostom|urostom|void|condom cath|straight cath", what):
            return "urine_output"
    if "|blood products (ml)|" in location:
        if re.search(r"\bprbcs?\b|packed red|packed rbcs?|transfuse red blood", what):
            return "packed_red_blood_cells::bolus"
        if re.search(r"\bffp\b|fresh frozen plasma|transfuse plasma", what):
            return "fresh_frozen_plasma::bolus"
        if re.search(r"\bplatelets\b|platelet pheresis", what):
            return "platelets::bolus"
    return None

def create_contract():
    catalogs = ROOT / "reports"
    sources = ("lab", "respiratorycharting", "infusiondrug", "urine_blood", "respiratorycare",
               "pupils", "respiratorymode")
    frames = {s: pd.read_csv(catalogs / f"catalog_{s}.csv", keep_default_na=False) for s in sources}
    labs = sorted({n for n,t in zip(frames["lab"].name, frames["lab"].lab_type) if n in LABS and LABS[n][1] == t})
    resp = {"|".join([c,l]): RESP[c,l] for c,l in zip(frames["respiratorycharting"].category,
                    frames["respiratorycharting"].label) if (c,l) in RESP}
    infusions = {n: agent for n in frames["infusiondrug"].name.unique() if (agent := mapped_agents(n))}
    io = {p: concept for p,l in zip(frames["urine_blood"].cellpath, frames["urine_blood"].celllabel)
          if (concept := io_concept(p,l))}
    expected = {"creatinine","paco2","hgb","bicarbonate","platelets x 1000"}
    if not expected <= set(labs) or not {"propofol","norepinephrine"} <= set(infusions.values()) or not resp or not io:
        raise ValueError("Local vocabulary omits required concepts")
    maps = {"labs": {n: list(LABS[n]) for n in labs}, "respiratory": dict(sorted(resp.items())),
            "infusions": dict(sorted(infusions.items())), "io_paths": dict(sorted(io.items())),
            "nurse": {"|".join(k):v for k,v in NURSE.items()}, "gcs": GCS, "rate_units": RATES,
            "catalog_hashes": {s:digest(catalogs / f"catalog_{s}.csv") for s in sources}}
    write_json(DATA / "mapping.json", maps)
    rows = [(table, name, value[0] if isinstance(value, (list,tuple)) else value)
            for table in ("labs","respiratory","infusions","io_paths","nurse","gcs")
            for name,value in maps[table].items()]
    pd.DataFrame(rows, columns=["source_family","source_label","model_concept"]).to_csv(ROOT / "reports/concept_mapping.csv",index=False)
    return maps
