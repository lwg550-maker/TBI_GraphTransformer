"""Map eICU source rows to the frozen MIMIC vocabulary with two event clocks."""
from collections import Counter

import numpy as np
import pandas as pd
import eicu_events as old
from source_mapping import APERIODIC, NURSE, PERIODIC

PRESSORS = {"norepinephrine","epinephrine","dopamine","phenylephrine","vasopressin"}
OSMOTIC = {"mannitol","hypertonic_saline_3_percent"}
BLOOD = {"packed_red_blood_cells","fresh_frozen_plasma","platelets"}


def _events(frame, name, time, value, numeric, unit=""):
    occurrence = frame["obs"] if "obs" in frame else time
    return pd.DataFrame({
        "stay": frame["stay"].to_numpy("int32"),
        "occurred": np.asarray(occurrence, dtype="int32"),
        "available": np.asarray(time, dtype="int32"),
        "minute": np.asarray(time, dtype="int32"),
        "concept": name,
        "value": np.asarray(value, dtype="float64"),
        "continuous": numeric, "unit": unit,
    })


def numeric(frame, concept, *, val, when, unit=None):
    return _events(frame, concept, when, val, True, unit or old.BOUNDS[concept][-1])


def event(frame, concept, when):
    return _events(frame, concept, when, 1., False)


def monitored(raw, quality):
    channels = []
    for family, mapping in (("periodic", PERIODIC), ("aperiodic", APERIODIC)):
        table = raw[family]
        conflicts = old.pressure_conflicts(table, quality, family)
        for field, concept in mapping.items():
            value = old.numbers(table[field])
            mask = old.within(concept, value)
            if field in conflicts:
                mask &= ~conflicts[field]
            selected = table.loc[mask, ["stay","obs"]]
            channels.append(numeric(selected, concept, val=value[mask], when=selected.obs))
    table = raw["nurse"]
    for (category,label,field), concept in NURSE.items():
        rows = table[table.category.eq(category) & table.label.eq(label) & table.name.eq(field)]
        values = old.numbers(rows.raw_value)
        if concept == "temperature_f":
            values = (values - 32) * 5 / 9
        valid = old.within(concept, values)
        rows = rows[valid]
        channels.append(numeric(rows, concept, val=values[valid], when=old.visible(rows)))
    return old.block(channels)


def respiratory(frame, mapping, quality):
    pieces = []
    for concept, rows in frame.groupby((frame.category+"|"+frame.label).map(mapping["respiratory"]),sort=False):
        if concept == "ventilator_mode":
            mode = rows.raw_value.fillna("").map(old.mode)
            selected = rows[mode.notna()]
            pieces.append(event(selected, "ventilator_mode::"+mode[mode.notna()].to_numpy(), old.visible(selected)))
            continue
        raw = rows.raw_value
        if concept == "fio2":
            explicit = raw.str.contains(r"%\s*$",na=False) | rows.label.str.contains("%|percentage",case=False,na=False)
            val = old.numbers(raw.str.replace(r"%\s*$","",regex=True))
            val = val.mask(val.between(.2,1) & ~explicit, val*100)
        else:
            val = old.numbers(raw)
        valid = old.within(concept,val)
        quality["respiratory.implausible_"+concept] += int((val.notna() & ~valid).sum())
        selected = rows[valid]
        pieces.append(numeric(selected,concept,val=val[valid],when=old.visible(selected)))
    return old.block(pieces)


def ventilation(frame, caps, quality):
    bound = frame.stay.map(caps)
    pieces = []
    for action, column in (("start","start_min"),("stop","stop_min")):
        moment = frame[column]
        valid = moment.ge(0) & moment.le(bound)
        if action == "stop":
            valid &= moment.gt(0) & frame.start_min.notna() & moment.gt(frame.start_min)
            quality["ventilation.zero_stop"] += int(moment.eq(0).sum())
        rows = frame.loc[valid,["stay","available",column]].rename(columns={column:"obs"})
        available = old.visible(rows)
        keep = available.le(rows.stay.map(caps))
        tokens = event(rows[keep],"invasive_ventilation_order::"+action,available[keep])
        pieces.append(tokens.sort_values("available",kind="stable").drop_duplicates(["stay","occurred"]))
    return old.block(pieces)


def therapeutic_marker(frame, vocabulary):
    channels = []
    groups = {"vasopressor":"vasopressor_any", "osmotherapy":"osmotherapy_any", "transfusion":"transfusion_any"}
    for family, rows in frame.groupby("family", sort=False):
        for action in ("start","stop"):
            key = "therapy:"+groups[family]+":"+action
            if key not in vocabulary:
                continue
            # An order prospectively entered for a future time enters the
            # event stream only when its scheduled transition is reached.
            view = rows[rows.recorded.notna() & rows.start.notna() & rows[action].notna()
                        & (rows[action] >= 0) & ((rows.stop > rows.start) if action == "stop"
                                                  else (rows.stop.isna() | (rows.stop >= rows.start)))]
            if view.empty:
                continue
            ready = view.rename(columns={action:"obs"})
            tokens = event(ready,key,np.maximum(ready.obs,ready.recorded))
            channels.append(tokens)
    return old.block(channels)


def concept_map(key, unit, numeric_value, clinical):
    if key in clinical:
        return clinical[key], numeric_value
    if key.startswith("gcs_") and "::" in key:
        name, score = key.split("::")
        return clinical[name], float(score)
    if key.startswith(("pupil_", "ventilator_mode::")):
        return "obs:"+key.replace("::",":"), np.nan
    if key.startswith("invasive_ventilation_order::"):
        return "procedure:"+key.replace("::",":"), np.nan
    if "::" not in key:
        return clinical.get(key), numeric_value
    agent, action = key.split("::")
    family = ("vasopressor_any" if agent in PRESSORS else "osmotherapy_any" if agent in OSMOTIC
              else "transfusion_any" if agent in BLOOD else "benzodiazepine" if agent in {"midazolam","lorazepam"}
              else "opioid_any" if agent in {"fentanyl","hydromorphone","morphine"}
              else "nmb_any" if agent in {"cisatracurium","rocuronium","vecuronium","atracurium","pancuronium"}
              else agent)
    prefix = "therapy:"+family+":"
    if action == "bolus" and agent in BLOOD:
        return prefix+"dose:mL", numeric_value
    if action == "admin_unquantified":
        return prefix+"dose_unquantified", np.nan
    if action == "rate-update":
        if unit.startswith("mL/") and agent in OSMOTIC:
            return prefix+"rate:mL", numeric_value
        if unit.endswith("/hour"):
            base = unit.removesuffix("/hour")
            return prefix+"rate:"+base, numeric_value
    return None, np.nan


def osmotic_record(frame, mapping):
    kind = frame.name.map(mapping["infusions"])
    rows = frame[kind.isin(OSMOTIC)]
    volume = old.numbers(rows.volume_rate)
    drug = old.numbers(rows.drug_rate)
    in_volume_units = rows.name.str.contains(r"\(\s*ml\s*/\s*(?:hr|h|hour)\s*\)$",case=False,na=False)
    rate = drug.where(in_volume_units & drug.gt(0),volume)
    positive = drug.gt(0) | volume.gt(0)
    dose = rows[positive].assign(available=rows.loc[positive,"obs"])
    finite = np.isfinite(rate) & rate.gt(0)
    numeric_rows = rows[finite]
    tokens = numeric(numeric_rows,"therapy:osmotherapy_any:rate:mL",val=rate[finite],
                     when=numeric_rows.obs,unit="mL/h")
    return dose[["stay","obs","available"]], tokens


def first_actual_records(raw,mapping):
    io=raw["io"]
    transfusion=io[io.path.map(mapping["io_paths"]).str.endswith("::bolus",na=False) & io.value.gt(0)]
    osmotic, rates=osmotic_record(raw["infusion"],mapping)
    first={}
    for family,rows in (("transfusion",transfusion),("osmotherapy",osmotic)):
        view=rows[["stay","obs","available"]].copy()
        view["available"]=old.visible(view)
        unique=view.sort_values(["obs","available"],kind="stable").drop_duplicates("stay")
        for stay,occ,available in unique.itertuples(index=False,name=None):
            first.setdefault(int(stay),{})[family]=(int(occ),int(available))
    return first,rates


def convert(raw, caps, mapping, orders, vocab):
    # Keep the reviewed value/unit checks for the extraction sources. Convert
    # only the output representation here, retaining both original clocks.
    old.make_event, old.make_numeric = event, numeric
    quality = Counter()
    actual, osmotic_rates = first_actual_records(raw,mapping)
    pieces = [
        monitored(raw,quality), old.labs(raw["lab"],mapping,quality),
        old.gcs(raw["nurse"],raw["ventilation"],quality), old.pupils(raw["pupils"]),
        respiratory(raw["respiratory"],mapping,quality), ventilation(raw["ventilation"],caps,quality),
        old.infusion(raw["infusion"],mapping,quality), old.io(raw["io"],mapping), osmotic_rates,
        therapeutic_marker(orders,vocab),
    ]
    merged = old.block([part for part in pieces if not part.empty])
    if merged.empty:
        return pd.DataFrame(columns=["stay","obs","available","concept","value"]), quality, actual
    names = {v.split(":",2)[1]:v for v in vocab if v.startswith("obs:") and v.count(":")==2
             and not v.startswith(("obs:pupil_", "obs:ventilator_mode:"))}
    frames = []
    for (key,unit), rows in merged.groupby(["concept","unit"],sort=False):
        canonical,dummy = (key,1.) if key in vocab else concept_map(key,unit,1.,names)
        if canonical not in vocab:
            quality["unmapped_concept_"+str(key)] += len(rows)
            continue
        rows = rows[["stay","occurred","available","value"]].rename(columns={"occurred":"obs"}).copy()
        rows["concept"] = vocab[canonical]
        if "::" in key and key.startswith("gcs_"):
            rows["value"] = dummy
        elif np.isnan(dummy) or key.startswith("therapy:") and key.endswith((":start",":stop")):
            rows["value"] = np.nan
        ends = rows.stay.map(caps)
        rows = rows[(rows.obs>=0) & (rows.obs<=ends) & (rows.available<=ends) & (rows.available>=rows.obs)]
        frames.append(rows)
    if not frames:
        return pd.DataFrame(columns=["stay","obs","available","concept","value"]), quality, actual
    ready = (pd.concat(frames,ignore_index=True).drop_duplicates()
             .sort_values(["stay","obs","available","concept","value"],kind="stable",ignore_index=True))
    return ready, quality, actual
