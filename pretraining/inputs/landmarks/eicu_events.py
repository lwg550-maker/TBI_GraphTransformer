
"""Convert eICU raw rows to the 72h source model's concept, value and visible-time tokens."""
from collections import Counter
from functools import lru_cache
import re
import numpy as np
import pandas as pd

from source_mapping import APERIODIC, PERIODIC, GCS, LABS, NURSE, RATES
from tbi_event_features.categorical import normalize_ventilator_mode
from tbi_event_features.numeric import RULES

BOUNDS = {
    **{k:(r.lower,r.upper,r.lower_inclusive,r.upper_inclusive,r.canonical_unit) for k,r in RULES.items()},
    "temperature_c": (25.,45.,True,True,"°C"), "temperature_f": (25.,45.,True,True,"°C"),
    "respiratory_rate": (1.,80.,True,True,"/min"), "respiratory_rate_total": (1.,80.,True,True,"/min"),
    "respiratory_rate_spontaneous": (0.,80.,True,True,"/min"), "fio2": (20.,100.,True,True,"%"),
    "hematocrit": (0.,100.,False,True,"%"),
    "urine_output": (0.,None,True,True,"mL"),
}
MODE = {"ac/cmv":"controlled_assist","a/c":"controlled_assist","apv":"controlled_assist",
        "spontaneous":"spontaneous_support","ps":"spontaneous_support","simv":"mixed_support",
        "simv+":"mixed_support","pressure control":"controlled_assist"}
PUPIL = {"react to light":"reactive","reactive":"reactive","brisk":"reactive","sluggish":"reactive",
         "non-reactive to light":"nonreactive","non-reactive":"nonreactive","nonreactive":"nonreactive","fixed":"nonreactive"}
INCOMPATIBLE = re.compile(r"unable to score|not (?:assessed|test(?:able|ed))|intubat|ett|sedat|paraly",re.I)
RATE = re.compile(r"^(mcg|mg|g|units|ml)/(kg/)?(min|hour)$")
MASS = {"mcg":1., "mg":1000., "g":1e6}
MULT = {"hour":1., "min":60.}
# Broad plausibility limits in the canonical rate units. A rejected quantity still
# produces an administration marker when the source records a positive rate.
RATE_MAX = {
    "cisatracurium":3., "dexmedetomidine":5., "dopamine":6000.,
    "epinephrine":600., "fentanyl":2000., "midazolam":250.,
    "norepinephrine":600., "phenylephrine":3000., "propofol":12000.,
    "rocuronium":3600., "vasopressin":30.,
}
ENDOTRACHEAL = {"Oral ETT","Nasal ETT","Double-Lumen Tube"}

def numbers(x):
    return pd.to_numeric(x, errors="coerce").astype("float64")

def unit_key(raw):
    return re.sub(r"\s+","",raw.casefold()).replace("μ","u").replace("µ","u")

def within(concept, values):
    low, high, include_low, include_high, _ = BOUNDS[concept]
    out = np.isfinite(values)
    if low is not None:
        out &= values.ge(low) if include_low else values.gt(low)
    if high is not None:
        out &= values.le(high) if include_high else values.lt(high)
    return out

def visible(f):
    if "available" not in f:
        return f["obs"].astype("int32")
    if f[["obs","available"]].isna().any().any():
        raise ValueError("An input event has an absent availability clock")
    return f[["obs","available"]].max(axis=1).astype("int32")

def bins(minutes):
    # Right-closed 15-minute bins, including admission observations in the first bin.
    return np.maximum(15, ((minutes + 14)//15)*15).astype("int32")

def make_numeric(frame, concept, *, val, when, unit=None):
    return pd.DataFrame({"stay":frame["stay"].to_numpy("int32"),"minute":np.asarray(when,dtype="int32"),
                         "concept":concept,"value":np.asarray(val,dtype="float64"),"continuous":True,
                         "unit":unit or BOUNDS[concept][-1]})

def make_event(frame, concept, when):
    return pd.DataFrame({"stay":frame["stay"].to_numpy("int32"),"minute":np.asarray(when,dtype="int32"),
                         "concept":np.asarray(concept) if not isinstance(concept,str) else concept,
                         "value":1.,"continuous":False,"unit":""})

def block(frames):
    return pd.concat(frames,ignore_index=True) if frames else pd.DataFrame(
        columns=["stay","minute","concept","value","continuous","unit"])

def reduce_numeric(frame):
    reduced = frame.groupby(["stay","minute"],sort=False)["value"].median().reset_index()
    reduced["minute"] = reduced["minute"].astype("int32")
    return reduced

def pressure_conflicts(frame, quality, source):
    sbp, dbp, mean = (numbers(frame[name]) for name in ("sbp","dbp","map"))
    paired = within("sbp",sbp)&within("dbp",dbp)
    reversed_pair = paired&sbp.lt(dbp)
    inconsistent_mean = paired&~reversed_pair&within("map",mean)&(mean.lt(dbp-2)|mean.gt(sbp+2))
    quality[f"{source}.bp_reversed_rows"] += int(reversed_pair.sum())
    quality[f"{source}.bp_mean_inconsistent_rows"] += int(inconsistent_mean.sum())
    return {"sbp":reversed_pair,"dbp":reversed_pair,"map":reversed_pair|inconsistent_mean}

def monitored(inputs, nurse, quality):
    frames = []
    sources = (("periodic",PERIODIC),("aperiodic",APERIODIC))
    pressure = {source:pressure_conflicts(inputs[source],quality,source) for source,_ in sources}
    keys = set(PERIODIC.values()) | set(APERIODIC.values()) | set(NURSE.values())
    for key in sorted(keys):
        readings = []
        for source, channels in sources:
            x=inputs[source]
            for name,c in channels.items():
                if c != key:
                    continue
                v = numbers(x[name])
                good = within(key, v)
                quality[f"{source}.{key}.out_of_range_values"] += int((v.notna()&~good).sum())
                if name in pressure[source]:
                    good &= ~pressure[source][name]
                # The same measure may be copied at the same minute.
                obs = x.loc[good,["stay","obs"]].assign(value=v[good]).drop_duplicates()
                quality[f"{source}.{key}.duplicate_values"] += int(good.sum())-len(obs)
                readings.append(make_numeric(obs,key,val=obs.value,when=bins(obs.obs)))
        measured = reduce_numeric(block(readings)) if readings else None
        nurses = []
        for (cat,lab,name), c in NURSE.items():
            if c != key:
                continue
            view = nurse[nurse.category.eq(cat)&nurse.label.eq(lab)&nurse.name.eq(name)]
            v = numbers(view["raw_value"])
            if key == "temperature_f":
                v = (v-32)*5/9
            good = within(key,v)
            quality[f"nurse.{key}.out_of_range_values"] += int((v.notna()&~good).sum())
            obs = view.loc[good,["stay","obs","available"]].assign(value=v[good]).drop_duplicates()
            quality[f"nurse.{key}.duplicate_values"] += int(good.sum())-len(obs)
            nurses.append(make_numeric(obs,key,val=obs.value,when=bins(visible(obs))))
        bedside = reduce_numeric(block(nurses)) if nurses else None
        # Do not give parallel charting of a monitor stream extra votes in its bin.
        if measured is not None and bedside is not None:
            on = ["stay","minute"]
            after = pd.MultiIndex.from_frame(bedside[on])
            from_monitor = pd.MultiIndex.from_frame(measured[on])
            result = pd.concat([measured,bedside.loc[~after.isin(from_monitor)]],ignore_index=True)
        else:
            result = bedside if measured is None else measured
        if result is not None and len(result):
            frames.append(make_numeric(result,key,val=result.value,when=result.minute))
    return block(frames)

def gcs(frame, airways, quality):
    g = frame.loc[frame.category.eq("Scores")&frame.label.eq("Glasgow coma score")].copy()
    g["unscorable"] = g.raw_value.fillna("").str.contains(INCOMPATIBLE)
    keys = ["stay","obs","available"]
    unreliable_exam = g.name.isin(["GCS Total","Total","Glasgow coma score"])
    exact_airway = airways.loc[airways.airway.isin(ENDOTRACHEAL)&
                              airways.start_min.between(0,airways.available)&
                              (airways.stop_min.le(airways.start_min)|airways.stop_min.gt(airways.available)),
                              ["stay","available"]].drop_duplicates()
    exact_airway = pd.MultiIndex.from_frame(exact_airway)
    frames = []
    for component,(name,maximum) in GCS.items():
        x = g.loc[g.name.eq(component)].copy()
        x["score"] = numbers(x.raw_value)
        marked = g["unscorable"]&(unreliable_exam|g.name.eq(component))
        invalid = pd.MultiIndex.from_frame(g.loc[marked,keys].drop_duplicates())
        blocked = pd.MultiIndex.from_frame(x[keys]).isin(invalid)
        valid_score = x.score.between(1,maximum)&x.score.mod(1).eq(0)
        quality[f"{name}.invalid_scores"] += int((x.score.notna()&~valid_score).sum())
        quality[f"{name}.numeric_rows_with_unscorable_text"] += int((valid_score&blocked).sum())
        x = x[valid_score&~blocked]
        if component=="Verbal":
            tube = pd.MultiIndex.from_frame(x[["stay","obs"]]).isin(exact_airway)
            confirmed = x.score.eq(1)&tube
            quality["gcs_verbal.v1_with_same_minute_ett"] += int(confirmed.sum())
            x = x[~confirmed]
        grouped = x.groupby(keys)["score"].transform("nunique")
        quality[f"{name}.conflicting_numeric_rows"] += int(grouped.gt(1).sum())
        consistent = x.loc[grouped.eq(1)]
        unique = consistent.drop_duplicates(keys)
        quality[f"{name}.duplicate_numeric_rows"] += len(consistent)-len(unique)
        frames.append(make_event(unique,name+"::"+unique.score.astype(int).astype(str),visible(unique)))
    return block(frames)

@lru_cache(maxsize=None)
def lab_factor(concept, raw):
    if not raw:
        return None
    k = unit_key(raw)
    expected = unit_key(BOUNDS[concept][-1])
    if expected == k:
        return 1.
    equivalent = {"meq/l":{"mmol/l"},"iu/l":{"u/l","units/l","unit/l"},"s":{"sec","seconds","secs"},
                  "mmhg":{"mm(hg)","torr"},"k/ul":{"k/mcl","k/mm3","10e3/ul","10^3/ul","x1000"},
                  "ratio":{"none"},"ph":{"units","phunits"},"g/dl":{"gm/dl"}}
    if k in equivalent.get(expected,set()):
        return 1.
    conversion={("creatinine","umol/l"):1/88.4,("glucose","mmol/l"):18.0156,
                ("albumin","g/l"):.1,("hemoglobin","g/l"):.1,("lactate","mg/dl"):1/9.008}
    return conversion.get((concept,k))

def lookup_unit(concept, system, interface):
    raw = [u.strip() for u in (system,interface) if u.strip()]
    if not raw:
        return 1. if concept in ("ph","inr") else np.nan
    factors = [lab_factor(concept,u) for u in raw]
    return factors[0] if None not in factors and len(set(factors)) == 1 else np.nan

def labs(frame, mapping, quality):
    clock_error = frame.available.lt(frame.obs)
    quality["lab.result_entry_before_draw"] += int(clock_error.sum())
    quality["lab.rows"] += len(frame)
    frames = []
    for lab,x in frame.groupby("name",sort=False):
        key, lab_type = mapping["labs"][lab]
        x = x[x.lab_type.eq(lab_type)]
        raw = x.raw_value.fillna("").str.strip()
        text_num = numbers(raw)
        v = numbers(x.value)
        consistent = raw.eq("")|np.isclose(v,text_num,atol=5e-5,rtol=1e-8)|v.isna()
        parsed = v.fillna(text_num)
        for (system,interface),z in x.groupby([x.unit_system.fillna(""),x.unit_interface.fillna("")],sort=False):
            factor = lookup_unit(key,system,interface)
            if not np.isfinite(factor):
                quality[f"lab.{key}.unmapped_or_conflicting_unit_rows"] += len(z)
                continue
            value = parsed.loc[z.index]*factor
            numeric = (raw.loc[z.index].eq("")|text_num.loc[z.index].notna())&consistent.loc[z.index]
            in_range = within(key,value)
            quality[f"lab.{key}.non_numeric_or_inconsistent_rows"] += int((~numeric|value.isna()).sum())
            quality[f"lab.{key}.out_of_range_values"] += int((numeric&value.notna()&~in_range).sum())
            ready = numeric&in_range
            quality["lab.numeric_rows_removed_by_clock"] += int((ready&clock_error.loc[z.index]).sum())
            good = ready&~clock_error.loc[z.index]
            z = z[good]
            tokens = make_numeric(z,key,val=value[good],when=z.available)
            tokens["obs"] = z.obs.to_numpy()
            frames.append(tokens)
    if not frames:
        return block(frames)
    rows = block(frames)
    keys = ["stay","concept","obs","minute"]
    tied = rows.duplicated(keys,keep=False)
    repeats = rows[tied].groupby(keys,sort=False)["value"].agg(["min","max"])
    conflict = repeats.index[(repeats["max"]-repeats["min"]).gt(5e-5)]
    rejected = pd.MultiIndex.from_frame(rows[keys]).isin(conflict)
    quality["lab.same_clock_conflicting_groups"] += len(conflict)
    quality["lab.same_clock_conflicting_rows"] += int(rejected.sum())
    consistent = rows[~rejected]
    unique = consistent.sort_values("value",kind="stable").drop_duplicates(keys)
    quality["lab.same_clock_duplicate_rows"] += len(consistent)-len(unique)
    return unique.drop(columns="obs")

def pupils(frame):
    state = frame.raw_value.fillna("").str.lower().str.strip().map(PUPIL)
    x = frame[state.notna()].copy()
    x["name"] = "pupil_"+x.side.str.lower()+"::"+state[x.index]
    keys = ["stay","side","obs","available"]
    x = x.loc[x.groupby(keys).name.transform("nunique").eq(1)].drop_duplicates(keys)
    return make_event(x,x.name,visible(x))

def mode(value):
    k=value.strip().casefold()
    return normalize_ventilator_mode(k) or MODE.get(k)

def respiratory(frame, mapping, quality):
    f=frame.copy()
    f["kind"]=(f.category+"|"+f.label).map(mapping["respiratory"])
    frames=[]
    for concept,x in f.groupby("kind",sort=False):
        if concept == "ventilator_mode":
            state=x.raw_value.fillna("").map(mode)
            view=x.loc[state.notna()].copy()
            view["concept"]="ventilator_mode::"+state[view.index]
            view["minute"]=bins(visible(view))
            view=(view.sort_values(["stay","minute","available","obs","row_id"])
                  .drop_duplicates(["stay","minute"],keep="last"))
            frames.append(make_event(view,view.concept,view.minute))
        else:
            raw=x.raw_value
            if concept=="fio2":
                explicit_percent=raw.str.contains(r"%\s*$",na=False)|x.label.str.contains(r"%|percentage",case=False,na=False)
                raw=raw.str.replace(r"%\s*$","",regex=True)
            value=numbers(raw)
            if concept=="fio2":
                fraction_like=value.between(.2,1)
                quality["respiratory.fio2.fraction_in_percent_channel"] += int((fraction_like&explicit_percent).sum())
                fraction=fraction_like&~explicit_percent
                quality["respiratory.fio2.fraction_to_percent_rows"] += int(fraction.sum())
                value=value.mask(fraction,value*100)
            valid=within(concept,value)
            quality[f"respiratory.{concept}.out_of_range_values"] += int((value.notna()&~valid).sum())
            obs=x.loc[valid,["stay","obs","available"]].assign(value=value[valid]).drop_duplicates()
            quality[f"respiratory.{concept}.duplicate_values"] += int(valid.sum())-len(obs)
            measured=make_numeric(obs,concept,val=obs.value,when=bins(visible(obs)))
            result=reduce_numeric(measured)
            frames.append(make_numeric(result,concept,val=result.value,when=result.minute))
    return block(frames)

@lru_cache(maxsize=None)
def rate_metadata(label, canonical):
    inside=re.findall(r"\(([^()]*)\)",label)
    raw=unit_key(inside[-1]) if inside else ""
    raw=re.sub(r"/hr$","/hour",raw).replace("unit/","units/").replace("ug/","mcg/")
    a,b=RATE.fullmatch(raw),RATE.fullmatch(canonical.casefold())
    if not a or not b:
        return np.nan,0
    if a[1]==b[1]:
        factor=1.
    elif a[1] in MASS and b[1] in MASS:
        factor=MASS[a[1]]/MASS[b[1]]
    else:
        return np.nan,0
    weight_power=int(bool(a[2]))-int(bool(b[2]))
    return factor*MULT[a[3]]/MULT[b[3]],weight_power

def infusion(frame, mapping, quality):
    frames=[]
    for label,x in frame.groupby("name",sort=False):
        agent=mapping["infusions"][label]
        v=numbers(x.drug_rate)
        mass_unit=RATES.get(agent)
        quantified=pd.Series(False,index=x.index)
        if mass_unit:
            factor, power=rate_metadata(label,mass_unit)
            if np.isfinite(factor) and power==0:
                value=v*factor
                plausible = value.le(RATE_MAX.get(agent,np.inf))
                quality[f"infusion.{agent}.rate_above_limit_rows"] += int(value.gt(RATE_MAX.get(agent,np.inf)).sum())
                quantified=np.isfinite(value)&value.gt(0)&plausible
                frames.append(make_numeric(x[quantified],agent+"::rate-update",val=value[quantified],
                                           when=x.loc[quantified,"obs"],unit=mass_unit))
            elif power:
                quality[f"infusion.{agent}.weight_dimension_mismatch_rows"] += int(v.gt(0).sum())
            else:
                quality[f"infusion.{agent}.unmapped_rate_unit_rows"] += int(v.gt(0).sum())
        activity=(v.gt(0)|numbers(x.volume_rate).gt(0))&~quantified
        quality[f"infusion.{agent}.quantified_rows"] += int(quantified.sum())
        quality[f"infusion.{agent}.marker_only_rows"] += int(activity.sum())
        frames.append(make_event(x[activity],agent+"::admin_unquantified",x.loc[activity,"obs"]))
    return block(frames).drop_duplicates()

def io(frame, mapping):
    f=frame.copy()
    f["concept"]=f.path.map(mapping["io_paths"])
    f=f.drop_duplicates(["stay","obs","available","path","value"])
    result=[]
    for concept,x in f.groupby("concept",sort=False):
        good=np.isfinite(x.value)&(x.value.ge(0) if concept=="urine_output" else x.value.gt(0))
        result.append(make_numeric(x[good],concept,val=x.loc[good,"value"],when=visible(x[good]),unit="mL"))
    return block(result)

def ventilation(frame,caps):
    # eICU's paired vent offsets can be repeated across respiratory-care snapshots.
    # A zero/sentinel stop or a stop at/before start is not a timed cessation.
    x=frame.copy()
    x["end"]=x.stay.map(caps)
    positive_start=x.start_min.ge(0)&x.start_min.le(x.end)
    positive_stop=x.stop_min.gt(0)&x.stop_min.gt(x.start_min)&x.stop_min.le(x.end)
    counts = {"rows_with_zero_stop":int(x.stop_min.eq(0).sum()),"rows_with_nonincreasing_stop":int(x.stop_min.le(x.start_min).sum())}
    tokens=[]
    for key,clock,observed in (("start","start_min",positive_start),("stop","stop_min",positive_stop)):
        view=x[observed].copy()
        view["min_visible"]=view[[clock,"available"]].max(axis=1)
        view=(view[view.min_visible.le(view.end)].sort_values("min_visible")
              .drop_duplicates(["stay",clock],keep="first"))
        tokens.append(make_event(view,"invasive_ventilation_order::"+key,view.min_visible))
        counts[key+"_tokens"]=len(view)
    return block(tokens),counts

def convert(inputs,caps,mapping,quality=None):
    if quality is None:
        quality=Counter()
    vents, stats=ventilation(inputs["ventilation"],caps)
    streams={
        "vitals":monitored(inputs,inputs["nurse"],quality),
        "lab":labs(inputs["lab"],mapping,quality),
        "gcs":gcs(inputs["nurse"],inputs["ventilation"],quality),
        "pupils":pupils(inputs["pupils"]),
        "respiratory":respiratory(inputs["respiratory"],mapping,quality),
        "ventilation":vents,
        "infusion":infusion(inputs["infusion"],mapping,quality),
        "io":io(inputs["io"],mapping)
    }
    result = block([v for v in streams.values() if len(v)])
    # Clamp only the terminal incomplete bin. At a grid-landmark 15 divides
    # the cutoff exactly. All old and new records were filtered before binning.
    cap=result.stay.map(caps)
    assert cap.notna().all()
    result["minute"]=np.minimum(result.minute,cap).astype("int32")
    assert result.minute.between(0,4680).all() and np.isfinite(result.value).all()
    return result,{name:len(v) for name,v in streams.items()},stats
