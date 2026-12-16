"""Rebuild six vital signs using fixed segments and the audited source cleaners."""
from collections import defaultdict, Counter
from decimal import Decimal
import json
import recover
from gcs import raw, load_units
from workspace import vitals as vocabulary, key

V = vocabulary()
TARGET = {V[name] for name in ('temperature_c','heart_rate','spo2','sbp','dbp','map')}

def merge_vital(pre, late, post, blocked=()):
    late_times={(e[0],e[1]) for e in late}|set(blocked)
    return {e:src for e,src in pre.items() if (e[0],e[1]) not in late_times} | late | post

def late_conflicts(units,people):
    # Match the nursing replay mapping and the last-version conflict policy.
    root=recover.root
    labels=json.loads(recover.checked(root/'runtime/eicu_mapping.json').read_bytes())['nurse']
    labels.update({'Other Vital Signs and Infusions|'+k+'|Value':v for k,v in
                   [('Pulse','heart_rate'),('SpO2','spo2'),('MAP (mmHg)','map')]})
    by_time=defaultdict(lambda: defaultdict(set))
    temperatures=defaultdict(list)
    for _,sid,obs,entry,cat,label,field,txt in raw('nursing_vitals'):
        patient,origin,lim=units[sid]
        w=people[patient].get('24')
        if w is None or entry is None or not 0<=obs<=entry or not 0<=obs+origin<=720 or entry+origin>1440:
            continue
        name=labels.get('|'.join((cat or '',label or '',field or '')))
        if name not in V and name!='temperature_f':
            continue
        v=recover.finite((txt or '').strip().removesuffix('%') if label=='SpO2' else txt)
        if v is None:continue
        t,a=(origin+obs)*60,(origin+entry)*60
        fahr=name=='temperature_f'
        if fahr:name,v='temperature_c',(v-32)*5/9
        if V[name] not in TARGET or not recover.valid(name,v):continue
        if name=='temperature_c':
            half=10.0**Decimal(str(txt).strip()).as_tuple().exponent/(3.6 if fahr else 2)
            temperatures[w,t].append((a,v,half))
        else:
            by_time[w,V[name],t][a].add(v)
    conflict=defaultdict(set)
    for (w,c,t),v in by_time.items():
        last=max(v)
        if last>43200 and len(v[last])>1:
            conflict[w].add((c,t))
    for (w,t),items in temperatures.items():
        if any(a>43200 for a,_,_ in items) and max(v-e for a,v,e in items)>min(v+e for a,v,e in items)+1e-8:
            conflict[w].add((V['temperature_c'],t))
    return conflict

def build():
    units,people=load_units()
    ids={i:(k,None,None,None,None,origin,lim) for i,(k,origin,lim) in units.items()}
    windows={int(h):set() for h in ('12','24')}
    for person in people.values():
        for h,w in person.items():windows[int(h)].add(w)
    old_stream=recover.stream
    recover.stream=lambda *_: (r[1:] for r in raw('nursing_vitals'))
    try:
        nurse=recover.nursing(None,ids,{k:{int(h):w for h,w in p.items()} for k,p in people.items()})
    finally:
        recover.stream=old_stream
    plans={}
    for person in people.values():
        w12=person['12']
        pre={e for e in nurse.get(w12,()) if e[0] in TARGET}
        plans[w12]=[pre,set(),set()]
        if '24' in person:
            w24=person['24']
            later={e for e in nurse.get(w24,()) if e[0] in TARGET}
            # Use the 24h visible nursing versions for clocks observed in the first segment.
            late={e for e in later if e[1]<=43200<e[2]}
            post={e for e in later if e[1]>43200}
            plans[w24]=[pre,late,post]
    missing={w:[TARGET-{e[0] for e in phases[0]},TARGET-{e[0] for e in phases[2]}] for w,phases in plans.items()}
    monitors=defaultdict(dict)
    for source in ('vitalPeriodic','vitalAperiodic'):
        for id,sid,obs,*values in raw(source):
            k,origin,lim=units[sid]
            t=(origin+obs)*60
            if not 0<=obs<=lim:raise ValueError('Unexpected monitor clock')
            p=people[k]
            w=p['12'] if t<=43200 else p.get('24')
            if w is None:continue
            phase=int(t>43200)
            vals=list(map(recover.finite,values))
            sbp,dbp,mean=vals[3:]
            bad_pair=sbp is not None and dbp is not None and sbp<dbp
            bad_mean=sbp is not None and dbp is not None and mean is not None and not dbp-2<=mean<=sbp+2
            for name,v in zip(('temperature_c','heart_rate','spo2','sbp','dbp','map'),vals,strict=True):
                c=V[name]
                if c not in missing[w][phase] or not recover.valid(name,v):continue
                if bad_pair and name in ('sbp','dbp','map') or bad_mean and name=='map':continue
                monitors[w].setdefault((c,t,t,v),source)
    cleaned={w:{e:r[e] for e in recover.clean(r)} for w,r in monitors.items()}
    conflicts=late_conflicts(units,people)
    train={}
    for person in people.values():
        w12=person['12']
        make_nurse=lambda seq:{e:'nurseCharting' for e in seq}
        first=make_nurse(plans[w12][0])|cleaned.get(w12,{})
        train[w12]=first
        if '24' in person:
            w=person['24']
            train[w]=merge_vital(first,make_nurse(plans[w][1]),make_nurse(plans[w][2])|cleaned.get(w,{}),conflicts.get(w,()))
    return train,conflicts
