"""Recover source evidence only for the seven monitored vital signs. No downstream labels."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).parent))
from workspace import *
import importlib.util
from collections import defaultdict,Counter
import gzip,math,re
from decimal import Decimal
from itertools import groupby
V=vitals()
root=ROOT.parent/'eicu_cohort'
evdir=folder('events')
proof=evdir/'vital_evidence.jsonl.gz'
def connect():
    import psycopg
    con=psycopg.connect(os.environ["TBI_EICU_DSN"],options="-c default_transaction_read_only=on")
    con.execute("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ, READ ONLY")
    assert con.execute("SELECT current_database(),current_setting('transaction_read_only'),current_setting('transaction_isolation')").fetchone()==('eicu','on','repeatable read')
    return con
def population():
    ids={(r['patient_key'],int(r['landmark_h'])):r['window_id'] for r in rows(source('eicu','cohort'))}
    stays={}
    participants=defaultdict(dict)
    for h in (12,24):
        ref=checked(root/f'private/reference/Statics/eICU_Physical_ICU_start/{h}h/eicu_crd20_tbi_landmark_{h}h_physical_icu_start.csv')
        assert sha(ref) in checked(ref.parent/'README.md').read_text(encoding='utf-8-sig')
        for p in rows(ref):
            who=p['uniquepid'].strip()
            k=hashlib.sha256(('GNNT24h:eicu:'+who).encode()).hexdigest()[:24]
            participants[k][h]=ids.pop((k,h))
            origin=int(p['icu_start_min_from_hospital_admission'])
            end=min(int(p['hospital_discharge_min_from_hospital_admission']),int(p['first_monitored_episode_end_min_from_hospital_admission']))
            for u in json.loads(p['unit_stays_json']):
                if u['observed_unit_role'] not in ('icu_proxy','stepdown_proxy'):continue
                a=u['unit_start_min_from_hospital_admission']
                b=u['unit_end_min_from_hospital_admission']
                if not origin<=a<min(b,end) or a-origin>h*60:continue
                sid=int(u['patientunitstayid'])
                common=(k,who,int(p['patienthealthsystemstayid']),a,b,a-origin)
                if sid in stays:assert stays[sid][:-1]==common
                stays[sid]=common+(min(b-1,end-1,origin+h*60)-a,)
    assert not ids and len(participants)==3828
    return stays,participants
def finite(v):
    try:v=float(v)
    except (TypeError,ValueError):return None
    return v if math.isfinite(v) else None
def valid(name,v):
    if v is None:return False
    if name=='spo2':return 0<v<=100
    if name=='temperature_c':return 25<=v<=45
    if name=='respiratory_rate':return 1<=v<=80
    return 0<v<(400 if name=='sbp' else 300)
# Columns and clock rules follow eicu_cohort/audit/eicu_events.py and refresh_eicu_shared.py.
scope="WITH units AS (SELECT * FROM unnest(%s::int[],%s::int[]) AS u(stay,lim)) "
nurse="""SELECT u.stay,x.nursingchartoffset,x.nursingchartentryoffset,x.nursingchartcelltypecat,
 x.nursingchartcelltypevallabel,x.nursingchartcelltypevalname,x.nursingchartvalue
 FROM units u JOIN public.nursecharting x ON x.patientunitstayid=u.stay
 WHERE x.nursingchartoffset BETWEEN 0 AND u.lim AND x.nursingchartentryoffset>=x.nursingchartoffset
 AND ( (x.nursingchartcelltypecat='Vital Signs' AND x.nursingchartcelltypevallabel IN
 ('Heart Rate','Respiratory Rate','O2 Saturation','Invasive BP','Non-Invasive BP','Temperature'))
 OR (x.nursingchartcelltypecat='Other Vital Signs and Infusions'
 AND x.nursingchartcelltypevallabel IN ('Arterial Line MAP (mmHg)','Pulse','SpO2','MAP (mmHg)')))"""
monitor={
'vitalPeriodic':"""SELECT u.stay,x.observationoffset,x.temperature,x.heartrate,x.sao2,
 x.systemicsystolic,x.systemicdiastolic,x.systemicmean FROM units u JOIN public.vitalperiodic x
 ON x.patientunitstayid=u.stay WHERE x.observationoffset BETWEEN 0 AND u.lim""",
'vitalAperiodic':"""SELECT u.stay,x.observationoffset,NULL,NULL,NULL,
 x.noninvasivesystolic,x.noninvasivediastolic,x.noninvasivemean FROM units u JOIN public.vitalaperiodic x
 ON x.patientunitstayid=u.stay WHERE x.observationoffset BETWEEN 0 AND u.lim"""}
def stream(con,label,sql,stays,selected=None):
    keys=[sid for sid,r in stays.items() if selected is None or r[0] in selected]
    with con.cursor(name=label) as c:
        c.itersize=10000
        c.execute(scope+sql,(keys,[stays[sid][-1] for sid in keys]))
        yield from c
def clean(events):
    versions=defaultdict(lambda:defaultdict(set))
    for name,t,a,v in events:versions[name,t][a].add(v)
    return {(name,t,a,next(iter(values))) for (name,t),revs in versions.items() if len(revs[max(revs)])==1
            for a,values in revs.items() if len(values)==1}
def nursing(con,stays,participants):
    labels=json.loads(checked(root/'runtime/eicu_mapping.json').read_bytes())['nurse']
    labels.update({'Other Vital Signs and Infusions|'+k+'|Value':v for k,v in [('Pulse','heart_rate'),('SpO2','spo2'),('MAP (mmHg)','map')]})
    temps=defaultdict(list)
    candidates=defaultdict(set)
    for sid,obs,entry,cat,label,field,raw in stream(con,'nurse',nurse,stays):
        k,_,_,_,_,offset,_=stays[sid]
        name=labels.get('|'.join((cat or '',label or '',field or '')))
        if not name:continue
        v=finite((raw or '').strip().removesuffix('%') if label=='SpO2' else raw)
        if v is None:continue
        fahr=name=='temperature_f'
        if fahr:name,v='temperature_c',(v-32)*5/9
        if not valid(name,v):continue
        t,a=(offset+obs)*60,(offset+entry)*60
        for h,w in participants[k].items():
            if not 0<=t<=a<=h*3600:continue
            if name=='temperature_c':
                half=10.0**Decimal(str(raw).strip()).as_tuple().exponent/(3.6 if fahr else 2)
                temps[w,t].append((fahr,a,v,half))
            else:candidates[w].add((V[name],t,a,v))
    for (w,t),group in temps.items():
        if max(v-half for _,_,v,half in group)<=min(v+half for _,_,v,half in group)+1e-8:
            _,a,v,_=min(group)
            candidates[w].add((V['temperature_c'],t,a,v))
    return {w:clean(events) for w,events in candidates.items()}
def recover():
    stays,people=population()
    with connect() as con:
        print("eICU read-only snapshot",flush=True)
        check=con.execute("""SELECT patientunitstayid,btrim(uniquepid),patienthealthsystemstayid,
           -hospitaladmitoffset,unitdischargeoffset-hospitaladmitoffset FROM public.patient
           WHERE patientunitstayid=ANY(%s::int[])""",(list(stays),)).fetchall()
        assert len(check)==len(stays) and all(tuple(r[1:])==stays[r[0]][1:5] for r in check)
        care=nursing(con,stays,people)
        print('nursing replayed',sum(map(len,care.values())),flush=True)
        missing={w:(set(V.values())-{V['respiratory_rate']})-{e[0] for e in care.get(w,())}
                 for person in people.values() for w in person.values()}
        selected={k for k,p in people.items() if any(missing[w] for w in p.values())}
        candidates=defaultdict(dict)
        for src,query in monitor.items():
            for sid,obs,*values in stream(con,src,query,stays,selected):
                k,_,_,_,_,offset,_=stays[sid]
                t=(offset+obs)*60
                values=list(map(finite,values))
                s,d,m=values[3:]
                rev=s is not None and d is not None and s<d
                bad=s is not None and d is not None and m is not None and not d-2<=m<=s+2
                for name,v in zip(('temperature_c','heart_rate','spo2','sbp','dbp','map'),values,strict=True):
                    if (rev and name in ('sbp','dbp','map')) or (bad and name=='map') or not valid(name,v):continue
                    for h,w in people[k].items():
                        if t<=h*3600 and V[name] in missing[w]:
                            candidates[w].setdefault((V[name],t,t,v),src)
            print(src,'read',flush=True)
    issued=Counter()
    diff=Counter()
    with gzip.open(proof,'wt',encoding='utf8',compresslevel=2) as out:
        for p in packets(source('eicu','shared_events')):
            w=p['window_id'];h=p['landmark_h']
            tagged={e:'nurseCharting' for e in care.get(w,())}
            mb=candidates.get(w,{})
            tagged.update({e:mb[e] for e in clean(mb)})
            got={key(e) for e in p['events'] if e['concept'] in V.values()}
            for sign,g in [('missing',got-tagged.keys()),('surplus',tagged.keys()-got)]:
                diff.update((h,sign,e[0]) for e in g)
            issued.update((h,s,e[0]) for e,s in tagged.items())
            emit(out,dict(window_id=w,landmark_h=h,events=[[*e,tagged[e]] for e in sorted(tagged)]))
    print('differences',dict(diff),flush=True)
    expected={(int(r['landmark_h']),'vitalPeriodic' if r['source']=='periodic' else 'vitalAperiodic',r['concept']):int(r['n'])
              for r in rows(root/'eicu_shared_refresh_run_01/monitor_source_qc.csv') if r['decision']=='retained'}
    observed={k:v for k,v in issued.items() if k[1]!='nurseCharting'}
    assert not diff and expected==observed, 'Event replay or monitor totals mismatch'
    dump(evdir/'source_replay.json',dict(verified=True,window_count=sum(map(len,people.values())),unit_count=len(stays),
         source_counts=[dict(landmark_h=h,source=s,concept=c,n=n) for (h,s,c),n in sorted(issued.items())],
         evidence_sha256=sha(proof),matched_monitor_counts=len(expected),event_differences=0))
if __name__=='__main__':
    recover()
