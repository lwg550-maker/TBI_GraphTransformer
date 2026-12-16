"""SICdb external cohort and deterministic event adapter. No outcome-based choice of mapping."""
from pathlib import Path
import os,sys,json,hashlib,statistics,math,gzip,csv
from collections import defaultdict,Counter
from bisect import bisect_right
base=Path(__file__).absolute().parent
assert Path.cwd()==base and sys.dont_write_bytecode and __debug__
sys.path.insert(0,str(base))
from common import setup,digest
setup()
import numpy as np,pandas as pd
from numeric import RULES
broader=False
def read(tbl): return pd.read_csv(base/'raw'/(tbl+'.csv'),low_memory=False)
def get(file): return json.loads((base/file).read_bytes())
def save(file,x):Path(file).write_text(json.dumps(x,indent=2,ensure_ascii=False,allow_nan=False)+'\n',encoding='utf8')
def dump(file,rows):pd.DataFrame(rows).to_csv(file,index=False,encoding='utf-8-sig')
order=get('prefit_manifest.json')['feature_order']
schema=get('schema.json')
assert [e['name'] for e in schema]==order['M0']
tokens={e['concept'].split(':')[1]:e['concept'] for e in schema if 'concept' in e}
assert len(tokens)==40
vitals={'sbp','dbp','map','heart_rate','spo2','temperature_c','respiratory_rate'}
monitor={701:'sbp',702:'dbp',703:'map',704:'sbp',705:'dbp',706:'map',707:'heart_rate',709:'temperature_c',710:'spo2',2274:'respiratory_rate',719:'respiratory_rate_total',2278:'peep',2283:'fio2',725:'urine_output'}
# Use the chemistry lab for glucose, not bedside/device glucose. Do not substitute gas HCO3.
lab={287:'albumin',617:'alt',597:'aptt',616:'ast',456:'bicarbonate',333:'bilirubin_total',355:'bun',457:'calcium',450:'chloride',367:'creatinine',348:'glucose',217:'hematocrit',289:'hemoglobin',3128:'inr',465:'lactate',657:'lactate',468:'magnesium',687:'paco2',689:'pao2',688:'ph',471:'phosphate',314:'platelet',463:'potassium',469:'sodium',301:'wbc'}
# 672 is a four-ion BGA gap, not the chemistry gap. No inferred gaps.
drug={k:'therapy:transfusion_any:dose:mL' for k in (2046,2047,2048,2088)}
drug.update({k:'therapy:osmotherapy_any:dose:mL' for k in (2050,2091,2135,2168)})
scale={355:28.014/60.056,457:4.0078,468:2.4305,471:3.0973762,2278:100/98.0665}
extra=get('policy.json')['expanded_markers']
assert set(drug.values())<=set(extra)
def valid(k,v):
    if not math.isfinite(v):return False
    if k=='temperature_c':return 25<=v<=45
    if k.startswith('respiratory_rate'):return 1<=v<=80
    if k=='fio2':return 20<=v<=100
    if k=='urine_output':return v>=0
    if k in extra:return v>0
    r=RULES[k]
    return (v>=r.lower if r.lower_inclusive else v>r.lower) and (v<=r.upper if r.upper_inclusive else v<r.upper)
def inside(segs,a,b=None):
    return any(s<=a and (a<e if b is None else a<=b<=e) for s,e in segs)
def cohort():
    cases=read('cases')
    labels=read('labels')
    assert labels.conflicts.sum()==0 and len(labels)==20 and not cases.CaseID.duplicated().any()
    allow=set(labels.label)-{'Epidurale Blutung'}
    cases['main']=cases.ICD10Main.fillna('').str.upper().str.strip().str.match(r'^S06\.\d{1,2}$')
    cases['text']=cases.DiagnosisT2.fillna('').str.strip().isin(allow)&~cases.ICD10Main.fillna('').str.startswith('T9')
    matches=cases[cases.main|cases.text]
    adults=matches[ matches.AgeOnAdmission>=18 ].copy()
    assert not adults.duplicated(['PatientID','OffsetAfterFirstAdmission']).any()
    assert ((adults.ICUOffset>=0)&(adults.TimeOfStay>adults.ICUOffset)).all()
    cand=adults.sort_values(['PatientID','OffsetAfterFirstAdmission','CaseID']).drop_duplicates('PatientID')
    flow=Counter(total=int(read('counts').total.iloc[0]),S06=int(cases.main.sum()),expanded_cases=len(matches),adult_cases=len(adults),adult_S06_people=adults[adults.main].PatientID.nunique(),index=len(cand),adult_extra_cases=int((~adults.main).sum()),surgical_site_only=int(((~cases.main)&(~cases.text)&(cases.SurgicalSite==2231)&(cases.AgeOnAdmission>=18)).sum()))
    cases['dx_rule']=np.select([cases.main,cases.text,cases.ICD10Main.fillna('').str.startswith('T9'),cases.DiagnosisT2.eq('Epidurale Blutung')],['main_S06','text_S06','exclude_sequela','exclude_ambiguous_epidural'],'exclude_site_only')
    cases['adult']=cases.AgeOnAdmission>=18
    cases['index']=cases.CaseID.isin(cand.CaseID)
    cases[['CaseID','PatientID','ICD10Main','DiagnosisT2','SurgicalSite','dx_rule','adult','index']].to_csv('diagnosis_audit.csv',index=False)
    from timeline import intervals,origin,merged
    from anchor_policy import AnchorPolicy
    policy = AnchorPolicy(base / 'audit_inputs/patients.csv')
    logs={i:list(g.itertuples()) for i,g in read('unitlog').groupby('CaseID')}
    eligible=[];audit=[];stays=[];episodes=[]
    for r in cand.itertuples():
        rows = logs[r.CaseID]
        spans,tr=intervals(r,rows)
        rows, basis = policy.choose(r, rows, origin(spans,tr)[1])
        if basis == 'inferred_unique_mapped_ICU':
            spans,tr=intervals(r,rows)
            flow['inferred_origin']+=1
        stays.extend(tr)
        anchor,status=origin(spans,tr)
        flow[status]+=1
        if not anchor:
            episodes.append(dict(CaseID=r.CaseID,status=status))
            continue
        t0=anchor.start*60
        y,segs,end,gaps,results=merged(r,spans,anchor)
        flow['T0_after_ICUOffset']+=int(t0>r.ICUOffset)
        flow['any_bridge']+=int(bool(gaps))
        episodes.append(dict(CaseID=r.CaseID,status=status,anchor_basis=basis,T0=t0,ICUOffset=r.ICUOffset,finish_s=end*60,segments=segs,gaps_s=[[a*60,b*60] for a,b in gaps]))
        for h in (12,24):
            info=results[h]
            flow[f'{h}_'+info['reason']]+=1
            audit.append(dict(CaseID=r.CaseID,h=h,T0=t0,landmark=t0+h*3600,**info))
            if info['reason']!='included':continue
            assert inside(segs,t0+h*3600)
            eligible.append(dict(window_id=f'sic_{r.CaseID}_{h}',CaseID=r.CaseID,PatientID=r.PatientID,h=h,T0=t0,age=r.AgeOnAdmission,sex={735:1,736:-1,737:0}[r.Sex],outcome=y,transfer=int(r.HospitalDischargeType==3131),segs=segs,level=info['level'],main_S06=int(r.main),anchor_basis=basis,bridges_before=info['bridges_before'],stepdown_before=info['stepdown_before']))
    policy.verify()
    dump('intervals.csv',stays)
    dump('episodes.csv',episodes)
    dump('eligibility.csv',audit)
    save('flow.json',dict(flow))
    print(flow,flush=True)
    return eligible

def traces_for(segs,t0,h,F,L,M,qc):
    stop=t0+h*3600
    grouped=defaultdict(list)
    def add(k,t,v,source,id_,code,mode,priority=0,entered=None):
        a=t if entered is None else entered
        if not (t0<=t<=a<=stop and inside(segs,t) and inside(segs,a)):return
        v=float(v)*scale.get(code,1)
        if not valid(k,v):qc['invalid_'+k]+=1;return
        grouped[k,t].append((priority,dict(concept=tokens.get(k,k),occurred_s=int(t-t0),recorded_s=int(a-t0),value=v,source=source,source_id=id_,code=code,proxy=mode)))
    for r in F:
        k=monitor.get(r.DataID)
        if not k or r.Offset>stop:continue
        pr=int(r.DataID in [704,705,706])
        if isinstance(r.rawdata,str):
            assert r.rawdata.startswith('0x')
            raw=np.frombuffer(bytes.fromhex(r.rawdata[2:]),'<f4')
            assert len(raw)==60
            for minute in np.flatnonzero(raw):
                t=r.Offset+int(minute)*60
                if t0<=t<=stop:
                    add(k,t,raw[minute],'data_float_h',r.id,r.DataID,'minute',pr)
        elif r.cnt==1 and r.Offset+3600<=stop and inside(segs,r.Offset,r.Offset+3600):
            # Cannot assign a within-hour time. Whole hour must be covered.
            add(k,r.Offset+3600,r.Val,'data_float_h',r.id,r.DataID,'completed_hour',pr)
        else:qc['hour_no_usable_minute_or_partial']+=1
    for r in L:
        k=lab.get(r.LaboratoryID)
        if not k or r.Offset>stop:continue
        if k in ('ph','paco2','pao2') and r.LaboratoryType!=2296:
            qc['no_arterial_flag']+=1;continue
        add(k,r.Offset,r.LaboratoryValue,'laboratory',r.id,r.LaboratoryID,'lab_offset')
    if h==24:
        for r in M:
            if r.DrugID not in drug or r.Offset>stop:continue
            if not (r.Offset<r.OffsetDrugEnd<=stop and inside(segs,r.Offset,r.OffsetDrugEnd)):
                qc['incomplete_medication']+=1;continue
            add(drug[r.DrugID],r.Offset,r.Amount,'medication',r.id,r.DrugID,'completed_dose',entered=r.OffsetDrugEnd)
    out={}
    for (k,t),a in grouped.items():
        p=min(i for i,_ in a)
        a=[e for i,e in a if i==p]
        if len(set((e['value'],e['recorded_s']) for e in a))>1:
            qc['time_conflict_'+k]+=1;continue
        qc['duplicate_same']+=len(a)-1
        out[k,t]=a[0]
    for t in {t for k,t in out if k=='sbp' and ('dbp',t) in out}:
        a,b=out['sbp',t]['value'],out['dbp',t]['value']
        if a<b:
            for n in ('sbp','dbp','map'):out.pop((n,t),None)
            qc['reversed_pressure']+=1
        elif ('map',t) in out and not b-2<=out['map',t]['value']<=a+2:
            del out['map',t];qc['discordant_map']+=1
    return sorted(out.values(),key=lambda e:(e['occurred_s'],e['recorded_s'],e['concept']))
def summarize(r,events):
    hist=defaultdict(list)
    for e in events:hist[e['concept']].append((e['occurred_s'],e['value']))
    row={'age':r['age'],'sex':r['sex']}
    for k,name in tokens.items():
        group=hist[name]
        recent=[v for t,v in group if t>=(r['h']-12)*3600]
        if k=='urine_output':
            row[k+'_sum_ml']=sum(x for _,x in group) if group else None
            row[k+'_missing']=int(not group)
        elif k.startswith('gcs_'):
            assert not group
            row[k+'_first_0_6h']=row[k+'_minimum']=row[k+'_recent_last']=None
            row[k+'_missing']=row[k+'_recent_missing']=1
        else:
            row[k+'_recent_last']=recent[-1] if recent else None
            row[k+'_missing']=int(not recent)
            if k in vitals:
                bins=defaultdict(list)
                for t,v in group:bins[min(t//3600,r['h']-1)].append(v)
                row[k+'_hourly_median']=statistics.median([statistics.median(v) for v in bins.values()]) if bins else None
            else:row[k+'_median']=statistics.median(v for _,v in group) if group else None
    row['gcs_motor_first_0_6h_hours_ago']=row['gcs_motor_recent_hours_ago']=None
    assert set(row)==set(order['M0']) and len(row)==129
    return {k:row[k] for k in order['M0']}
def thin(events):
    streams=defaultdict(list);ret=[]
    for e in events:
        if e['source']=='data_float_h' and e['code'] not in (725,704,705,706):streams[e['concept']].append(e)
        else:ret.append(e)
    for group in streams.values():
        t=[e['occurred_s'] for e in group];i=0
        while i<len(group):
            ret.append(group[i]);i=max(i+1,bisect_right(t,t[i]+3600)-1)
    return sorted(ret,key=lambda e:(e['occurred_s'],e['recorded_s'],e['concept']))
def run():
    d=read('dictionary').set_index('ReferenceGlobalID')
    assert not d.ReferenceValue.str.contains(r'GCS|Glasgow|Coma Score',case=False,na=False).any()
    mapping=[]
    for src,mapping_ in [('data_float_h',monitor),('laboratory',lab),('medication',drug)]:
        for i,k in mapping_.items():
            x=d.loc[i];mapping.append(dict(table=src,code=i,label=x.ReferenceValue,unit=x.ReferenceUnit,loinc=x.LOINC_code,concept=tokens.get(k,k),factor=scale.get(i,1)))
    dump('mapping.csv',mapping)
    people=cohort()
    dump('cohort.csv',people)
    groups=[{k:list(x.itertuples()) for k,x in read(f).groupby('CaseID')} for f in ('data_float_h','laboratory','medication')]
    coverage=[];qc={};rows=[];packets=[]
    with gzip.open('trace.csv.gz','wt',encoding='utf8',newline='') as f:
        writer=csv.writer(f);writer.writerow(['window_id','concept','t','a','value','table','id','code','clock','encoder'])
        for h in (24,12):
            c=Counter();n=Counter();b=Counter();pop=[r for r in people if r['h']==h]
            assert len({r['PatientID'] for r in pop})==len(pop)
            qc[h]=Counter()
            for r in pop:
                w=r['window_id']
                events=traces_for(r['segs'],r['T0'],h,*(g.get(r['CaseID'],[]) for g in groups),qc[h])
                selected=thin(events)
                keep={id(e) for e in selected}
                for e in events:writer.writerow([w,*e.values(),int(id(e) in keep)])
                rows.append(dict(window_id=w,**summarize(r,events)))
                n.update(set(e['concept'] for e in events))
                c.update(e['concept'] for e in events)
                b.update(e['concept'] for e in selected)
                for variant in (['shared','expanded'] if h==24 else ['shared']):
                    seq=[e for e in selected if variant=='expanded' or e['concept'] not in extra]
                    assert all(0<=e['occurred_s']<=e['recorded_s']<=3600*h for e in seq)
                    packets.append(dict(window_id=w+'_'+variant,landmark_h=h,events=seq))
            for k in [*tokens.values(),*(extra if h==24 else [])]:
                coverage.append(dict(h=h,concept=k,patients=n[k],total=len(pop),fraction=n[k]/len(pop),raw_valid=c[k],encoder=b[k]))
            print(h,len(pop),sum(c.values()),sum(b.values()),flush=True)
    save('qa.json',qc);dump('coverage.csv',coverage);dump('M0.csv',rows)
    dump('baseline.csv',[{k:r[k] for k in ['window_id',*order['M3'][:7]]} for r in rows])
    with gzip.open('packets.jsonl.gz','wt',encoding='utf8') as f:
        for packet in packets:f.write(json.dumps(packet,ensure_ascii=False,separators=(',',':'))+'\n')
    files=[*(base/'raw').glob('*.csv'),*[base/k for k in ['build.py','anchor_policy.py','audit_inputs/patients.csv','reference.py','timeline.py','numeric.py','schema.json','model_lock.json','policy.json','prefit_manifest.json','Graph Transformer.zip']],*[Path.cwd()/k for k in ['mapping.csv','cohort.csv','M0.csv','baseline.csv','packets.jsonl.gz','trace.csv.gz','coverage.csv','qa.json','flow.json']]]
    save('input_hashes.json',{f.relative_to(base).as_posix():digest(f) for f in files})
if __name__=='__main__':run()
