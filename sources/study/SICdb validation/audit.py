"""Independent post-construction audit of index, coverage and bridging. Aggregate output only."""
from pathlib import Path
import json,sys
root=Path(__file__).absolute().parent
assert sys.dont_write_bytecode and Path.cwd()==root
sys.path.insert(0,str(root))
from build import *
e=pd.read_csv('episodes.csv')
i=pd.read_csv('intervals.csv')
r=pd.read_csv('cohort.csv')
a=pd.read_csv('eligibility.csv')
cases=read('cases')
assert len(e)==537 and e.CaseID.is_unique
candidates=pd.read_csv('diagnosis_audit.csv')
c=cases[cases.CaseID.isin(candidates[candidates.adult & candidates.dx_rule.isin(['main_S06','text_S06'])].CaseID)]
assert set(e.CaseID)==set(c.sort_values('OffsetAfterFirstAdmission').drop_duplicates('PatientID').CaseID)
groups={k:list(g.sort_values('start_s').itertuples()) for k,g in i.groupby('CaseID')}
co={k:g.iloc[0] for k,g in cases.groupby('CaseID')}

checks=Counter();gaps=[];landmarks={}
for rec in e.itertuples():
    if rec.status!='anchored':continue
    k=rec.CaseID;case=co[k];t0=int(rec.T0)
    seq=[v for v in groups[k] if v.start_s>=t0 and v.role!='unit_uncertain']
    assert seq[0].role=='icu_proxy' and seq[0].start_s==t0 and t0>=case.ICUOffset
    assert not any(s.start_s<t0 and set(json.loads(s.raw_units))&{3,4} for s in groups[k])
    bound=min(case.TimeOfStay,(case.HospitalDischargeDay+1)*86400,case.OffsetOfDeath)
    ranges=[[t0,seq[0].end_s]]
    last_icu=seq[0].end_s
    for j,s in enumerate(seq[1:],1):
        if s.start_s>=bound:break
        if s.start_s>ranges[-1][1]:
            next_return=min([v.start_s for v in seq[j:] if v.role=='icu_proxy' and v.start_s<bound],default=float('inf'))
            if next_return-last_icu>10800:break
            gaps.append(dict(CaseID=k,start_s=ranges[-1][1],end_s=s.start_s,previous_ICU_exit=last_icu,ICU_return=next_return,return_minutes=(next_return-last_icu)/60,return_hours_from_T0=(next_return-t0)/3600))
            ranges.append([s.start_s,s.end_s])
        else:ranges[-1][1]=max(ranges[-1][1],s.end_s)
        if s.role=='icu_proxy':last_icu=s.end_s
    assert ranges==json.loads(rec.segments)
    assert json.loads(rec.gaps_s)==[[x[1],y[0]] for x,y in zip(ranges,ranges[1:])]
    for h in (12,24):
        t=t0+h*3600
        active=any(l<=t<end for l,end in ranges)
        alive=pd.isna(case.OffsetOfDeath) or case.OffsetOfDeath>t
        inpatient=pd.notna(case.HospitalDischargeDay) and t<(case.HospitalDischargeDay+1)*86400
        qualified=active and alive and inpatient and case.HospitalDischargeType in (3129,3130,3131,3132)
        actual=r[(r.h==h)&(r.CaseID==k)]
        assert len(actual)==int(qualified)
        if qualified:
            assert actual.iloc[0].T0==t0
            checks[f'{h}_coverage_passed']+=1
dump('bridges.csv',gaps)
for h in [24,12]:
    q=r[r.h==h] 
    assert q.PatientID.is_unique
    landmarks[h]=dict(n=len(q),deaths=int(q.outcome.sum()),earlier_bridge=int((q.bridges_before>0).sum()),at_stepdown=int((q.level=='stepdown_proxy').sum()))
assert set(r[r.h==24].CaseID)<=set(r[r.h==12].CaseID)
unitlog=read('unitlog')
for row in i[i.inferred].itertuples():
    assert row.start_s==co[row.CaseID].ICUOffset
    log=unitlog[unitlog.CaseID==row.CaseID]
    assert not log.loc[log.Offset<row.start_s,'HospitalUnit'].isin([3,4]).any()
    assert set(log.loc[log.Offset==row.start_s,'HospitalUnit']) & {2,3,4,5} in ({3},{4})
assert len(i[i.inferred])==22
summary=dict(coverage=dict(checks),landmarks=landmarks,bridged=len(gaps),inferred=int(i.inferred.sum()))
print(summary)
save('episode_verification.json',summary)
