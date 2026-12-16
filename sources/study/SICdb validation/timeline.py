"""Translate SICdb event clocks to the minute intervals expected by the eICU reference."""
from collections import defaultdict
from reference import Interval,HospitalOutcome,merged_episode,qualifies
from math import isnan
ICU={3,4};IMC={2,5}
def minute(x):
    assert x%60==0
    return int(x//60)
def intervals(c,rows):
    by_time=defaultdict(set)
    for r in rows:
        assert r.PatientID==c.PatientID
        if r.Offset<c.TimeOfStay:by_time[minute(r.Offset)].add(r.HospitalUnit)
    lower=minute(c.ICUOffset)
    points=sorted(by_time)
    previous=set();spans=[];trace=[]
    for at,end in zip(points,points[1:]+[minute(c.TimeOfStay)]):
        raw=by_time[at]
        active=raw-previous if len(previous)==1 and previous<raw else raw
        # At the first monitored transfer only, resolve mixed codes when
        # exactly one known monitored unit is present and it is a physical ICU.
        mapped = raw & (ICU | IMC)
        inferred = (at == lower and len(active)>1 and len(mapped)==1
                    and mapped <= ICU and not any(r.Offset<c.ICUOffset and r.HospitalUnit in ICU for r in rows))
        if inferred:
            active = mapped
        previous=active
        if at<lower:continue
        assert at<end
        role='icu_proxy' if len(active)==1 and active<=ICU else ('stepdown_proxy' if active<=IMC else 'unit_uncertain')
        trace.append(dict(CaseID=c.CaseID,start_s=at*60,end_s=end*60,raw_units=sorted(raw),inferred=inferred,units=sorted(active),role=role))
        spans.append(Interval({'unitdischargestatus':'','units':sorted(active)},role,at,end))
    return spans,trace
def origin(spans,logs):
    for s,g in zip(spans,logs,strict=True):
        if set(g['raw_units'])&ICU:
            # Do not use a later ICU stay in place of ambiguous first evidence.
            if s.role!='icu_proxy':return None,'ambiguous_first_icu'
            return s,'anchored'
    return None,'no_timed_physical_icu'
def merged(c,spans,anchor):
    # HospitalDischargeDay is day-resolution only. The right edge is an upper bound.
    discharge=None if isnan(c.HospitalDischargeDay) else int((c.HospitalDischargeDay+1)*1440)
    death=None if isnan(c.OffsetOfDeath) else minute(c.OffsetOfDeath)
    code={3129:0,3130:1,3131:0,3132:0}.get(c.HospitalDischargeType)
    state={1:'expired',0:'alive',None:'unknown'}[code]
    boundary=min((s for s in (discharge,death,minute(c.TimeOfStay)) if s is not None),default=None)
    outcome=HospitalOutcome(state,death)
    timeline,finish,gaps=merged_episode([s for s in spans if s.role!='unit_uncertain'],anchor,boundary)
    uncertain=[s for s in spans if s.role=='unit_uncertain']
    coverage=[]
    for s in timeline:
        if coverage and s.start*60<=coverage[-1][1]:coverage[-1][1]=max(coverage[-1][1],s.end*60)
        else:coverage.append([s.start*60,s.end*60])
    for a,b in gaps:
        last=max(s.end for s in timeline if s.role=='icu_proxy' and s.end<=a)
        ret=min(s.start for s in timeline if s.role=='icu_proxy' and s.start>=b)
        assert 0<b-a<=ret-last<=180
    result={}
    for h in (12,24):
        mark=anchor.start+h*60
        reason,clock=qualifies(mark,timeline,finish,discharge,outcome,uncertain)
        locations=[s.role for s in timeline if s.covers(mark)]
        if reason=='included':
            assert len(locations)==1 and all(not a<=mark<b for a,b in gaps)
            assert mark<finish and mark<discharge and (death is None or death>mark)
        result[h]=dict(reason=reason,level=locations[0] if locations else 'none',clock=clock,gap_at_landmark=int(any(a<=mark<b for a,b in gaps)),bridges_before=sum(b<=mark for a,b in gaps),stepdown_before=int(any(s.role=='stepdown_proxy' and s.start<=mark for s in timeline)))
    return code,coverage,finish,gaps,result
