"""Parse source GCS and assemble landmark-specific nursing and exam events."""
from collections import Counter, defaultdict
import gzip
import json
import re
from extract import LABELS, TOTALS, OUT
from workspace import checked, emit, dump

PARTS = {'eye':4, 'verbal':5, 'motor':6}
TOKENS = {name:f'obs:gcs_{name}:score' for name in PARTS}
RESPONSE = {
    'eye': {
        'none':1,'no eye opening':1,'to pain':2,'to pressure':2,
        'to voice':3,'to sound':3,'to speech':3,'spontaneous':4,'spontaneously':4,
    },
    'verbal': {
        'none':1,'no verbal response':1,'incomprehensible speech':2,
        'incomprehensible sounds':2,'inappropriate words':3,'confused':4,'oriented':5,
    },
    'motor': {
        'none':1,'no motor response':1,'no movement':1,'extension to pain':2,
        'flexion to pain':3,'withdraws from pain':4,'localizes pain':5,
        'localizes to noxious stimuli':5,'obeys commands':6,'obeys simple commands':6,
    },
}
U = re.compile(r'unable to (?:score|assess|test)|not (?:assessed|test(?:able|ed))|intubat|\bett\b|sedat|paraly|estimated due to med|^[1-5]\s*t$',re.I)
CODE = re.compile(r'(\d+)\s*-->\s*\(([evm])(\d+)\)\s*(.+)')
PATH = {'eyes score':'eye','verbal score':'verbal','motor score':'motor'}
ADDED = {'Best Eye Response','Motor Response','Verbal Response'}

def raw(name):
    with gzip.open(checked(OUT/(name+'.jsonl.gz')),'rt',encoding='utf8') as f:
        yield from map(json.loads, f)

def normal(raw_value):
    return ' '.join((raw_value or '').casefold().split())

def integer(value):
    return int(value.split('.')[0]) if re.fullmatch(r'\d+(?:\.0+)?',value) else None

def parse(part, original):
    value = normal(original)
    if not value:
        return None,'empty'
    if U.search(value):
        return None,'unassessable'
    score = integer(value)
    if score is not None:
        lo, hi = (3,15) if part=='total' else (1,PARTS[part])
        return (score,'integer') if lo<=score<=hi else (None,'outside_range')
    if part=='total':
        return None,'unsupported_total'
    dictionary = RESPONSE[part]
    coded = CODE.fullmatch(value)
    if coded:
        prefix, letter, suffix, response = coded.groups()
        if prefix==suffix and letter==part[0] and dictionary.get(response)==int(prefix):
            return int(prefix),'coded_response'
        return None,'coded_response_conflict_or_unknown'
    if value in dictionary:
        return dictionary[value],'response'
    return None,'unknown_response'

def bounds(h):
    return {'early':(0,21600),'recent':((h-12)*3600,h*3600),'whole':(0,h*3600)}

def in_window(event,start,end):
    return start<=event['occurred_s']<=end

def events_by_time(versions, qc):
    """Keep individually valid versions except at a time whose last version conflicts."""
    group = defaultdict(lambda:defaultdict(list))
    for e in versions:
        group[e['concept'],e['occurred_s']][e['recorded_s']].append(e)
    result=[]
    for clocks in group.values():
        last=max(clocks)
        pairs = {a:{e['value'] for e in es} for a,es in clocks.items()}
        for a, items in clocks.items():
            if len(pairs[last])>1 or len(pairs[a])>1:
                for e in items:
                    qc[e['record_id']]='latest_conflict' if len(pairs[last])>1 else 'version_conflict'
                continue
            pick=min(items,key=lambda x:x['record_id'])
            result.append({**pick,'support_ids':sorted(e['record_id'] for e in items)})
            for e in items:
                qc[e['record_id']]='valid' if e is pick else 'duplicate'
    return result

def event(part,t,a,v,source,id,sid):
    return {'concept':TOKENS[part],'occurred_s':t,'recorded_s':a,'value':v,
            'source':source,'record_id':id,'source_unit':sid,'time_proxy':source=='physicalExam'}

def load_units():
    roster=json.loads(checked(OUT/'roster_mapping.json').read_bytes())
    return {int(k):v for k,v in roster['units'].items()},roster['people']

def airway_evidence():
    result=defaultdict(list)
    for id,sid,a,kind,start,end in raw('airway'):
        if start is not None and a is not None and 0<=start<=a:
            result[sid].append((a,start,end if end is not None and end>start else float('inf'),id))
    return result

def blocked_verbal(airways,sid,t,a,v):
    return v==1 and any(ready<=a and start<=t<stop for ready,start,stop,_ in airways[sid])

def candidate_nursing(units,people,airways,provenance):
    assessment=defaultdict(list)
    freq=Counter()
    for id,sid,obs,entry,category,label,field,value in raw('nursing_gcs'):
        part=LABELS.get((category,label,field))
        if part is None and (label in TOTALS or (label=='Glasgow coma score' and field in TOTALS) or field in TOTALS[:2]):
            part='total'
        if part is None:
            continue
        score,reason=parse(part,value)
        freq[(category,label,field,value,score,reason)]+=1
        assessment[sid,obs,entry].append((id,part,score,reason,label))
    rows=defaultdict(list)
    quality=Counter()
    for (sid,obs,entry),group in assessment.items():
        k,offset,lim=units[sid]
        t=(obs+offset)*60
        a=None if entry is None else (entry+offset)*60
        unable={p for _,p,_,r,_ in group if r=='unassessable'}
        vals=defaultdict(set)
        for _,part,value,_,_ in group:
            if value is not None:vals[part].add(value)
        comparable=all(len(vals[p])==1 for p in PARTS) and len(vals['total'])==1
        inconsistent=comparable and sum(next(iter(vals[p])) for p in PARTS)!=next(iter(vals['total']))
        for hour,w in people[k].items():
            h=int(hour)
            time_valid=a is not None and 0<=obs<=lim and 0<=t<=a<=h*3600
            if time_valid and comparable:
                quality[h,'nursing_total_compared']+=1
                quality[h,'nursing_total_disagrees']+=inconsistent
            for id,part,v,r,label in group:
                reason=r
                if not time_valid:reason='time_not_available_or_invalid'
                elif part=='total':reason='total_audit_only'
                elif 'total' in unable or part in unable:reason='documented_unassessable'
                elif inconsistent:reason='total_component_disagreement'
                elif part=='verbal' and blocked_verbal(airways,sid,obs,entry,v):reason='airway_interference'
                elif v is not None:reason='candidate'
                quality[h,'nurse',part,reason]+=1
                emit(provenance,[w,'nurseCharting',id,sid,part,t,a,v,reason,label])
                if reason=='candidate':
                    rows[w].append(event(part,t,a,v,'nurseCharting',id,sid))
    dump(OUT/'nurse_text_frequency.json',[dict(category=c,label=l,field=f,raw=v,score=s,decision=r,n=n)
                  for (c,l,f,v,s,r),n in freq.most_common()])
    return rows,quality

def candidate_exam(units, people, airways, provenance, quality):
    exams=defaultdict(list)
    for id,sid,offset,path,value,txt in raw('exam_gcs'):
        tail=path.casefold().split('/neurologic/gcs/',1)[-1]
        exams[sid,offset].append((id,tail,value,txt))
    rows=defaultdict(list)
    for (sid,obs),items in exams.items():
        who,offset,lim=units[sid]
        t=(obs+offset)*60
        status=set()
        totals=set()
        valid=defaultdict(set)
        evidence=[]
        for id,tail,raw_value,txt in items:
            bits=tail.split('/')
            value,text=normal(raw_value),normal(txt)
            if bits[0]=='score' and len(bits)==2:
                status.add(bits[1])
                if value!=bits[1] or (text!=bits[1] and not (U.search(text) and U.search(bits[1]))):
                    status.add('inconsistent_status')
            part=PATH.get(bits[0])
            if part:
                score=integer(bits[-1])
                ok=score is not None and 1<=score<=PARTS[part] and integer(value)==score and integer(text)==score
                if ok:valid[part].add(score)
                evidence.append((id,part,score if ok else None,'component' if ok else 'path_value_disagreement'))
            elif len(bits)==1 and integer(bits[0]) is not None:
                score=integer(bits[0])
                if integer(value)==integer(text)==score and 3<=score<=15:
                    totals.add(score)
                else:
                    totals.add(None)
            elif bits[0]=='score' and len(bits)==2 and integer(bits[1]) is not None:
                totals.add(integer(bits[1]))
        if status!={'scored'}:
            reason='status_conflict' if 'scored' in status else ('no_scored_status' if not status else 'unassessable_or_estimated')
        elif None in totals or len(totals)>1:
            reason='conflicting_total'
        elif all(len(valid[p])==1 for p in PARTS) and totals and sum(next(iter(valid[p])) for p in PARTS)!=next(iter(totals)):
            reason='total_component_disagreement'
        else:
            reason=None
        for hour,w in people[who].items():
            h=int(hour)
            for id,part,score,component_reason in evidence:
                decision=reason
                if not 0<=obs<=lim or not 0<=t<=h*3600:decision='time_not_available_or_invalid'
                elif decision is None:
                    if component_reason!='component':decision=component_reason
                    elif len(valid[part])>1:decision='component_conflict'
                    elif any(p==part and r!='component' for _,p,_,r in evidence):decision='conflicting_path_value'
                    elif part=='verbal' and blocked_verbal(airways,sid,obs,obs,score):decision='airway_interference'
                    else:decision='candidate'
                quality[h,'exam',part,decision]+=1
                emit(provenance,[w,'physicalExam',id,sid,part,t,t,score,decision,sorted(status)])
                if decision=='candidate':
                    rows[w].append(event(part,t,t,score,'physicalExam',id,sid))
    return rows

def merge(nurse,exam,h):
    available={token:{which for which,(left,right) in bounds(h).items()
                      if not any(e['concept']==token and in_window(e,left,right) for e in nurse)}
               for token in TOKENS.values()}
    chosen=[]
    nurse_times={(e['concept'],e['occurred_s']) for e in nurse}
    for e in exam:
        triggers=sorted(which for which,(a,b) in bounds(h).items()
                        if which in available[e['concept']] and in_window(e,a,b))
        if triggers and (e['concept'],e['occurred_s']) not in nurse_times:
            chosen.append({**e,'triggers':triggers})
    return [*nurse,*chosen]

def gather():
    units,people=load_units()
    airways=airway_evidence()
    windows={w:int(h) for person in people.values() for h,w in person.items()}
    with gzip.open(OUT/'gcs_candidate_trace.jsonl.gz','wt',encoding='utf8',compresslevel=2) as trace:
        nursing,quality=candidate_nursing(units,people,airways,trace)
        exam=candidate_exam(units,people,airways,trace,quality)
    with gzip.open(OUT/'gcs_version_trace.jsonl.gz','wt',encoding='utf8',compresslevel=2) as trace:
        for w,h in windows.items():
            for source,d in [('nurseCharting',nursing),('physicalExam',exam)]:
                qc={}
                d[w]=events_by_time(d.get(w,()),qc)
                if qc:
                    emit(trace,[w,source,qc])
                    quality.update((h,source,'version',reason) for reason in qc.values())
    dump(OUT/'gcs_quality.json',[dict(group=k,n=v) for k,v in sorted(quality.items(),key=lambda x:str(x[0]))])
    return nursing,exam
