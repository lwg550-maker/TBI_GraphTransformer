"""Build two reproducible eICU versions and isolated input-change statistics."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).absolute().parent))
import csv
import gzip
import json
import statistics
from collections import Counter, defaultdict
from contextlib import ExitStack
from itertools import chain
from gcs import OUT, TOKENS, PARTS, bounds, gather, merge
from vitals import build as build_vitals, TARGET
from workspace import checked, source, folder, key, packets, rows, emit, dump, sha

VARIANTS=('formal','nursing_only')
EXCLUDED={'obs:ventilator_mode:controlled_assist','therapy:antiepileptic_any:dose:mg'}
BASE=['age','sex','gcs_motor_recent_last','gcs_motor_recent_hours_ago',
      'gcs_motor_recent_missing','gcs_eye_recent_last','gcs_eye_recent_missing']

def by_window(data):
    return {p['window_id']:p for p in data}

def comparable(before,after,criteria=lambda e:True):
    return {key(e)+(e['source'],) for e in before if criteria(e)}=={key(e)+(e['source'],) for e in after if criteria(e)}

def pref(events,part,left,right,first):
    selected=[e for e in events if e['concept']==TOKENS[part] and left<=e['occurred_s']<=right]
    if not selected:return None
    return max(selected,key=lambda e:((-1 if first else 1)*e['occurred_s'],e['recorded_s']))

def write_features(prior,events,gcs,h):
    end=h*3600
    left=end-43200
    feat=prior.copy()
    for c in TARGET:
        name=c.split(':')[1]
        group=[e for e in events if e['concept']==c]
        recent=[e for e in group if e['occurred_s']>=left]
        last=max(recent,key=lambda e:(e['occurred_s'],e['recorded_s']),default=None)
        bins=defaultdict(list)
        for e in group:
            bins[min(h-1,e['occurred_s']//3600)].append(e['value'])
        feat[name+'_recent_last']=last['value'] if last else None
        feat[name+'_missing']=int(not last)
        feat[name+'_hourly_median']=statistics.median([statistics.median(v) for v in bins.values()]) if bins else None
    trace={}
    for part,c in TOKENS.items():
        name='gcs_'+part
        early=pref(gcs,part,0,21600,True)
        recent=pref(gcs,part,left,end,False)
        latest={}
        for e in sorted(gcs,key=lambda a:a['recorded_s']):
            if e['concept']==c:latest[e['occurred_s']]=e['value']
        feat[name+'_first_0_6h']=early['value'] if early else None
        feat[name+'_missing']=int(early is None)
        feat[name+'_recent_last']=recent['value'] if recent else None
        feat[name+'_recent_missing']=int(recent is None)
        feat[name+'_minimum']=min(latest.values(),default=None)
        if part=='motor':
            for label,e in [('recent_hours_ago',recent),('first_0_6h_hours_ago',early)]:
                feat[name+'_'+label]=(end-e['occurred_s'])/3600 if e else None
        trace[part]={'early':early,'recent':recent}
    return feat,trace

def thin(events,h):
    groups=defaultdict(list)
    result=[]
    for e in events:
        if e['source']=='vitalPeriodic' and e['concept'] in TARGET:
            groups[e['concept']].append(e)
        else:
            result.append(e)
    for group in groups.values():
        start=0
        while start<len(group):
            e=group[start]
            result.append(e)
            next_idx=start+1
            while next_idx<len(group) and group[next_idx]['occurred_s']<=e['occurred_s']+3600:
                next_idx+=1
            start=max(start+1,next_idx-1)
    return sorted(result,key=key)

def choose_pairs(nurse,exam):
    pairs=[]
    for part,token in TOKENS.items():
        ln={e['occurred_s']:e for e in sorted(nurse,key=lambda x:x['recorded_s']) if e['concept']==token}
        rn={e['occurred_s']:e for e in exam if e['concept']==token}
        possible=sorted((abs(t-u),t,u) for t in ln for u in rn if abs(t-u)<=1800)
        seen_left,seen_right=set(),set()
        for gap,t,u in possible:
            if t in seen_left or u in seen_right:continue
            seen_left.add(t)
            seen_right.add(u)
            pairs.append((part,gap,ln[t],rn[u]))
    return pairs

def flatten_counts(ctr):
    return [dict(group=k,n=v) for k,v in sorted(ctr.items(),key=lambda x:str(x[0]))]

def manifest_input():
    check=json.loads(checked('analysis_manifest.json').read_bytes())
    for path,digest in check['sha256'].items():
        if path=='研究计划.md': continue
        p=type(OUT)(path)
        assert not p.is_absolute() and '..' not in p.parts and sha(p)==digest,path

def run():
    manifest_input()
    for f,m in [('extraction.json','records'),('airway_extraction.json',None)]:
        d=json.loads(checked(OUT/f).read_bytes())
        assert d['mapping_sha256']==sha(OUT/'roster_mapping.json')
        for tag,meta in (d[m] if m else {'airway':d}).items():
            assert sha(OUT/(tag+'.jsonl.gz'))==meta['sha256']
    nurses,exams=gather()
    vital,vital_conflicts=build_vitals()
    print('Sources cleaned',len(vital),flush=True)
    old_meta={r['window_id']:r for h in (12,24) for r in rows(f'folds/eicu_{h}h.csv')}
    schema=json.loads(checked('feature_order.json').read_bytes())['M0']
    prior={r['window_id']:r for h in (12,24) for r in rows(f'baseline/eicu_{h}h_m0.csv')}
    assert len(schema)==129 and len(prior)==len(old_meta)==len(vital)==6851
    old_keys=dict()
    for r in old_meta.values():
        h=int(r['landmark_h'])
        old_keys[r['patient_key'],h]=r['window_id']
    extras_map=json.loads(checked('events/mapping24.json').read_bytes())
    eligible=set(extras_map)-EXCLUDED
    assert len(eligible)==7
    dump(OUT/'expanded_mapping.json',{k:extras_map[k] for k in sorted(eligible)})
    extras={}
    previous_extras={}
    for db in ('eicu','mimic'):
        cov = dict()
        for p in packets(f'events/{db}_24h_expanded.jsonl'):
            es=[e for e in p['events'] if e['concept'] in extras_map]
            cov[p['window_id']]=[e for e in es if e['concept'] in eligible]
            if db=='eicu':previous_extras[p['window_id']]=len(es)
        extras[db]=cov
    meta=Counter()
    isolated=Counter()
    pair_qc=Counter()
    cover=Counter()
    patients=defaultdict(set)
    hospital=defaultdict(set)
    lags=defaultdict(list)
    monitor_audit=Counter()
    preserved_pre={}
    with ExitStack() as stack:
        def open_file(path,compressed=False):
            if path.is_symlink() or path.is_junction():raise ValueError('Unexpected output link')
            return stack.enter_context((gzip.open if compressed else open)(path,'wt' if compressed else 'w',encoding='utf8',newline=''))
        writers={}
        files={}
        for v in VARIANTS:
            d=folder(str(OUT/v))
            for h in (12,24):
                for artifact,cols in [('m0',schema),('baseline',BASE)]:
                    writer=csv.writer(open_file(d/f'{h}h_{artifact}.csv'),lineterminator='\n')
                    writer.writerow(['window_id',*cols]);writers[v,h,artifact]=writer
                for artifact in ('raw','shared')+(('expanded',) if h==24 else ()):
                    files[v,h,artifact]=open_file(d/f'{h}h_{artifact}.jsonl')
        trace=open_file(OUT/'selected_gcs_trace.jsonl.gz',True)
        vital_delta=open_file(OUT/'vital_segment_delta.jsonl.gz',True)
        pairs=open_file(OUT/'gcs_source_pairs.jsonl.gz',True)
        for p in packets('events/eicu_shared_source.jsonl'):
            h,w=p['landmark_h'],p['window_id']
            r=old_meta[w]
            who,site,fold=r['patient_key'],r['hospital_id'],r['outer_fold'] or 'unknown_outcome'
            previous=p['events']
            new_vital=[dict(concept=c,occurred_s=t,recorded_s=a,value=v,source=s)
                       for (c,t,a,v),s in vital[w].items()]
            old_vital={key(e)+(e['source'],) for e in previous if e['concept'] in TARGET}
            new_keys={key(e)+(e['source'],) for e in new_vital}
            if h==12:
                assert old_vital==new_keys,(h,len(old_vital-new_keys),len(new_keys-old_vital))
                preserved_pre[who]=old_vital
            else:
                add,dropped=new_keys-old_vital,old_vital-new_keys
                if add or dropped:isolated[h,'vitals_changed_windows']+=1
                for c in TARGET:
                    post_sources={e['source'] for e in new_vital if e['concept']==c and e['occurred_s']>43200}
                    state='nursing' if 'nurseCharting' in post_sources else 'monitor' if post_sources else 'missing'
                    monitor_audit['post_opportunity',c,state,site]+=1
                for e in add:
                    reason='late_nursing' if e[1]<=43200<e[2] and e[4]=='nurseCharting' else ('early_restored' if e[1]<=43200 else 'late_segment')
                    monitor_audit[reason,e[0],e[4],site]+=1
                for e in dropped:monitor_audit['removed',e[0],e[4],site]+=1
                # Reconcile all earlier monitor values, including those originally suppressed.
                retained={e for e in preserved_pre[who] if e[4]!='nurseCharting'}
                previously_lost=retained-old_vital
                for e in previously_lost:
                    replaced=any(a[:2]==e[:2] and a[4]=='nurseCharting' for a in new_keys)
                    why='same_time_conflict' if e[:2] in vital_conflicts.get(w,()) else 'unexplained'
                    reason='retained' if e in new_keys else ('same_time_replaced' if replaced else why)
                    monitor_audit['old_12h_monitor_'+reason,e[0],e[4],site]+=1
                    assert reason!='unexplained'
                if add or dropped:emit(vital_delta,dict(window_id=w,added=sorted(add),removed=sorted(dropped),
                                                      late_conflicts=sorted(vital_conflicts.get(w,()))))
            constant=[e for e in previous if e['concept'] not in TARGET|set(TOKENS.values())]
            g0=[e for e in previous if e['concept'] in TOKENS.values()]
            g1=nurses[w]
            g2=merge(g1,exams[w],h)
            if not comparable(g0,g1):
                isolated[h,'nurse_changed_windows']+=1
            if not comparable(g1,g2):
                isolated[h,'exam_changed_windows']+=1
            for part,gap,l,rp in choose_pairs(g1,exams[w]):
                pair_qc[h,part,'exact' if gap==0 else 'within_30min_nonzero', 'same' if l['value']==rp['value'] else 'different']+=1
                emit(pairs,[w,part,gap,l['record_id'],rp['record_id'],l['value'],rp['value']])
            for part,c in TOKENS.items():
                key_g0=set(map(key,g0))
                add_n=[e for e in g1 if e['concept']==c and key(e) not in key_g0]
                add_p=[e for e in g2 if e['concept']==c and e['source']=='physicalExam']
                for stage,de in [('nurse_new',add_n),('exam',add_p)]:
                    isolated[h,part,stage,'records']+=len(de)
                    if de:
                        patients[h,part,stage].add(w)
                        hospital[h,part,stage].add(site)
                for phase,(a,b) in bounds(h).items():
                    for stage,seq in [('before',g0),('nursing_only',g1),('formal',g2)]:
                        avail={e['source'] for e in seq if e['concept']==c and a<=e['occurred_s']<=b}
                        category='nurseCharting' if 'nurseCharting' in avail else 'physicalExam' if avail else 'missing'
                        for grouping,value in [('total','all'),('hospital',site),('outer_fold',fold)]:
                            cover[h,stage,part,phase,grouping,value,category]+=1
            emit(trace,dict(window_id=w,landmark_h=h,events=g2))
            for v,g in zip(VARIANTS,(g2,g1),strict=True):
                plain=[{k:e[k] for k in ('concept','occurred_s','recorded_s','value','source')} for e in g]
                es=sorted([*constant,*new_vital,*plain],key=key)
                assert len({key(e)[:3] for e in es})==len(es)
                assert all(0<=e['occurred_s']<=e['recorded_s']<=h*3600 for e in es)
                vals,gs=write_features(prior[w],es,g,h)
                assert list(vals)==['window_id',*schema]
                for artifact,cols in [('m0',schema),('baseline',BASE)]:
                    writers[v,h,artifact].writerow([w,*[vals[c] for c in cols]])
                motor=gs['motor']['recent']
                if motor:
                    for typ,label in [('total','all'),('hospital',site),('outer_fold',fold)]:
                        lags[h,v,typ,label,motor['source']].append(vals['gcs_motor_recent_hours_ago'])
                selected=thin(es,h)
                for tag,ev in [('raw',es),('shared',selected)]+([('expanded',sorted(selected+extras['eicu'][w],key=key))] if h==24 else []):
                    emit(files[v,h,tag],dict(window_id=w,landmark_h=h,events=ev))
                meta[v,h,'windows']+=1
                meta[v,h,'event_raw']+=len(es)
                meta[v,h,'event_shared']+=len(selected)
                meta[v,h,'empty']+=not es
                if h==24:
                    meta[v,h,'expanded_records']+=len(extras['eicu'][w])
                    meta[v,h,'expanded_covered']+=bool(extras['eicu'][w])
    for name,ctr in [('coverage',cover),('source_pairs_summary',pair_qc),('stage_records',isolated),('build_counts',meta),('monitor_summary',monitor_audit)]:
        dump(OUT/(name+'.json'),flatten_counts(ctr))
    dump(OUT/'stage_patients_hospitals.json',[dict(group=k,patients=len(v),hospitals=len(hospital[k])) for k,v in sorted(patients.items())])
    dump(OUT/'motor_lag_distribution.json',[dict(group=k,n=len(v),minimum=min(v),median=statistics.median(v),maximum=max(v),
         p10=sorted(v)[int((len(v)-1)*.10)],p90=sorted(v)[int((len(v)-1)*.90)]) for k,v in sorted(lags.items())])
    md=folder(str(OUT/'mimic'))
    with (md/'24h_expanded.jsonl').open('w',encoding='utf8',newline='\n') as fp:
        for p in packets('events/mimic_24h_shared.jsonl'):
            p['events']=sorted(p['events']+extras['mimic'][p['window_id']],key=key)
            emit(fp,p)
    print('Completed eICU event and feature assembly',flush=True)

if __name__=='__main__':
    run()
