"""Build both databases' frozen encoder inputs from checked cohort releases."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).parent))
from workspace import *
import gzip,math
from collections import Counter,defaultdict
from contextlib import ExitStack
from zipfile import ZipFile
from itertools import zip_longest
D=folder('events')
bundles={'M1':'Transformer.zip','M2':'GNN.zip','M3':'Graph Transformer.zip'}
def release():
    packages={}
    for m,f in bundles.items():
        assert sha(f) in checked('研究计划.md').read_text(encoding='utf8')
        with ZipFile(checked(f)) as z:
            assert z.testzip() is None
            digest={line.split('  ',1)[1]:line.split('  ',1)[0] for line in z.read('SHA256SUMS').decode().splitlines() if line.strip()}
            assert len(z.namelist())==len(set(z.namelist()))
            assert set(digest)=={n for n in z.namelist() if n!='SHA256SUMS' and not n.endswith('/')}
            for n,h in digest.items():
                assert hashlib.sha256(z.read(n)).hexdigest()==h
                if n.endswith(('.py','/assets/ontology.json')) or n in ('encoder.pt','release.json','references/periodic/manifest.json','run/run.json','references/scaling.json','examples/raw.jsonl','examples/selected.jsonl'):
                    assert '..' not in Path(n).parts and not Path(n).is_absolute()
                    q=folder(Path('encoders')/m/Path(n).parent)/Path(n).name
                    if q.exists():assert sha(q)==h
                    else:
                        with q.open('xb') as out:out.write(z.read(n))
            spec=json.loads(z.read('run/run.json'))['contract']
            rel=json.loads(z.read('release.json'))
            assert rel['embedding_width']==128 and rel['selected_epoch']==8 and rel['encoder_sha256']==digest['encoder.pt']
            assert spec['scaling']==json.loads(z.read('references/scaling.json'))['scale']
            assert set(vitals().values())==set(json.loads(z.read('references/periodic/manifest.json'))['sampled_concepts'])
            if packages:
                assert base['scaling']==spec['scaling'] and base['vocabulary']==spec['vocabulary']
                assert packages['M1']['files']['thin_window.py']==digest['thin_window.py']
            else:base=spec
            packages[m]=dict(zip=f,sha256=sha(f),encoder_sha256=rel['encoder_sha256'],epoch=8,files=digest)
    dump('encoders/verification.json',packages)
    return base
def extra_map(spec):
    cov=checked('pretraining/concept_coverage.csv')
    assert sha(cov) in checked('研究计划.md').read_text(encoding='utf8')
    support={r['concept'] for r in rows(cov) if int(r['train_reused'])+int(r['train_supplement'])>0}
    em={r['mimic_concept']:r for r in rows(source('eicu','expansion_crosswalk')) if r['landmark_h']=='24' and int(r['eicu_events'] or 0)>0 and r['mimic_concept'] in support}
    mm={r['concept']:r for r in rows(source('mimic','expansion_crosswalk'))}
    expected={'obs:ventilator_mode:controlled_assist','procedure:extubation','procedure:intubation',
              'procedure:invasive_ventilation_order:start','procedure:invasive_ventilation_order:stop',
              'therapy:antiepileptic_any:dose:mg','therapy:antiepileptic_any:dose_unquantified',
              'therapy:osmotherapy_any:dose:mL','therapy:transfusion_any:dose:mL'}
    assert expected==set(em) and expected<=set(spec['vocabulary'])
    for c,r in em.items():
        assert (c in spec['scaling'])==c.endswith((':mg',':mL'))
        for k in ('occurrence','available','source','rule'):
            assert r['mimic_'+k] and r['mimic_'+k]==mm[c][k]
        assert r['eicu_occurrence'] and r['eicu_availability'] and r['eicu_rule']
    dump(D/'mapping24.json',em)
    return em,support
def extensions(db,shared,extra,cohort):
    traces=Counter()
    if db=='eicu':
        for r in rows(source(db,'expanded_event_sources')):
            c=r['concept']
            if r['landmark_h']!='24' or c not in extra:continue
            assert r['source_table']==extra[c]['eicu_source'] and r['source_record_id']
            traces[r['window_id'],c,int(r['occurred_s']),int(r['recorded_s']),float(r['value']) if r['value'] else None]+=1
    ledger=Counter();rejected=Counter();data={};ref={}
    for p in packets(source(db,'expanded_events')):
        if p['landmark_h']!=24:continue
        w=p['window_id']
        assert w in cohort and int(cohort[w]['landmark_h'])==24 and w not in data
        data[w]=[]
        used=set()
        for e in p['events']:
            c,t,a,v=key(e)
            if c in shared:
                used.add(key(e))
                continue
            if c not in extra:
                rejected[c]+=1
                continue
            assert 0<=t<=a<=86400
            assert ((c.endswith((':mg',':mL')) and v is not None and math.isfinite(v) and v>0)
                    or (not c.endswith((':mg',':mL')) and v is None))
            if db=='eicu':
                k=(w,c,t,a,v)
                assert traces[k]>=1
                del traces[k]
            ledger[c]+=1
            data[w].append(dict(e,source=extra[c][db+'_source']))
        assert len(set(map(key,data[w])))==len(data[w])
        ref[w]=hashlib.sha256(repr(sorted(used)).encode()).hexdigest()
    assert not traces and set(data)=={k for k,r in cohort.items() if r['landmark_h']=='24'}
    assert set(ledger)==set(extra)
    return data,ref,dict(kept_by_token=dict(ledger),excluded_by_token=dict(rejected),patients=sum(bool(v) for v in data.values()),records=sum(ledger.values()))
def independent_check(events):
    # Independent linear walk equivalent to package bisect-based selection.
    by=defaultdict(list);kept=set()
    for e in events:
        if e['source']=='vitalPeriodic':by[e['concept']].append(e)
        else:kept.add(key(e))
    for stream in by.values():
        stream.sort(key=lambda x:x['occurred_s'])
        i=0
        while i<len(stream):
            kept.add(key(stream[i]))
            j=i+1
            while j<len(stream) and stream[j]['occurred_s']<=stream[i]['occurred_s']+3600:j+=1
            i=max(i+1,j-1)
    return kept
def adapt(db,extra,support,spec):
    from thin_window import thin_events
    groups={r['concept']:r['group'] for r in json.loads(source(db,'feature_schema').read_bytes()) if 'concept' in r}
    assert len(groups)==40 and set(groups)<=set(spec['scaling']) & support
    cohort={r['window_id']:r for r in rows(source(db,'cohort'))}
    additions,ref,meta=extensions(db,groups,extra,cohort)
    print(db,meta['patients'],meta['records'],flush=True)
    vit=set(vitals().values())
    counts={12:Counter(),24:Counter()}; covered=Counter()
    provenance={'mimic':{'lab':'labevents','urine':'outputevents','vital':'chartevents','resp':'chartevents','gcs':'chartevents'},
                'eicu':{'lab':'lab','urine':'intakeOutput','resp':'respiratoryCharting','gcs':'nurseCharting'}}[db]
    with ExitStack() as stack:
        if db=='eicu':
            proof=D/'vital_evidence.jsonl.gz'
            receipt=json.loads(checked(D/'source_replay.json').read_bytes())
            assert receipt['verified'] and receipt['evidence_sha256']==sha(proof)
            evidence=stack.enter_context(gzip.open(proof,'rt',encoding='utf8'))
        def op(n):
            return stack.enter_context((D/(db+'_'+n)).open('w',encoding='utf8',newline='\n'))
        selected={h:op(f'{h}h_shared.jsonl') for h in counts}
        traced=op('shared_source.jsonl')
        expanded=op('24h_expanded.jsonl')
        qc=csv.writer(op('counts.csv'))
        qc.writerow(['window_id','landmark_h','raw','periodic_before','periodic_after','visible_shared','visible_extra'])
        for p in packets(source(db,'shared_events')):
            w,h,events=p['window_id'],p['landmark_h'],p['events']
            patient=cohort.pop(w)
            assert h==int(patient['landmark_h']) and int(patient['visible_events'])==len(events)
            assert len(set(map(key,events)))==len(events)
            if h==24:assert ref.pop(w)==hashlib.sha256(repr(sorted(map(key,events))).encode()).hexdigest()
            if db=='eicu':
                ev=json.loads(next(evidence))
                assert ev['window_id']==w and ev['landmark_h']==h
                lookup={tuple(e[:4]):e[4] for e in ev['events']}
            for e in events:
                c,t,a,v=key(e)
                assert c in groups and 0<=t<=a<=3600*h and math.isfinite(v)
                e['source']=lookup.pop(key(e)) if db=='eicu' and c in vit else provenance[groups[c]]
            if db=='eicu':assert not lookup
            emit(traced,p)
            keep=thin_events(events,h,vit)
            assert set(map(key,keep))==independent_check(events)
            assert {e['concept'] for e in keep}=={e['concept'] for e in events}
            keep.sort(key=lambda e:(e['occurred_s'],e['recorded_s'],e['concept'],e['value']))
            emit(selected[h],dict(p,events=keep))
            add=additions.pop(w) if h==24 else []
            if h==24:
                emit(expanded,dict(p,events=sorted(keep+add,key=lambda e:(e['occurred_s'],e['recorded_s'],e['concept'],e['value'] is not None,e['value'] or 0))))
            before=sum(x['source']=='vitalPeriodic' for x in events)
            after=sum(x['source']=='vitalPeriodic' for x in keep)
            assert before-after==len(events)-len(keep)
            qc.writerow([w,h,len(events),before,after,len(keep),len(add)])
            counts[h].update(patients=1,raw=len(events),visible=len(keep),empty=int(not keep),periodic_raw=before,
                             periodic_kept=after,periodic_patients=int(before>0),patients_thinned=int(before!=after),
                             extra=len(add),patients_extra=int(bool(add)),lost_concepts=0)
            covered.update((h,e['concept']) for e in keep)
        assert not cohort and not ref and not additions
        assert db!='eicu' or next(evidence,None) is None
    assert all(len([c for time,c in covered if time==h])==40 for h in counts)
    return dict(windows=counts,expansion24=meta,coverage={h:{c:covered[h,c] for c in sorted(groups)} for h in counts})
if __name__=='__main__':
    spec=release()
    sys.path.insert(0,str(ROOT/'encoders/M1'))
    extra,support=extra_map(spec)
    qc={}
    for db in ('eicu','mimic'):
        qc[db]=adapt(db,extra,support,spec)
        print(qc[db]['windows'],flush=True)
    dump(D/'verification.json',qc)
