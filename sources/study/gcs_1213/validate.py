"""Independently reconcile matrices, provenance, unchanged inputs and publication manifest."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).absolute().parent))
import csv
import gzip
import importlib.util
import io
import json
import math
from collections import Counter,defaultdict
import numpy as np
from assemble import OUT, BASE, VARIANTS, EXCLUDED, TARGET
from gcs import TOKENS, PARTS, load_units, raw, parse, event, events_by_time, merge, blocked_verbal, candidate_exam
from frozen import expected_dictionary, verify_dictionary, verify_contract, matches, DICT
from workspace import checked, source, rows, packets, key, dump, sha
from zipfile import ZipFile

def reject(fn):
    try:fn()
    except ValueError:return
    raise AssertionError('Invalid fixture was accepted')

def regression():
    c='motor'
    nw=lambda t,a,v,i=1:event(c,t,a,v,'nurseCharting',i,22)
    ex=lambda t,v,i=1:event(c,t,t,v,'physicalExam',i,22)
    assert parse('eye','3-->(E3) to speech')==(3,'coded_response')
    for text in ('3-->(M3) to speech','2-->(E3) to speech','3-->(E3) spontaneous','999','', 'Unable to score due to medication'):
        assert parse('eye',text)[0] is None
    assert parse('verbal','1T')[0] is None and parse('motor','none')[0]==1
    assert blocked_verbal({22:[(3,2,9,100)]},22,4,5,1)
    assert not blocked_verbal({22:[(7,2,9,100)]},22,4,5,1)
    assert merge([],[],12)==[]
    n=[nw(21600,21600,5),nw(43200,43200,4),nw(86400,86400,2)]
    x=[ex(21600,6),ex(43200,6),ex(86400,6)]
    assert merge(n,x,24)==n
    assert merge([],x,24)[0]['triggers']==['early','whole']
    assert merge([],x,24)[1]['triggers']==['recent','whole']
    assert merge([nw(30000,49000,4)],[],24)[0]['recorded_s']==49000
    decisions={}
    assert len(events_by_time([nw(0,0,3),nw(0,0,3,2)],decisions))==1 and decisions[2]=='duplicate'
    assert not events_by_time([nw(0,0,3),nw(0,1,4,2),nw(0,1,5,3)],{})
    import gcs as g
    saved=g.raw
    front='notes/.../Neurologic/GCS/'
    assessment=[(1,22,100,front+'Score/estimated due to meds','estimated due to meds','estimated due to meds'),
                (2,22,100,front+'Motor Score/1','1','1'),
                (3,22,110,front+'Score/scored','scored','scored'),
                (4,22,110,front+'Eyes Score/4','4','4'),
                (5,22,110,front+'Motor Score/1','4','1')]
    g.raw=lambda tag:iter(assessment)
    qc=Counter()
    try:
        r=candidate_exam({22:['patient',0,1440]},{'patient':{'12':'w'}},{22:[]},io.StringIO(),qc)
    finally:
        g.raw=saved
    assert [e['concept'] for e in r['w']]==[TOKENS['eye']]
    assert qc[12,'exam','motor','unassessable_or_estimated']==1 and qc[12,'exam','motor','path_value_disagreement']==1
    with ZipFile(checked('Graph Transformer.zip')) as z:
        config=json.loads(z.read('run/run.json'))
        scaling=json.loads(z.read('references/scaling.json'))
        contract=config['contract']
        expected=expected_dictionary(z.read('assets/event_dictionary.csv').decode('utf-8-sig'),contract)
    payload=checked(DICT).read_text('utf8')
    verify_dictionary(payload,expected)
    reject(lambda:matches(b'changed','0'*64,'encoder'))
    reject(lambda:verify_dictionary('\n'.join(payload.splitlines()[:-1]),expected))
    corrupted=dict(scaling,scale={})
    reject(lambda:verify_contract(contract,config,corrupted))
    fields,table=expected
    blank=next(r for r in table if not r['training_mean'])
    altered=payload.replace(','.join(blank[f] for f in fields),','.join([*(blank[f] for f in fields[:-3]),'1','0','1']),1)
    assert altered!=payload
    reject(lambda:verify_dictionary(altered,expected))
    from vitals import merge_vital
    k=('obs:heart_rate:bpm',43200,43200,80)
    k2=('obs:heart_rate:bpm',600,600,71)
    late=('obs:heart_rate:bpm',43200,43320,82)
    assert merge_vital({k:'vitalPeriodic',k2:'vitalPeriodic'},{late:'nurseCharting'},{})=={k2:'vitalPeriodic',late:'nurseCharting'}
    assert merge_vital({k:'vitalPeriodic',k2:'vitalPeriodic'},{},{},[k[:2]])=={k2:'vitalPeriodic'}
    return ['vital_late_same_time_and_conflict','gcs_coded' ,'bad_scores','airway_pre_available','gcs_h6_h12_h24','late','duplicate',
            'last_conflicting_version','nursing_preferred_same_clock','exam_estimated_and_inconsistent','empty',
            'freeze_hash','freeze_scaling','freeze_dict_missing_row','freeze_dict_unscaled_nonblank']

def indexed(path):
    result={}
    for r in rows(path):
        w=r['window_id']
        assert w not in result
        result[w]=r
    return result

def independent_builder():
    path=checked('audit_1212/audit_m0.py')
    spec=importlib.util.spec_from_file_location('independent_m0_audit',path)
    mod=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.build

def ext_compare(db,h,d,shared,extended):
    eligible=set(json.loads(checked(OUT/'expanded_mapping.json').read_bytes()))
    total=Counter()
    for p,q in zip(packets(shared),packets(extended),strict=True):
        assert p['window_id']==q['window_id'] and p['landmark_h']==q['landmark_h']==24
        assert not eligible.intersection(e['concept'] for e in p['events'])
        events=q['events']
        assert all(e['concept'] not in EXCLUDED and 0<=e['occurred_s']<=e['recorded_s']<=86400 for e in events)
        extra=[e for e in events if e['concept'] in eligible]
        assert [e for e in events if e['concept'] not in eligible]==sorted(p['events'],key=key)
        total.update(windows=1,covered=bool(extra),records=len(extra))
    assert total['windows']==(3023 if db=='eicu' else 2290)
    return dict(total)

def same_val(x,y):
    return y=='' if x is None else bool(y) and math.isclose(float(y),x,rel_tol=0,abs_tol=1e-12)

def audit():
    report={'regression':regression(),'datasets':{},'expanded':{}}
    orig=json.loads(checked('analysis_manifest.json').read_bytes())
    for name,digest in orig['sha256'].items():
        if name!='研究计划.md':assert digest==sha(name),name
    schema=json.loads(checked('feature_order.json').read_bytes())['M0']
    cohort=indexed(source('eicu','cohort'))
    outcomes=indexed(source('eicu','outcomes'))
    assert outcomes.keys()==cohort.keys()
    units,people=load_units()
    active={(w,int(h)):k for k,p in people.items() for h,w in p.items()}
    nurse={r[0]:r for r in raw('nursing_gcs')}
    exams={r[0]:r for r in raw('exam_gcs')}
    trace={}
    with gzip.open(checked(OUT/'selected_gcs_trace.jsonl.gz'),'rt',encoding='utf8') as f:
        for row in map(json.loads,f):
            w,h=row['window_id'],row['landmark_h']
            assert w not in trace
            es=row['events']
            trace[w]=es
            for e in es:
                old=(exams if e['time_proxy'] else nurse)[e['record_id']]
                sid=old[1]
                patient,start,lim=units[sid]
                expected_t=(old[2]+start)*60
                expected_a=(old[2 if e['time_proxy'] else 3]+start)*60
                assert e['source_unit']==sid and patient==active[w,h] and 0<=old[2]<=lim
                assert 0<=expected_t<=expected_a<=h*3600
                assert (e['occurred_s'],e['recorded_s'])==(expected_t,expected_a)
                if e['time_proxy']:
                    assert int(old[4])==e['value'] and e['triggers']
                else:
                    assert parse(e['concept'].split('_')[-1].split(':')[0],old[-1])[0]==e['value']
    build=independent_builder()
    for h,n,known,deaths in [(12,3828,3786,442),(24,3023,2990,358)]:
        index=indexed(f'folds/eicu_{h}h.csv')
        assert len(index)==n and sum(bool(v['outer_fold']) for v in index.values())==known
        assert sum(outcomes[k]['hospital_death']=='1' for k in index)==deaths
        assert sum(outcomes[k]['hospital_death'] in ('0','1') for k in index)==known
        old=indexed(f'baseline/eicu_{h}h_m0.csv')
        original=(x for x in packets('events/eicu_shared_source.jsonl') if x['landmark_h']==h)
        previous={p['window_id']:{key(e)+(e['source'],) for e in p['events']} for p in original}
        for variant in VARIANTS:
            folder=OUT/variant
            m0=indexed(folder/f'{h}h_m0.csv')
            base=indexed(folder/f'{h}h_baseline.csv')
            assert m0.keys()==index.keys()==base.keys()==old.keys() and len(next(iter(m0.values())))==130
            assert list(next(iter(m0.values())))==['window_id',*schema]
            counts=Counter(windows=n,m0_cells=n*129,baseline_cells=n*7)
            seen=set()
            for p in packets(folder/f'{h}h_raw.jsonl'):
                w=p['window_id'];es=p['events']
                assert w not in seen and p['landmark_h']==h
                seen.add(w)
                assert len({key(e)[:3] for e in es})==len(es)
                selected={key(e)+(e['source'],) for e in es if e['concept'] in TOKENS.values()}
                assert selected=={key(e)+(e['source'],) for e in trace[w] if variant=='formal' or not e['time_proxy']}
                preserved={key(e)+(e['source'],) for e in es if e['concept'] not in TARGET|set(TOKENS.values())}
                assert preserved=={e for e in previous[w] if e[0] not in TARGET|set(TOKENS.values())}
                independently=build(es,h,cohort[w],Counter(),Counter(),Counter())
                assert all(same_val(independently[c],m0[w][c]) for c in schema),w
                assert all(same_val(independently[c],base[w][c]) and base[w][c]==m0[w][c] for c in BASE),w
                counts['m0_changed']+=any(m0[w][c]!=old[w][c] and not same_val(independently[c],old[w][c]) for c in schema)
                counts['empty']+=not es
            assert seen==set(index)
            for model in ('M1','M2','M3'):
                result=json.loads(checked(OUT/f'{model}_inference.json').read_bytes())[variant+str(h)]
                cube=np.load(checked(folder/f'{h}h_{model}.npz'),allow_pickle=False)
                full=indexed(folder/f'{h}h_{model}.csv')
                assert result['n']==n and result['max_replay_abs']<=1e-5
                assert full.keys()==base.keys() and list(full)==list(cube['window_id'])
                assert cube['embedding'].shape==(n,128) and np.isfinite(cube['embedding']).all()
                for (_,r),v,k in zip(full.items(),cube['embedding'],cube['window_id'],strict=True):
                    assert len(r)==136 and all(r[c]==base[k][c] for c in BASE)
                    np.testing.assert_array_equal(np.asarray(list(r.values())[8:],dtype='float32'),v)
            if h==24:
                report['expanded'][variant]=ext_compare('eicu',h,folder,folder/'24h_shared.jsonl',folder/'24h_expanded.jsonl')
            report['datasets'][variant+str(h)]=dict(counts)
        del previous
    report['expanded']['mimic']=ext_compare('mimic',24,OUT/'mimic','events/mimic_24h_shared.jsonl',OUT/'mimic/24h_expanded.jsonl')
    report['selected_gcs_provenance_windows']=len(trace)
    report['status']='PASS'
    dump(OUT/'verification.json',report)
    return report

if __name__=='__main__':
    result=audit()
    print(json.dumps(result,ensure_ascii=False),flush=True)
