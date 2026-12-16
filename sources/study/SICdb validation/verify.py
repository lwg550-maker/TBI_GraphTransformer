"""Cross-check event provenance, unthinned summaries, patient alignment, risk and thresholds."""
from pathlib import Path
import sys,json,gzip
root=Path(__file__).absolute().parent
assert root==Path.cwd() and sys.dont_write_bytecode and __debug__
sys.path.insert(0,str(root))
from common import setup,digest
setup()
import numpy as np,pandas as pd
from scipy.special import expit
from scipy.stats import rankdata
from build import read,get,save,order,tokens,extra
from model_lock import restore_model
lock=get('model_lock.json')['payload']['landmarks']
sources={n:read(n).set_index('id') for n in ['data_float_h','medication','laboratory']}
cases=read('cases').set_index('CaseID')
minutes={}
for r in sources['data_float_h'].itertuples():
    if isinstance(r.rawdata,str):minutes[r.Index]=np.frombuffer(bytes.fromhex(r.rawdata[2:]),'<f4')
def check(folder):
    for name,s in get(folder/'input_hashes.json').items():assert digest(root/name)==s
    co=pd.read_csv(folder/'cohort.csv').set_index('window_id')
    mp=pd.read_csv(folder/'mapping.csv',float_precision='round_trip').set_index('code')
    trace=pd.read_csv(folder/'trace.csv.gz',float_precision='round_trip')
    assert trace.window_id.isin(co.index).all() and (trace.t>=0).all() and (trace.a>=trace.t).all() and (trace.a<=trace.window_id.map(co.h)*3600).all()
    assert (trace.code.map(mp.concept)==trace.concept).all()
    assert (trace.code.map(mp.table)==trace.table).all()
    for src,tag in zip(sources,['DataID','DrugID','LaboratoryID']):
        x=trace[trace.table==src]
        tbl=sources[src]
        assert (x.id.map(tbl.CaseID)==x.window_id.map(co.CaseID)).all()
        assert (x.id.map(tbl[tag])==x.code).all()
        a=x.a+x.window_id.map(co.T0)
        t=x.t+x.window_id.map(co.T0)
        off=x.id.map(tbl.Offset)
        val=x.value/x.code.map(mp.factor)
        if src=='data_float_h':
            single=x.clock=='completed_hour'
            assert (off[single]+3600==t[single]).all() and (t==a).all()
            np.testing.assert_allclose(x.id[single].map(tbl.Val),val[single],atol=1e-10)
            ix=(t-off)[~single]
            assert (ix%60==0).all() and ix.between(0,3540).all()
            raw=np.array([minutes[i][j] for i,j in zip(x.id[~single],ix//60)])
            np.testing.assert_allclose(raw,val[~single],atol=1e-10)
        elif src=='medication':
            assert (off==t).all() and (a==x.id.map(tbl.OffsetDrugEnd)).all()
            np.testing.assert_allclose(x.id.map(tbl.Amount),val)
        else:
            assert (off==t).all() and (t==a).all()
            np.testing.assert_allclose(x.id.map(tbl.LaboratoryValue),val)
            gas=x[x.code.isin([687,688,689])]
            assert (gas.id.map(tbl.LaboratoryType)==2296).all()
    for w,g in trace.groupby('window_id'):
        row=co.loc[w];mask=np.zeros(len(g),dtype=bool)
        for a,b in json.loads(row.segs):
            mask|=((g.t+row.T0>=a)&(g.a+row.T0<b)).to_numpy()
        assert mask.all()
    X=pd.read_csv(folder/'M0.csv',float_precision='round_trip').set_index('window_id')
    seq={}
    with gzip.open(folder/'packets.jsonl.gz','rt',encoding='utf8') as f:
        for line in f:
            packet=json.loads(line)
            seq[packet['window_id']]=[(e['source_id'],e['occurred_s'],e['recorded_s'],e['value'],e['concept']) for e in packet['events']]
    for w,g in trace[trace.encoder==1].groupby('window_id'):
        actual=list(g[['id','t','a','value','concept']].itertuples(index=False,name=None))
        assert [e for e in actual if e[-1] not in extra]==seq[w+'_shared']
        if co.at[w,'h']==24: assert actual==seq[w+'_expanded']
    ref=pd.DataFrame(index=X.index,columns=X.columns,dtype='float64')
    ref['age']=co.CaseID.map(cases.AgeOnAdmission)
    ref['sex']=co.CaseID.map(cases.Sex).map({735:1,736:-1,737:0})
    for col in X.columns:
        if col.endswith('_missing'):ref[col]=1.
    trace['hour']=np.minimum(trace.t//3600,trace.window_id.map(co.h)-1)
    trace['recent']=trace.t>=(trace.window_id.map(co.h)-12)*3600
    for name,token in tokens.items():
        g=trace.loc[trace.concept==token]
        if name.startswith('gcs_'):assert g.empty;continue
        if name=='urine_output':
            ref[name+'_sum_ml']=g.groupby('window_id').value.sum()
            ref[name+'_missing']=ref[name+'_sum_ml'].isna().astype(float)
            continue
        ref[name+'_recent_last']=g[g.recent].sort_values(['t','a']).groupby('window_id').value.last()
        ref[name+'_missing']=ref[name+'_recent_last'].isna().astype(float)
        if name+'_hourly_median' in ref:
            ref[name+'_hourly_median']=g.groupby(['window_id','hour']).value.median().groupby(level=0).median()
        else:ref[name+'_median']=g.groupby('window_id').value.median()
    np.testing.assert_allclose(X,ref,atol=1e-10,rtol=0,equal_nan=True)
    ans={'raw_event_rows':len(trace),'M0_columns':len(X.columns),'empty_windows':len(set(co.index)-set(trace.window_id)),'M0_replay':'PASS','source_trace':'PASS'}
    for h in (24,12):
        pred=pd.read_csv(folder/f'predictions_{h}h.csv',float_precision='round_trip').set_index('window_id')
        rec=lock[str(h)]
        c=co.loc[pred.index]
        assert c.h.eq(h).all() and c.PatientID.is_unique and len(c)==sum(co.h==h)
        assert (c.T0+h*3600<c.CaseID.map(cases.TimeOfStay)).all()
        assert (c.T0+h*3600<c.CaseID.map(cases.OffsetOfDeath).fillna(np.inf)).all()
        y=c.CaseID.map(cases.HospitalDischargeType).map({3129:0,3130:1,3131:0,3132:0}).to_numpy()
        np.testing.assert_array_equal(y,pred.outcome)
        metrics=get(folder/f'metrics_{h}h.json')
        primary=rec['primary'];x=pred[primary].to_numpy()
        cuts=np.quantile(rec['models'][primary]['payload']['all_eligible_probability'],[.25,.5,.75])
        np.testing.assert_array_equal(cuts,metrics['Q_cutpoints'])
        np.testing.assert_array_equal(pred.main_Q,1+(x[:,None]>cuts).sum(1))
        for model,item in rec['models'].items():
            k,v=model.split('/')
            head,cal=restore_model(item['payload']['parameters'])
            if k=='M3':
                with np.load(folder/f'{h}_M3_{v}.npz') as data:
                    np.testing.assert_array_equal(data['window_id'],pred.index)
                    matrix=np.column_stack((ref.loc[c.index,order['M3'][:7]],data['embedding']))
                    np.testing.assert_allclose(matrix,data['features'],atol=1e-10,equal_nan=True)
            else:matrix=ref.loc[c.index].to_numpy(float)
            p=cal.probability(head.logit(matrix,order[k]))
            np.testing.assert_allclose(p,pred[model],atol=1e-12,rtol=0)
            auroc=((p[y==1,None]>p[y==0]).mean()+.5*(p[y==1,None]==p[y==0]).mean())
            np.testing.assert_allclose([metrics['models'][model]['auroc'],metrics['models'][model]['brier']],[auroc,((p-y)**2).mean()],atol=1e-12)
        idx=np.random.default_rng(20261207).integers(len(c),size=(2000,len(c)))
        for name,item in metrics['paired'].items():
            a,b=name.split('-')
            delta=(y-pred[a].to_numpy())**2-(y-pred[b].to_numpy())**2
            np.testing.assert_allclose(np.quantile(delta[idx].mean(1),[.025,.975]),item['brier_interval']['ci'],atol=1e-12)
        for m in [primary,'M0/shared']:
            for i,pt in enumerate(range(5,31)):
                hi=pred[m].to_numpy()>=pt/100
                nb=((y*hi).sum()-(hi*(1-y)).sum()*pt/(100-pt))/len(c)
                assert abs(nb-metrics['DCA']['curves'][m][i])<1e-12
        ans[str(h)]={'n':len(c),'deaths':int(y.sum()),'transfer':int(c.transfer.sum()),'Q_counts':np.bincount(pred.main_Q,minlength=5)[1:].tolist(),'verified':'cohort; score; Brier; AUROC; paired intervals; DCA; Q'}
    print(ans,flush=True);save(folder/'verification.json',ans)
check(root)
