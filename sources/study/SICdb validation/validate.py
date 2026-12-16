"""Isolated locked external validation. No risk head fitting, calibration updates or threshold selection."""
import sys,os,gzip,json
from pathlib import Path
here=Path(__file__).absolute().parent
assert Path.cwd()==here and sys.dont_write_bytecode and __debug__
sys.path.insert(0,str(here))
from common import setup,digest
setup()
from build import get,order,save,extra,tokens
import numpy as np,pandas as pd,torch
from model_lock import verify_lock,restore_model
from batch import score
from frozen import open_frozen
from evaluation import assign_q,draw_rows,interval
from external import external_performance
from line_ci import calibration_line_intervals
from decision_curve import compute_dca
from scipy.stats import binomtest
from scipy.special import expit
torch.set_num_threads(4);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True)
policy=get('policy.json')
lock=get('model_lock.json')
assert digest(here/'model_lock.json')==get('results_manifest.json')['sha256_output']['model_lock.json']=='7d5b51c98bb0930c0f46509b2a7a15be2ca1bb91ae22d5f00b71cd73fa7018ea'
prov=get('results_manifest.json')['provenance']
assert digest(here/'policy.json')==prov['rules_sha256'] and digest(here/'prefit_manifest.json')==prov['fit_input_sha256']
locked=verify_lock(lock,prov,'clinical',order,policy['inheritance'])
for row in locked['landmarks'].values():
    assert row['primary']=='M3/shared'
    assert digest(here/'Graph Transformer.zip')==row['models']['M3/shared']['payload']['input']['encoder_sha256']
api,net,contract=open_frozen('M3')
def verify_score(x,param,p):
    # Independent implementation of the locked numeric transform, dot product and calibration.
    x=x.copy()
    take=[i for i,k in enumerate(param['columns']) if k not in param['kept_unscaled']]
    raw=x[:,take]
    x[:,take]=(np.where(np.isnan(raw),np.asarray(param['training_median']),raw)-param['training_mean'])/param['training_sd']
    eta=(x*np.asarray(param['coefficient'])).sum(axis=1)+param['risk_intercept']
    a=param['calibration']
    np.testing.assert_allclose(expit(a['intercept']+a['slope']*eta),p,atol=1e-12,rtol=0)
def exact(a,b):
    return list(binomtest(int(a),int(b)).proportion_ci(method='exact')) if b else None
def run(folder):
    for f,s in get(folder/'input_hashes.json').items():assert digest(here/f)==s,f
    cohort=pd.read_csv(folder/'cohort.csv').set_index('window_id')
    m0=pd.read_csv(folder/'M0.csv',float_precision='round_trip').set_index('window_id')
    baseline=pd.read_csv(folder/'baseline.csv',float_precision='round_trip').set_index('window_id')
    assert list(m0)==order['M0'] and list(baseline)==order['M3'][:7] and cohort.index.is_unique
    assert m0.index.equals(baseline.index) and set(cohort.index)==set(m0.index)
    pd.testing.assert_frame_equal(baseline,m0[list(baseline)])
    assert (baseline.iloc[:,[4,6]]==1).all().all() and baseline.iloc[:,[2,3,5]].isna().all().all()
    assert cohort.index.is_unique and not cohort.duplicated(['h','PatientID']).any()
    records=[];seq={};added={}
    with gzip.open(folder/'packets.jsonl.gz','rt',encoding='utf8') as f:
        for line in f:
            row=json.loads(line);key=row['window_id'];w,v=key.rsplit('_',1)
            assert w in cohort.index and cohort.at[w,'h']==row['landmark_h'] and key not in seq
            events=row['events']
            assert all(e['concept'] in set(tokens.values())|set(extra) and 0<=e['occurred_s']<=e['recorded_s']<=row['landmark_h']*3600 for e in events)
            if v=='expanded':
                assert row['landmark_h']==24 and [e for e in events if e['concept'] not in extra]==seq[w+'_shared']
                added[w]=len(events)-len(seq[w+'_shared'])
            else:assert not any(e['concept'] in extra for e in events)
            seq[key]=events
            z=api.prepare_window(row,contract,require_id=True,thin_concepts=None)
            assert len(z[1][0])==len(events)
            records.append(z)
    records.sort(key=lambda z:(len(z[1][0]),z[0]))
    a=score(api,net,records,16,2048)
    b=score(api,net,records[::-1],11,1870)
    assert a.keys()==b.keys()==seq.keys()
    diff=max(float(abs(a[w]-b[w]).max()) for w in a)
    assert diff<=1e-5
    print(folder,'max replay difference',diff,flush=True)
    for h in (24,12):
        sample=cohort.loc[cohort.h==h]
        keys=sample.index.tolist()
        rec=locked['landmarks'][str(h)]
        scores={};prediction=sample[['h','outcome','transfer']].copy()
        if h==24:prediction['additional_events']=[added[w] for w in keys]
        for name,model in rec['models'].items():
            k,v=name.split('/')
            pars=model['payload']['parameters']
            head,cal=restore_model(pars)
            if k=='M0':x=m0.loc[keys].to_numpy(float)
            else:
                vec=np.stack([a[w+'_'+v] for w in keys])
                assert vec.shape==(len(keys),128) and np.isfinite(vec).all()
                x=np.column_stack((baseline.loc[keys].to_numpy(float),vec))
                np.savez_compressed(folder/f'{h}_{k}_{v}.npz',embedding=vec,features=x,columns=order[k],window_id=keys)
            assert x.shape==(len(keys),129 if k=='M0' else 135)
            risk=cal.probability(head.logit(x,order[k]))
            assert np.isfinite(risk).all()
            verify_score(x,pars,risk)
            scores[name]=dict(zip(keys,risk,strict=True));prediction[name]=risk
        cuts=rec['Q_cutpoints'];primary=rec['primary']
        prediction['main_Q']=assign_q(prediction[primary].values,cuts)
        np.testing.assert_array_equal(prediction.main_Q,1+np.searchsorted(cuts,prediction[primary],side='left'))
        prediction.to_csv(folder/f'predictions_{h}h.csv')
        y=sample.outcome.to_numpy(float)
        results=external_performance(keys,y,scores,rec,policy)
        results['Q_cutpoints']=cuts;results['max_embedding_difference']=diff
        results['DCA']=compute_dca(keys,y,scores,primary,policy['dca'],'sicdb',h)
        for name,item in results['models'].items():
            x=prediction[name].to_numpy(float);ok=np.isfinite(y)
            item['mean_predicted']=float(x[ok].mean())
            item['calibration_line_intervals']=calibration_line_intervals(y[ok],x[ok],policy['bootstrap'])
        for g in results['fixed_q']['groups']:g['binomial_exact_95']=exact(g['deaths'],g['known'])
        if h==24:
            groups={}
            for flag in (False,True):
                sel=(prediction.additional_events.values>0)==flag
                obs=y[sel];r=prediction['M3/shared'].values[sel];q=prediction['M3/expanded'].values[sel]
                valid=np.isfinite(obs)
                delta=((obs-q)**2-(obs-r)**2)[valid]
                groups[str(flag)]=dict(n=int(sel.sum()),deaths=int(np.nansum(obs)),delta_expanded_minus_shared=float(delta.mean()) if len(delta) else None,interval=interval([delta[i].mean() for i in draw_rows(len(delta),policy['bootstrap'])],2000))
            results['expansion_coverage']=groups
        save(folder/f'metrics_{h}h.json',results)
        print(folder,h,len(keys),int(np.nansum(y)),results['paired']['M3/shared-M0/shared']['delta_brier'],flush=True)
if __name__=='__main__':
    run(here)
