from pathlib import Path
import pandas as pd,numpy as np,json,sys,os,collections
out=Path(__file__).resolve().parent
sic=Path('SICdb validation')
sys.path.insert(0,str(sic.resolve()))
from calibration_eval import spline_design,spline_fit,probability_logit,local_support,draw_rows,expit
pol=json.loads((sic/'policy.json').read_bytes());s=pol['advancement'];boot=pol['bootstrap']
for h in [24,12]:
 d=pd.read_csv(sic/f'predictions_{h}h.csv',float_precision='round_trip')
 p=d['M3/shared'].values;y=d.outcome.values
 print(h,pd.crosstab(d.transfer,d.outcome),local_support(y,p,s))
 if h==12:continue
 z=probability_logit(p);kn=np.quantile(z,s['spline_knot_quantiles']);x=spline_design(z,kn);t=spline_design(probability_logit(.2),kn)
 c=collections.Counter();vals=[]
 for ix in draw_rows(len(y),boot):
  b,r=spline_fit(x[ix],y[ix]);r=r or local_support(y[ix],p[ix],s)[1];c[r]+=1
  if not r:vals.append(expit(t@b)-.2)
 print(c,np.percentile(vals,[2.5,97.5]))
 assert len(vals)==1724
run=Path('prefit_1213_v4/runs/tbi_20261213')
for h in [24,12]:
 a=pd.read_csv(run/f'mimic_{h}h_predictions.csv').merge(pd.read_csv('gcs_1213/cohort/mimic_outcomes.csv'),on='window_id',validate='1:1')
 print(h,len(a),a.hospital_death.value_counts(dropna=False),a['M3/shared'].isna().sum())
def stage(n):return json.loads((run/(n+'.json')).read_bytes())['payload']['result']
a=stage('round2');o=a['oof'];keys=list(o);w=o[keys[0]]['windows']
print(keys)
assert all(o[k]['windows']==w for k in keys)
df=pd.read_csv('folds/eicu_24h.csv').merge(pd.read_csv('gcs_1213/cohort/eicu_outcomes.csv'),on='window_id').set_index('window_id').loc[w]
mask=df.hospital_death.notna().values;df=df[mask]
ps=np.array([o[k]['calibrated_probability'] for k in keys],float)[:,mask]
y=df.hospital_death.values
print(df.hospital_id.dtype,len(y),sum(y))
from scipy.stats import rankdata
def auc(j):
 n=y[j].sum()
 return (rankdata(ps[:,j],axis=1)@y[j]-n*(n+1)/2)/(n*(len(j)-n))
A=auc(np.arange(len(y)))
for i,k in enumerate(keys):assert abs(A[i]-a['report']['common_profile'][k]['auroc'])<1e-10
L=(ps-y)**2
aa=[];bb=[]
for j in draw_rows(len(y),boot,df.outer_fold,df.hospital_id):
 aa.append(auc(j));bb.append(L[:,j].mean(1))
for i in range(4,7):
 k=keys[i]+'-'+keys[i-3]
 ci=np.percentile(np.array(bb)[:,i]-np.array(bb)[:,i-3],[2.5,97.5])
 print(k,ci,a['report']['paired'][k]['brier_interval']['ci'])
np.savez(out/'paired.npz',A=A,B=L.mean(1),aa=aa,bb=bb)

