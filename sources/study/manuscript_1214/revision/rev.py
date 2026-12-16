from pathlib import Path
import os, json, gzip,sys,subprocess,shutil
out=Path(__file__).resolve().parent
os.environ.update({k:str(out) for k in ['TEMP','TMP','TMPDIR','MPLCONFIGDIR']})
import numpy as np,pandas as pd
from sklearn.metrics import roc_auc_score
run=Path("prefit_1213_v4/runs/tbi_20261213")
sic=Path("SICdb validation")
m="M3/shared"; b="M0/shared"
def read(p):return pd.read_csv(p,index_col='window_id')
def stage(h):return json.loads((run/f'mimic_{h}h.json').read_bytes())['payload']['result']
def stats(v):
 a=np.nanpercentile(v,[50,25,75])
 return '%.1f（%.1f，%.1f）'%tuple(a)
fields=['age','gcs_motor_recent_last','gcs_eye_recent_last','gcs_motor_recent_hours_ago']+[v+'_recent_last' for v in ['sbp','heart_rate','respiratory_rate','spo2','hemoglobin','glucose','sodium','creatinine']]
labels='年龄（岁） 运动评分 睁眼评分 运动时距（h） 收缩压（mmHg） 心率（次/min） 呼吸频率（次/min） SpO₂（%） 血红蛋白（g/dL） 血糖（mg/dL） 钠（mEq/L） 肌酐（mg/dL）'.split()
base=[labels+['男性，例（%）','有效概念数','编码前序列条数']]
miss=[labels]
for i,(f,g) in enumerate([('gcs_1213/formal/24h_m0.csv','gcs_1213/formal/24h_shared.jsonl'),('baseline/mimic_24h_m0.csv','events/mimic_24h_shared.jsonl'),(sic/'M0.csv',sic/'packets.jsonl.gz')]):
 df=read(f)
 if i==2:df=df.loc[read(sic/"predictions_24h.csv").index]
 ids=set()
 with (gzip.open(g,'rt') if i==2 else open(g,encoding='utf8')) as stream:
  counts=[]
  for line in stream:
   a=json.loads(line)
   if i==2:a["window_id"]=a["window_id"].removesuffix("_shared")
   if a["landmark_h"]!=24:continue
   if a['window_id'] not in df.index:continue
   ids.add(a['window_id'])
   events=a['events']
   counts.append((len(set(e['concept'] for e in events)),len(events)))
 assert len(ids)==len(df)==len(counts)
 n=len(df)
 base.append([stats(df[k]) if df[k].count() else '不可获得' for k in fields]+['%d（%.1f）'%((df.sex==1).sum(),(df.sex==1).mean()*100),*map(stats,zip(*counts))])
 miss.append(['%d（%.1f）'%(n-df[k].count(),100*(1-df[k].count()/n)) for k in fields])
 print(n,base[-1])
def interval(x):
 a,l,u=x[0],*np.percentile(x[1:],[2.5,97.5])
 return f'{a:.2f} [{l:.2f}, {u:.2f}]'
dcat=[];quota=[];plots={}
for h in [24,12]:
 df=read(run/f'mimic_{h}h_predictions.csv').join(read('gcs_1213/cohort/mimic_outcomes.csv'),validate='1:1').dropna(subset=['hospital_death'])
 n=len(df);y=df.hospital_death.to_numpy()
 assert (n,y.sum())=={24:(2286,306),12:(2876,374)}[h]
 rng=np.random.default_rng(20261207)
 idx=np.vstack([np.arange(n),rng.integers(n,size=(2000,n))])
 yy=y[idx];deaths=yy.sum(1)
 curves=[];caps=[]
 for model in [b,m]:
  p=df[model].to_numpy()
  v=p[idx]
  nb=[]
  for t in range(5,31):
   flags=v>=t/100
   tp=(flags*yy).sum(1);count=flags.sum(1)
   z=100*(tp-(count-tp)*t/(100-t))/n
   nb.append(z)
   if t%5==0:
    dcat.append([h,t,model[:2],int(count[0]),int(tp[0]),int(count[0]-tp[0]),interval(count*100/n),interval(tp*100/deaths),interval(z)])
  curves.append(np.array(nb))
  # Equal workloads. Fractional weighting at the boundary for tied risks.
  cc=[]
  for frac in [.1,.2,.25,.3]:
   k=round(frac*n)
   boundary=np.partition(v,n-k,axis=1)[:,n-k,None]
   top=v>boundary; tie=v==boundary
   hit=(top*yy).sum(1)+(k-top.sum(1))*(tie*yy).sum(1)/tie.sum(1)
   cc.append(100*hit/deaths)
  caps.append(cc)
 for j,frac in enumerate([.1,.2,.25,.3]):
  quota.append([h,int(100*frac),round(frac*n),interval(caps[0][j]),interval(caps[1][j]),interval(caps[1][j]-caps[0][j])])
 plots[h]=(curves,y.mean(),df[m].to_numpy())
print(quota)
print(str(stage(24)['decision_curve']['net_benefit_differences'])[:220])
print(json.loads((sic/'metrics_24h.json').read_bytes()).keys())


import pickle
