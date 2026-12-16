from pathlib import Path
import sys,json,hashlib,platform
root=Path(__file__).absolute().parent
assert root==Path.cwd() and sys.dont_write_bytecode and __debug__
sys.path.insert(0,str(root))
from common import setup,digest
setup()
from build import save,get
import pandas as pd,numpy as np
from scipy.stats import binomtest
from importlib.metadata import version
ms=[];ds=[];qs=[];ps=[]
def ci(x):return x['ci'] or [None,None]
for s,folder in [('SICdb validation',root)]:
 for h in [24,12]:
    obj=get(folder/f'metrics_{h}h.json')
    assert get(folder/'verification.json')[str(h)]['n']==obj['models']['M3/shared']['n']
    for k,row in obj['models'].items():
        m=dict(cohort=s,h=h,model=k,n=row['n'],deaths=row['deaths'],observed=row['deaths']/row['n'],predicted=row['mean_predicted'])
        for name,val,iv in [('Brier',row['brier'],row['brier_interval']),('AUROC',row['auroc'],row['auroc_interval']),('obs_minus_pred',row['calibration_bias'],row['overall']),('intercept',row['calibration_intercept'],row['calibration_line_intervals']['intercept']),('slope',row['calibration_slope'],row['calibration_line_intervals']['slope']),('bias_at_20pct',row['local']['estimate'],row['local'])]:
            m[name]=val;m[name+'_lower'],m[name+'_upper']=ci(iv);m[name+'_valid']=iv['valid_replicates']
        ms.append(m)
    for name,x in obj['paired'].items():
        lo,hi=ci(x['brier_interval'])
        ps.append(dict(cohort=s,h=h,contrast=name,n=x['n'],deaths=x['deaths'],delta=x['delta_brier'],lower=lo,upper=hi))
    for g in obj['fixed_q']['groups']:
        j=g['q'];left,right=g.pop('binomial_exact_95') or [None,None]
        qs.append(dict(cohort=s,h=h,**g,lower_exact=left,upper_exact=right,share=g['scored']/obj['models']['M3/shared']['n'],death_fraction=g['deaths']/obj['models']['M3/shared']['deaths']))
    d=obj['DCA']
    for i,pt in enumerate(d['threshold_pct']):
        for k,vals in {**d['curves'],**d['net_benefit_differences']}.items():
            lo=hi=None
            if pt in d['representative']['threshold_pct']:
                j=d['representative']['threshold_pct'].index(pt)
                lo,hi=[z[j] for z in d['representative']['values'][k]['ci']]
            ds.append(dict(cohort=s,h=h,threshold_pct=pt,strategy_or_contrast=k,NB=vals[i],lower=lo,upper=hi))
for name,rows in [('performance',ms),('contrasts',ps),('quartiles',qs),('net_benefit',ds)]:
    pd.DataFrame(rows).to_csv(name+'.csv',index=False,encoding='utf-8-sig')
