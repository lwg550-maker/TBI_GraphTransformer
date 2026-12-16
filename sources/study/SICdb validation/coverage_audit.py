from pathlib import Path
import sys
base=Path(__file__).absolute().parent
assert base==Path.cwd() and sys.dont_write_bytecode
sys.path.insert(0,str(base))
from build import *
co=pd.read_csv('cohort.csv').set_index('window_id')
T=defaultdict(set)
for df in pd.read_csv('trace.csv.gz',usecols=['window_id','concept'],chunksize=300000):
    for w,token in df.drop_duplicates().itertuples(index=False,name=None):T[w].add(token)
presence=pd.DataFrame({k:[int(v in T[w]) for w in co.index] for k,v in tokens.items()},index=co.index)
assert presence.shape==(len(co),40)
presence.to_csv('presence.csv')
audit=[];byconcept=[]
for h in (24,12):
    sample=co[co.h==h]
    masks={'all':sample.index,'S06_only':sample[sample.main_S06==1].index,'text_added':sample[sample.main_S06==0].index,
       'ICU_at_landmark':sample[sample.level=='icu_proxy'].index,'stepdown_at_landmark':sample[sample.level=='stepdown_proxy'].index}
    for name,idx in masks.items():
        present=presence.loc[idx]
        N=len(idx)
        if N==0:continue
        n=present.sum(1)
        nv=present[sorted(vitals)].sum(1)
        nl=present[sorted(set(lab.values())|{'anion_gap'})].sum(1)
        for k,v in present.sum().items():byconcept.append(dict(h=h,group=name,concept=tokens[k],n=v,denom=N,fraction=v/N))
        audit.append(dict(h=h,group=name,n=N,deaths=sample.loc[idx,'outcome'].sum(),unique_concepts=(present.sum()>0).sum(),vitals=(nv>0).sum(),all7=(nv==7).sum(),lab=(nl>0).sum(),both=((nv>0)&(nl>0)).sum(),empty=(n==0).sum(),over20=(n>20).sum(),q25=n.quantile(.25),median=n.median(),q75=n.quantile(.75),median_vitals=nv.median(),median_lab=nl.median()))
dump('group_coverage.csv',audit)
dump('concept_by_group.csv',byconcept)
print(pd.DataFrame(audit).to_string(index=False))
for row in pd.read_csv('coverage.csv').itertuples():
    if row.concept in extra:continue
    assert presence.loc[co.h==row.h,row.concept.split(':')[1]].sum()==row.patients
