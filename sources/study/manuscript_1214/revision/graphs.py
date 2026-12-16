from pathlib import Path
import json,pickle,os,sys,shutil,subprocess
out=Path(__file__).resolve().parent
os.environ.update({k:str(out) for k in ['TEMP','TMP','TMPDIR','MPLCONFIGDIR']})
run=Path("prefit_1213_v4/runs/tbi_20261213")
sic=Path("SICdb validation")
import numpy as np,pandas as pd
import runpy
plots=runpy.run_path(str(out/'rev.py'))['plots']
def stage(n):return json.loads((run/(n+'.json')).read_bytes())['payload']['result']
m='M3/shared';b='M0/shared'
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter
from matplotlib.patches import FancyBboxPatch
src=(run/'plot_results.py').read_text(encoding='utf8')
exec(src[src.index('def setup_style'):src.index('def stage')].replace('require(journal == "nature", "Unrecognized plotting style")','assert journal=="nature"'))
exec(src[src.index('def label'):src.index('def validation_figures')])
FIGURES=out
setup_style(journal="nature")
spec=dict(title='Study design',canvas=dict(width=1000,height=450),style={'font_size':16},nodes=[],edges=[])
for i,lab in enumerate(['eICU without TBI\n104,942 training patients','Frozen encoders\n128 features per patient','Adult TBI at 24 h\neICU, 118 hospitals','3,023 eligible\n2,990 known outcomes','Hospital-grouped validation\n4 shared + 3 extended models','Model lock at 24 h\nSeparate fit at 12 h','MIMIC-IV at 24 h\n2,290 scored, 2,286 known','SICdb at 24 h\n98 scored, 98 known','Risk and calibration\nFixed groups and net benefit']):
 x,y=[(165,60),(500,60),(165,210),(500,210),(835,210),(835,60),(165,375),(500,375),(835,375)][i]
 spec['nodes'].append(dict(id=str(i),x=x,y=y,width=302,height=90,shape='rounded',label=lab,fill='#E7F2EF',stroke='#326454'))
# Flow from cohort and source to the two validation populations
for i,(x,y) in enumerate([(160,53),(160,169),(500,53),(500,169),(330,287),(330,402),(835,287),(835,402),(835,107)]):
 spec['nodes'][i].update(x=x,y=y,height=78)
spec['nodes'][8]['label']='Validation targets\nRisk, Q groups and net benefit'
for a,c in [(0,1),(2,3),(1,4),(3,4),(4,5),(5,7),(6,8),(7,8)]:
 spec['edges'].append({'from':str(a),'to':str(c)})
# Place the two validations side by side under a common lock.
for i,(x,y) in enumerate([(165,50),(165,162),(835,50),(835,162),(500,162),(500,275),(165,393),(835,393),(500,393)]):
 spec['nodes'][i].update(x=x,y=y)
spec['edges']=[{'from':str(a),'to':str(c)} for a,c in [(0,1),(2,3),(1,4),(3,4),(4,5),(5,6),(5,7),(6,8),(7,8)]]
(out/'design.json').write_text(json.dumps(spec),encoding='utf8')
def save(fig,i):
 fig.savefig(out/f'Figure_{i}.pdf');fig.savefig(out/f'Figure_{i}.png',dpi=600);plt.close(fig)
fig=plt.figure(figsize=(7.2,3.24));ax=fig.add_axes([0,0,1,1]);ax.set(xlim=(0,1000),ylim=(450,0));ax.axis('off')
for edge in spec['edges']:
 n,k=[spec['nodes'][int(edge[t])] for t in ('from','to')]
 x,y=n['x'],n['y'];u,v=k['x'],k['y']
 if y==v: pts=[(x+150*np.sign(u-x),y),(u-150*np.sign(u-x),v)]
 elif x==u:pts=[(x,y+39),(u,v-39)]
 else:pts=[(x+150*np.sign(u-x),y),(u,y),(u,v-39)]
 for j,(p,q) in enumerate(zip(pts,pts[1:])):
  ax.annotate('',q,p,arrowprops=dict(arrowstyle='->' if j==len(pts)-2 else '-',shrinkA=0,shrinkB=0,color='#45645c',lw=.85))
for n in spec['nodes']:
 x,y=n['x'],n['y']
 ax.add_patch(FancyBboxPatch((x-150,y-39),300,78,boxstyle='round,pad=0,rounding_size=8',fc=n['fill'],ec=n['stroke'],lw=.7))
 ax.text(x,y,n['label'],ha='center',va='center',fontsize=7.4)
save(fig,1)
fig,axes=plt.subplots(2,3,figsize=(7.2,5.2))
fig.subplots_adjust(left=.088,right=.975,bottom=.155,top=.925,wspace=.36,hspace=.65)
for i,ax in enumerate(axes.flat):
 h=[24,12][i//3];db=i%3
 if db==0:
  r=stage('round1' if h==24 else 'fit12')
  profiles=r['report']['common_profile'];ps=r['oof'][m]['calibrated_probability']
 elif db==1:
  profiles=stage(f'mimic_{h}h')['models'];ps=pd.read_csv(run/f'mimic_{h}h_predictions.csv').merge(pd.read_csv('gcs_1213/cohort/mimic_outcomes.csv')).dropna(subset=['hospital_death'])[m]
 else:
  profiles=json.loads((sic/f'metrics_{h}h.json').read_bytes())['models'];ps=pd.read_csv(sic/f'predictions_{h}h.csv')[m]
 panel_title(ax,chr(97+i),['eICU','MIMIC-IV','SICdb'][db]+f' at {h} h')
 calibration_panel(ax,profiles,[m,b],{m:(BLUE,'-'),b:(ORANGE,'--')},focus=m)
 ax.set(xticks=[0,.5,1],yticks=[0,.5,1],ylabel='Observed risk' if db==0 else '',xlabel='Predicted risk')
 ax.plot(np.nanquantile(np.asarray(ps,float),np.arange(.1,1,.1)),[.97]*9,'|',color='#353535',ms=4,mew=.65)
fig.legend([style_handle((BLUE,'-'),'M3'),style_handle((ORANGE,'--'),'M0'),style_handle((GRAY,':'),'Ideal')],['M3 shared','M0','Ideal calibration'],loc='lower center',ncol=3)
export(fig,'Figure_3')
fig,axes=canvas()
for i,ax in enumerate(axes):
 h=[24,12][i//2];x=np.arange(5,31);c,r,_=plots[h];z=c[1]-c[0]
 np.testing.assert_allclose(z[:,0],np.array(stage(f'mimic_{h}h')['decision_curve']['net_benefit_differences'][m+'-'+b])*100,atol=1e-10)
 panel_title(ax,'abcd'[i],f'{h} h   '+('Paired difference' if i%2 else 'Review strategies'))
 if i%2:
  l,u=np.percentile(z[:,1:],[2.5,97.5],axis=1)
  ax.fill_between(x,l,u,color=BLUE,alpha=.18)
  ax.plot(x,z[:,0],color=BLUE);ax.axhline(0,color=GRAY,ls=':',lw=1)
  ax.set_ylabel('M3 minus M0 per 100')
 else:
  for yy,(col,ls),lab in zip([c[1][:,0],c[0][:,0],100*(r-(1-r)*x/(100-x)),np.zeros(26)],[(BLUE,'-'),(ORANGE,'--'),(GRAY,'-.'),('black',':')],['M3 shared','M0','Review all','Review none']):
   ax.plot(x,yy,color=col,ls=ls,label=lab,lw=1.2)
  ax.set(ylim=(-26,14),ylabel='Net benefit per 100')
 ax.set(xlabel='Risk threshold',xticks=x[::5]);ax.xaxis.set_major_formatter(PercentFormatter(100,0))
fig.legend(*axes[0].get_legend_handles_labels(),loc='lower center',ncol=4)
export(fig,'Figure_5')



