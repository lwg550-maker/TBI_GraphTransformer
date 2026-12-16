from pathlib import Path
out=Path(__file__).resolve().parent
exec((out.parent/'graphs.py').read_text('utf8').split('spec=dict')[0].replace("plots=runpy.run_path(str(out/'rev.py'))['plots']", ''))
from PIL import Image
from sklearn.metrics import roc_curve,auc
t=np.load(out/'paired.npz')
fig,axes=plt.subplots(2,2,figsize=(7.2,6.2))
fig.subplots_adjust(left=.09,right=.906,bottom=.095,top=.925,wspace=.50,hspace=.53)
a=stage('round2')['oof']
labels=pd.read_csv('gcs_1213/cohort/eicu_outcomes.csv').set_index('window_id').hospital_death
colors=['#4C5054','#18689C','#BA541B','#176C54']
curves=[]
for k,v in a.items():
 y=labels.loc[v['windows']].values;mask=np.isfinite(y)
 assert mask.sum()==2990 and y[mask].sum()==358
 fpr,tpr,_=roc_curve(y[mask],np.asarray(v['calibrated_probability'],float)[mask],drop_intermediate=False)
 assert abs(auc(fpr,tpr)-t['A'][len(curves)])<1e-10
 curves.append((fpr,tpr))
rows=[]
for i,ax in enumerate(axes.flat):
 panel_title(ax,'abcd'[i],['Shared inputs   ·   ROC curves','Shared inputs   ·   Brier score','Shared and expanded   ·   ROC curves','Expanded vs shared   ·   ΔBrier'][i])
 if i in (0,2):
  ax.plot([0,1],[0,1],ls=':',color='#AAAAAA',lw=.7)
  ax.set(xlim=(0,1),ylim=(0,1.01),xlabel='1 − specificity',ylabel='Sensitivity')
  for j in (range(4) if i==0 else [1,2,3,4,5,6]):
   model=j if j<4 else j-3
   st=['-.','-','-','-'][model] if i==0 else ('--' if j>3 else '-')
   ax.plot(*curves[j],lw=.95 if j<4 else .85,ls=st,color=colors[model],marker=['','o','s','^'][model],markevery=(model*29,360),ms=2.3,mec=colors[model],mfc='white' if j>3 else colors[model],label=f'M{model}  '+(('Shared  ' if j<4 else 'Expanded  ') if i else '')+f"{t['A'][j]:.5f}")
  ax.legend(loc='lower right',title='AUROC',title_fontsize=7,fontsize=7,labelspacing=.28,handlelength=2.1,frameon=True,facecolor='white',framealpha=.94,edgecolor='none')
  continue
 x=t['B'];bs=t['bb']
 if i==3:x=x[4:]-x[1:4];bs=bs[:,4:]-bs[:,1:4];ax.axvline(0,color=GRAY,lw=.85,ls='--')
 else:x=x[:4];bs=bs[:,:4]
 lo,hi=np.percentile(bs,[2.5,97.5],axis=0)
 ticks=[.065,.07,.075,.08,.085,.09] if i==1 else [-.0015,-.001,-.0005,0,.0005,.001]
 ax.set_xlim(*((.064,.092) if i==1 else (-.00168,.0011)))
 ax.set_xticks(ticks,[('0' if v==0 else f'{v:.{3 if i==1 else 4}f}').replace('-','−') for v in ticks])
 ax.set_yticks(range(len(x)),[f'M{j+int(i>=2)}' for j in range(len(x))]);ax.set_ylim(len(x)-.45,-.55)
 ax.set_axisbelow(True);ax.grid(axis='x',color='#E9EBEE',lw=.6)
 ax.set_xlabel('Brier score   (lower is better)' if i==1 else 'ΔBrier   (negative favours expansion)',labelpad=5)
 for j,v in enumerate(x):
  model=j+int(i>=2);col=colors[model]
  ax.errorbar(v,j,xerr=[[v-lo[j]],[hi[j]-v]],fmt=['D','o','s','^'][model],ms=3.5,capsize=2,lw=1.05,color=col)
  ax.text(1.025,j,(f'{v:+.6f}' if i>=2 else f'{v:.5f}').replace('-','−'),transform=ax.get_yaxis_transform(),va='center',fontsize=7,color=col)
  rows.append([i,model,v,lo[j],hi[j]])
pd.DataFrame(rows,columns=['panel_index','model','estimate','lower','upper']).to_csv(out/'figure2_data.csv',index=False)
FIGURES=out.parent
export(fig,'Figure_2')
a=Image.open(out/'Figure_2.png');a.thumbnail((900,800));a.save(out/'preview.png');a.convert('L').resize((470,405)).save(out/'gray.png')

