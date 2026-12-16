from pathlib import Path
from datetime import datetime as dt,timedelta
from collections import Counter
import csv,json,hashlib,zipfile
root=Path(__file__).absolute().parents[1]
m=root.parent/'mimic_cohort/private/reference/Statics'
e=root.parent/'eicu_cohort/private/reference/Statics'
def read(f):
 with open(f,encoding='utf-8-sig',newline='') as fin:return list(csv.DictReader(fin))
def time(s):return dt.fromisoformat(s) if s else None
allowed={u.lower() for u in ['Cardiac Vascular Intensive Care Unit (CVICU)','Coronary Care Unit (CCU)','Intensive Care Unit (ICU)','Medical Intensive Care Unit (MICU)','Medical/Surgical Intensive Care Unit (MICU/SICU)','Neuro Surgical Intensive Care Unit (Neuro SICU)','Surgical Intensive Care Unit (SICU)','Trauma SICU (TSICU)','Cardiology Surgery Intermediate','Hematology/Oncology Intermediate','Medicine/Cardiology Intermediate','Neuro Intermediate','Neuro Stepdown','Surgery/Vascular/Intermediate','Surgical Intermediate']}
def classify(row,h):
 start=time(row['icu_intime']);cut=start+timedelta(hours=h);dc=time(row['dischtime'])
 if not dc or dc<=cut:return 'discharged_death' if row['hospital_death']=='1' else 'discharged_alive'
 good=[];bad=[]
 for event in json.loads(row['transfers_json']):
  if (event['eventtype'] or '').strip().lower()=='discharge': continue
  a,b=time(event['intime']),time(event['outtime'])
  unit=(event['careunit'] or '').strip().lower()
  if unit in allowed:
   if a and b and a<b:good.append((a,b))
  elif a and (not b or b>a):bad.append((a,b))
 def end(s):
  f=s
  for a,b in sorted(good):
   if a>f:break
   f=max(b,f)
  return min([f,dc]+[a for a,b in bad if s<a<=f])
 gaps=json.loads(row['monitoring_gaps_json'])
 if end(time(gaps[-1]['outtime']) if gaps else start)<=cut:return 'monitor_end'
 if row['hospital_death']=='1' and row['death_time_quality']=='within_admission' and time(row['deathtime'])<=cut:return 'died_by_cut'
 if any(time(g['intime'])<=cut<time(g['outtime']) for g in gaps):
  if any(a<=cut and (b is None or b>cut) for a,b in bad) or not any(a<=cut<b for a,b in good):return 'gap'
 return 'possible'
base=m/'MIMIC_Physical_ICU_start'
rows=read(next((base/'all').glob('*.csv')))
print(len(rows))
for h in [12,24]:
 y={r['subject_id'] for r in read(next((base/f'{h}h').glob('*.csv')))}
 c=Counter((classify(r,h),r['subject_id'] in y) for r in rows)
 print(h,c)
 print(Counter((r['death_time_quality'],r['hospital_death'],r['death_status_conflict']) for r in rows if classify(r,h)=='possible' and r['subject_id'] not in y))
print(json.loads((e/'eICU_Audit/audit_counts.json').read_text(encoding='utf-8-sig'))['merge_supported_by_recorded_units']['24'])
print('raw',len(read(m/'Others/TBI_mimic_all/mimiciv31_tbi_master.csv')))

