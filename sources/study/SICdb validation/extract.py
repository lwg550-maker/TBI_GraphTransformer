"""Export the data needed for the inclusive analysis in one read-only snapshot."""
import os,sys
from pathlib import Path
import psycopg2
base=Path(__file__).absolute().parent
assert base==Path.cwd() and sys.dont_write_bytecode
out=base/'raw'
out.mkdir(exist_ok=True)
assert not out.is_junction() and not out.is_symlink()
con=psycopg2.connect(os.environ["TBI_SICDB_DSN"],connect_timeout=8,
        options="-c default_transaction_read_only=on -c statement_timeout=420000")
con.set_session(readonly=True,isolation_level='REPEATABLE READ')
pool="""with labels as (select distinct trim("ICD10MainText") as label from public.cases where upper(trim("ICD10Main")) like 'S06%'),
b as materialized (select * from public.cases where upper(trim("ICD10Main")) like 'S06%' or trim("DiagnosisT2") in (select label from labels) or "SurgicalSite"=2231) """
sql={'dictionary':'select * from public.d_references order by 1',
'cases':pool+'''select "CaseID","PatientID","AdmissionYear","TimeOfStay","ICUOffset","HospitalDischargeType","HospitalDischargeDay","HospitalStayDays","DischargeState","OffsetOfDeath","Sex","AgeOnAdmission","HospitalUnit","ICD10Main","OffsetAfterFirstAdmission","OrbisDataAvailable","SurgicalSite","DiagnosisT2","ICD10MainText" from b order by 1''',
'labels':pool+'''select "ICD10MainText" as label, count(*) as n,count(*) filter(where not coalesce("ICD10Main" like 'S06%',false)) as conflicts from public.cases where "ICD10MainText" in (select label from labels) group by 1 order by 1''',
'counts':'select count(*) as total,count(distinct "PatientID") as patients from public.cases'}
for t in ['unitlog','laboratory','medication','data_float_h']:
    sql[t]=pool+f'''select a.* from public.{t} a join b using("CaseID") '''
    if t!='unitlog':sql[t]+=' where a."Offset" between b."ICUOffset"-3600 and b."ICUOffset"+86400'
    if t=='data_float_h':sql[t]+=' and a."DataID" in (701,702,703,704,705,706,707,709,710,2274,719,2278,2283,725)'
    if t=='medication':sql[t]+=' and a."DrugID" in (2046,2047,2048,2088,2050,2091,2135,2168)'
    sql[t]+=' order by a.id'
with con.cursor() as cur:
    cur.execute("show transaction_read_only")
    assert cur.fetchone()==("on",)
    for name,q in sql.items():
        print(name,flush=True)
        with (out/f'{name}.csv').open('wb') as stream:
            cur.copy_expert("COPY ("+q+") TO STDOUT WITH (FORMAT CSV,HEADER TRUE, ENCODING 'UTF8')",stream)
con.rollback()
con.close()
