"""Extract the indexed eICU source records in a repeatable read-only snapshot."""
import gzip
from decimal import Decimal
from math import isfinite
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).absolute().parent.parent))
from recover import connect, population, monitor, nurse, scope, stream
from workspace import checked, folder, emit, dump, sha

OUT = folder('gcs_1213')
LABELS = {
    ('Scores', 'Glasgow coma score', name): concept
    for name, concept in [('Eyes','eye'), ('Verbal','verbal'), ('Motor','motor')]
}
LABELS.update({
    ('Other Vital Signs and Infusions', label, 'Value'): concept
    for label, concept in [
        ('Eye Opening','eye'), ('Best Verbal Response','verbal'),
        ('Best Motor Response','motor'), ('Best Eye Response','eye'),
        ('Verbal Response','verbal'), ('Motor Response','motor')]
})
TOTALS = ('GCS Total', 'Score (Glasgow Coma Scale)', 'Total', 'Score', 'Total Score')
NURSE = """
SELECT x.nursingchartid, u.stay, x.nursingchartoffset, x.nursingchartentryoffset,
       x.nursingchartcelltypecat, x.nursingchartcelltypevallabel,
       x.nursingchartcelltypevalname, x.nursingchartvalue
FROM units u JOIN public.nursecharting x ON x.patientunitstayid=u.stay
WHERE x.nursingchartoffset BETWEEN 0 AND u.lim
AND (
    (x.nursingchartcelltypecat = 'Scores' AND x.nursingchartcelltypevallabel = 'Glasgow coma score')
    OR (x.nursingchartcelltypecat = 'Other Vital Signs and Infusions'
        AND x.nursingchartcelltypevallabel = ANY(%s::text[]) AND x.nursingchartcelltypevalname = 'Value')
    OR x.nursingchartcelltypevallabel IN ('GCS Total', 'Score (Glasgow Coma Scale)')
    OR x.nursingchartcelltypevalname IN ('GCS Total', 'Score (Glasgow Coma Scale)')
)
"""
EXAM = """
SELECT x.physicalexamid, u.stay, x.physicalexamoffset, x.physicalexampath, x.physicalexamvalue, x.physicalexamtext
FROM units u JOIN public.physicalexam x ON x.patientunitstayid=u.stay
WHERE x.physicalexamoffset BETWEEN 0 AND u.lim AND lower(x.physicalexampath) LIKE '%%neurologic%%gcs%%'
"""

def query(con, label, sql, stays, extra=()):
    keys = list(stays)
    with con.cursor(name=label) as cur:
        cur.itersize = 10000
        cur.execute(scope+sql, (keys, [stays[k][-1] for k in keys], *extra))
        yield from cur

def save(tag, records):
    file = OUT / (tag+'.jsonl.gz')
    part = file.with_suffix('.part')
    for p in (file, part):
        if p.is_symlink() or p.is_junction():
            raise ValueError('Unexpected link '+str(p))
    count = 0
    with gzip.open(part,'wt', encoding='utf8', compresslevel=2) as output:
        for row in records:
            emit(output, [str(item) if isinstance(item, Decimal) or isinstance(item,float) and not isfinite(item) else item for item in row])
            count += 1
    part.replace(file)
    print(tag, count, flush=True)
    return {'n':count, 'sha256':sha(file)}

def main():
    stays, people = population()
    dump(OUT/'roster_mapping.json', dict(units={i:[r[0],r[5],r[6]] for i,r in stays.items()},people=people))
    result = {}
    with connect() as con:
        port, mode = con.execute("SELECT inet_server_port(), current_setting('transaction_read_only')").fetchone()
        if mode != 'on':
            raise ValueError('Expected a read-only eICU transaction')
        units = con.execute("""SELECT patientunitstayid,btrim(uniquepid),patienthealthsystemstayid,
                  -hospitaladmitoffset,unitdischargeoffset-hospitaladmitoffset FROM public.patient
                  WHERE patientunitstayid=ANY(%s::int[])""",(list(stays),)).fetchall()
        if len(units)!=len(stays) or not all(tuple(r[1:])==stays[r[0]][1:5] for r in units):
            raise ValueError('Source unit clock mapping changed')
        result['nursing_gcs'] = save('nursing_gcs',query(con,'gcs_nursing',NURSE,stays,
            ([l for c,l,n in LABELS if c.startswith('Other')],)))
        result['exam_gcs'] = save('exam_gcs',query(con,'gcs_exam',EXAM,stays))
        sql = nurse.replace('SELECT u.stay','SELECT x.nursingchartid,u.stay')
        result['nursing_vitals'] = save('nursing_vitals',query(con,'gcs_vital_nursing',sql,stays))
        for source,sql in monitor.items():
            sql = sql.replace('SELECT u.stay','SELECT x.'+source.lower()+'id,u.stay')
            result[source] = save(source,query(con,'gcs_'+source.lower(),sql,stays))
        con.rollback()
    dump(OUT/'extraction.json', {'transaction':'repeatable read, read only','port':port,'records':result,
                                'mapping_sha256':sha(OUT/'roster_mapping.json'),'source_units':len(stays)})

if __name__=='__main__':
    main()
