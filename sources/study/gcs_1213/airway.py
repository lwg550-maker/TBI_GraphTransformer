"""Extract airway evidence for GCS verbal checks in a read-only transaction."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).absolute().parent))
from extract import OUT, connect, population, save, query
from workspace import dump, sha

AIRWAY = """
SELECT md5(row_to_json(x)::text),u.stay,x.respcarestatusoffset,x.airwaytype,x.ventstartoffset,x.ventendoffset
FROM units u JOIN public.respiratorycare x ON x.patientunitstayid=u.stay
WHERE x.airwaytype IN ('Oral ETT','Nasal ETT','Tracheostomy','Double-Lumen Tube','Cricothyrotomy')
AND (x.respcarestatusoffset BETWEEN 0 AND u.lim OR x.ventstartoffset BETWEEN 0 AND u.lim
OR x.ventendoffset BETWEEN 1 AND u.lim)
"""
if __name__=='__main__':
    stays,_ = population()
    with connect() as con:
        port=con.execute('SELECT inet_server_port()').fetchone()[0]
        result=save('airway',query(con,'gcs_airway',AIRWAY,stays))
        con.rollback()
    dump(OUT/'airway_extraction.json',{**result,'mapping_sha256':sha(OUT/'roster_mapping.json'),
                                     'transaction':'repeatable read, read only','port':port})
