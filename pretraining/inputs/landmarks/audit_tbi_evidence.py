
"""Check the non-TBI roster against the project's earlier eICU definition and related labels."""
import pandas as pd
from prepare_landmarks import ROOT, DATA, query, connect, ensure_readonly, write_json

PRIOR = r"(^|[,[:space:]])(85[0-4]([.]|[0-9]|[,[:space:]]|$)|80[0134][.]?[12346789]|S06[.A-Z0-9])"
WIDER_TERMS = r"(head (trauma|injury)|trauma[, -]*head|concussion|diffuse axonal|skull fracture|traumatic brain|intracranial injury)"
QUERIES = {
    "previous_eicu_tbi_code_definition": ("""SELECT DISTINCT p.uniquepid AS person
        FROM public.patient p JOIN public.diagnosis d USING(patientunitstayid)
        WHERE upper(coalesce(d.icd9code,'')) ~ %s""", PRIOR),
    "admission_dx_head_trauma_terms": ("""SELECT DISTINCT p.uniquepid AS person, a.admitdxpath AS label
        FROM public.patient p JOIN public.admissiondx a USING(patientunitstayid)
        WHERE concat_ws('|',a.admitdxpath,a.admitdxname) ~* %s""", WIDER_TERMS),
    "apache_head_trauma_terms": ("""SELECT DISTINCT p.uniquepid AS person, p.apacheadmissiondx AS label
        FROM public.patient p WHERE p.apacheadmissiondx ~* %s""", WIDER_TERMS)
}

def main():
    roster=set(pd.read_parquet(DATA/"landmarks_v1/roster.parquet",columns=["person"]).person)
    result={"existing_eicu_tbi_overlap":None,"read_only":True,"label_review":{}}
    with connect("eicu") as conn:
        ensure_readonly(conn)
        for key,(statement,regex) in QUERIES.items():
            frame=query(conn,statement,(regex,))
            frame["in_new_roster"]=frame.person.str.strip().isin(roster)
            report={"people_with_evidence":int(frame.person.nunique()),
                    "overlap":int(frame.loc[frame.in_new_roster,"person"].nunique())}
            if "label" in frame:
                counts=(frame.groupby(["label","in_new_roster"],dropna=False)
                        .person.nunique().rename("patients").reset_index())
                counts.to_csv(ROOT/"reports"/(key+".csv"),index=False)
            result["label_review"][key]=report
            if key=="previous_eicu_tbi_code_definition":
                result["existing_eicu_tbi_overlap"]=report["overlap"]
    write_json(ROOT/"reports/tbi_exclusion_robustness.json",result)
    print(result,flush=True)

if __name__=="__main__":
    main()
