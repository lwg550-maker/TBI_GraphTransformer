
SET default_transaction_read_only = on;
SET statement_timeout = '10min';
WITH tbi_stays AS MATERIALIZED (
  SELECT d.patientunitstayid AS stay, 'coded_diagnosis' AS source
  FROM public.diagnosis d
  WHERE coalesce(d.icd9code,'') ~* %(icd)s
  UNION
  SELECT d.patientunitstayid, 'structured_diagnosis'
  FROM public.diagnosis d
  WHERE coalesce(d.diagnosisstring,'') ~* %(terms)s
  UNION
  SELECT a.patientunitstayid, 'structured_admission'
  FROM public.admissiondx a
  WHERE concat_ws('|',a.admitdxpath,a.admitdxname) ~* %(terms)s
  UNION
  SELECT p.patientunitstayid, 'apache_admission'
  FROM public.patient p
  WHERE coalesce(p.apacheadmissiondx,'') ~* %(terms)s
), tbi_people AS MATERIALIZED (
  SELECT btrim(p.uniquepid) AS uniquepid, array_agg(DISTINCT t.source ORDER BY t.source) AS tbi_sources
  FROM tbi_stays t JOIN public.patient p ON p.patientunitstayid = t.stay
  WHERE nullif(btrim(p.uniquepid),'') IS NOT NULL
  GROUP BY btrim(p.uniquepid)
)
SELECT p.patientunitstayid AS stay, nullif(btrim(p.uniquepid),'') AS person,
  p.patienthealthsystemstayid AS admission, p.hospitalid AS hospital,
  CASE WHEN btrim(p.age) ~ '^>[[:space:]]*89$' THEN 89
       WHEN btrim(p.age) ~ '^[0-9]{1,3}$' THEN least(89,btrim(p.age)::integer) END AS age,
  p.unitdischargeoffset AS unit_end, p.hospitaldischargeoffset AS hospital_end,
  lower(btrim(p.unitdischargestatus)) AS unit_status, lower(btrim(p.hospitaldischargestatus)) AS hospital_status,
  coalesce(t.tbi_sources, ARRAY[]::text[]) AS tbi_sources
FROM public.patient p LEFT JOIN tbi_people t ON t.uniquepid = btrim(p.uniquepid)
ORDER BY p.patientunitstayid
