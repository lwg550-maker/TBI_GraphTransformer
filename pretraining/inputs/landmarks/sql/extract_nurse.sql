SET default_transaction_read_only = on;
SET statement_timeout = '10min';
SELECT s.shard, s.stay, n.nursingchartid AS row_id, n.nursingchartoffset AS obs, n.nursingchartentryoffset AS available,
       n.nursingchartcelltypecat AS category, n.nursingchartcelltypevallabel AS label,
       n.nursingchartcelltypevalname AS name, n.nursingchartvalue AS raw_value
FROM scope s JOIN public.nursecharting n ON n.patientunitstayid=s.stay
WHERE n.nursingchartoffset BETWEEN 0 AND s.through AND n.nursingchartentryoffset <= s.through
AND (
    (n.nursingchartcelltypecat='Scores' AND n.nursingchartcelltypevallabel='Glasgow coma score'
     AND n.nursingchartcelltypevalname IN ('Eyes','Verbal','Motor','GCS Total'))
 OR (n.nursingchartcelltypecat='Vital Signs' AND n.nursingchartcelltypevallabel IN ('Heart Rate','Respiratory Rate',
     'O2 Saturation','Invasive BP','Non-Invasive BP','Temperature'))
 OR (n.nursingchartcelltypecat='Other Vital Signs and Infusions' AND n.nursingchartcelltypevallabel='Arterial Line MAP (mmHg)')
)
