SET default_transaction_read_only = on;
SET statement_timeout = '10min';
SELECT s.shard, s.stay, v.observationoffset AS obs, v.temperature::float8 AS temperature,
       v.heartrate AS hr, v.sao2 AS spo2, v.respiration AS rr, v.systemicsystolic AS sbp,
       v.systemicdiastolic AS dbp, v.systemicmean AS map
FROM scope s JOIN public.vitalperiodic v ON v.patientunitstayid=s.stay
WHERE v.observationoffset BETWEEN 0 AND s.through
AND (v.temperature IS NOT NULL OR v.heartrate IS NOT NULL OR v.sao2 IS NOT NULL OR v.respiration IS NOT NULL
     OR v.systemicsystolic IS NOT NULL OR v.systemicdiastolic IS NOT NULL OR v.systemicmean IS NOT NULL)
