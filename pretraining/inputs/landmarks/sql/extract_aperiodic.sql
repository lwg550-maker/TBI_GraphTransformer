SET default_transaction_read_only = on;
SET statement_timeout = '10min';
SELECT s.shard, s.stay, v.observationoffset AS obs, v.noninvasivesystolic AS sbp, v.noninvasivediastolic AS dbp,
       v.noninvasivemean AS map
FROM scope s JOIN public.vitalaperiodic v ON v.patientunitstayid=s.stay
WHERE v.observationoffset BETWEEN 0 AND s.through
AND (v.noninvasivesystolic IS NOT NULL OR v.noninvasivediastolic IS NOT NULL OR v.noninvasivemean IS NOT NULL)
