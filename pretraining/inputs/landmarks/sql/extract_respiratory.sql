SET default_transaction_read_only = on;
SET statement_timeout = '10min';
SELECT s.shard, s.stay, r.respchartid AS row_id, r.respchartoffset AS obs, r.respchartentryoffset AS available,
       r.respcharttypecat AS category, r.respchartvaluelabel AS label, r.respchartvalue AS raw_value
FROM scope s JOIN public.respiratorycharting r ON r.patientunitstayid=s.stay
WHERE r.respchartoffset BETWEEN 0 AND s.through AND r.respchartentryoffset <= s.through
AND (r.respcharttypecat || '|' || r.respchartvaluelabel)=ANY(%(respiratory)s::text[])
