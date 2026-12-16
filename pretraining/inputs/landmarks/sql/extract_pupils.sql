SET default_transaction_read_only = on;
SET statement_timeout = '10min';
SELECT s.shard, s.stay, n.nurseassessid AS row_id, n.nurseassessoffset AS obs,
       n.nurseassessentryoffset AS available, n.cellattribute AS side, n.cellattributevalue AS raw_value
FROM scope s JOIN public.nurseassessment n ON n.patientunitstayid=s.stay
WHERE n.nurseassessoffset BETWEEN 0 AND s.through AND n.nurseassessentryoffset <= s.through
AND n.celllabel='Pupils' AND n.cellattribute IN ('Left','Right')
