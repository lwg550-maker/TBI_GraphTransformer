SET default_transaction_read_only = on;
SET statement_timeout = '10min';
SELECT s.shard, s.stay, x.labid AS row_id, x.labresultoffset AS obs, x.labresultrevisedoffset AS available,
       x.labtypeid::integer AS lab_type, lower(btrim(x.labname)) AS name, x.labresult::float8 AS value,
       x.labresulttext AS raw_value, x.labmeasurenamesystem AS unit_system, x.labmeasurenameinterface AS unit_interface
FROM scope s JOIN public.lab x ON x.patientunitstayid=s.stay
WHERE x.labresultoffset BETWEEN 0 AND s.through AND x.labresultrevisedoffset <= s.through
AND lower(btrim(x.labname))=ANY(%(labs)s::text[])
