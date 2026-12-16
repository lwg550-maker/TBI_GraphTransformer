SET default_transaction_read_only = on;
SET statement_timeout = '10min';
SELECT s.shard, s.stay, x.intakeoutputid AS row_id, x.intakeoutputoffset AS obs, x.intakeoutputentryoffset AS available,
       x.cellpath AS path, x.celllabel AS label, x.cellvaluenumeric::float8 AS value
FROM scope s JOIN public.intakeoutput x ON x.patientunitstayid=s.stay
WHERE x.intakeoutputoffset BETWEEN 0 AND s.through AND x.intakeoutputentryoffset <= s.through
AND x.cellvaluenumeric IS NOT NULL AND x.cellpath=ANY(%(io_paths)s::text[])
