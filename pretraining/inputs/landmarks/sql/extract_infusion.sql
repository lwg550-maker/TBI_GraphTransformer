SET default_transaction_read_only = on;
SET statement_timeout = '10min';
SELECT s.shard, s.stay, x.infusiondrugid AS row_id, x.infusionoffset AS obs,
       x.drugname AS name, x.drugrate AS drug_rate, x.infusionrate AS volume_rate, x.patientweight AS weight
FROM scope s JOIN public.infusiondrug x ON x.patientunitstayid=s.stay
WHERE x.infusionoffset BETWEEN 0 AND s.through AND x.drugname=ANY(%(infusions)s::text[])
