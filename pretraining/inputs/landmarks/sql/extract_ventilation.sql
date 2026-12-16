SET default_transaction_read_only = on;
SET statement_timeout = '10min';
SELECT s.shard, s.stay, r.respcareid AS row_id, r.respcarestatusoffset AS available, r.airwaytype AS airway,
       r.ventstartoffset AS start_min, r.ventendoffset AS stop_min
FROM scope s JOIN public.respiratorycare r ON r.patientunitstayid=s.stay
WHERE r.respcarestatusoffset BETWEEN 0 AND s.through
AND r.airwaytype IN ('Oral ETT','Nasal ETT','Tracheostomy','Double-Lumen Tube','Cricothyrotomy')
AND (r.ventstartoffset BETWEEN 0 AND s.through OR r.ventendoffset BETWEEN 0 AND s.through)
