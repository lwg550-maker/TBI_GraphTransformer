SET default_transaction_read_only = on;
SET statement_timeout = '10min';

-- QUERY_START
-- Only uncertain cases in the new eligible monitoring streams are submitted.
WITH requested AS (
    SELECT * FROM jsonb_to_recordset(%s::jsonb) AS x(
        subject_id integer, hadm_id integer, stay_id integer, landmark_hours integer,
        cutoff timestamp, dischtime timestamp, deathtime timestamp, hospital_expire_flag integer
    )
), bound AS (
    SELECT x.*,
           a.hadm_id IS NOT NULL AND i.stay_id IS NOT NULL
           AND (a.dischtime IS NOT DISTINCT FROM x.dischtime)
           AND (a.deathtime IS NOT DISTINCT FROM x.deathtime)
           AND (a.hospital_expire_flag IS NOT DISTINCT FROM x.hospital_expire_flag)
           AND COALESCE(i.intime + make_interval(hours => x.landmark_hours) = x.cutoff,false) AS source_matches
    FROM requested x
    LEFT JOIN mimiciv_hosp.admissions a USING (subject_id,hadm_id)
    LEFT JOIN mimiciv_icu.icustays i USING (subject_id,hadm_id,stay_id)
)
SELECT b.landmark_hours,b.subject_id,b.hadm_id,b.stay_id,b.source_matches,obs.first_positive_charttime
FROM bound b
LEFT JOIN LATERAL (
    SELECT min(p.starttime) AS brain_death_procedure_time
    FROM mimiciv_icu.procedureevents p
    WHERE b.source_matches AND p.subject_id=b.subject_id AND p.hadm_id=b.hadm_id
      AND p.itemid=225819
) guard ON true
LEFT JOIN LATERAL (
    SELECT min(first_in_stay.charttime) AS first_positive_charttime
    FROM mimiciv_icu.icustays s
    JOIN LATERAL (
        SELECT e.charttime
        FROM mimiciv_icu.chartevents e
        WHERE e.stay_id=s.stay_id AND e.subject_id=b.subject_id AND e.hadm_id=b.hadm_id
          AND e.charttime>=b.cutoff AND e.charttime<b.dischtime
          AND e.charttime>=s.intime AND (s.outtime IS NULL OR e.charttime<s.outtime)
          AND (guard.brain_death_procedure_time IS NULL OR e.charttime<guard.brain_death_procedure_time)
          AND COALESCE(e.warning,0)=0
          AND e.itemid IN (223900,223901,228096)
          AND ((e.itemid=223900 AND e.valuenum IN (3,4,5))
            OR (e.itemid=223901 AND e.valuenum IN (5,6))
            OR (e.itemid=228096 AND e.valuenum IN (-2,-1,0,1,2,3,4)))
        ORDER BY e.charttime
        LIMIT 1
    ) first_in_stay ON true
    WHERE b.source_matches AND s.subject_id=b.subject_id AND s.hadm_id=b.hadm_id
) obs ON true
ORDER BY b.landmark_hours,b.subject_id;
