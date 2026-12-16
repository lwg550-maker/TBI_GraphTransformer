SET default_transaction_read_only = on;
SET statement_timeout = '10min';

-- QUERY_START
WITH
dictionary_normalized AS (
    SELECT icd_version, regexp_replace(upper(icd_code::text), '[.[:space:]]', '', 'g') AS code
    FROM mimiciv_hosp.d_icd_diagnoses
    WHERE icd_version IN (9,10)
),
eligible_codes AS MATERIALIZED (
    SELECT DISTINCT icd_version, code,
           CASE
               WHEN icd_version=10 THEN 'icd10_s06_a'
               WHEN code LIKE '804%' THEN 'icd9_804_intracranial'
               WHEN code LIKE '80%' THEN 'icd9_800_801_803_intracranial'
               ELSE 'icd9_850_854'
           END AS code_path
    FROM dictionary_normalized
    WHERE (icd_version=9 AND (code ~ '^85[0-4][0-9]{1,2}$'
                              OR code ~ '^80[0134][12346789][0-9]$'))
       OR (icd_version=10 AND code ~ '^S06[A-Z0-9]{3}A$')
),
coded_admissions AS MATERIALIZED (
    SELECT d.subject_id, d.hadm_id,
           bool_or(c.code_path='icd9_804_intracranial') AS has_804,
           bool_or(c.code_path<>'icd9_804_intracranial') AS has_other_path
    FROM mimiciv_hosp.diagnoses_icd d
    JOIN eligible_codes c ON c.icd_version=d.icd_version
       AND c.code=regexp_replace(upper(d.icd_code::text), '[.[:space:]]', '', 'g')
    WHERE d.icd_version IN (9,10)
    GROUP BY d.subject_id, d.hadm_id
),
first_icu AS (
    SELECT DISTINCT ON (i.subject_id,i.hadm_id)
           i.subject_id,i.hadm_id,i.stay_id,i.intime AS icu_intime,i.outtime AS icu_outtime
    FROM mimiciv_icu.icustays i
    JOIN coded_admissions d USING (subject_id,hadm_id)
    WHERE i.intime IS NOT NULL
    ORDER BY i.subject_id,i.hadm_id,i.intime,i.stay_id
),
admission_pool AS MATERIALIZED (
    SELECT a.subject_id,a.hadm_id,i.stay_id,a.admittime,a.dischtime,
           i.icu_intime,i.icu_outtime,a.deathtime,a.hospital_expire_flag,
           upper(NULLIF(btrim(a.discharge_location),'')) AS discharge_disposition,
           p.anchor_age + extract(year FROM a.admittime)::integer - p.anchor_year AS age_at_admission,
           d.has_804,d.has_other_path
    FROM coded_admissions d
    JOIN mimiciv_hosp.admissions a USING (subject_id,hadm_id)
    LEFT JOIN mimiciv_hosp.patients p USING (subject_id)
    LEFT JOIN first_icu i USING (subject_id,hadm_id)
),
eligible_admissions AS MATERIALIZED (
    SELECT * FROM admission_pool WHERE age_at_admission>=18 AND stay_id IS NOT NULL
),
index_cohort AS MATERIALIZED (
    SELECT DISTINCT ON (subject_id) *
    FROM eligible_admissions
    ORDER BY subject_id,admittime,icu_intime,hadm_id,stay_id
),
outcome_inputs AS (
    SELECT c.*,
           CASE
               WHEN discharge_disposition='DIED' THEN 1
               WHEN discharge_disposition IN (
                   'ACUTE HOSPITAL','AGAINST ADVICE','ASSISTED LIVING',
                   'CHRONIC/LONG TERM ACUTE CARE','HEALTHCARE FACILITY','HOME','HOME HEALTH CARE',
                   'HOSPICE','OTHER FACILITY','PSYCH FACILITY','REHAB','SKILLED NURSING FACILITY'
               ) THEN 0
           END AS discharge_died_flag,
           CASE
               WHEN deathtime IS NULL THEN 'missing'
               WHEN deathtime < admittime THEN 'before_admission'
               WHEN dischtime IS NULL THEN 'no_discharge_time'
               WHEN dischtime < admittime THEN 'invalid_admission_window'
               WHEN deathtime > dischtime THEN 'after_discharge'
               ELSE 'within_admission'
           END AS death_time_quality
    FROM index_cohort c
),
outcome_labels AS (
    SELECT s.*,
           COALESCE(
               (hospital_expire_flag=1 AND discharge_died_flag=0)
               OR (hospital_expire_flag=0 AND
                   (discharge_died_flag=1 OR death_time_quality='within_admission'))
               OR (discharge_died_flag=0 AND death_time_quality='within_admission'),false
           ) AS death_status_conflict,
           CASE
               WHEN hospital_expire_flag IN (0,1) THEN 'hospital_expire_flag'
               WHEN hospital_expire_flag IS NOT NULL THEN 'unknown'
               WHEN discharge_died_flag=1
                    AND death_time_quality NOT IN ('before_admission','invalid_admission_window')
                   THEN 'discharge_disposition'
               WHEN discharge_died_flag=0 AND dischtime>=admittime AND deathtime IS NULL
                   THEN 'discharge_disposition'
               WHEN discharge_disposition IS NULL AND death_time_quality='within_admission'
                   THEN 'within_admission_deathtime'
               ELSE 'unknown'
           END AS death_label_source
    FROM outcome_inputs s
),
transfer_paths AS (
    SELECT t.subject_id,t.hadm_id,
           jsonb_agg(jsonb_build_object('eventtype',t.eventtype,'careunit',t.careunit,
                                       'intime',t.intime,'outtime',t.outtime)
                     ORDER BY t.intime NULLS LAST,t.outtime NULLS LAST,t.transfer_id) AS transfers_json
    FROM mimiciv_hosp.transfers t
    JOIN index_cohort i USING (subject_id,hadm_id)
    GROUP BY t.subject_id,t.hadm_id
),
exported AS (
    SELECT s.subject_id,s.hadm_id,s.stay_id,s.admittime,s.dischtime,s.icu_intime,s.icu_outtime,
           CASE s.death_label_source
               WHEN 'hospital_expire_flag' THEN s.hospital_expire_flag
               WHEN 'discharge_disposition' THEN s.discharge_died_flag
               WHEN 'within_admission_deathtime' THEN 1
           END AS hospital_death,
           s.hospital_expire_flag,s.discharge_died_flag,s.deathtime,s.death_time_quality,
           s.death_status_conflict,s.death_label_source,
           COALESCE(t.transfers_json,'[]'::jsonb) AS transfers_json
    FROM outcome_labels s
    LEFT JOIN transfer_paths t USING (subject_id,hadm_id)
),
screening AS (
    SELECT count(*) AS coded_admissions,
           count(DISTINCT subject_id) AS coded_patients,
           count(*) FILTER (WHERE age_at_admission IS NULL) AS coded_admissions_age_unknown,
           count(*) FILTER (WHERE age_at_admission<18) AS coded_admissions_under_18,
           count(*) FILTER (WHERE age_at_admission>=18) AS adult_coded_admissions,
           count(*) FILTER (WHERE age_at_admission>=18 AND stay_id IS NULL) AS adult_coded_admissions_no_icu_anchor,
           count(*) FILTER (WHERE age_at_admission>=18 AND stay_id IS NOT NULL) AS adult_coded_admissions_with_icu,
           count(DISTINCT subject_id) FILTER (WHERE age_at_admission>=18 AND stay_id IS NOT NULL)
               AS adult_coded_patients_with_icu
    FROM admission_pool
),
source_checks AS (
    SELECT
        (SELECT count(*) FROM index_cohort WHERE age_at_admission<18
            OR age_at_admission IS NULL OR icu_intime IS NULL) AS index_ineligible,
        (SELECT count(*) FROM index_cohort i WHERE EXISTS (
             SELECT 1 FROM eligible_admissions e
             WHERE e.subject_id=i.subject_id AND
                (e.admittime,e.icu_intime,e.hadm_id,e.stay_id)<(i.admittime,i.icu_intime,i.hadm_id,i.stay_id)
         )) AS nonfirst_admission,
        (SELECT count(*) FROM index_cohort i WHERE EXISTS (
             SELECT 1 FROM mimiciv_icu.icustays j
             WHERE j.subject_id=i.subject_id AND j.hadm_id=i.hadm_id AND
                   (j.intime,j.stay_id)<(i.icu_intime,i.stay_id)
         )) AS nonfirst_icu,
        (SELECT count(*) FROM index_cohort WHERE has_804) AS index_with_804,
        (SELECT count(*) FROM index_cohort WHERE has_804 AND NOT has_other_path) AS index_804_only
)
-- EXPORT_SELECT
SELECT * FROM exported ORDER BY subject_id;
