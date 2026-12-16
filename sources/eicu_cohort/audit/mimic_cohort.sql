SET default_transaction_read_only = on;
SET statement_timeout = '10min';

-- One adult, acute TBI hospitalization per person, selected before applying any landmark.
WITH dictionary_codes AS (
    SELECT icd_version, icd_code,
           upper(replace(btrim(icd_code), '.', '')) AS code,
           long_title
    FROM mimiciv_hosp.d_icd_diagnoses
    WHERE icd_version IN (9, 10)
), tbi_codes AS MATERIALIZED (
    SELECT icd_version, icd_code,
           CASE
               WHEN icd_version = 9 AND code ~ '^80[0134]4[0-69]$' THEN 'skull_fourth_digit_4'
               WHEN icd_version = 9 AND code ~ '^80[0134][1236789][0-69]$' THEN 'skull_other'
               ELSE 'core'
           END AS evidence
    FROM dictionary_codes
    WHERE (icd_version = 9 AND code ~ '^85[0-4]')
       OR (icd_version = 10 AND code ~ '^S06[A-Z0-9]{3}A$')
       OR (icd_version = 9 AND code ~ '^80[0134][12346789][0-69]$'
           AND long_title ~* '(intracranial|contusion|laceration|hemorrhag|concussion)'
           AND long_title !~* 'without mention of intracranial injury')
), coded_admissions AS MATERIALIZED (
    SELECT d.subject_id, d.hadm_id,
           bool_or(c.evidence = 'core') AS has_core,
           bool_or(c.evidence = 'skull_other') AS has_skull_other,
           bool_or(c.evidence = 'skull_fourth_digit_4') AS has_skull_fourth_digit_4
    FROM mimiciv_hosp.diagnoses_icd d
    JOIN tbi_codes c USING (icd_version, icd_code)
    GROUP BY d.subject_id, d.hadm_id
), icu_careunits(careunit) AS (
    VALUES
        ('Cardiac Vascular Intensive Care Unit (CVICU)'),
        ('Coronary Care Unit (CCU)'),
        ('Intensive Care Unit (ICU)'),
        ('Medical Intensive Care Unit (MICU)'),
        ('Medical/Surgical Intensive Care Unit (MICU/SICU)'),
        ('Neuro Surgical Intensive Care Unit (Neuro SICU)'),
        ('Surgical Intensive Care Unit (SICU)'),
        ('Trauma SICU (TSICU)')
), icu_coverage AS MATERIALIZED (
    SELECT c.subject_id, c.hadm_id,
           range_agg(tsrange(t.intime, t.outtime, '[)')) FILTER (
               WHERE isfinite(t.intime) AND isfinite(t.outtime) AND t.intime < t.outtime
           ) AS covered
    FROM coded_admissions c
    JOIN mimiciv_hosp.transfers t USING (subject_id, hadm_id)
    JOIN icu_careunits u USING (careunit)
    GROUP BY c.subject_id, c.hadm_id
), candidate_admissions AS (
    SELECT c.*, a.admittime, a.dischtime, a.deathtime, a.hospital_expire_flag,
           a.discharge_location, p.anchor_year_group,
           u.hadm_id IS NOT NULL AS has_icu_transfer,
           episode.icu_start, episode.icu_end,
           p.anchor_age + extract(year FROM coalesce(
               episode.icu_start,
               CASE WHEN isfinite(a.admittime) THEN a.admittime END
           ))::integer - p.anchor_year AS age
    FROM coded_admissions c
    JOIN mimiciv_hosp.admissions a USING (subject_id, hadm_id)
    JOIN mimiciv_hosp.patients p USING (subject_id)
    LEFT JOIN icu_coverage u USING (subject_id, hadm_id)
    LEFT JOIN LATERAL (
        -- Explore the entire admission because an earlier Neuro Intermediate or
        -- Neuro Stepdown stay may be followed by a true ICU admission.
        -- The first connected interval ends at the first gap in ICU coverage.
        SELECT lower(segment) AS icu_start, upper(segment) AS icu_end
        FROM unnest(u.covered) AS segments(segment)
        ORDER BY lower(segment)
        LIMIT 1
    ) episode ON true
), index_admissions AS MATERIALIZED (
    SELECT DISTINCT ON (subject_id) *
    FROM candidate_admissions
    WHERE age >= 18
    ORDER BY subject_id, (icu_start IS NULL), has_icu_transfer DESC,
             admittime NULLS LAST, icu_start NULLS LAST, hadm_id
), index_episodes AS (
    SELECT a.*, s.stay_id
    FROM index_admissions a
    LEFT JOIN LATERAL (
        -- The official stay key may include non-ICU units. It identifies source
        -- records, while the transfer interval defines time zero and ICU exit.
        SELECT stay.stay_id
        FROM mimiciv_icu.icustays stay
        WHERE stay.subject_id = a.subject_id AND stay.hadm_id = a.hadm_id
          AND stay.intime <= a.icu_start AND a.icu_start < stay.outtime
        ORDER BY stay.intime DESC, stay.stay_id
        LIMIT 1
    ) s ON true
), checked_endpoints AS (
    SELECT *,
           CASE WHEN hospital_expire_flag IN (0, 1) THEN hospital_expire_flag::integer END AS outcome,
           -- An expired admission is known to have ended in death. Use the earlier
           -- discharge boundary when the exact death timestamp conflicts with it.
           CASE WHEN hospital_expire_flag = 1 THEN least(deathtime, dischtime) END AS death_time,
           CASE
               WHEN NOT has_icu_transfer THEN 'no_intensive_icu_transfer'
               WHEN icu_start IS NULL OR icu_end IS NULL THEN 'no_valid_icu_interval'
               WHEN admittime IS NULL OR NOT isfinite(admittime)
                 OR dischtime IS NULL OR NOT isfinite(dischtime)
                 OR admittime >= dischtime THEN 'invalid_hospital_interval'
               WHEN icu_start < admittime THEN 'icu_start_before_admission'
               WHEN icu_start >= dischtime THEN 'icu_start_at_or_after_discharge'
               WHEN deathtime IS NOT NULL AND hospital_expire_flag IS DISTINCT FROM 1
                   THEN 'death_flag_conflict'
               WHEN deathtime IS NOT NULL AND NOT isfinite(deathtime) THEN 'invalid_death_time'
               WHEN deathtime < admittime THEN 'death_before_admission'
               WHEN deathtime < icu_start THEN 'death_before_index_icu'
           END AS timing_issue
    FROM index_episodes
), counted_admissions AS (
    SELECT *,
           CASE
               WHEN timing_issue IS NULL THEN 'accepted'
               WHEN timing_issue = 'no_intensive_icu_transfer' THEN 'no_icu'
               ELSE 'invalid_timing'
           END AS status
    FROM checked_endpoints
)
SELECT subject_id AS patient_id, hadm_id AS admission_id, stay_id AS index_stay_id,
       CASE WHEN isfinite(icu_start) THEN icu_start END AS index_icu_start,
       anchor_year_group AS era, 'MIMIC'::text AS hospital_id, age,
       extract(epoch FROM (CASE WHEN isfinite(icu_end) THEN icu_end END - icu_start))::double precision AS icu_end_s,
       extract(epoch FROM (CASE WHEN isfinite(dischtime) THEN dischtime END - icu_start))::double precision AS hospital_end_s,
       extract(epoch FROM (CASE WHEN isfinite(death_time) THEN death_time END - icu_start))::double precision AS death_s,
       outcome,
       coalesce(outcome = 0 AND upper(btrim(discharge_location)) = 'ACUTE HOSPITAL', false)
           AS cross_hospital_transfer,
       NOT has_core AND (has_skull_other OR has_skull_fourth_digit_4) AS combo_only,
       NOT has_core AND NOT has_skull_other AND has_skull_fourth_digit_4 AS fourth_digit4_only,
       CASE
           WHEN has_core AND (has_skull_other OR has_skull_fourth_digit_4) THEN 'core_and_skull_combo'
           WHEN has_core THEN 'core'
           WHEN has_skull_other THEN 'skull_combo_only'
           ELSE 'skull_combo_only_fourth_digit_4'
       END AS case_evidence,
       status,
       CASE
           WHEN status = 'accepted' AND outcome = 1 AND deathtime > dischtime
               THEN 'discharge_proxy_after_conflict'
           WHEN status = 'accepted' AND outcome = 1 AND deathtime IS NOT NULL THEN 'recorded_hospital_death'
           WHEN status = 'accepted' AND outcome = 1 THEN 'hospital_discharge_proxy'
       END AS death_time_source,
       timing_issue,
       CASE
           WHEN stay_id IS NOT NULL THEN 'canonical_icustays'
           WHEN icu_start IS NOT NULL THEN 'verified_transfer_only'
       END AS icu_record_source
FROM counted_admissions
ORDER BY patient_id;
