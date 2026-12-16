SET default_transaction_read_only = on;
SET statement_timeout = '10min';
WITH RECURSIVE phenotype AS (
    SELECT
        '\m(traumatic brain injury|intracranial injury|cerebral contusion|cerebral laceration|diffuse axonal injury|concussion)\M'
        || '|\mtraumatic[ |]+(subdural|epidural|subarachnoid|intracerebral|intraparenchymal|intraventricular)[ |]+(hemorrhage|hematoma)\M'
        || '|\m(cerebral (subdural|epidural) hematoma|subarachnoid hemorrhage)[ |]+(secondary to trauma|traumatic)\M'
            AS explicit_pattern,
        '\m(closed head injury|head (trauma|injury)|trauma[, |:-]+head|skull fracture)\M' AS broad_pattern,
        '\m(history of|remote|old|sequela|sequelae|subsequent encounter|nontraumatic|non-traumatic)\M'
            AS nonacute_pattern
), units AS MATERIALIZED (
    -- Every clock in the cohort CTEs is in minutes from hospital admission.
    SELECT nullif(btrim(uniquepid), '') AS patient_id,
           patienthealthsystemstayid AS admission_id, patientunitstayid AS stay_id,
           hospitalid, hospitaldischargeyear AS discharge_year, unitvisitnumber AS visit_number,
           lower(btrim(unitstaytype)) AS unit_type,
           lower(btrim(unitstaytype)) IN ('admit', 'transfer', 'readmit') AS is_icu,
           lower(btrim(unitadmitsource)) AS unit_origin,
           lower(btrim(unitdischargelocation)) AS unit_destination,
           lower(nullif(btrim(unitdischargestatus), '')) AS unit_status,
           lower(nullif(btrim(hospitaldischargestatus), '')) AS hospital_status,
           lower(nullif(btrim(hospitaldischargelocation), '')) AS hospital_destination,
           -hospitaladmitoffset AS unit_start,
           unitdischargeoffset - hospitaladmitoffset AS unit_end,
           hospitaldischargeoffset - hospitaladmitoffset AS hospital_end,
           CASE WHEN regexp_replace(btrim(age), '[[:space:]]', '', 'g') = '>89' THEN 90
                WHEN btrim(age) ~ '^[0-9]{1,3}$' THEN btrim(age)::integer END AS age
    FROM public.patient
    WHERE nullif(btrim(uniquepid), '') IS NOT NULL
), candidate_diagnoses AS MATERIALIZED (
    SELECT d.patientunitstayid AS stay_id, lower(coalesce(d.diagnosisstring, '')) AS label,
           coalesce(d.icd9code, '') AS codes
    FROM public.diagnosis d CROSS JOIN phenotype p
    WHERE d.icd9code ~* '85[0-4]|S06|80[0134][.]?[12346789]'
       OR d.diagnosisstring ~* (p.explicit_pattern || '|' || p.broad_pattern)
), diagnosis_evidence AS (
    SELECT d.stay_id, c.core_code, c.combo_code, c.combo4_code, c.combo_other_code,
           d.label ~ p.explicit_pattern AND NOT c.nonacute_s06 AS explicit_label,
           d.label ~ p.broad_pattern AS broad_label
    FROM candidate_diagnoses d CROSS JOIN phenotype p
    CROSS JOIN LATERAL (
        SELECT coalesce(bool_or(code ~ '^85[0-4][0-9]{0,2}$'
                         OR code ~ '^S06[0-9A-Z]{0,3}$'
                         OR code ~ '^S06[0-9A-Z]{3}A$'), false) AS core_code,
               coalesce(bool_or(code ~ '^80[0134][12346789][0-69]?$'), false) AS combo_code,
               coalesce(bool_or(code ~ '^80[0134]4[0-69]?$'), false) AS combo4_code,
               coalesce(bool_or(code ~ '^80[0134][1236789][0-69]?$'), false) AS combo_other_code,
               coalesce(bool_or(code ~ '^S06[0-9A-Z]{3}[DS]$'), false) AS nonacute_s06
        FROM (
            SELECT upper(replace(token, '.', '')) AS code
            FROM regexp_split_to_table(d.codes, '[,;|/[:space:]]+') AS split(token)
        ) normalized
    ) c
    WHERE d.label !~ p.nonacute_pattern
    UNION ALL
    SELECT a.patientunitstayid, false, false, false, false,
           label ~ p.explicit_pattern AND label !~ p.nonacute_pattern,
           label ~ p.broad_pattern
    FROM public.admissiondx a CROSS JOIN phenotype p
    CROSS JOIN LATERAL (SELECT lower(concat_ws('|', a.admitdxpath, a.admitdxname)) AS label) t
    WHERE label ~ (p.explicit_pattern || '|' || p.broad_pattern)
    UNION ALL
    SELECT a.patientunitstayid, false, false, false, false,
           label ~ p.explicit_pattern AND label !~ p.nonacute_pattern,
           label ~ p.broad_pattern
    FROM public.patient a CROSS JOIN phenotype p
    CROSS JOIN LATERAL (SELECT lower(coalesce(a.apacheadmissiondx, '')) AS label) t
    WHERE label ~ (p.explicit_pattern || '|' || p.broad_pattern)
), candidate_admissions AS MATERIALIZED (
    SELECT u.patient_id, u.admission_id,
           bool_or(e.core_code) AS core_code, bool_or(e.combo_code) AS combo_code,
           bool_or(e.combo4_code) AS combo4_code, bool_or(e.combo_other_code) AS combo_other_code,
           bool_or(e.explicit_label) AS explicit_label
    FROM diagnosis_evidence e JOIN units u USING (stay_id)
    WHERE e.core_code OR e.combo_code OR e.explicit_label OR e.broad_label
    GROUP BY u.patient_id, u.admission_id
), candidate_units AS MATERIALIZED (
    SELECT u.* FROM units u JOIN candidate_admissions a USING (patient_id, admission_id)
), admission_units AS (
    SELECT u.patient_id, u.admission_id,
           CASE WHEN count(DISTINCT discharge_year) = 1 AND min(discharge_year) > 1900
                THEN min(discharge_year) END AS year,
           CASE WHEN count(DISTINCT hospitalid) = 1 THEN min(hospitalid) END AS hospital_id,
           CASE WHEN count(DISTINCT hospital_end) = 1 THEN min(hospital_end) END AS hospital_end,
           count(DISTINCT hospital_status) FILTER (WHERE hospital_status IN ('alive', 'expired'))
                AS known_statuses,
           min(hospital_status) FILTER (WHERE hospital_status IN ('alive', 'expired')) AS hospital_status,
           min(unit_end) FILTER (WHERE unit_status = 'expired' AND unit_end > unit_start) AS unit_death,
           count(DISTINCT unit_end) FILTER (WHERE unit_status = 'expired' AND unit_end > unit_start)
                AS unit_death_times,
           bool_or(hospital_destination IN ('other hospital', 'acute care hospital')) AS cross_hospital_transfer
    FROM candidate_units u
    GROUP BY u.patient_id, u.admission_id
), icu_order AS (
    SELECT u.*,
           rank() OVER (PARTITION BY patient_id, admission_id
                        ORDER BY unit_start NULLS FIRST, visit_number NULLS LAST) AS order_rank,
           count(*) OVER (PARTITION BY patient_id, admission_id, unit_start, visit_number) AS tie_n
    FROM candidate_units u WHERE u.is_icu
), first_icu AS (
    -- An unresolved earliest ICU tie produces one excluded admission.
    SELECT patient_id, admission_id, min(stay_id) AS stay_id,
           min(unit_start) AS unit_start, min(unit_end) AS unit_end,
           min(age) AS age, max(tie_n) AS tie_n
    FROM icu_order
    WHERE order_rank = 1
    GROUP BY patient_id, admission_id
), candidate_index AS MATERIALIZED (
    SELECT a.*, h.year, h.hospital_id, h.hospital_end, h.known_statuses, h.hospital_status,
           h.unit_death, h.unit_death_times, h.cross_hospital_transfer,
           i.stay_id AS index_stay_id, i.unit_start AS index_start, i.age,
           CASE WHEN NOT (a.core_code OR a.combo_code OR a.explicit_label) THEN 'broad_head_injury_only'
                WHEN i.stay_id IS NULL THEN 'no_icu'
                WHEN i.tie_n <> 1 THEN 'ambiguous_index_icu'
                WHEN i.age IS NULL THEN 'age_unknown'
                WHEN i.age < 18 THEN 'underage'
                WHEN i.unit_start IS NULL OR i.unit_end IS NULL OR i.unit_start < 0
                    OR i.unit_end <= i.unit_start OR h.hospital_end IS NULL
                    OR h.hospital_end <= i.unit_start OR h.hospital_id IS NULL
                    OR h.unit_death <= i.unit_start OR h.unit_death_times > 1
                    OR (h.unit_death > h.hospital_end
                        AND (h.known_statuses <> 1 OR h.hospital_status IS DISTINCT FROM 'expired'))
                    THEN 'invalid_timing'
                WHEN h.year IS NULL THEN 'unresolved_discharge_year'
                ELSE 'viable' END AS screen_status
    FROM candidate_admissions a JOIN admission_units h USING (patient_id, admission_id)
    LEFT JOIN first_icu i USING (patient_id, admission_id)
), person_order AS (
    SELECT patient_id, min(year) FILTER (WHERE screen_status = 'viable') AS first_year,
           bool_or(screen_status = 'unresolved_discharge_year') AS unknown_year,
           bool_or(screen_status = 'ambiguous_index_icu') AS ambiguous_icu,
           bool_or(screen_status = 'invalid_timing') AS invalid_timing,
           bool_or(screen_status = 'age_unknown') AS age_unknown,
           bool_or(screen_status = 'underage') AS underage,
           bool_or(screen_status = 'no_icu') AS no_icu
    FROM candidate_index GROUP BY patient_id
), first_year AS (
    SELECT c.*, count(*) OVER (PARTITION BY patient_id) AS first_year_options
    FROM candidate_index c JOIN person_order p USING (patient_id)
    WHERE c.screen_status = 'viable' AND c.year = p.first_year AND NOT p.unknown_year
), selected AS MATERIALIZED (
    SELECT * FROM first_year WHERE first_year_options = 1
), units_for_episode AS MATERIALIZED (
    SELECT u.* FROM candidate_units u JOIN selected s USING (patient_id, admission_id)
), direct_handoffs AS (
    SELECT p.patient_id, p.admission_id, p.stay_id AS from_stay_id, min(n.stay_id) AS to_stay_id
    FROM units_for_episode p JOIN units_for_episode n
      ON p.patient_id = n.patient_id AND p.admission_id = n.admission_id
      AND p.hospitalid = n.hospitalid AND n.unit_start = p.unit_end
    WHERE p.is_icu AND n.is_icu AND p.unit_end > p.unit_start AND n.unit_end > n.unit_start
      AND p.unit_status IS DISTINCT FROM 'expired'
      AND p.unit_destination IN ('icu', 'other icu', 'other icu (cabg)')
      AND n.unit_type <> 'readmit'
      AND (n.unit_origin IN ('icu', 'other icu')
           OR (n.unit_type = 'transfer' AND coalesce(n.unit_origin, '') IN ('', 'other')))
      AND NOT EXISTS (
          SELECT 1 FROM units_for_episode w
          WHERE w.patient_id = p.patient_id AND w.admission_id = p.admission_id
            AND NOT w.is_icu AND w.unit_start <= p.unit_end AND w.unit_end > p.unit_end
      )
    GROUP BY p.patient_id, p.admission_id, p.stay_id
    HAVING count(*) = 1
), episode AS (
    SELECT u.patient_id, u.admission_id, u.stay_id, u.unit_start, u.unit_end
    FROM units_for_episode u JOIN selected s USING (patient_id, admission_id)
    WHERE u.stay_id = s.index_stay_id
    UNION ALL
    SELECT n.patient_id, n.admission_id, n.stay_id, n.unit_start, n.unit_end
    FROM episode e JOIN direct_handoffs h
      ON h.patient_id = e.patient_id AND h.admission_id = e.admission_id AND h.from_stay_id = e.stay_id
    JOIN units_for_episode n ON n.stay_id = h.to_stay_id
), episode_summary AS (
    SELECT e.patient_id, e.admission_id, (max(e.unit_end) - s.index_start) * 60 AS icu_end_s,
           array_agg(e.stay_id ORDER BY e.unit_start) AS episode_stay_ids,
           array_agg((e.unit_start - s.index_start) * 60 ORDER BY e.unit_start) AS episode_start_s,
           array_agg((e.unit_end - s.index_start) * 60 ORDER BY e.unit_start) AS episode_end_s
    FROM episode e JOIN selected s USING (patient_id, admission_id)
    GROUP BY e.patient_id, e.admission_id, s.index_start
), accepted AS (
    SELECT s.patient_id, s.admission_id, s.index_stay_id, s.year::text AS era,
           s.hospital_id::text AS hospital_id, s.age, e.icu_end_s,
           (s.hospital_end - s.index_start) * 60 AS hospital_end_s,
           (CASE WHEN s.unit_death <= s.hospital_end THEN s.unit_death
                 WHEN s.known_statuses = 1 AND s.hospital_status = 'expired' THEN s.hospital_end
            END - s.index_start) * 60 AS death_s,
           CASE WHEN s.known_statuses <> 1 THEN NULL::integer
                WHEN s.hospital_status = 'expired' THEN 1
                WHEN s.hospital_status = 'alive' AND s.unit_death IS NULL THEN 0 END AS outcome,
           coalesce(s.cross_hospital_transfer, false) AS cross_hospital_transfer,
           s.combo_code AND NOT s.core_code AND NOT s.explicit_label AS combo_only,
           s.combo4_code AND NOT s.combo_other_code AND NOT s.core_code AND NOT s.explicit_label
                AS fourth_digit4_only,
           CASE WHEN s.core_code THEN 'acute_tbi_code'
                WHEN s.combo_code AND s.explicit_label THEN 'skull_combination_and_structured_tbi'
                WHEN s.combo_code THEN 'skull_combination_only'
                ELSE 'structured_tbi_only' END AS case_evidence,
           'accepted'::text AS status, e.episode_stay_ids, e.episode_start_s, e.episode_end_s,
           -- When both statuses are Expired but the unit clock is later, keep
           -- the known death and use the earlier hospital discharge as proxy.
           CASE WHEN s.unit_death <= s.hospital_end THEN 'recorded_unit_death'
                WHEN s.known_statuses = 1 AND s.hospital_status = 'expired'
                    THEN 'hospital_discharge_proxy' END AS death_time_source,
           coalesce(s.unit_death > s.hospital_end, false) AS unit_death_after_hospital
    FROM selected s JOIN episode_summary e USING (patient_id, admission_id)
), unresolved AS (
    SELECT p.patient_id, p.first_year::text AS era,
           CASE WHEN p.unknown_year THEN 'unresolved_discharge_year'
                WHEN p.first_year IS NOT NULL THEN 'multiple_qualifying_admissions_in_earliest_year'
                WHEN p.ambiguous_icu THEN 'ambiguous_index_icu'
                WHEN p.invalid_timing THEN 'invalid_timing'
                WHEN p.age_unknown THEN 'age_unknown'
                WHEN p.underage THEN 'underage'
                WHEN p.no_icu THEN 'no_icu'
                ELSE 'broad_head_injury_only' END AS status
    FROM person_order p LEFT JOIN accepted a USING (patient_id)
    WHERE a.patient_id IS NULL
)
SELECT * FROM accepted
UNION ALL
SELECT patient_id, NULL::integer, NULL::integer, era, NULL::text, NULL::integer,
       NULL::integer, NULL::integer, NULL::integer, NULL::integer, false, false, false,
       NULL::text, status, ARRAY[]::integer[], ARRAY[]::integer[], ARRAY[]::integer[], NULL::text, false
FROM unresolved
ORDER BY patient_id;
