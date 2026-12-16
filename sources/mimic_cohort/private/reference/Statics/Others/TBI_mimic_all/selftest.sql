-- Synthetic, non-patient fixtures for the actual production SELECT.
WITH
fixture_dictionary(icd_version, icd_code) AS (
    VALUES (9,'80421  '),(9,'80101  '),(9,'8500   '),(9,'85405  '),
           (9,'80341  '),(10,'S060X0A'),(10,'S060X0D'),(10,'S060X0')
),
fixture_patients(subject_id, anchor_age, anchor_year) AS (
    VALUES (10,17,2100),(20,40,2101),(30,40,2101),(40,40,2101),
           (50,40,2101),(60,40,2101),(70,40,2101),(80,40,2101),(90,40,2101)
),
fixture_admissions(subject_id, hadm_id, admittime, dischtime, deathtime,
                   hospital_expire_flag, discharge_location) AS (
    VALUES
        (10,101,TIMESTAMP '2100-01-01',TIMESTAMP '2100-01-03',NULL::timestamp,0,'HOME'),
        (10,102,'2101-01-01','2101-01-03','2101-01-04',1,'DIED'),
        (10,103,'2101-02-01','2101-02-03',NULL,0,'HOME'),
        (20,201,'2101-01-01','2101-01-03',NULL,0,'HOME'),
        (30,301,'2101-01-01','2101-01-03',NULL,0,'HOME'),
        (40,401,'2101-01-01','2101-01-03',NULL,0,'HOME'),
        (50,501,'2101-01-01','2101-01-03',NULL,NULL,NULL),
        (60,601,'2101-01-01','2101-01-03','2101-01-04',NULL,'DIED'),
        (70,701,'2101-01-01','2101-01-03','2101-01-03',0,'DIED'),
        (80,801,'2101-01-01','2101-01-03',NULL,0,'HOME'),
        (90,901,'2101-01-01','2101-01-03','2101-01-02',NULL,'HOME')
),
fixture_diagnoses(subject_id, hadm_id, seq_num, icd_version, icd_code) AS (
    VALUES (10,101,1,10,'S060X0A'),(10,102,2,9,'804.21'),(10,103,1,9,'8500'),
           (20,201,1,9,'80101'),(20,201,2,10,'S060X0D'),
           (30,301,1,10,'S060X0'),(30,301,2,10,'S06ZZZA'),
           (40,401,2,10,' s06.0x0a '),(50,501,1,9,' 850.0 '),
           (60,601,1,9,'85405'),(70,701,1,10,'S060X0A'),
           (80,801,1,9,'80341'),(90,901,1,9,'8500')
),
fixture_icu(subject_id, hadm_id, stay_id, intime, outtime) AS (
    SELECT a.subject_id, a.hadm_id, a.hadm_id*10+1,
           CASE WHEN a.hadm_id <> 801 THEN a.admittime+INTERVAL '1 hour' END,
           a.admittime+INTERVAL '7 hours'
    FROM fixture_admissions a
    UNION ALL
    SELECT 10,102,1022,TIMESTAMP '2101-01-02 06:00',TIMESTAMP '2101-01-03'
),
fixture_transfers(subject_id, hadm_id, transfer_id, eventtype, careunit, intime, outtime) AS (
    VALUES
        (10,102,1,'transfer','Test ICU',TIMESTAMP '2101-01-01 01:00',TIMESTAMP '2101-01-01 07:00'),
        (10,102,2,'transfer','Test stepdown','2101-01-01 07:00','2101-01-01 15:00'),
        (10,102,3,'transfer','Test ward','2101-01-01 17:00',NULL),
        (10,103,4,'transfer','Other admission','2101-02-01',NULL),
        (999,102,5,'transfer','Other patient','2101-01-01',NULL)
),
result AS (
-- COHORT_QUERY_HERE
),
checks(name, passed) AS (
    SELECT 'adult_first_then_first_icu_no_replacement',
           (SELECT count(*)=1 AND min(hadm_id)=102 AND min(stay_id)=1021
               AND min(icu_outtime-icu_intime)=INTERVAL '6 hours'
            FROM result WHERE subject_id=10)
    UNION ALL SELECT 'standalone_skull_and_subsequent_s06_excluded',
           NOT EXISTS (SELECT FROM result WHERE subject_id=20)
    UNION ALL SELECT 'short_s06_and_unlisted_code_excluded',
           NOT EXISTS (SELECT FROM result WHERE subject_id=30)
    UNION ALL SELECT 'normalized_s06_secondary_diagnosis_is_eligible',
           EXISTS (SELECT FROM result WHERE subject_id=40 AND hospital_death=0)
    UNION ALL SELECT 'four_digit_icd9_and_unresolved_death_is_unknown',
           EXISTS (SELECT FROM result WHERE subject_id=50 AND hospital_death IS NULL)
    UNION ALL SELECT 'explicit_in_hospital_death_survives_late_timestamp',
           EXISTS (SELECT FROM result WHERE subject_id=10 AND hospital_death=1
                     AND death_time_quality='after_discharge' AND deathtime>dischtime)
    UNION ALL SELECT 'missing_flag_died_with_late_timestamp_still_death',
           EXISTS (SELECT FROM result WHERE subject_id=60 AND hospital_death=1
                     AND death_time_quality='after_discharge')
    UNION ALL SELECT 'raw_flag_retained_and_status_conflict_flagged',
           EXISTS (SELECT FROM result WHERE subject_id=70 AND hospital_death=0
                     AND death_status_conflict IS TRUE)
    UNION ALL SELECT 'no_index_without_known_icu_start',
           NOT EXISTS (SELECT FROM result WHERE subject_id=80)
    UNION ALL SELECT 'conflicting_fallback_evidence_left_unknown',
           EXISTS (SELECT FROM result WHERE subject_id=90 AND hospital_death IS NULL
                     AND death_status_conflict IS TRUE)
    UNION ALL SELECT 'transfers_same_subject_and_admission_with_raw_gap_and_missing',
           EXISTS (SELECT FROM result WHERE subject_id=10 AND
                     jsonb_array_length(transfers_json)=3 AND
                     transfers_json->1->>'careunit'='Test stepdown' AND
                     transfers_json->1->>'outtime'='2101-01-01T15:00:00' AND
                     transfers_json->2->>'intime'='2101-01-01T17:00:00' AND
                     transfers_json->2->'outtime'='null'::jsonb)
)
SELECT name, COALESCE(passed,false) AS passed FROM checks ORDER BY name;
