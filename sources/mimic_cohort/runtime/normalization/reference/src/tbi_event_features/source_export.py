"""SQL contract and streaming export helpers for the historical source domain."""

from __future__ import annotations

import gzip
import hashlib
import json
import os
import subprocess
import tempfile
import csv
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Mapping

from .artifact_snapshot import read_stable_bytes, snapshot_tree
from .pretraining_config import PretrainingConfig
from .registry import CONCEPT_SPECS


PROCEDURE_ITEMIDS = (225792, 224385, 227194, 225468, 225477)
_FROZEN_V3_SEMANTICS = {
    "split_namespace": "20260928-source-pretraining-v3",
    "audit_bucket": 0,
    "validation_bucket": 1,
    "landmarks": (6, 12, 24, 48),
    "future_hours": 2,
}

FROZEN_SOURCE_CONFIG_SHA256 = (
    "427dbfacc91f1416e680cb102fb3242c8210a23d3a354f9bd1f42d2193151325"
)
SOURCE_RAW_FILES_V3 = (
    "cohort.csv.gz",
    "risk_sets.csv.gz",
    "observations_chartevents.csv.gz",
    "observations_labevents.csv.gz",
    "observations_outputevents.csv.gz",
    "treatments.csv.gz",
    "procedures.csv.gz",
    "future_window_selection.csv.gz",
)
SOURCE_RAW_HEADERS_V3: Mapping[str, tuple[str, ...]] = {
    "cohort.csv.gz": (
        "subject_id", "hadm_id", "stay_id", "intime", "age_model", "sex",
        "anchor_year_group", "split",
    ),
    "risk_sets.csv.gz": (
        "subject_id", "hadm_id", "stay_id", "landmark_hour", "landmark_time",
        "target_end_time", "split",
    ),
    "observations_chartevents.csv.gz": (
        "subject_id", "hadm_id", "stay_id", "intime", "source_table", "itemid",
        "effective_time", "available_time", "valuenum", "value", "valueuom",
    ),
    "observations_labevents.csv.gz": (
        "subject_id", "hadm_id", "stay_id", "intime", "source_table", "itemid",
        "effective_time", "available_time", "valuenum", "value", "valueuom",
    ),
    "observations_outputevents.csv.gz": (
        "subject_id", "hadm_id", "stay_id", "intime", "source_table", "itemid",
        "effective_time", "available_time", "valuenum", "value", "valueuom",
    ),
    "treatments.csv.gz": (
        "subject_id", "hadm_id", "stay_id", "intime", "itemid", "starttime",
        "endtime", "storetime", "statusdescription", "rate", "rateuom", "amount",
        "amountuom", "linkorderid", "orderid",
    ),
    "procedures.csv.gz": (
        "subject_id", "hadm_id", "stay_id", "intime", "itemid", "starttime",
        "endtime", "storetime", "statusdescription", "value", "valueuom",
        "linkorderid", "orderid",
    ),
    "future_window_selection.csv.gz": (
        "split", "landmark_hour", "candidate_stays", "retained_stays",
        "early_death_stays", "early_icu_exit_stays", "timestamp_conflict_stays",
    ),
}
SOURCE_RAW_MANIFEST_KEYS_V3 = {
    "schema_version",
    "manifest_version",
    "created_at_utc",
    "outcome_blind",
    "config_sha256",
    "split_contract",
    "expected_raw_files",
    "queries",
    "source_query_commitment_sha256",
    "files",
}
_RAW_FILE_ENTRY_KEYS = {"path", "bytes", "sha256", "header", "header_sha256"}
_RAW_QUERY_ENTRY_KEYS = {"name", "output_path", "sql_sha256"}
_QUERY_NAMES_V3 = {
    "cohort.csv.gz": "cohort",
    "risk_sets.csv.gz": "risk_sets",
    "observations_chartevents.csv.gz": "observations_chartevents",
    "observations_labevents.csv.gz": "observations_labevents",
    "observations_outputevents.csv.gz": "observations_outputevents",
    "treatments.csv.gz": "treatments",
    "procedures.csv.gz": "procedures",
    "future_window_selection.csv.gz": "future_window_selection",
}


def _itemids(source_table: str) -> tuple[int, ...]:
    return tuple(
        sorted(
            {
                itemid
                for spec in CONCEPT_SPECS
                if spec.source_table == source_table
                for itemid in spec.itemids
            }
        )
    )


def _ids(values: tuple[int, ...]) -> str:
    return ",".join(str(value) for value in values)


SOURCE_COHORT_CTE = r"""
WITH tbi_subjects AS MATERIALIZED (
  SELECT DISTINCT subject_id
  FROM mimiciv_hosp.diagnoses_icd
  WHERE (
    icd_version = 9
    AND left(upper(regexp_replace(icd_code,'[^A-Z0-9]','','g')),3)
        BETWEEN '850' AND '854'
  ) OR (
    icd_version = 10
    AND upper(regexp_replace(icd_code,'[^A-Z0-9]','','g')) LIKE 'S06%'
  )
), eligible AS MATERIALIZED (
  SELECT i.subject_id, i.hadm_id, i.stay_id, i.intime, i.outtime,
         p.gender AS sex, p.anchor_year_group,
         least(p.anchor_age + extract(year FROM a.admittime)::integer - p.anchor_year, 89)
           AS age_model,
         encode(sha256(convert_to('20260926:' || i.subject_id::text, 'UTF8')), 'hex')
           AS split_hash
  FROM mimiciv_icu.icustays i
  JOIN mimiciv_hosp.admissions a USING (hadm_id, subject_id)
  JOIN mimiciv_hosp.patients p USING (subject_id)
  WHERE p.anchor_year_group IN ('2008 - 2010','2011 - 2013','2014 - 2016')
    AND p.anchor_age + extract(year FROM a.admittime)::integer - p.anchor_year >= 18
    AND NOT EXISTS (
      SELECT 1 FROM tbi_subjects t WHERE t.subject_id = i.subject_id
    )
), c AS (
  SELECT *, CASE
    WHEN (('x' || substr(split_hash,1,15))::bit(60)::bigint % 10) = 0
      THEN 'pretrain_validation'
    ELSE 'pretrain_train'
  END AS split
  FROM eligible
)
"""


def build_source_queries() -> dict[str, str]:
    char_ids = _ids(_itemids("chartevents"))
    lab_ids = _ids(_itemids("labevents"))
    output_ids = _ids(_itemids("outputevents"))
    input_ids = _ids(_itemids("inputevents"))
    procedure_ids = _ids(PROCEDURE_ITEMIDS)
    return {
        "cohort.csv.gz": SOURCE_COHORT_CTE
        + r"""
SELECT subject_id, hadm_id, stay_id, intime, age_model, sex, anchor_year_group, split
FROM c
ORDER BY subject_id, stay_id
""",
        "risk_sets.csv.gz": SOURCE_COHORT_CTE
        + r"""
SELECT c.subject_id, c.hadm_id, c.stay_id, l.landmark_hour,
       c.intime + make_interval(hours => l.landmark_hour) AS landmark_time,
       c.intime + make_interval(hours => l.landmark_hour + 2) AS target_end_time,
       c.split
FROM c CROSS JOIN (VALUES (6),(12),(24),(48)) AS l(landmark_hour)
WHERE c.outtime >= c.intime + make_interval(hours => l.landmark_hour + 2)
ORDER BY c.subject_id, c.stay_id, l.landmark_hour
""",
        "observations_chartevents.csv.gz": SOURCE_COHORT_CTE
        + f"""
SELECT c.subject_id, c.hadm_id, c.stay_id, c.intime,
       'chartevents'::text AS source_table, ce.itemid,
       ce.charttime AS effective_time, ce.storetime AS available_time,
       ce.valuenum, ce.value, ce.valueuom
FROM c JOIN mimiciv_icu.chartevents ce
  ON ce.stay_id = c.stay_id AND ce.subject_id = c.subject_id
WHERE ce.itemid IN ({char_ids})
  AND ce.charttime >= c.intime AND ce.charttime <= c.intime + interval '50 hours'
ORDER BY c.stay_id, ce.charttime, ce.storetime, ce.itemid,
         ce.valuenum NULLS LAST, ce.value NULLS LAST
""",
        "observations_labevents.csv.gz": SOURCE_COHORT_CTE
        + f"""
SELECT c.subject_id, c.hadm_id, c.stay_id, c.intime,
       'labevents'::text AS source_table, le.itemid,
       le.charttime AS effective_time, le.storetime AS available_time,
       le.valuenum, le.value, le.valueuom
FROM c JOIN mimiciv_hosp.labevents le
  ON le.subject_id = c.subject_id AND le.hadm_id = c.hadm_id
WHERE le.itemid IN ({lab_ids})
  AND le.charttime >= c.intime AND le.charttime <= c.intime + interval '50 hours'
ORDER BY c.stay_id, le.charttime, le.storetime, le.itemid,
         le.valuenum NULLS LAST, le.value NULLS LAST
""",
        "observations_outputevents.csv.gz": SOURCE_COHORT_CTE
        + f"""
SELECT c.subject_id, c.hadm_id, c.stay_id, c.intime,
       'outputevents'::text AS source_table, oe.itemid,
       oe.charttime AS effective_time, oe.storetime AS available_time,
       oe.value AS valuenum, oe.value::text AS value, oe.valueuom
FROM c JOIN mimiciv_icu.outputevents oe
  ON oe.subject_id = c.subject_id AND oe.stay_id = c.stay_id
WHERE oe.itemid IN ({output_ids})
  AND oe.charttime >= c.intime AND oe.charttime <= c.intime + interval '50 hours'
ORDER BY c.stay_id, oe.charttime, oe.storetime, oe.itemid,
         oe.value NULLS LAST
""",
        "treatments.csv.gz": SOURCE_COHORT_CTE
        + f"""
SELECT c.subject_id, c.hadm_id, c.stay_id, c.intime, ie.itemid,
       ie.starttime, ie.endtime, ie.storetime, ie.statusdescription,
       ie.rate, ie.rateuom, ie.amount, ie.amountuom, ie.linkorderid, ie.orderid
FROM c JOIN mimiciv_icu.inputevents ie ON ie.stay_id = c.stay_id
WHERE ie.itemid IN ({input_ids})
  AND ie.endtime > c.intime AND ie.starttime <= c.intime + interval '50 hours'
ORDER BY c.stay_id, ie.starttime, ie.storetime, ie.itemid,
         ie.linkorderid NULLS LAST, ie.orderid NULLS LAST, ie.endtime
""",
        "procedures.csv.gz": SOURCE_COHORT_CTE
        + f"""
SELECT c.subject_id, c.hadm_id, c.stay_id, c.intime, pe.itemid,
       pe.starttime, pe.endtime, pe.storetime, pe.statusdescription,
       pe.value, pe.valueuom, pe.linkorderid, pe.orderid
FROM c JOIN mimiciv_icu.procedureevents pe ON pe.stay_id = c.stay_id
WHERE pe.itemid IN ({procedure_ids})
  AND (
    (pe.itemid = 225792 AND pe.endtime > c.intime
      AND pe.starttime <= c.intime + interval '50 hours')
    OR
    (pe.itemid <> 225792 AND pe.starttime >= c.intime
      AND pe.starttime <= c.intime + interval '50 hours')
  )
ORDER BY c.stay_id, pe.starttime, pe.storetime, pe.itemid,
         pe.linkorderid NULLS LAST, pe.orderid NULLS LAST, pe.endtime
""",
    }


def _source_cohort_cte_v3(config: PretrainingConfig) -> str:
    return f"""
WITH tbi_subjects AS MATERIALIZED (
  SELECT DISTINCT subject_id
  FROM mimiciv_hosp.diagnoses_icd
  WHERE (
    icd_version = 9
    AND left(upper(regexp_replace(icd_code,'[^A-Z0-9]','','g')),3)
        BETWEEN '850' AND '854'
  ) OR (
    icd_version = 10
    AND upper(regexp_replace(icd_code,'[^A-Z0-9]','','g')) LIKE 'S06%'
  )
), eligible AS MATERIALIZED (
  SELECT i.subject_id, i.hadm_id, i.stay_id, i.intime, i.outtime, a.deathtime,
         p.gender AS sex, p.anchor_year_group,
         least(p.anchor_age + extract(year FROM a.admittime)::integer - p.anchor_year, 89)
           AS age_model,
         encode(sha256(convert_to('{config.split_namespace}:' || i.subject_id::text, 'UTF8')), 'hex')
           AS split_hash
  FROM mimiciv_icu.icustays i
  JOIN mimiciv_hosp.admissions a USING (hadm_id, subject_id)
  JOIN mimiciv_hosp.patients p USING (subject_id)
  WHERE p.anchor_year_group IN ('2008 - 2010','2011 - 2013','2014 - 2016')
    AND p.anchor_age + extract(year FROM a.admittime)::integer - p.anchor_year >= 18
    AND NOT EXISTS (
      SELECT 1 FROM tbi_subjects t WHERE t.subject_id = i.subject_id
    )
), c AS (
  SELECT *, CASE (('x' || substr(split_hash,1,15))::bit(60)::bigint % 10)
    WHEN {config.audit_bucket} THEN 'pretrain_audit'
    WHEN {config.validation_bucket} THEN 'pretrain_validation'
    ELSE 'pretrain_train'
  END AS split
  FROM eligible
)
"""


def _validate_v3_semantics(config: PretrainingConfig) -> None:
    changed = [
        name
        for name, expected in _FROZEN_V3_SEMANTICS.items()
        if getattr(config, name) != expected
    ]
    if changed:
        raise ValueError(
            "frozen v3 semantics changed: " + ", ".join(sorted(changed))
        )


def build_source_queries_v3(config: PretrainingConfig) -> dict[str, str]:
    """Build v3 source SQL, keeping eligibility timestamps inside the database."""
    _validate_v3_semantics(config)
    char_ids = _ids(_itemids("chartevents"))
    lab_ids = _ids(_itemids("labevents"))
    output_ids = _ids(_itemids("outputevents"))
    input_ids = _ids(_itemids("inputevents"))
    procedure_ids = _ids(PROCEDURE_ITEMIDS)
    cohort = _source_cohort_cte_v3(config)
    landmark_values = ",".join(f"({hour})" for hour in config.landmarks)
    future_hours = config.future_hours
    risk_predicate = f"""
WHERE isfinite(c.intime)
  AND isfinite(c.outtime)
  AND (c.deathtime IS NULL OR isfinite(c.deathtime))
  AND c.outtime >= c.intime + make_interval(hours => l.landmark_hour + {future_hours})
  AND (
    c.deathtime IS NULL
    OR c.deathtime >= c.intime + make_interval(hours => l.landmark_hour + {future_hours})
  )"""
    decision = f"""
CASE
  WHEN c.intime IS NULL
    OR c.outtime IS NULL
    OR NOT isfinite(c.intime)
    OR NOT isfinite(c.outtime)
    OR (c.deathtime IS NOT NULL AND NOT isfinite(c.deathtime))
    OR c.outtime < c.intime
    OR (c.deathtime IS NOT NULL AND c.deathtime < c.intime)
    THEN 'timestamp_conflict'
  WHEN c.deathtime IS NOT NULL
    AND c.deathtime < c.intime + make_interval(hours => l.landmark_hour + {future_hours})
    THEN 'early_death'
  WHEN c.outtime < c.intime + make_interval(hours => l.landmark_hour + {future_hours})
    THEN 'early_icu_exit'
  ELSE 'retained'
END"""
    return {
        "cohort.csv.gz": cohort
        + """
SELECT subject_id, hadm_id, stay_id, intime, age_model, sex, anchor_year_group, split
FROM c
ORDER BY subject_id, stay_id
""",
        "risk_sets.csv.gz": cohort
        + f"""
SELECT c.subject_id, c.hadm_id, c.stay_id, l.landmark_hour,
       c.intime + make_interval(hours => l.landmark_hour) AS landmark_time,
       c.intime + make_interval(hours => l.landmark_hour + {future_hours}) AS target_end_time,
       c.split
FROM c CROSS JOIN (VALUES {landmark_values}) AS l(landmark_hour)
{risk_predicate}
ORDER BY c.subject_id, c.stay_id, l.landmark_hour
""",
        "observations_chartevents.csv.gz": cohort
        + f"""
SELECT c.subject_id, c.hadm_id, c.stay_id, c.intime,
       'chartevents'::text AS source_table, ce.itemid,
       ce.charttime AS effective_time, ce.storetime AS available_time,
       ce.valuenum, ce.value, ce.valueuom
FROM c JOIN mimiciv_icu.chartevents ce
  ON ce.stay_id = c.stay_id AND ce.subject_id = c.subject_id
WHERE ce.itemid IN ({char_ids})
  AND ce.charttime >= c.intime AND ce.charttime <= c.intime + interval '50 hours'
ORDER BY c.stay_id, ce.charttime, ce.storetime, ce.itemid,
         ce.valuenum NULLS LAST, ce.value NULLS LAST
""",
        "observations_labevents.csv.gz": cohort
        + f"""
SELECT c.subject_id, c.hadm_id, c.stay_id, c.intime,
       'labevents'::text AS source_table, le.itemid,
       le.charttime AS effective_time, le.storetime AS available_time,
       le.valuenum, le.value, le.valueuom
FROM c JOIN mimiciv_hosp.labevents le
  ON le.subject_id = c.subject_id AND le.hadm_id = c.hadm_id
WHERE le.itemid IN ({lab_ids})
  AND le.charttime >= c.intime AND le.charttime <= c.intime + interval '50 hours'
ORDER BY c.stay_id, le.charttime, le.storetime, le.itemid,
         le.valuenum NULLS LAST, le.value NULLS LAST
""",
        "observations_outputevents.csv.gz": cohort
        + f"""
SELECT c.subject_id, c.hadm_id, c.stay_id, c.intime,
       'outputevents'::text AS source_table, oe.itemid,
       oe.charttime AS effective_time, oe.storetime AS available_time,
       oe.value AS valuenum, oe.value::text AS value, oe.valueuom
FROM c JOIN mimiciv_icu.outputevents oe
  ON oe.subject_id = c.subject_id AND oe.stay_id = c.stay_id
WHERE oe.itemid IN ({output_ids})
  AND oe.charttime >= c.intime AND oe.charttime <= c.intime + interval '50 hours'
ORDER BY c.stay_id, oe.charttime, oe.storetime, oe.itemid,
         oe.value NULLS LAST
""",
        "treatments.csv.gz": cohort
        + f"""
SELECT c.subject_id, c.hadm_id, c.stay_id, c.intime, ie.itemid,
       ie.starttime, ie.endtime, ie.storetime, ie.statusdescription,
       ie.rate, ie.rateuom, ie.amount, ie.amountuom, ie.linkorderid, ie.orderid
FROM c JOIN mimiciv_icu.inputevents ie ON ie.stay_id = c.stay_id
WHERE ie.itemid IN ({input_ids})
  AND ie.endtime > c.intime AND ie.starttime <= c.intime + interval '50 hours'
ORDER BY c.stay_id, ie.starttime, ie.storetime, ie.itemid,
         ie.linkorderid NULLS LAST, ie.orderid NULLS LAST, ie.endtime
""",
        "procedures.csv.gz": cohort
        + f"""
SELECT c.subject_id, c.hadm_id, c.stay_id, c.intime, pe.itemid,
       pe.starttime, pe.endtime, pe.storetime, pe.statusdescription,
       pe.value, pe.valueuom, pe.linkorderid, pe.orderid
FROM c JOIN mimiciv_icu.procedureevents pe ON pe.stay_id = c.stay_id
WHERE pe.itemid IN ({procedure_ids})
  AND (
    (pe.itemid = 225792 AND pe.endtime > c.intime
      AND pe.starttime <= c.intime + interval '50 hours')
    OR
    (pe.itemid <> 225792 AND pe.starttime >= c.intime
      AND pe.starttime <= c.intime + interval '50 hours')
  )
ORDER BY c.stay_id, pe.starttime, pe.storetime, pe.itemid,
         pe.linkorderid NULLS LAST, pe.orderid NULLS LAST, pe.endtime
""",
        "future_window_selection.csv.gz": cohort
        + f"""
SELECT split, landmark_hour,
       count(*) AS candidate_stays,
       count(*) FILTER (WHERE decision = 'retained') AS retained_stays,
       count(*) FILTER (WHERE decision = 'early_death') AS early_death_stays,
       count(*) FILTER (WHERE decision = 'early_icu_exit') AS early_icu_exit_stays,
       count(*) FILTER (WHERE decision = 'timestamp_conflict') AS timestamp_conflict_stays
FROM (
  SELECT c.split, l.landmark_hour, {decision} AS decision
  FROM c CROSS JOIN (VALUES {landmark_values}) AS l(landmark_hour)
) classified
GROUP BY split, landmark_hour
ORDER BY split, landmark_hour
""",
    }


def _split_contract_v3(config: PretrainingConfig) -> dict[str, object]:
    _validate_v3_semantics(config)
    return {
        "namespace": config.split_namespace,
        "digest": "SHA-256",
        "encoding": "UTF-8",
        "digest_prefix_hex_chars": 15,
        "modulo": 10,
        "bucket_labels": {
            "0": "pretrain_audit",
            "1": "pretrain_validation",
            "2-9": "pretrain_train",
        },
    }


def _query_entries_v3(config: PretrainingConfig) -> list[dict[str, str]]:
    queries = build_source_queries_v3(config)
    if tuple(queries) != SOURCE_RAW_FILES_V3:
        raise ValueError("canonical v3 query order differs from the raw-file contract")
    return [
        {
            "name": _QUERY_NAMES_V3[path],
            "output_path": path,
            "sql_sha256": hashlib.sha256(queries[path].encode("utf-8")).hexdigest(),
        }
        for path in SOURCE_RAW_FILES_V3
    ]


def source_query_commitment_v3(
    config: PretrainingConfig,
    *,
    config_sha256: str,
) -> str:
    """Commit the frozen config, split rule, query names, and exact SQL bytes."""
    if config_sha256 != FROZEN_SOURCE_CONFIG_SHA256:
        raise ValueError("source config SHA-256 differs from the frozen v3 config")
    payload = {
        "config_sha256": config_sha256,
        "split_contract": _split_contract_v3(config),
        "queries": _query_entries_v3(config),
    }
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()


def _header_sha256(header: tuple[str, ...]) -> str:
    return hashlib.sha256(
        json.dumps(list(header), separators=(",", ":")).encode("utf-8")
    ).hexdigest()


def _strict_json_bytes(data: bytes, label: str) -> dict[str, object]:
    def no_duplicates(pairs: list[tuple[str, object]]) -> dict[str, object]:
        result: dict[str, object] = {}
        for key, value in pairs:
            if key in result:
                raise ValueError(f"{label} contains duplicate JSON key: {key}")
            result[key] = value
        return result

    try:
        payload = json.loads(
            data.decode("utf-8"), object_pairs_hook=no_duplicates
        )
    except (UnicodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"cannot read {label}") from exc
    if not isinstance(payload, dict):
        raise ValueError(f"{label} must contain a JSON object")
    return payload


def _strict_json_object(path: Path, label: str) -> dict[str, object]:
    try:
        with path.open("rb") as handle:
            data = handle.read()
    except FileNotFoundError:
        raise
    except OSError as exc:
        raise ValueError(f"cannot read {label}") from exc
    return _strict_json_bytes(data, label)


def _validate_expected_raw_manifest_sha256(value: object) -> str:
    if (
        not isinstance(value, str)
        or len(value) != 64
        or any(character not in "0123456789abcdef" for character in value)
    ):
        raise ValueError("expected raw manifest SHA-256 is malformed")
    return value


def _assert_unaliased_regular_file(root: Path, path: Path, label: str) -> None:
    try:
        if root.is_symlink() or root.resolve(strict=True) != root.absolute():
            raise ValueError("raw directory is a path alias or symlink")
        if path.is_symlink() or not path.is_file():
            raise ValueError(f"{label} is missing or is a symlink")
        if path.resolve(strict=True) != path.absolute():
            raise ValueError(f"{label} resolves through a path alias")
        if path.stat().st_nlink != 1:
            raise ValueError(f"{label} is hard-linked")
        path.resolve(strict=True).relative_to(root.resolve(strict=True))
    except OSError as exc:
        raise ValueError(f"cannot inspect {label}") from exc


def _read_csv_header(path: Path) -> tuple[str, ...]:
    try:
        with gzip.open(path, "rt", encoding="utf-8-sig", newline="") as handle:
            return tuple(next(csv.reader(handle)))
    except (OSError, EOFError, UnicodeError, csv.Error, StopIteration) as exc:
        raise ValueError(f"cannot read raw CSV header: {path.name}") from exc


def write_source_raw_manifest_v3(
    raw_dir: Path | str,
    config: PretrainingConfig,
    *,
    config_sha256: str,
    created_at_utc: str | None = None,
) -> dict[str, object]:
    """Exclusively create the closed-world source-raw-v3 trust manifest."""
    raw_dir = Path(raw_dir)
    if config_sha256 != FROZEN_SOURCE_CONFIG_SHA256:
        raise ValueError("source config SHA-256 differs from the frozen v3 config")
    expected = set(SOURCE_RAW_FILES_V3)
    discovered = {path.name for path in raw_dir.iterdir()}
    manifest_path = raw_dir / "SOURCE_RAW_MANIFEST.json"
    if manifest_path.exists():
        raise FileExistsError(f"refusing to overwrite SOURCE_RAW_MANIFEST.json: {manifest_path}")
    if discovered != expected:
        raise ValueError("raw artifact set must equal the eight frozen v3 CSV files")
    files: list[dict[str, object]] = []
    for name in SOURCE_RAW_FILES_V3:
        path = raw_dir / name
        _assert_unaliased_regular_file(raw_dir, path, f"raw file {name}")
        header = _read_csv_header(path)
        if header != SOURCE_RAW_HEADERS_V3[name]:
            raise ValueError(f"raw CSV header mismatch: {name}")
        files.append(
            {
                "path": name,
                "bytes": path.stat().st_size,
                "sha256": _sha256(path),
                "header": list(header),
                "header_sha256": _header_sha256(header),
            }
        )
    queries = _query_entries_v3(config)
    manifest: dict[str, object] = {
        "schema_version": "mimic-source-raw-v3",
        "manifest_version": 1,
        "created_at_utc": created_at_utc or datetime.now(timezone.utc).isoformat(),
        "outcome_blind": True,
        "config_sha256": config_sha256,
        "split_contract": _split_contract_v3(config),
        "expected_raw_files": list(SOURCE_RAW_FILES_V3),
        "queries": queries,
        "source_query_commitment_sha256": source_query_commitment_v3(
            config, config_sha256=config_sha256
        ),
        "files": files,
    }
    with manifest_path.open("x", encoding="utf-8", newline="\n") as handle:
        json.dump(manifest, handle, ensure_ascii=False, indent=2, sort_keys=True)
        handle.write("\n")
    return manifest


def verify_source_raw_manifest_copy_v3(
    manifest_path: Path | str,
    config: PretrainingConfig,
    *,
    expected_manifest_sha256: str,
) -> dict[str, object]:
    """Verify a preserved raw manifest without requiring its raw CSV siblings."""
    manifest_path = Path(manifest_path)
    _validate_expected_raw_manifest_sha256(expected_manifest_sha256)
    if not manifest_path.exists():
        raise FileNotFoundError("missing SOURCE_RAW_MANIFEST.json")
    data, digest = read_stable_bytes(manifest_path, root=manifest_path.parent)
    if digest != expected_manifest_sha256:
        raise ValueError("caller-held raw manifest SHA-256 mismatch")
    manifest = _strict_json_bytes(data, "SOURCE_RAW_MANIFEST.json")
    if set(manifest) != SOURCE_RAW_MANIFEST_KEYS_V3:
        raise ValueError("SOURCE_RAW_MANIFEST.json schema is not closed-world v3")
    if (
        manifest.get("schema_version") != "mimic-source-raw-v3"
        or type(manifest.get("manifest_version")) is not int
        or manifest.get("manifest_version") != 1
        or manifest.get("outcome_blind") is not True
    ):
        raise ValueError("SOURCE_RAW_MANIFEST.json version/outcome boundary is invalid")
    created = manifest.get("created_at_utc")
    try:
        parsed_created = datetime.fromisoformat(created) if type(created) is str else None
    except ValueError as exc:
        raise ValueError("SOURCE_RAW_MANIFEST.json created_at_utc is invalid") from exc
    if (
        parsed_created is None
        or parsed_created.tzinfo is None
        or parsed_created.utcoffset() != timezone.utc.utcoffset(parsed_created)
        or "T" not in created
    ):
        raise ValueError("SOURCE_RAW_MANIFEST.json created_at_utc must be a UTC timestamp")
    if manifest.get("config_sha256") != FROZEN_SOURCE_CONFIG_SHA256:
        raise ValueError("raw manifest config SHA-256 is not the frozen v3 config")
    canonical_queries = _query_entries_v3(config)
    queries = manifest.get("queries")
    if not isinstance(queries, list) or any(
        not isinstance(item, dict) or set(item) != _RAW_QUERY_ENTRY_KEYS
        for item in queries
    ):
        raise ValueError("raw manifest query schema is invalid")
    if queries != canonical_queries:
        raise ValueError("raw manifest differs from canonical source query hashes")
    split_contract = manifest.get("split_contract")
    if split_contract != _split_contract_v3(config):
        raise ValueError("raw manifest split contract is not frozen")
    commitment = source_query_commitment_v3(
        config, config_sha256=FROZEN_SOURCE_CONFIG_SHA256
    )
    if manifest.get("source_query_commitment_sha256") != commitment:
        raise ValueError("raw manifest source-query commitment mismatch")
    if manifest.get("expected_raw_files") != list(SOURCE_RAW_FILES_V3):
        raise ValueError("raw manifest expected-file order is not frozen")
    files = manifest.get("files")
    if not isinstance(files, list) or any(
        not isinstance(item, dict) or set(item) != _RAW_FILE_ENTRY_KEYS
        for item in files
    ):
        raise ValueError("raw manifest file schema is invalid")
    if [item["path"] for item in files] != list(SOURCE_RAW_FILES_V3):
        raise ValueError("raw manifest file order is not frozen")
    for item in files:
        name = str(item["path"])
        expected_header = SOURCE_RAW_HEADERS_V3[name]
        if type(item.get("bytes")) is not int or item["bytes"] < 0:
            raise ValueError(f"invalid raw file byte count: {name}")
        digest = item.get("sha256")
        if (
            not isinstance(digest, str)
            or len(digest) != 64
            or any(character not in "0123456789abcdef" for character in digest)
        ):
            raise ValueError(f"invalid raw file SHA-256: {name}")
        if item.get("header") != list(expected_header):
            raise ValueError(f"raw manifest header identity mismatch: {name}")
        if item.get("header_sha256") != _header_sha256(expected_header):
            raise ValueError(f"raw manifest header SHA-256 mismatch: {name}")
    return manifest


def _verify_source_raw_snapshot_v3(
    raw_dir: Path | str,
    config: PretrainingConfig,
    *,
    expected_manifest_sha256: str,
) -> dict[str, object]:
    """Verify manifest trust roots and all raw bytes before CSV content is used."""
    raw_dir = Path(raw_dir)
    manifest = verify_source_raw_manifest_copy_v3(
        raw_dir / "SOURCE_RAW_MANIFEST.json",
        config,
        expected_manifest_sha256=expected_manifest_sha256,
    )
    files = manifest["files"]
    assert isinstance(files, list)
    discovered = {path.name for path in raw_dir.iterdir()}
    expected_set = {*SOURCE_RAW_FILES_V3, "SOURCE_RAW_MANIFEST.json"}
    if discovered != expected_set:
        raise ValueError("raw artifact set does not match the closed manifest")

    # Hash every byte before opening any raw CSV stream or trusting a header.
    for item in files:
        name = str(item["path"])
        path = raw_dir / name
        _assert_unaliased_regular_file(raw_dir, path, f"raw file {name}")
        if path.stat().st_size != item["bytes"]:
            raise ValueError(f"raw file byte-size mismatch: {name}")
        if _sha256(path) != item.get("sha256"):
            raise ValueError(f"raw file sha256 mismatch: {name}")
    for item in files:
        name = str(item["path"])
        expected_header = SOURCE_RAW_HEADERS_V3[name]
        if _read_csv_header(raw_dir / name) != expected_header:
            raise ValueError(f"raw CSV header mismatch: {name}")
    return manifest


@contextmanager
def verified_source_raw_snapshot_v3(
    raw_dir: Path | str,
    config: PretrainingConfig,
    *,
    expected_manifest_sha256: str,
):
    """Yield a verified private snapshot of the complete raw artifact tree."""
    raw_dir = Path(raw_dir)
    _validate_expected_raw_manifest_sha256(expected_manifest_sha256)
    relative = "SOURCE_RAW_MANIFEST.json"
    manifest_path = raw_dir / relative
    if not manifest_path.exists():
        raise FileNotFoundError("missing SOURCE_RAW_MANIFEST.json")

    # Phase 1 opens only the trust root.  Its digest and strict JSON object are
    # both derived from the same stable byte read, before any CSV or temporary
    # snapshot can be opened.
    manifest_bytes, manifest_digest = read_stable_bytes(
        manifest_path, root=raw_dir
    )
    prevalidated_manifest = _strict_json_bytes(
        manifest_bytes, "SOURCE_RAW_MANIFEST.json"
    )
    if manifest_digest != expected_manifest_sha256:
        raise ValueError("caller-held raw manifest SHA-256 mismatch")

    # Phase 2 snapshots the closed tree only after its caller-held trust root
    # has passed.  Rechecking the snapshot digest closes the swap window
    # between the manifest-only read and the tree snapshot.
    with snapshot_tree(raw_dir) as snapshot:
        if snapshot.sha256.get(relative) != manifest_digest:
            raise ValueError("caller-held raw manifest SHA-256 mismatch")
        manifest = verify_source_raw_manifest_copy_v3(
            snapshot.root / relative,
            config,
            expected_manifest_sha256=expected_manifest_sha256,
        )
        _verify_source_raw_snapshot_v3(
            snapshot.root,
            config,
            expected_manifest_sha256=expected_manifest_sha256,
        )
        if manifest != prevalidated_manifest:
            raise ValueError("raw manifest changed before snapshot")
        yield snapshot, manifest


def verify_source_raw_v3(
    raw_dir: Path | str,
    config: PretrainingConfig,
    *,
    expected_manifest_sha256: str,
) -> dict[str, object]:
    """Verify raw artifacts only through a private, one-handle snapshot."""
    with verified_source_raw_snapshot_v3(
        raw_dir,
        config,
        expected_manifest_sha256=expected_manifest_sha256,
    ) as (_, manifest):
        return manifest


def export_query_gzip(
    command_prefix: list[str],
    connection: dict[str, str],
    query: str,
    output: Path | str,
    session_options: tuple[str, ...] = (),
) -> None:
    """Stream PostgreSQL COPY output into deterministic gzip without RAM buffering."""
    output = Path(output)
    if output.exists():
        raise FileExistsError(f"refusing to overwrite: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    sql = (
        f"COPY ({query.strip().rstrip(';')}) TO STDOUT "
        "WITH (FORMAT CSV, HEADER TRUE, ENCODING 'UTF8');\n"
    ).encode("utf-8")
    command = [
        *command_prefix,
        "-X",
        "-q",
        "-v",
        "ON_ERROR_STOP=1",
        "--no-password",
        "-h",
        connection["host"],
        "-p",
        connection["port"],
        "-U",
        connection["user"],
        "-d",
        connection["database"],
        "-f",
        "-",
    ]
    environment = os.environ.copy()
    options = [
        "default_transaction_read_only=on",
        "statement_timeout=7200000",
        *session_options,
    ]
    environment["PGOPTIONS"] = " ".join(f"-c {option}" for option in options)
    with tempfile.TemporaryFile() as stderr_file:
        process = subprocess.Popen(
            command,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=stderr_file,
            env=environment,
        )
        try:
            assert process.stdin is not None
            assert process.stdout is not None
            process.stdin.write(sql)
            process.stdin.close()
            with output.open("wb") as binary:
                with gzip.GzipFile(filename="", mode="wb", fileobj=binary, mtime=0) as compressed:
                    for block in iter(lambda: process.stdout.read(1024 * 1024), b""):
                        compressed.write(block)
            return_code = process.wait()
            stderr_file.seek(0)
            stderr = stderr_file.read().decode("utf-8", errors="replace")
            if return_code != 0:
                output.unlink(missing_ok=True)
                raise RuntimeError(stderr or f"database export failed with code {return_code}")
        except BaseException:
            output.unlink(missing_ok=True)
            if process.poll() is None:
                process.kill()
                process.wait()
            raise


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def export_source_dataset(
    command_prefix: list[str],
    connection: dict[str, str],
    output_dir: Path | str,
) -> dict[str, object]:
    """Export the frozen historical source-domain raw inputs and manifest."""
    output_dir = Path(output_dir)
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(f"output directory is not empty: {output_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)
    queries = build_source_queries()
    for name, query in queries.items():
        session_options = (
            ("enable_nestloop=off",)
            if name == "observations_outputevents.csv.gz"
            else ()
        )
        export_query_gzip(
            command_prefix,
            connection,
            query,
            output_dir / name,
            session_options=session_options,
        )
    files = [
        {
            "path": name,
            "bytes": (output_dir / name).stat().st_size,
            "sha256": _sha256(output_dir / name),
            "query_sha256": hashlib.sha256(query.encode("utf-8")).hexdigest(),
            "session_options": (
                ["enable_nestloop=off"]
                if name == "observations_outputevents.csv.gz"
                else []
            ),
        }
        for name, query in queries.items()
    ]
    manifest: dict[str, object] = {
        "schema_version": "mimic-source-raw-v1",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "format": "deterministic gzip-compressed CSV",
        "database": connection["database"],
        "outcome_blind": True,
        "cohort_contract": {
            "adult": "age at hospital admission >=18",
            "calendar_domain": "anchor_year_group in 2008-2010, 2011-2013, 2014-2016",
            "tbi_exclusion": "exclude entire subject for any all-time ICD-9 850-854 or ICD-10 S06 code, any priority/suffix",
            "stay_policy": "retain every eligible ICU stay; split by subject",
            "split": "SHA-256('20260926:' + subject_id), first 15 hex modulo 10; bucket 0 validation",
            "future_target_hours": 2,
            "risk_eligibility": "ICU outtime >= landmark + 2h; outtime is eligibility-only and not exported",
            "event_horizon_hours": 50,
        },
        "files": files,
    }
    (output_dir / "SOURCE_RAW_MANIFEST.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return manifest


def export_source_dataset_v3(
    command_prefix: list[str],
    connection: dict[str, str],
    output_dir: Path | str,
    config: PretrainingConfig,
    *,
    config_sha256: str,
) -> dict[str, object]:
    """Export v3 source inputs plus aggregate complete-window selection counts."""
    output_dir = Path(output_dir)
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(f"output directory is not empty: {output_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)
    queries = build_source_queries_v3(config)
    for name, query in queries.items():
        session_options = (
            ("enable_nestloop=off",)
            if name == "observations_outputevents.csv.gz"
            else ()
        )
        export_query_gzip(
            command_prefix,
            connection,
            query,
            output_dir / name,
            session_options=session_options,
        )
    return write_source_raw_manifest_v3(
        output_dir,
        config,
        config_sha256=config_sha256,
    )
