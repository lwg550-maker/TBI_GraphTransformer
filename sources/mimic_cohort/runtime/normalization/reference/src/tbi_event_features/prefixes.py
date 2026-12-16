"""Freeze outcome-blind 6/12/24/48 h event prefixes for model development."""

from __future__ import annotations

import csv
import gzip
import hashlib
import io
import json
import math
import sqlite3
import statistics
import tempfile
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable, Mapping, TextIO

from .materialize import MaterializedEvent, assert_outcome_blind_columns
from .model_payload import ModelPayloadError, project_model_payload
from .event_finalization import finalize_source_token_precontract


HIGH_FREQUENCY_CONCEPTS = frozenset(
    {
        "heart_rate",
        "sbp",
        "dbp",
        "map",
        "respiratory_rate",
        "respiratory_rate_spontaneous",
        "respiratory_rate_total",
        "spo2",
        "temperature_f",
        "temperature_c",
        "fio2",
        "peep",
        "tidal_volume",
        "ventilator_mode",
    }
)

LANDMARKS = (6, 12, 24, 48)
VENTILATION_FIELDS = (
    "iv_order_active",
    "iv_order_started_by_landmark",
    "iv_order_row_visible_by_landmark",
    "iv_chart_derived_active",
    "iv_order_chart_agree",
)

TOKEN_FIELDS = [
    "subject_id",
    "hadm_id",
    "stay_id",
    "landmark_hour",
    "landmark_time",
    "period",
    "token_index",
    "token_time_h",
    "model_concept",
    "model_value_num",
    "source_table",
    "concept",
    "itemid",
    "event_kind",
    "effective_time",
    "available_time",
    "visible_time",
    "value_num",
    "value_text",
    "unit",
    "linkorderid",
    "orderid",
    "clock_policy",
    "n_raw_events",
    "aggregation_method",
]

INDEX_FIELDS = [
    "subject_id",
    "hadm_id",
    "stay_id",
    "landmark_hour",
    "landmark_time",
    "period",
    "age_model",
    "sex",
    "anchor_year_group",
    *VENTILATION_FIELDS,
    "token_count",
    "high_frequency_bin_minutes",
    "fallback_30m",
    "first_token_time_h",
    "last_token_time_h",
]


class TokenCapExceeded(ValueError):
    """Raised when an outcome-blind prefix remains above the frozen cap."""


class PrefixIntegrityError(ValueError):
    """Raised when source keys or aggregation payloads violate the contract."""


@dataclass(frozen=True)
class PrefixBuildResult:
    tokens: list[dict[str, object]]
    bin_minutes: int
    fallback_used: bool


class _DeterministicGzipCsv:
    def __init__(self, path: Path, fieldnames: list[str]):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.path = path
        self.fieldnames = fieldnames
        self._binary = path.open("wb")
        self._gzip = gzip.GzipFile(filename="", mode="wb", fileobj=self._binary, mtime=0)
        self._text: TextIO = io.TextIOWrapper(self._gzip, encoding="utf-8", newline="")
        self.writer = csv.DictWriter(self._text, fieldnames=fieldnames, extrasaction="raise")
        self.writer.writeheader()
        self.rows = 0

    def write(self, row: Mapping[str, object]) -> None:
        self.writer.writerow(dict(row))
        self.rows += 1

    def close(self) -> None:
        self._text.flush()
        self._text.close()
        self._binary.close()


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _as_float(value: object) -> float | None:
    text = "" if value is None else str(value).strip()
    if not text:
        return None
    try:
        result = float(text)
    except (TypeError, ValueError):
        return None
    return result if math.isfinite(result) else None


def right_closed_bin_end(hour: float, bin_minutes: int = 15) -> float:
    """Return the end of [0,w], (w,2w], ... without moving exact boundaries."""
    if bin_minutes <= 0 or 60 % bin_minutes != 0:
        raise ValueError("bin_minutes must be a positive divisor of 60")
    if hour < 0 or not math.isfinite(hour):
        raise ValueError("hour must be finite and nonnegative")
    width = bin_minutes / 60.0
    bin_index = max(0, math.ceil(hour / width - 1e-12) - 1)
    return (bin_index + 1) * width


def _stable_raw_key(row: Mapping[str, object]) -> tuple[object, ...]:
    return (
        _as_float(row.get("hours_from_icu")) or 0.0,
        str(row.get("visible_time") or ""),
        str(row.get("source_table") or ""),
        str(row.get("itemid") or ""),
        str(row.get("event_kind") or ""),
        str(row.get("linkorderid") or ""),
        str(row.get("orderid") or ""),
        str(row.get("value_text") or ""),
        str(row.get("value_num") or ""),
    )


def _identity_token(row: Mapping[str, object]) -> dict[str, object]:
    return {
        "subject_id": row.get("subject_id", ""),
        "hadm_id": row.get("hadm_id", ""),
        "stay_id": row.get("stay_id", ""),
        "token_time_h": float(str(row["hours_from_icu"])),
        "source_table": row.get("source_table", ""),
        "concept": row.get("concept", ""),
        "itemid": row.get("itemid", ""),
        "event_kind": row.get("event_kind", ""),
        "effective_time": row.get("effective_time", ""),
        "available_time": row.get("available_time", ""),
        "visible_time": row.get("visible_time", ""),
        "value_num": row.get("value_num", ""),
        "value_text": row.get("value_text", ""),
        "unit": row.get("unit", ""),
        "linkorderid": row.get("linkorderid", ""),
        "orderid": row.get("orderid", ""),
        "clock_policy": row.get("clock_policy", ""),
        "n_raw_events": 1,
        "aggregation_method": "identity",
    }


def _attach_model_payload(token: dict[str, object]) -> dict[str, object] | None:
    """Attach the model payload and its frozen contract-only semantics.

    ``treatment_admin`` is a completed total from an otherwise unquantifiable
    administration.  It becomes the separate product-specific
    ``admin_unquantified`` presence channel and is never treated as a bolus.
    Original value/unit fields remain audit data; only ``model_*`` fields may
    drive source pretraining.
    """
    event_kind = str(token.get("event_kind") or "")
    concept = str(token.get("concept") or "")
    value_num = _as_float(token.get("value_num"))
    value_text = str(token.get("value_text") or "").strip()
    try:
        projected = project_model_payload(
            concept=concept,
            itemid=(
                int(str(token["itemid"]))
                if event_kind.startswith("treatment_")
                and str(token.get("itemid") or "").strip()
                else None
            ),
            event_kind=event_kind,
            value_num=value_num,
            value_text=value_text,
        )
    except ModelPayloadError as exc:
        raise PrefixIntegrityError(str(exc)) from exc
    if projected is None:
        return None
    token["model_concept"] = projected.model_concept
    token["model_value_num"] = projected.model_value
    token["model_unit"] = (
        str(token.get("unit") or "").strip() if projected.is_continuous else None
    )
    return finalize_source_token_precontract(token)


def _aggregate_high_frequency(
    rows: list[Mapping[str, object]], *, bin_minutes: int
) -> dict[str, object]:
    ordered = sorted(rows, key=_stable_raw_key)
    first = ordered[0]
    concepts = {str(row.get("concept") or "") for row in ordered}
    if len(concepts) != 1:
        raise PrefixIntegrityError("a high-frequency bin mixed concepts")
    concept = next(iter(concepts))
    units = {str(row.get("unit") or "").strip() for row in ordered if str(row.get("unit") or "").strip()}
    if len(units) > 1:
        raise PrefixIntegrityError(
            f"unit conflict within {concept} {bin_minutes}m bin: {sorted(units)}"
        )
    numbers = [_as_float(row.get("value_num")) for row in ordered]
    present_numbers = [number for number in numbers if number is not None]
    present_text = [str(row.get("value_text") or "").strip() for row in ordered]
    present_text = [value for value in present_text if value]
    if present_numbers and present_text:
        raise PrefixIntegrityError(f"mixed numeric and categorical payloads for {concept}")
    if present_numbers:
        if len(present_numbers) != len(ordered):
            raise PrefixIntegrityError(f"missing numeric payload within {concept} bin")
        value_num: object = statistics.median(present_numbers)
        value_text: object = ""
        method = f"median_{bin_minutes}m_right_closed"
    elif present_text:
        if len(present_text) != len(ordered):
            raise PrefixIntegrityError(f"missing categorical payload within {concept} bin")
        value_num = ""
        value_text = str(ordered[-1].get("value_text") or "")
        method = f"last_{bin_minutes}m_right_closed"
    else:
        raise PrefixIntegrityError(f"empty payload within {concept} bin")
    source_tables = {str(row.get("source_table") or "") for row in ordered}
    bin_end = right_closed_bin_end(
        max(float(str(row["hours_from_icu"])) for row in ordered), bin_minutes
    )
    return {
        "subject_id": first.get("subject_id", ""),
        "hadm_id": first.get("hadm_id", ""),
        "stay_id": first.get("stay_id", ""),
        "token_time_h": bin_end,
        "source_table": next(iter(source_tables)) if len(source_tables) == 1 else "mixed",
        "concept": concept,
        "itemid": "",
        "event_kind": "aggregated_observation",
        "effective_time": "",
        "available_time": "",
        "visible_time": "",
        "value_num": value_num,
        "value_text": value_text,
        "unit": next(iter(units)) if units else "",
        "linkorderid": "",
        "orderid": "",
        "clock_policy": f"right_closed_{bin_minutes}m",
        "n_raw_events": len(ordered),
        "aggregation_method": method,
    }


def _aggregate_with_bin(
    events: Iterable[Mapping[str, object]], *, landmark_hour: int, bin_minutes: int
) -> list[dict[str, object]]:
    sparse: list[dict[str, object]] = []
    high_groups: defaultdict[tuple[str, int], list[Mapping[str, object]]] = defaultdict(list)
    width = bin_minutes / 60.0
    for row in events:
        hour = _as_float(row.get("hours_from_icu"))
        if hour is None:
            raise PrefixIntegrityError("event is missing finite hours_from_icu")
        if hour < 0 or hour > landmark_hour + 1e-12:
            continue
        concept = str(row.get("concept") or "")
        if concept in HIGH_FREQUENCY_CONCEPTS:
            bin_index = max(0, math.ceil(hour / width - 1e-12) - 1)
            high_groups[(concept, bin_index)].append(row)
        else:
            sparse.append(_identity_token(row))
    tokens = sparse + [
        _aggregate_high_frequency(rows, bin_minutes=bin_minutes)
        for _key, rows in sorted(high_groups.items())
    ]
    tokens = [
        model_token
        for token in tokens
        if (model_token := _attach_model_payload(token)) is not None
    ]
    tokens.sort(
        key=lambda row: (
            float(str(row["token_time_h"])),
            str(row["source_table"]),
            str(row["concept"]),
            str(row["event_kind"]),
            str(row["itemid"]),
            str(row["linkorderid"]),
            str(row["orderid"]),
            str(row["value_text"]),
            str(row["value_num"]),
        )
    )
    return tokens


def aggregate_prefix(
    events: Iterable[Mapping[str, object]], *, landmark_hour: int, max_tokens: int = 2048
) -> PrefixBuildResult:
    """Aggregate one stay-prefix using the frozen 15m rule and bounded 30m fallback."""
    if landmark_hour not in LANDMARKS:
        raise ValueError(f"unsupported landmark: {landmark_hour}")
    if max_tokens <= 0:
        raise ValueError("max_tokens must be positive")
    materialized = list(events)
    tokens = _aggregate_with_bin(materialized, landmark_hour=landmark_hour, bin_minutes=15)
    if len(tokens) <= max_tokens:
        return PrefixBuildResult(tokens=tokens, bin_minutes=15, fallback_used=False)
    tokens = _aggregate_with_bin(materialized, landmark_hour=landmark_hour, bin_minutes=30)
    if len(tokens) <= max_tokens:
        return PrefixBuildResult(tokens=tokens, bin_minutes=30, fallback_used=True)
    raise TokenCapExceeded(
        f"prefix at {landmark_hour}h has {len(tokens)} tokens after 30m fallback; cap={max_tokens}"
    )


def _read_gzip_rows(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    with gzip.open(path, "rt", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        fields = list(reader.fieldnames or [])
        assert_outcome_blind_columns(fields)
        return fields, list(reader)


def _risk_key(row: Mapping[str, object]) -> tuple[str, str, str, int]:
    return (
        str(row.get("subject_id") or ""),
        str(row.get("hadm_id") or ""),
        str(row.get("stay_id") or ""),
        int(str(row.get("landmark_hour") or "0")),
    )


def _quantile(values: list[int], probability: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    position = (len(ordered) - 1) * probability
    left = math.floor(position)
    right = math.ceil(position)
    if left == right:
        return float(ordered[left])
    return ordered[left] * (right - position) + ordered[right] * (position - left)


def _count_rows(path: Path) -> int:
    opener = gzip.open if path.suffix == ".gz" else Path.open
    if path.suffix == ".gz":
        with opener(path, "rt", encoding="utf-8", newline="") as handle:  # type: ignore[arg-type]
            return sum(1 for _ in csv.DictReader(handle))
    with path.open("r", encoding="utf-8", newline="") as handle:
        return sum(1 for _ in csv.DictReader(handle))


def materialize_prefix_dataset(
    source_dir: Path | str, output_dir: Path | str, *, max_tokens: int = 2048
) -> dict[str, object]:
    """Materialize deterministic, outcome-blind prefix files from event dataset v3."""
    source_dir = Path(source_dir)
    output_dir = Path(output_dir)
    required = [
        source_dir / "DATASET_MANIFEST.json",
        source_dir / "cohort.csv.gz",
        source_dir / "risk_sets.csv.gz",
        source_dir / "ventilation_states.csv.gz",
        source_dir / "events",
    ]
    missing = [path.name for path in required if not path.exists()]
    if missing:
        raise FileNotFoundError(f"missing source dataset components: {', '.join(missing)}")
    source_manifest = json.loads((source_dir / "DATASET_MANIFEST.json").read_text(encoding="utf-8"))
    if source_manifest.get("schema_version") != "tbi-outcome-blind-events-v3":
        raise PrefixIntegrityError("source dataset must use tbi-outcome-blind-events-v3")
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(f"output directory is not empty: {output_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)

    _, cohort_rows = _read_gzip_rows(source_dir / "cohort.csv.gz")
    _, risk_rows = _read_gzip_rows(source_dir / "risk_sets.csv.gz")
    _, state_rows = _read_gzip_rows(source_dir / "ventilation_states.csv.gz")
    cohort_by_stay: dict[str, dict[str, str]] = {}
    for row in cohort_rows:
        stay = row["stay_id"]
        if stay in cohort_by_stay:
            raise PrefixIntegrityError(f"duplicate cohort stay_id: {stay}")
        cohort_by_stay[stay] = row
    states: dict[tuple[str, str, str, int], dict[str, str]] = {}
    for row in state_rows:
        key = _risk_key(row)
        if key in states:
            raise PrefixIntegrityError(f"duplicate ventilation-state key: {key}")
        states[key] = row
    risk_keys: set[tuple[str, str, str, int]] = set()
    risk_by_stay: defaultdict[str, list[dict[str, str]]] = defaultdict(list)
    for row in risk_rows:
        key = _risk_key(row)
        if key in risk_keys:
            raise PrefixIntegrityError(f"duplicate risk-set key: {key}")
        if key[3] not in LANDMARKS:
            raise PrefixIntegrityError(f"unsupported risk-set landmark: {key[3]}")
        if row["stay_id"] not in cohort_by_stay:
            raise PrefixIntegrityError(f"risk stay missing from cohort: {row['stay_id']}")
        risk_keys.add(key)
        risk_by_stay[row["stay_id"]].append(row)
    if set(states) != risk_keys:
        raise PrefixIntegrityError(
            f"ventilation-state keys do not match risk-set keys: states={len(states)} risk={len(risk_keys)}"
        )

    event_fields = MaterializedEvent.field_names()
    assert_outcome_blind_columns(TOKEN_FIELDS)
    prefix_writers = {
        landmark: _DeterministicGzipCsv(
            output_dir / "prefixes" / f"landmark={landmark:02d}h" / "part-000.csv.gz",
            TOKEN_FIELDS,
        )
        for landmark in LANDMARKS
    }
    index_writer = _DeterministicGzipCsv(output_dir / "PREFIX_INDEX.csv.gz", INDEX_FIELDS)
    token_counts: defaultdict[tuple[str, int], list[int]] = defaultdict(list)
    fallback_counts: Counter[tuple[str, int]] = Counter()
    prefix_event_kind_counts: Counter[str] = Counter()
    prefix_aggregation_counts: Counter[str] = Counter()
    model_concept_counts: Counter[str] = Counter()

    sqlite_columns = ["stay_id INTEGER", "hours_from_icu REAL"] + [
        f'"{field}" TEXT' for field in event_fields if field not in {"stay_id", "hours_from_icu"}
    ]
    insert_order = ["stay_id", "hours_from_icu"] + [
        field for field in event_fields if field not in {"stay_id", "hours_from_icu"}
    ]
    placeholders = ",".join("?" for _ in insert_order)
    quoted_insert = ",".join(f'"{field}"' for field in insert_order)
    select_fields = ",".join(f'"{field}"' for field in event_fields)

    try:
        with tempfile.TemporaryDirectory(prefix="tbi-prefix-") as temp_dir:
            connection = sqlite3.connect(str(Path(temp_dir) / "events.sqlite"))
            connection.execute("PRAGMA journal_mode=OFF")
            connection.execute("PRAGMA synchronous=OFF")
            connection.execute("PRAGMA temp_store=MEMORY")
            connection.execute(f"CREATE TABLE events ({','.join(sqlite_columns)})")
            insert_sql = f"INSERT INTO events ({quoted_insert}) VALUES ({placeholders})"
            batch: list[tuple[object, ...]] = []
            source_event_rows = 0
            source_event_kind_counts: Counter[str] = Counter()
            for path in sorted((source_dir / "events").rglob("*.csv.gz")):
                with gzip.open(path, "rt", encoding="utf-8", newline="") as handle:
                    reader = csv.DictReader(handle)
                    fields = list(reader.fieldnames or [])
                    assert_outcome_blind_columns(fields)
                    if fields != event_fields:
                        raise PrefixIntegrityError(f"unexpected event schema in {path}")
                    for row in reader:
                        source_event_rows += 1
                        source_event_kind_counts[row["event_kind"]] += 1
                        values: list[object] = []
                        for field in insert_order:
                            if field == "stay_id":
                                values.append(int(row[field]))
                            elif field == "hours_from_icu":
                                values.append(float(row[field]))
                            else:
                                values.append(row[field])
                        batch.append(tuple(values))
                        if len(batch) >= 10_000:
                            connection.executemany(insert_sql, batch)
                            batch.clear()
            if batch:
                connection.executemany(insert_sql, batch)
            connection.commit()
            connection.execute("CREATE INDEX idx_events_stay_hour ON events(stay_id, hours_from_icu)")
            connection.commit()

            for stay in sorted(risk_by_stay, key=int):
                stay_risks = sorted(risk_by_stay[stay], key=lambda row: int(row["landmark_hour"]))
                max_landmark = max(int(row["landmark_hour"]) for row in stay_risks)
                cursor = connection.execute(
                    f"SELECT {select_fields} FROM events WHERE stay_id=? AND hours_from_icu<=? "
                    "ORDER BY hours_from_icu, source_table, concept, itemid, event_kind, "
                    "visible_time, linkorderid, orderid, value_text, value_num",
                    (int(stay), max_landmark),
                )
                stay_events = [dict(zip(event_fields, values)) for values in cursor]
                cohort = cohort_by_stay[stay]
                for risk in stay_risks:
                    landmark = int(risk["landmark_hour"])
                    result = aggregate_prefix(
                        stay_events, landmark_hour=landmark, max_tokens=max_tokens
                    )
                    key = _risk_key(risk)
                    state = states[key]
                    for token_index, token in enumerate(result.tokens):
                        prefix_event_kind_counts[str(token["event_kind"])] += 1
                        prefix_aggregation_counts[str(token["aggregation_method"])] += 1
                        model_concept_counts[str(token["model_concept"])] += 1
                        row = {
                            "subject_id": risk["subject_id"],
                            "hadm_id": risk["hadm_id"],
                            "stay_id": risk["stay_id"],
                            "landmark_hour": landmark,
                            "landmark_time": risk["landmark_time"],
                            "period": risk["period"],
                            "token_index": token_index,
                            **{field: token.get(field, "") for field in TOKEN_FIELDS[7:]},
                        }
                        prefix_writers[landmark].write(row)
                    times = [float(str(token["token_time_h"])) for token in result.tokens]
                    index_writer.write(
                        {
                            "subject_id": risk["subject_id"],
                            "hadm_id": risk["hadm_id"],
                            "stay_id": risk["stay_id"],
                            "landmark_hour": landmark,
                            "landmark_time": risk["landmark_time"],
                            "period": risk["period"],
                            "age_model": cohort.get("age_model", ""),
                            "sex": cohort.get("sex", ""),
                            "anchor_year_group": cohort.get("anchor_year_group", ""),
                            **{field: state.get(field, "") for field in VENTILATION_FIELDS},
                            "token_count": len(result.tokens),
                            "high_frequency_bin_minutes": result.bin_minutes,
                            "fallback_30m": str(result.fallback_used).lower(),
                            "first_token_time_h": min(times) if times else "",
                            "last_token_time_h": max(times) if times else "",
                        }
                    )
                    group = (risk["period"], landmark)
                    token_counts[group].append(len(result.tokens))
                    if result.fallback_used:
                        fallback_counts[group] += 1
            connection.close()
    finally:
        for writer in prefix_writers.values():
            writer.close()
        index_writer.close()

    tracked_paths = [index_writer.path] + [prefix_writers[landmark].path for landmark in LANDMARKS]
    summaries: dict[str, object] = {}
    for (period, landmark), values in sorted(token_counts.items()):
        summaries[f"{period}:{landmark}"] = {
            "n": len(values),
            "median": _quantile(values, 0.5),
            "p90": _quantile(values, 0.9),
            "p95": _quantile(values, 0.95),
            "p99": _quantile(values, 0.99),
            "max": max(values, default=None),
            "n_fallback_30m": fallback_counts[(period, landmark)],
            "n_gt_cap": sum(value > max_tokens for value in values),
        }
    files = [
        {
            "path": path.relative_to(output_dir).as_posix(),
            "bytes": path.stat().st_size,
            "rows": index_writer.rows if path == index_writer.path else next(
                writer.rows for writer in prefix_writers.values() if writer.path == path
            ),
            "sha256": _sha256(path),
        }
        for path in tracked_paths
    ]
    manifest: dict[str, object] = {
        "schema_version": "tbi-frozen-prefixes-v1",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "format": "gzip-compressed CSV",
        "outcome_blind_scan": "PASS",
        "source_schema_version": source_manifest["schema_version"],
        "source_manifest_sha256": _sha256(source_dir / "DATASET_MANIFEST.json"),
        "source_event_rows": source_event_rows,
        "source_event_kind_counts": dict(sorted(source_event_kind_counts.items())),
        "model_excluded_source_events": {
            "treatment_admin": source_event_kind_counts["treatment_admin"]
        },
        "risk_set_rows": index_writer.rows,
        "prefix_token_rows": sum(writer.rows for writer in prefix_writers.values()),
        "prefix_token_qc": {
            "event_kind_counts": dict(sorted(prefix_event_kind_counts.items())),
            "aggregation_method_counts": dict(sorted(prefix_aggregation_counts.items())),
            "unique_model_concepts": len(model_concept_counts),
            "model_concept_counts": dict(sorted(model_concept_counts.items())),
        },
        "landmarks_hours": list(LANDMARKS),
        "maximum_tokens_per_prefix": max_tokens,
        "high_frequency_concepts": sorted(HIGH_FREQUENCY_CONCEPTS),
        "aggregation_contract": {
            "default_bin_minutes": 15,
            "bin_boundary": "[0,w], then (kw,(k+1)w]",
            "numeric": "median",
            "categorical": "last visible value with deterministic tie-break",
            "non_high_frequency": "identity",
            "fallback": "30m for high-frequency concepts only; fail rather than truncate if still above cap",
            "aggregated_token_time": "right edge of the source bin",
        },
        "model_input_contract": {
            "encoder_columns": ["token_time_h", "model_concept", "model_value_num"],
            "risk_head_index_input_columns": ["age_model", "sex", "iv_order_active"],
            "risk_head_token_derived_anchors": [
                "gcs_eye",
                "gcs_verbal",
                "gcs_motor",
                "bilateral_pupil_response_summary",
                "sedation_exam_validity_mask",
                "nmb_exam_validity_mask",
            ],
            "split_or_audit_only_index_columns": [
                "subject_id",
                "hadm_id",
                "stay_id",
                "landmark_time",
                "period",
                "anchor_year_group",
                "iv_order_started_by_landmark",
                "iv_order_row_visible_by_landmark",
                "iv_chart_derived_active",
                "iv_order_chart_agree",
                "token_count",
                "high_frequency_bin_minutes",
                "fallback_30m",
                "first_token_time_h",
                "last_token_time_h",
            ],
            "landmark_hour_role": "selects the prespecified landmark intercept; not a free slope predictor",
            "absolute_timestamp_columns": "audit only; forbidden as encoder inputs",
            "source_identifier_columns": "audit only; itemid/linkorderid/orderid forbidden as encoder inputs",
            "categorical_encoding": "concept::category with value 1",
            "treatment_encoding": "concept::action with action in start/rate-update/stop/bolus",
            "excluded_source_event_kinds": {
                "treatment_admin": "completed total of positive-rate unquantifiable infusion; not a frozen action"
            },
        },
        "token_columns": TOKEN_FIELDS,
        "index_columns": INDEX_FIELDS,
        "token_burden": summaries,
        "files": sorted(files, key=lambda item: str(item["path"])),
    }
    (output_dir / "PREFIX_MANIFEST.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    verification = verify_prefix_dataset(output_dir)
    (output_dir / "PREFIX_VERIFICATION.json").write_text(
        json.dumps(verification, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    if verification["status"] != "PASS":
        raise PrefixIntegrityError(f"materialized prefix verification failed: {verification['errors']}")
    return manifest


def verify_prefix_dataset(output_dir: Path | str) -> dict[str, object]:
    """Verify hashes, key cardinality, cap compliance, order, and landmark visibility."""
    output_dir = Path(output_dir)
    errors: list[str] = []
    manifest_path = output_dir / "PREFIX_MANIFEST.json"
    if not manifest_path.exists():
        return {"status": "FAIL", "errors": ["missing PREFIX_MANIFEST.json"]}
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("schema_version") != "tbi-frozen-prefixes-v1":
        errors.append("unexpected prefix schema version")
    for item in manifest.get("files", []):
        path = output_dir / str(item["path"])
        if not path.exists():
            errors.append(f"missing tracked file: {item['path']}")
            continue
        if _sha256(path) != item.get("sha256"):
            errors.append(f"hash mismatch: {item['path']}")
        actual_rows = _count_rows(path)
        if actual_rows != item.get("rows"):
            errors.append(f"row-count mismatch: {item['path']}")

    index_path = output_dir / "PREFIX_INDEX.csv.gz"
    if not index_path.exists():
        errors.append("missing PREFIX_INDEX.csv.gz")
        return {"status": "FAIL", "errors": errors}
    with gzip.open(index_path, "rt", encoding="utf-8", newline="") as handle:
        index_reader = csv.DictReader(handle)
        assert_outcome_blind_columns(list(index_reader.fieldnames or []))
        index_rows = list(index_reader)
    index_by_key: dict[tuple[str, str, str, int], dict[str, str]] = {}
    for row in index_rows:
        key = _risk_key(row)
        if key in index_by_key:
            errors.append(f"duplicate prefix-index key: {key}")
        index_by_key[key] = row

    observed_counts: Counter[tuple[str, str, str, int]] = Counter()
    expected_next_index: Counter[tuple[str, str, str, int]] = Counter()
    prefix_token_rows = 0
    for landmark in LANDMARKS:
        path = output_dir / "prefixes" / f"landmark={landmark:02d}h" / "part-000.csv.gz"
        if not path.exists():
            errors.append(f"missing landmark file: {landmark}h")
            continue
        with gzip.open(path, "rt", encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle)
            fields = list(reader.fieldnames or [])
            assert_outcome_blind_columns(fields)
            if fields != TOKEN_FIELDS:
                errors.append(f"unexpected token schema: {landmark}h")
            for row in reader:
                prefix_token_rows += 1
                key = _risk_key(row)
                if key not in index_by_key:
                    errors.append(f"token key absent from index: {key}")
                    continue
                if key[3] != landmark:
                    errors.append(f"token in wrong landmark file: {key}")
                token_time = _as_float(row.get("token_time_h"))
                if token_time is None or token_time < 0 or token_time > landmark + 1e-12:
                    errors.append(f"token outside prefix horizon: {key} time={row.get('token_time_h')}")
                token_index = int(row["token_index"])
                if token_index != expected_next_index[key]:
                    errors.append(f"noncontiguous token_index: {key}")
                expected_next_index[key] += 1
                observed_counts[key] += 1
                if row.get("aggregation_method", "").startswith(("median_", "last_")):
                    if row.get("effective_time") or row.get("available_time") or row.get("visible_time"):
                        errors.append(f"aggregated token carries fabricated raw timestamp: {key}")
                if not str(row.get("model_concept") or "").strip():
                    errors.append(f"empty model_concept: {key}")
                if _as_float(row.get("model_value_num")) is None:
                    errors.append(f"invalid model_value_num: {key}")
                if row.get("event_kind") == "treatment_admin":
                    errors.append(f"non-ontology treatment_admin entered model prefix: {key}")
    cap = int(manifest.get("maximum_tokens_per_prefix", 2048))
    for key, row in index_by_key.items():
        expected = int(row["token_count"])
        if observed_counts[key] != expected:
            errors.append(f"index/token count mismatch: {key}")
        if expected > cap:
            errors.append(f"token cap exceeded: {key}")
        if row["fallback_30m"].lower() == "true" and row["high_frequency_bin_minutes"] != "30":
            errors.append(f"fallback/bin mismatch: {key}")
        if row["fallback_30m"].lower() == "false" and row["high_frequency_bin_minutes"] != "15":
            errors.append(f"default/bin mismatch: {key}")
    if len(index_rows) != manifest.get("risk_set_rows"):
        errors.append("manifest risk-set count mismatch")
    if prefix_token_rows != manifest.get("prefix_token_rows"):
        errors.append("manifest prefix-token count mismatch")
    return {
        "status": "PASS" if not errors else "FAIL",
        "schema_version": manifest.get("schema_version"),
        "risk_set_rows": len(index_rows),
        "prefix_token_rows": prefix_token_rows,
        "maximum_observed_tokens": max(
            (int(row["token_count"]) for row in index_rows), default=0
        ),
        "fallback_30m_prefixes": sum(
            row["fallback_30m"].lower() == "true" for row in index_rows
        ),
        "errors": errors,
    }
