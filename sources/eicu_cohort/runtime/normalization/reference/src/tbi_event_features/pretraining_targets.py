"""Frozen future-two-hour self-supervised target contract."""

from __future__ import annotations

import csv
import gzip
import hashlib
import heapq
import json
import math
import statistics
import tempfile
from bisect import bisect_right
from collections import Counter, defaultdict
from dataclasses import dataclass, asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable, Mapping

import numpy as np

from .materialize import assert_outcome_blind_columns
from .dataset import _DeterministicGzipCsv, _sha256
from .prefixes import LANDMARKS, _aggregate_with_bin, _stable_raw_key
from .event_finalization import (
    ORDINAL_SCORE_LEVELS,
)


CONTINUOUS_TARGET_EVENT_KINDS = frozenset(
    {
        "observation",
        "aggregated_observation",
        "treatment_rate",
        "treatment_dose",
    }
)

@dataclass(frozen=True)
class PretrainingTarget:
    model_concept: str
    presence: int
    target_time_h: float
    value_observed: bool
    value_raw: float | None
    n_source_events: int
    target_rule: str

    def as_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class PrefixCapacity:
    tokens_15m: int
    final_tokens: int
    bin_minutes: int
    fallback_used: bool
    exceeds_cap: bool


@dataclass(frozen=True)
class RobustStats:
    n: int
    q005: float
    q25: float
    median: float
    q75: float
    q995: float
    iqr: float
    valid: bool


def pretraining_target_contract() -> dict[str, object]:
    return {
        "schema_version": "mimic-self-supervised-targets-v1",
        "window": "(landmark, landmark+2h]",
        "presence": "one sparse positive row per observed model_concept",
        "negative_presence": "inferred from frozen train vocabulary",
        "high_frequency_rule": "15m right-closed aggregation, then first future bin",
        "continuous_rule": "first future token; same-time numeric values use median",
        "continuous_event_kinds": sorted(CONTINUOUS_TARGET_EVENT_KINDS),
        "categorical_rule": "category is part of model_concept; presence only",
        "ordinal_score_rule": (
            "GCS eye/verbal/motor are exact-level categorical concepts; presence only"
        ),
        "ordinal_score_concepts": sorted(ORDINAL_SCORE_LEVELS),
        "indicator_action_rule": "start/stop/unquantified actions are presence only",
        "loss": "concept-macro BCE and conditional Huber, equally weighted",
        "validation_selection": "source validation loss only; TBI outcomes forbidden",
    }


def fit_robust_stats(values: Iterable[float]) -> RobustStats:
    if isinstance(values, np.ndarray):
        array = np.asarray(values, dtype=np.float64)
    else:
        array = np.fromiter(values, dtype=np.float64)
    if array.size == 0:
        raise ValueError("cannot fit robust stats without values")
    if not np.isfinite(array).all():
        raise ValueError("robust stats require finite values")
    q005, q25, median, q75, q995 = np.quantile(
        array, [0.005, 0.25, 0.5, 0.75, 0.995], method="linear"
    )
    iqr = float(q75 - q25)
    return RobustStats(
        n=int(array.size),
        q005=float(q005),
        q25=float(q25),
        median=float(median),
        q75=float(q75),
        q995=float(q995),
        iqr=iqr,
        valid=bool(iqr > 0 and math.isfinite(iqr)),
    )


def scale_continuous_value(value: float, stats: RobustStats) -> float:
    if not stats.valid:
        raise ValueError("continuous concept IQR is zero")
    clipped = min(max(float(value), stats.q005), stats.q995)
    return (clipped - stats.median) / stats.iqr


def _number(value: object) -> float:
    return float(str(value))


def _group_event_file(path: Path):
    with gzip.open(path, "rt", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        assert_outcome_blind_columns(list(reader.fieldnames or []))
        current_stay: int | None = None
        current_rows: list[dict[str, str]] = []
        for row in reader:
            stay_id = int(row["stay_id"])
            if current_stay is not None and stay_id < current_stay:
                raise ValueError(f"{path} is not ordered by stay_id")
            if current_stay is not None and stay_id != current_stay:
                yield current_stay, current_rows
                current_rows = []
            current_stay = stay_id
            current_rows.append(row)
        if current_stay is not None:
            yield current_stay, current_rows


def iter_stay_events(events_dir: Path | str):
    """K-way merge ordered event partitions while retaining one stay at a time."""
    events_dir = Path(events_dir)
    paths = sorted(events_dir.rglob("*.csv.gz"))
    streams = [iter(_group_event_file(path)) for path in paths]
    heap: list[tuple[int, int, list[dict[str, str]]]] = []
    for index, stream in enumerate(streams):
        try:
            stay_id, rows = next(stream)
        except StopIteration:
            continue
        heapq.heappush(heap, (stay_id, index, rows))
    while heap:
        stay_id = heap[0][0]
        merged: list[dict[str, str]] = []
        while heap and heap[0][0] == stay_id:
            _stay, index, rows = heapq.heappop(heap)
            merged.extend(rows)
            try:
                next_stay, next_rows = next(streams[index])
            except StopIteration:
                continue
            heapq.heappush(heap, (next_stay, index, next_rows))
        merged.sort(key=_stable_raw_key)
        yield stay_id, merged


def build_future_targets(
    events: Iterable[Mapping[str, object]], *, landmark_hour: int
) -> list[PretrainingTarget]:
    """Build sparse positive targets in the open-left, closed-right 2h window."""
    if landmark_hour not in LANDMARKS:
        raise ValueError(f"unsupported landmark: {landmark_hour}")
    tokens = _prepare_pretraining_tokens(
        events, landmark_hour=landmark_hour + 2
    )
    return build_future_targets_from_tokens(tokens, landmark_hour=landmark_hour)


def build_future_targets_from_tokens(
    tokens: Iterable[Mapping[str, object]], *, landmark_hour: int
) -> list[PretrainingTarget]:
    if landmark_hour not in LANDMARKS:
        raise ValueError(f"unsupported landmark: {landmark_hour}")
    future = [
        dict(token)
        for token in tokens
        if landmark_hour < _number(token["token_time_h"]) <= landmark_hour + 2
    ]
    by_concept: dict[str, list[dict[str, object]]] = {}
    for token in future:
        by_concept.setdefault(str(token["model_concept"]), []).append(token)

    targets: list[PretrainingTarget] = []
    for model_concept in sorted(by_concept):
        concept_tokens = by_concept[model_concept]
        first_time = min(_number(token["token_time_h"]) for token in concept_tokens)
        first_tokens = [
            token
            for token in concept_tokens
            if _number(token["token_time_h"]) == first_time
        ]
        numeric_tokens = []
        for token in first_tokens:
            event_kind = str(token.get("event_kind") or "")
            is_numeric_observation = event_kind in {
                "observation",
                "aggregated_observation",
            } and not str(token.get("value_text") or "").strip()
            is_numeric_treatment = (
                event_kind in {"treatment_rate", "treatment_dose"}
                and _is_continuous_token(token)
            )
            if is_numeric_observation or is_numeric_treatment:
                numeric_tokens.append(token)
        values = [_number(token["model_value_num"]) for token in numeric_tokens]
        aggregated = any(
            str(token.get("aggregation_method") or "").startswith(
                ("median_15m", "last_15m")
            )
            for token in first_tokens
        )
        targets.append(
            PretrainingTarget(
                model_concept=model_concept,
                presence=1,
                target_time_h=first_time,
                value_observed=bool(values),
                value_raw=statistics.median(values) if values else None,
                n_source_events=sum(
                    int(str(token.get("n_raw_events") or "1"))
                    for token in first_tokens
                ),
                target_rule=(
                    "first_future_15m_bin"
                    if aggregated
                    else "first_visible_time_same_time_median"
                ),
            )
        )
    return targets


def _is_continuous_token(token: Mapping[str, object]) -> bool:
    frozen = token.get("model_is_continuous")
    if type(frozen) is bool:
        return frozen
    if str(token.get("model_concept") or "").endswith("_presence"):
        return False
    event_kind = str(token.get("event_kind") or "")
    if event_kind in {"observation", "aggregated_observation"}:
        return not str(token.get("value_text") or "").strip()
    return event_kind in {"treatment_rate", "treatment_dose"}


def _prepare_pretraining_tokens(
    events: Iterable[Mapping[str, object]], *, landmark_hour: int
) -> list[dict[str, object]]:
    return _aggregate_with_bin(
        events,
        landmark_hour=landmark_hour,
        bin_minutes=15,
    )


SEQUENCE_FIELDS = [
    "subject_id",
    "hadm_id",
    "stay_id",
    "split",
    "token_index",
    "token_time_h",
    "concept_id",
    "model_concept",
    "model_value_raw",
    "model_value_scaled",
    "is_continuous",
    "event_kind",
    "n_raw_events",
    "aggregation_method",
]

PREFIX_INDEX_FIELDS = [
    "subject_id",
    "hadm_id",
    "stay_id",
    "split",
    "landmark_hour",
    "landmark_time",
    "target_end_time",
    "sequence_token_count",
    "sampling_eligible",
    "exclusion_reason",
    "target_positive_count",
    "target_continuous_count",
]

TARGET_FIELDS = [
    "subject_id",
    "hadm_id",
    "stay_id",
    "split",
    "landmark_hour",
    "concept_id",
    "model_concept",
    "presence",
    "target_time_h",
    "value_observed",
    "value_raw",
    "value_scaled",
    "n_source_events",
    "target_rule",
]


def _load_source_risks(path: Path) -> dict[int, list[dict[str, str]]]:
    by_stay: defaultdict[int, list[dict[str, str]]] = defaultdict(list)
    keys: set[tuple[int, int]] = set()
    identities: dict[int, tuple[str, str, str]] = {}
    with gzip.open(path, "rt", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        assert_outcome_blind_columns(list(reader.fieldnames or []))
        for row in reader:
            stay_id = int(row["stay_id"])
            landmark = int(row["landmark_hour"])
            key = (stay_id, landmark)
            if key in keys:
                raise ValueError(f"duplicate risk key: {stay_id}:{landmark}")
            keys.add(key)
            identity = (row["subject_id"], row["hadm_id"], row["split"])
            if stay_id in identities and identities[stay_id] != identity:
                raise ValueError(f"inconsistent risk identity/split for stay {stay_id}")
            identities[stay_id] = identity
            by_stay[stay_id].append(row)
    for rows in by_stay.values():
        rows.sort(key=lambda row: int(row["landmark_hour"]))
    return dict(by_stay)


def _flush_value_buffer(path: Path, values: list[float]) -> None:
    if not values:
        return
    with path.open("ab") as handle:
        np.asarray(values, dtype=np.float64).tofile(handle)
    values.clear()


def materialize_pretraining_dataset(
    source_dir: Path | str,
    output_dir: Path | str,
    *,
    max_tokens: int = 2048,
    temp_dir: Path | str | None = None,
) -> dict[str, object]:
    """Materialize one sequence per stay, prefix slices and sparse positive targets."""
    source_dir = Path(source_dir)
    output_dir = Path(output_dir)
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(f"output directory is not empty: {output_dir}")
    source_manifest_path = source_dir / "SOURCE_DATASET_MANIFEST.json"
    source_manifest = json.loads(source_manifest_path.read_text(encoding="utf-8"))
    if source_manifest.get("schema_version") != "mimic-source-events-v4":
        raise ValueError("source dataset must use mimic-source-events-v4")
    risks = _load_source_risks(source_dir / "risk_sets.csv.gz")
    output_dir.mkdir(parents=True, exist_ok=True)

    temp_parent = None if temp_dir is None else str(Path(temp_dir))
    concept_counts: Counter[str] = Counter()
    continuous_counts: Counter[str] = Counter()
    stats_by_concept: dict[str, RobustStats] = {}
    with tempfile.TemporaryDirectory(prefix="source-pretrain-", dir=temp_parent) as work:
        work_dir = Path(work)
        value_paths: dict[str, Path] = {}
        value_buffers: defaultdict[str, list[float]] = defaultdict(list)
        for stay_id, events in iter_stay_events(source_dir / "events"):
            stay_risks = risks.get(stay_id)
            if not stay_risks or stay_risks[0]["split"] != "pretrain_train":
                continue
            horizon = max(int(row["landmark_hour"]) for row in stay_risks) + 2
            tokens = _prepare_pretraining_tokens(events, landmark_hour=horizon)
            for token in tokens:
                concept = str(token["model_concept"])
                concept_counts[concept] += 1
                if not _is_continuous_token(token):
                    continue
                continuous_counts[concept] += 1
                if concept not in value_paths:
                    digest = hashlib.sha256(concept.encode("utf-8")).hexdigest()
                    value_paths[concept] = work_dir / f"{digest}.f64"
                value_buffers[concept].append(float(str(token["model_value_num"])))
                if len(value_buffers[concept]) >= 8192:
                    _flush_value_buffer(value_paths[concept], value_buffers[concept])
        for concept, values in value_buffers.items():
            _flush_value_buffer(value_paths[concept], values)
        for concept, count in continuous_counts.items():
            values = np.memmap(
                value_paths[concept], dtype=np.float64, mode="r", shape=(count,)
            )
            stats_by_concept[concept] = fit_robust_stats(values)
            del values

        dropped_zero_iqr = {
            concept for concept, stats in stats_by_concept.items() if not stats.valid
        }
        final_concepts = sorted(set(concept_counts) - dropped_zero_iqr)
        vocabulary = {concept: index + 2 for index, concept in enumerate(final_concepts)}

        vocabulary_path = output_dir / "VOCABULARY.csv"
        with vocabulary_path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(["concept_id", "model_concept", "n_train_tokens", "is_continuous"])
            writer.writerow([0, "__PAD__", 0, "false"])
            writer.writerow([1, "__UNK__", 0, "false"])
            for concept in final_concepts:
                writer.writerow(
                    [
                        vocabulary[concept],
                        concept,
                        concept_counts[concept],
                        str(concept in stats_by_concept).lower(),
                    ]
                )

        stats_path = output_dir / "CONTINUOUS_STATS.csv"
        with stats_path.open("w", encoding="utf-8", newline="") as handle:
            fields = [
                "concept_id",
                "model_concept",
                "n",
                "q005",
                "q25",
                "median",
                "q75",
                "q995",
                "iqr",
            ]
            writer = csv.DictWriter(handle, fieldnames=fields)
            writer.writeheader()
            for concept in final_concepts:
                stats = stats_by_concept.get(concept)
                if stats is None:
                    continue
                writer.writerow(
                    {
                        "concept_id": vocabulary[concept],
                        "model_concept": concept,
                        "n": stats.n,
                        "q005": f"{stats.q005:.12g}",
                        "q25": f"{stats.q25:.12g}",
                        "median": f"{stats.median:.12g}",
                        "q75": f"{stats.q75:.12g}",
                        "q995": f"{stats.q995:.12g}",
                        "iqr": f"{stats.iqr:.12g}",
                    }
                )

        contract_path = output_dir / "SELF_SUPERVISED_TARGET_CONTRACT.json"
        contract = pretraining_target_contract()
        contract.update(
            {
                "vocabulary_fit": "pretrain_train only",
                "continuous_stats_fit": "pretrain_train only",
                "continuous_preprocessing": "winsorize q0.5/q99.5 then (x-median)/IQR",
                "zero_iqr": "concept excluded",
                "unseen_validation_concept": "exclude and count; do not expand vocabulary",
                "empty_history": "retain index row but exclude prefix from sampling",
                "sequence_storage": "one 15m-aggregated sequence per stay plus prefix slices",
            }
        )
        contract_path.write_text(
            json.dumps(contract, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )

        sequence_writers = {
            split: _DeterministicGzipCsv(
                output_dir / "sequences" / f"split={split}" / "part-000.csv.gz",
                SEQUENCE_FIELDS,
            )
            for split in ("pretrain_train", "pretrain_validation")
        }
        target_writers = {
            split: _DeterministicGzipCsv(
                output_dir / "targets" / f"split={split}" / "part-000.csv.gz",
                TARGET_FIELDS,
            )
            for split in ("pretrain_train", "pretrain_validation")
        }
        prefix_writer = _DeterministicGzipCsv(
            output_dir / "PREFIX_INDEX.csv.gz", PREFIX_INDEX_FIELDS
        )
        unseen_inputs: Counter[str] = Counter()
        unseen_targets: Counter[str] = Counter()
        zero_iqr_inputs: Counter[str] = Counter()
        zero_iqr_targets: Counter[str] = Counter()
        empty_prefixes: Counter[str] = Counter()
        training_unknown_tokens = 0
        processed_stays: set[int] = set()

        def write_empty_risks(stay_risks: list[dict[str, str]]) -> None:
            for risk in stay_risks:
                split = risk["split"]
                empty_prefixes[split] += 1
                prefix_writer.write(
                    {
                        **{field: risk[field] for field in ("subject_id", "hadm_id", "stay_id", "split", "landmark_hour", "landmark_time", "target_end_time")},
                        "sequence_token_count": 0,
                        "sampling_eligible": "false",
                        "exclusion_reason": "empty_history_after_train_vocabulary",
                        "target_positive_count": 0,
                        "target_continuous_count": 0,
                    }
                )

        try:
            for stay_id, events in iter_stay_events(source_dir / "events"):
                stay_risks = risks.get(stay_id)
                if not stay_risks:
                    continue
                processed_stays.add(stay_id)
                split = stay_risks[0]["split"]
                horizon = max(int(row["landmark_hour"]) for row in stay_risks) + 2
                tokens = _prepare_pretraining_tokens(events, landmark_hour=horizon)
                max_input = max(int(row["landmark_hour"]) for row in stay_risks)
                identity = stay_risks[0]
                sequence_times: list[float] = []
                token_index = 0
                for token in tokens:
                    token_time = float(str(token["token_time_h"]))
                    if token_time > max_input:
                        continue
                    concept = str(token["model_concept"])
                    if concept not in vocabulary:
                        if concept in dropped_zero_iqr:
                            zero_iqr_inputs[split] += 1
                        elif split == "pretrain_train":
                            training_unknown_tokens += 1
                        else:
                            unseen_inputs[split] += 1
                        continue
                    continuous = _is_continuous_token(token)
                    raw_value = float(str(token["model_value_num"]))
                    scaled_value = (
                        scale_continuous_value(raw_value, stats_by_concept[concept])
                        if continuous
                        else raw_value
                    )
                    sequence_writers[split].write(
                        {
                            "subject_id": identity["subject_id"],
                            "hadm_id": identity["hadm_id"],
                            "stay_id": identity["stay_id"],
                            "split": split,
                            "token_index": token_index,
                            "token_time_h": f"{token_time:.9f}",
                            "concept_id": vocabulary[concept],
                            "model_concept": concept,
                            "model_value_raw": f"{raw_value:.12g}",
                            "model_value_scaled": f"{scaled_value:.12g}",
                            "is_continuous": str(continuous).lower(),
                            "event_kind": token["event_kind"],
                            "n_raw_events": token["n_raw_events"],
                            "aggregation_method": token["aggregation_method"],
                        }
                    )
                    sequence_times.append(token_time)
                    token_index += 1

                for risk in stay_risks:
                    landmark = int(risk["landmark_hour"])
                    prefix_count = bisect_right(sequence_times, landmark)
                    targets = build_future_targets_from_tokens(
                        tokens, landmark_hour=landmark
                    )
                    kept_targets: list[PretrainingTarget] = []
                    for target in targets:
                        if target.model_concept not in vocabulary:
                            if target.model_concept in dropped_zero_iqr:
                                zero_iqr_targets[split] += 1
                            elif split == "pretrain_validation":
                                unseen_targets[split] += 1
                            continue
                        kept_targets.append(target)
                        value_scaled: float | str = ""
                        if target.value_observed:
                            assert target.value_raw is not None
                            value_scaled = scale_continuous_value(
                                target.value_raw,
                                stats_by_concept[target.model_concept],
                            )
                        target_writers[split].write(
                            {
                                "subject_id": risk["subject_id"],
                                "hadm_id": risk["hadm_id"],
                                "stay_id": risk["stay_id"],
                                "split": split,
                                "landmark_hour": landmark,
                                "concept_id": vocabulary[target.model_concept],
                                "model_concept": target.model_concept,
                                "presence": 1,
                                "target_time_h": f"{target.target_time_h:.9f}",
                                "value_observed": str(target.value_observed).lower(),
                                "value_raw": "" if target.value_raw is None else f"{target.value_raw:.12g}",
                                "value_scaled": "" if value_scaled == "" else f"{float(value_scaled):.12g}",
                                "n_source_events": target.n_source_events,
                                "target_rule": target.target_rule,
                            }
                        )
                    eligible = prefix_count > 0
                    if not eligible:
                        empty_prefixes[split] += 1
                    prefix_writer.write(
                        {
                            **{field: risk[field] for field in ("subject_id", "hadm_id", "stay_id", "split", "landmark_hour", "landmark_time", "target_end_time")},
                            "sequence_token_count": prefix_count,
                            "sampling_eligible": str(eligible).lower(),
                            "exclusion_reason": "" if eligible else "empty_history_after_train_vocabulary",
                            "target_positive_count": len(kept_targets),
                            "target_continuous_count": sum(target.value_observed for target in kept_targets),
                        }
                    )
            for stay_id, stay_risks in risks.items():
                if stay_id not in processed_stays:
                    write_empty_risks(stay_risks)
        finally:
            for writer in sequence_writers.values():
                writer.close()
            for writer in target_writers.values():
                writer.close()
            prefix_writer.close()

    tracked_paths = [
        vocabulary_path,
        stats_path,
        contract_path,
        prefix_writer.path,
        *[writer.path for writer in sequence_writers.values()],
        *[writer.path for writer in target_writers.values()],
    ]
    row_counts = {
        prefix_writer.path: prefix_writer.rows,
        **{writer.path: writer.rows for writer in sequence_writers.values()},
        **{writer.path: writer.rows for writer in target_writers.values()},
    }
    files = [
        {
            "path": path.relative_to(output_dir).as_posix(),
            "bytes": path.stat().st_size,
            "rows": row_counts.get(path),
            "sha256": _sha256(path),
        }
        for path in tracked_paths
    ]
    manifest: dict[str, object] = {
        "schema_version": "mimic-source-pretraining-v1",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "source_schema_version": source_manifest["schema_version"],
        "source_manifest_sha256": _sha256(source_manifest_path),
        "risk_set_rows": prefix_writer.rows,
        "sequence_token_rows": {
            split: writer.rows for split, writer in sequence_writers.items()
        },
        "target_positive_rows": {
            split: writer.rows for split, writer in target_writers.items()
        },
        "vocabulary_size_including_special": len(vocabulary) + 2,
        "continuous_concepts": sum(
            concept in stats_by_concept for concept in final_concepts
        ),
        "zero_iqr_concepts_excluded": sorted(dropped_zero_iqr),
        "zero_iqr_input_tokens_excluded": sum(zero_iqr_inputs.values()),
        "zero_iqr_input_tokens_excluded_by_split": dict(zero_iqr_inputs),
        "zero_iqr_target_positives_excluded": sum(zero_iqr_targets.values()),
        "zero_iqr_target_positives_excluded_by_split": dict(zero_iqr_targets),
        "unseen_validation_input_tokens": unseen_inputs["pretrain_validation"],
        "unseen_validation_target_positives": unseen_targets["pretrain_validation"],
        "training_unknown_tokens": training_unknown_tokens,
        "empty_prefixes_excluded_from_sampling": dict(empty_prefixes),
        "maximum_tokens_per_prefix": max_tokens,
        "high_frequency_bin_minutes": 15,
        "negative_presence": "inferred from frozen train vocabulary",
        "files": sorted(files, key=lambda item: str(item["path"])),
    }
    (output_dir / "SOURCE_PRETRAINING_MANIFEST.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return manifest


def assess_prefix_capacity(
    events: Iterable[Mapping[str, object]], *, landmark_hour: int, max_tokens: int = 2048
) -> PrefixCapacity:
    if landmark_hour not in LANDMARKS:
        raise ValueError(f"unsupported landmark: {landmark_hour}")
    if max_tokens <= 0:
        raise ValueError("max_tokens must be positive")
    materialized = list(events)
    tokens_15m = len(
        _aggregate_with_bin(
            materialized, landmark_hour=landmark_hour, bin_minutes=15
        )
    )
    if tokens_15m <= max_tokens:
        return PrefixCapacity(
            tokens_15m=tokens_15m,
            final_tokens=tokens_15m,
            bin_minutes=15,
            fallback_used=False,
            exceeds_cap=False,
        )
    tokens_30m = len(
        _aggregate_with_bin(
            materialized, landmark_hour=landmark_hour, bin_minutes=30
        )
    )
    return PrefixCapacity(
        tokens_15m=tokens_15m,
        final_tokens=tokens_30m,
        bin_minutes=30,
        fallback_used=True,
        exceeds_cap=tokens_30m > max_tokens,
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


def audit_source_prefix_capacity(
    dataset_dir: Path | str, *, max_tokens: int = 2048
) -> dict[str, object]:
    """Audit every source risk prefix without materializing duplicated token rows."""
    dataset_dir = Path(dataset_dir)
    if max_tokens <= 0:
        raise ValueError("max_tokens must be positive")
    risk_by_stay: defaultdict[int, list[tuple[str, int]]] = defaultdict(list)
    risk_keys: set[tuple[int, int]] = set()
    with gzip.open(
        dataset_dir / "risk_sets.csv.gz", "rt", encoding="utf-8", newline=""
    ) as handle:
        reader = csv.DictReader(handle)
        assert_outcome_blind_columns(list(reader.fieldnames or []))
        for row in reader:
            stay_id = int(row["stay_id"])
            landmark = int(row["landmark_hour"])
            if landmark not in LANDMARKS:
                raise ValueError(f"unsupported landmark: {landmark}")
            key = (stay_id, landmark)
            if key in risk_keys:
                raise ValueError(f"duplicate risk key: {stay_id}:{landmark}")
            risk_keys.add(key)
            risk_by_stay[stay_id].append((row["split"], landmark))

    counts_15m: defaultdict[str, list[int]] = defaultdict(list)
    final_counts: defaultdict[str, list[int]] = defaultdict(list)
    fallback_counts: defaultdict[str, int] = defaultdict(int)
    overflow_counts: defaultdict[str, int] = defaultdict(int)
    processed_stays: set[int] = set()
    for stay_id, events in iter_stay_events(dataset_dir / "events"):
        risks = risk_by_stay.get(stay_id)
        if not risks:
            continue
        processed_stays.add(stay_id)
        max_landmark = max(landmark for _split, landmark in risks)
        tokens_15m = _aggregate_with_bin(
            events, landmark_hour=max_landmark, bin_minutes=15
        )
        times_15m = [float(str(token["token_time_h"])) for token in tokens_15m]
        needs_fallback = any(
            bisect_right(times_15m, landmark) > max_tokens
            for _split, landmark in risks
        )
        times_30m: list[float] = []
        if needs_fallback:
            tokens_30m = _aggregate_with_bin(
                events, landmark_hour=max_landmark, bin_minutes=30
            )
            times_30m = [float(str(token["token_time_h"])) for token in tokens_30m]
        for split, landmark in risks:
            group = f"{split}:{landmark}"
            count_15m = bisect_right(times_15m, landmark)
            counts_15m[group].append(count_15m)
            if count_15m > max_tokens:
                count_final = bisect_right(times_30m, landmark)
                fallback_counts[group] += 1
            else:
                count_final = count_15m
            final_counts[group].append(count_final)
            if count_final > max_tokens:
                overflow_counts[group] += 1

    for stay_id, risks in risk_by_stay.items():
        if stay_id in processed_stays:
            continue
        for split, landmark in risks:
            group = f"{split}:{landmark}"
            counts_15m[group].append(0)
            final_counts[group].append(0)

    summaries: dict[str, object] = {}
    for group in sorted(counts_15m):
        before = counts_15m[group]
        after = final_counts[group]
        summaries[group] = {
            "n": len(before),
            "median_final": _quantile(after, 0.5),
            "p90_final": _quantile(after, 0.9),
            "p95_final": _quantile(after, 0.95),
            "p99_final": _quantile(after, 0.99),
            "max_15m": max(before, default=0),
            "max_final": max(after, default=0),
            "n_fallback_30m": fallback_counts[group],
            "n_gt_cap_after_fallback": overflow_counts[group],
            "n_empty": sum(value == 0 for value in after),
        }
    return {
        "schema_version": "mimic-source-prefix-capacity-audit-v1",
        "max_tokens": max_tokens,
        "risk_set_rows": len(risk_keys),
        "risk_stays": len(risk_by_stay),
        "event_stays_with_risk": len(processed_stays),
        "token_burden": summaries,
        "total_fallback_30m": sum(fallback_counts.values()),
        "total_gt_cap_after_fallback": sum(overflow_counts.values()),
        "truncation_allowed": False,
    }
