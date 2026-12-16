"""Frozen train-only input, scaling, output-head, and UNK contracts for v3.

This module deliberately operates on small mappings rather than reading any data
source.  Materializers supply train rows and retain ownership of split I/O; this
keeps validation, audit, and target-domain values unable to alter the fitted
contract.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
import math
from types import MappingProxyType
from typing import Iterable, Mapping

import numpy as np


PAD_CONCEPT = "__PAD__"
UNK_CONCEPT = "__UNK__"
LANDMARK_CONCEPT = "__LANDMARK__"
SPECIAL_CONCEPTS = (PAD_CONCEPT, UNK_CONCEPT, LANDMARK_CONCEPT)
SPECIAL_IDS = {PAD_CONCEPT: 0, UNK_CONCEPT: 1, LANDMARK_CONCEPT: 2}
REQUIRED_UNKNOWN_POPULATIONS = (
    "source_validation",
    "source_audit",
    "tbi_development",
    "tbi_temporal_validation",
)
_CONTINUOUS_TREATMENT_ACTIONS = frozenset({"bolus", "rate-update"})


@dataclass(frozen=True)
class FrozenVocabulary:
    """An immutable model vocabulary with train-only raw-to-model resolution."""

    _concept_ids: Mapping[str, int]
    _raw_to_model: Mapping[str, str]

    @classmethod
    def from_train_concepts(cls, concepts: Iterable[str]) -> "FrozenVocabulary":
        known = {str(concept) for concept in concepts}
        forbidden = known & set(SPECIAL_CONCEPTS)
        if forbidden:
            raise ValueError(f"train concepts must not include reserved tokens: {sorted(forbidden)}")
        ordered = [*SPECIAL_CONCEPTS, *sorted(known)]
        return cls(
            MappingProxyType({concept: index for index, concept in enumerate(ordered)}),
            MappingProxyType({concept: concept for concept in known}),
        )

    @classmethod
    def _from_model_concepts(
        cls, model_concepts: Iterable[str], raw_to_model: Mapping[str, str]
    ) -> "FrozenVocabulary":
        known = {str(concept) for concept in model_concepts}
        forbidden = known & set(SPECIAL_CONCEPTS)
        if forbidden:
            raise ValueError(f"model concepts must not include reserved tokens: {sorted(forbidden)}")
        ordered = [*SPECIAL_CONCEPTS, *sorted(known)]
        frozen_raw = {str(raw): str(model) for raw, model in raw_to_model.items()}
        if set(frozen_raw.values()) - known:
            raise ValueError("raw concept resolution refers to an absent model concept")
        return cls(
            MappingProxyType({concept: index for index, concept in enumerate(ordered)}),
            MappingProxyType(frozen_raw),
        )

    def __contains__(self, raw_concept: object) -> bool:
        return str(raw_concept) in self._raw_to_model

    def id_of(self, model_concept: str) -> int:
        try:
            return self._concept_ids[model_concept]
        except KeyError as exc:
            raise KeyError(f"concept is not in frozen vocabulary: {model_concept}") from exc

    def model_concept_for(self, raw_concept: str) -> str | None:
        return self._raw_to_model.get(str(raw_concept))

    def items(self) -> tuple[tuple[str, int], ...]:
        return tuple(self._concept_ids.items())

    def candidate_mapping(self) -> Mapping[str, str]:
        """Return the frozen static-candidate to final-model mapping."""
        return self._raw_to_model


@dataclass(frozen=True)
class ContinuousStats:
    """Train-only robust scaling parameters for one continuous model concept."""

    n_finite: int
    q005: float
    q995: float
    median: float
    iqr: float


@dataclass(frozen=True)
class TransformedToken:
    """Only fields permitted to enter the model after contract transformation."""

    model_concept: str
    concept_id: int
    model_value: float
    is_continuous: bool


@dataclass(frozen=True)
class UnknownAudit:
    """Counting-safe audit metadata; values and units are intentionally absent."""

    raw_concept: str
    subject_id: str | None = None
    stay_id: str | None = None
    landmark_hour: int | None = None
    population: str | None = None


@dataclass(frozen=True)
class OutputConcepts:
    presence: tuple[str, ...]
    value: tuple[str, ...]


@dataclass(frozen=True)
class CandidateSemantics:
    is_continuous: bool
    canonical_unit: str | None


@dataclass(frozen=True)
class TrainContract:
    vocabulary: FrozenVocabulary
    stats: Mapping[str, ContinuousStats]
    outputs: OutputConcepts
    downgraded_concepts: Mapping[str, str]
    candidate_semantics: Mapping[str, CandidateSemantics]


def scale_continuous_value(value: float, stats: ContinuousStats) -> float:
    """Winsorize then apply the fitted train median/IQR transform."""
    numeric = float(value)
    if not math.isfinite(numeric):
        raise ValueError("continuous model value must be finite")
    if not math.isfinite(stats.iqr) or stats.iqr <= 0:
        raise ValueError("continuous concept IQR must be positive and finite")
    clipped = min(max(numeric, stats.q005), stats.q995)
    return (clipped - stats.median) / stats.iqr


def transform_input_token(
    *,
    raw_concept: str,
    raw_value: object,
    vocabulary: FrozenVocabulary,
    stats: Mapping[str, ContinuousStats],
    raw_unit: object | None = None,
    subject_id: object | None = None,
    stay_id: object | None = None,
    landmark_hour: object | None = None,
    population: object | None = None,
) -> tuple[TransformedToken, UnknownAudit | None]:
    """Resolve concepts before any numeric handling, enforcing the UNK contract.

    ``raw_value`` and ``raw_unit`` are deliberately unused on the unknown path:
    neither may survive in the transformed token nor the audit record.
    """
    del raw_unit
    raw = str(raw_concept)
    model_concept = vocabulary.model_concept_for(raw)
    if model_concept is None:
        audit = UnknownAudit(
            raw_concept=raw,
            subject_id=None if subject_id is None else str(subject_id),
            stay_id=None if stay_id is None else str(stay_id),
            landmark_hour=_optional_landmark(landmark_hour),
            population=None if population is None else str(population),
        )
        return TransformedToken(UNK_CONCEPT, SPECIAL_IDS[UNK_CONCEPT], 1.0, False), audit
    fitted = stats.get(model_concept)
    if fitted is None:
        return TransformedToken(model_concept, vocabulary.id_of(model_concept), 1.0, False), None
    return TransformedToken(
        model_concept,
        vocabulary.id_of(model_concept),
        scale_continuous_value(float(raw_value), fitted),
        True,
    ), None


def fit_train_contract(
    train_inputs: Iterable[Mapping[str, object]],
    train_targets: Iterable[Mapping[str, object]],
    *,
    min_continuous_tokens: int = 100,
    min_expected: float = 100.0,
) -> TrainContract:
    """Fit all mutable pieces solely from training input and target rows.

    Input mappings need ``raw_concept`` (or ``model_concept``).  Continuous rows
    explicitly set ``is_continuous=True``; a finite numeric value with a plain
    (non-``::``) concept is also accepted for simple observation inputs.
    """
    if min_continuous_tokens != 100:
        raise ValueError("min_continuous_tokens is fixed at 100 for v3")
    rows = [dict(row) for row in train_inputs]
    by_raw: dict[str, list[dict[str, object]]] = defaultdict(list)
    for row in rows:
        raw = _row_concept(row)
        if raw in SPECIAL_CONCEPTS:
            raise ValueError("special concepts are reserved and cannot be train inputs")
        by_raw[raw].append(row)

    raw_to_model: dict[str, str] = {}
    stats: dict[str, ContinuousStats] = {}
    downgraded: dict[str, str] = {}
    candidate_semantics: dict[str, CandidateSemantics] = {}
    for raw, concept_rows in by_raw.items():
        continuous_flags = [_is_continuous_candidate(row, raw) for row in concept_rows]
        if any(continuous_flags) and not all(continuous_flags):
            raise ValueError(f"mixed continuous and presence-only values: {raw}")
        if not any(continuous_flags):
            raw_to_model[raw] = raw
            candidate_semantics[raw] = CandidateSemantics(False, None)
            continue
        _validate_continuous_treatment(raw, concept_rows)
        units = {
            str(row.get("canonical_unit") or "").strip()
            for row in concept_rows
            if str(row.get("canonical_unit") or "").strip()
        }
        if len(units) > 1:
            raise ValueError(f"continuous concept has multiple canonical units: {raw}")
        candidate_semantics[raw] = CandidateSemantics(
            True,
            next(iter(units)) if units else None,
        )
        values = _finite_values(concept_rows)
        fitted = _fit_stats(values) if len(values) >= min_continuous_tokens else None
        if fitted is None:
            presence_concept = _presence_only_name(raw)
            raw_to_model[raw] = presence_concept
            downgraded[raw] = presence_concept
        else:
            raw_to_model[raw] = raw
            stats[raw] = fitted

    collisions = sorted(set(downgraded.values()) & set(by_raw))
    if collisions:
        raise ValueError(f"downgrade concept collision: {', '.join(collisions)}")
    vocabulary = FrozenVocabulary._from_model_concepts(set(raw_to_model.values()), raw_to_model)
    continuous_concepts = frozenset(stats)
    resolved_targets = [
        _resolve_target(row, raw_to_model)
        for row in train_targets
    ]
    outputs = freeze_output_concepts(
        resolved_targets,
        min_expected=min_expected,
        continuous_concepts=continuous_concepts,
    )
    return TrainContract(
        vocabulary=vocabulary,
        stats=MappingProxyType(dict(sorted(stats.items()))),
        outputs=outputs,
        downgraded_concepts=MappingProxyType(dict(sorted(downgraded.items()))),
        candidate_semantics=MappingProxyType(dict(sorted(candidate_semantics.items()))),
    )


def freeze_output_concepts(
    train_targets: Iterable[Mapping[str, object]],
    *,
    min_expected: float = 100.0,
    continuous_concepts: Iterable[str] | None = None,
) -> OutputConcepts:
    """Freeze output membership from positive training targets only."""
    if min_expected <= 0:
        raise ValueError("min_expected must be positive")
    presence_counts: Counter[str] = Counter()
    value_counts: Counter[str] = Counter()
    for row in train_targets:
        concept = _row_concept(row)
        if concept in SPECIAL_CONCEPTS:
            continue
        weight = _target_weight(row)
        if _as_bool(row.get("presence", True)):
            presence_counts[concept] += weight
        if _as_bool(row.get("value_observed", False)):
            value_counts[concept] += weight
    presence = tuple(sorted(concept for concept, count in presence_counts.items() if count >= min_expected))
    allowed_value = set(continuous_concepts) if continuous_concepts is not None else set(value_counts)
    value = tuple(
        sorted(
            concept
            for concept, count in value_counts.items()
            if count >= min_expected and concept in allowed_value and concept not in SPECIAL_CONCEPTS
        )
    )
    return OutputConcepts(presence=presence, value=value)


def summarize_unknowns(
    unknown_audits: Iterable[UnknownAudit | Mapping[str, object]],
    *,
    total_nonpad_tokens: Mapping[str, int | Mapping[str, object]],
) -> dict[str, dict[str, object]]:
    """Produce the required four-population UNK burden report without values."""
    grouped: dict[str, list[dict[str, object]]] = defaultdict(list)
    for audit in unknown_audits:
        row = _audit_row(audit)
        population = str(row.get("population") or "")
        if population not in REQUIRED_UNKNOWN_POPULATIONS:
            raise ValueError(f"unknown UNK reporting population: {population!r}")
        grouped[population].append(row)

    report: dict[str, dict[str, object]] = {}
    for population in REQUIRED_UNKNOWN_POPULATIONS:
        rows = grouped[population]
        totals = total_nonpad_tokens.get(population, 0)
        token_total = _population_total(totals, "total_nonpad_tokens")
        subjects = _population_total(totals, "subjects", fallback=len({row.get("subject_id") for row in rows if row.get("subject_id") is not None}))
        stays = _population_total(totals, "stays", fallback=len({row.get("stay_id") for row in rows if row.get("stay_id") is not None}))
        landmark_totals = totals.get("by_landmark", {}) if isinstance(totals, Mapping) else {}
        by_landmark = _summarize_by_landmark(rows, landmark_totals)
        raw_counts = Counter(str(row["raw_concept"]) for row in rows)
        top = sorted(raw_counts.items(), key=lambda item: (-item[1], item[0]))[:20]
        report[population] = {
            "population": population,
            "total_nonpad_tokens": token_total,
            "unk_tokens": len(rows),
            "unk_token_fraction": 0.0 if token_total == 0 else len(rows) / token_total,
            "subjects": subjects,
            "subjects_with_unk": len({row.get("subject_id") for row in rows if row.get("subject_id") is not None}),
            "stays": stays,
            "stays_with_unk": len({row.get("stay_id") for row in rows if row.get("stay_id") is not None}),
            "by_landmark": by_landmark,
            "top_20_raw_concepts": [
                {"raw_concept": concept, "tokens": count} for concept, count in top
            ],
            "other_raw_concepts_tokens": sum(raw_counts.values()) - sum(count for _, count in top),
        }
    return report


def _row_concept(row: Mapping[str, object]) -> str:
    value = row.get("raw_concept", row.get("model_concept"))
    if value is None or not str(value).strip():
        raise ValueError("row requires a non-empty raw_concept or model_concept")
    return str(value)


def _is_continuous_candidate(row: Mapping[str, object], raw_concept: str) -> bool:
    explicit = row.get("is_continuous")
    if explicit is not None:
        return _as_bool(explicit)
    if str(row.get("value_channel") or "").strip().lower() == "continuous":
        return True
    return "::" not in raw_concept and _finite_number(_row_value(row)) is not None


def _row_value(row: Mapping[str, object]) -> object:
    for key in ("raw_value", "model_value", "model_value_num", "value"):
        if key in row:
            return row[key]
    return None


def _finite_values(rows: Iterable[Mapping[str, object]]) -> list[float]:
    return [value for row in rows if (value := _finite_number(_row_value(row))) is not None]


def _finite_number(value: object) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return None
    return numeric if math.isfinite(numeric) else None


def _fit_stats(values: list[float]) -> ContinuousStats | None:
    array = np.asarray(values, dtype=np.float64)
    q005, q25, median, q75, q995 = np.quantile(
        array, [0.005, 0.25, 0.5, 0.75, 0.995], method="linear"
    )
    iqr = float(q75 - q25)
    if not math.isfinite(iqr) or iqr <= 0:
        return None
    return ContinuousStats(
        n_finite=int(array.size), q005=float(q005), q995=float(q995),
        median=float(median), iqr=iqr,
    )


def _validate_continuous_treatment(raw_concept: str, rows: Iterable[Mapping[str, object]]) -> None:
    if "::" not in raw_concept:
        return
    agent, action = raw_concept.rsplit("::", 1)
    if not agent or agent.endswith("_any"):
        raise ValueError(f"continuous treatment must be agent/product-specific: {raw_concept}")
    if action not in _CONTINUOUS_TREATMENT_ACTIONS:
        raise ValueError("continuous treatment action must be bolus or rate-update")
    units = {str(row.get("canonical_unit") or "").strip() for row in rows}
    if "" in units or len(units) != 1:
        raise ValueError(f"continuous treatment must have one canonical unit: {raw_concept}")


def _presence_only_name(raw_concept: str) -> str:
    if "::" in raw_concept:
        agent, action = raw_concept.rsplit("::", 1)
        if action == "bolus":
            return f"{agent}::bolus_presence"
        if action == "rate-update":
            return f"{agent}::rate_update_presence"
    return f"{raw_concept}_presence"


def _resolve_target(row: Mapping[str, object], raw_to_model: Mapping[str, str]) -> dict[str, object]:
    resolved = dict(row)
    raw = _row_concept(row)
    if raw in raw_to_model:
        resolved["model_concept"] = raw_to_model[raw]
        resolved.pop("raw_concept", None)
    return resolved


def _target_weight(row: Mapping[str, object]) -> float:
    for name in ("expected_weight", "prefix_weight", "weight"):
        if name in row:
            value = float(row[name])
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"target {name} must be finite and non-negative")
            return value
    return 1.0


def _as_bool(value: object) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return bool(value)
    return str(value).strip().lower() in {"1", "true", "yes"}


def _optional_landmark(value: object | None) -> int | None:
    if value is None:
        return None
    converted = int(value)
    return converted


def _audit_row(audit: UnknownAudit | Mapping[str, object]) -> dict[str, object]:
    if isinstance(audit, UnknownAudit):
        return {
            "raw_concept": audit.raw_concept,
            "subject_id": audit.subject_id,
            "stay_id": audit.stay_id,
            "landmark_hour": audit.landmark_hour,
            "population": audit.population,
        }
    allowed = {"raw_concept", "subject_id", "stay_id", "landmark_hour", "population"}
    forbidden = set(audit) - allowed
    if forbidden:
        raise ValueError(f"unknown audit record has forbidden fields: {sorted(forbidden)}")
    raw = audit.get("raw_concept")
    if raw is None or not str(raw).strip():
        raise ValueError("unknown audit requires raw_concept")
    return dict(audit)


def _population_total(
    totals: int | Mapping[str, object], field: str, fallback: int = 0
) -> int:
    value: object = totals if isinstance(totals, int) and field == "total_nonpad_tokens" else fallback
    if isinstance(totals, Mapping):
        value = totals.get(field, fallback)
    converted = int(value)
    if converted < 0:
        raise ValueError(f"population {field} must be non-negative")
    return converted


def _summarize_by_landmark(
    rows: Iterable[Mapping[str, object]], landmark_totals: Mapping[object, object]
) -> dict[int, dict[str, int | float]]:
    by_landmark: dict[int, list[Mapping[str, object]]] = defaultdict(list)
    for row in rows:
        value = row.get("landmark_hour")
        if value is not None:
            by_landmark[int(value)].append(row)
    report: dict[int, dict[str, int | float]] = {}
    for landmark, group in sorted(by_landmark.items()):
        totals = landmark_totals.get(landmark, landmark_totals.get(str(landmark), {}))
        if not isinstance(totals, Mapping):
            totals = {}
        stays = _population_total(totals, "stays")
        stays_with_unk = len(
            {row.get("stay_id") for row in group if row.get("stay_id") is not None}
        )
        report[landmark] = {
            "total_nonpad_tokens": _population_total(totals, "total_nonpad_tokens"),
            "unk_tokens": len(group),
            "stays": stays,
            "stays_with_unk": stays_with_unk,
            "unk_stay_fraction": 0.0 if stays == 0 else stays_with_unk / stays,
        }
    return report
