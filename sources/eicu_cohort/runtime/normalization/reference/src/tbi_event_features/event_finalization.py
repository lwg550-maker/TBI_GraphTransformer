"""Pure, shared pre-contract to finalization-candidate projection."""

from __future__ import annotations

import math
from dataclasses import dataclass
from collections.abc import Mapping


EVENT_FINALIZER_VERSION = "source-event-static-finalizer-v1"
FINALIZATION_CONTRACT_SCHEMA = "source-event-finalization-contract-v1"
ORDINAL_SCORE_LEVELS: dict[str, tuple[int, ...]] = {
    "gcs_eye": (1, 2, 3, 4),
    "gcs_verbal": (1, 2, 3, 4, 5),
    "gcs_motor": (1, 2, 3, 4, 5, 6),
}


@dataclass(frozen=True, slots=True)
class FinalizationCandidate:
    candidate_concept: str
    model_value: float
    canonical_unit: str | None
    is_continuous: bool


def _finite_number(value: object, *, label: str) -> float:
    if value is None or isinstance(value, bool):
        raise ValueError(f"{label} must be finite numeric")
    try:
        numeric = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{label} must be finite numeric") from exc
    if not math.isfinite(numeric):
        raise ValueError(f"{label} must be finite numeric")
    return numeric


def _validate_continuous_layer_a(
    *,
    value: float,
    raw_unit: object | None,
    entry: Mapping[str, object],
) -> str:
    normalization = entry.get("normalization")
    if not isinstance(normalization, Mapping):
        raise RuntimeError("pre-contract registry normalization is malformed")
    units = normalization.get("canonical_units")
    if (
        not isinstance(units, list)
        or len(units) != 1
        or type(units[0]) is not str
        or not units[0]
    ):
        raise RuntimeError("continuous pre-contract candidate lacks one canonical unit")
    canonical_unit = units[0]
    if type(raw_unit) is not str or raw_unit != canonical_unit:
        raise ValueError("continuous event requires its frozen canonical unit")
    bounds = normalization.get("accepted_value_range")
    if bounds is None and "lower" in normalization and "upper" in normalization:
        bounds = [normalization.get("lower"), normalization.get("upper")]
    if not isinstance(bounds, list) or len(bounds) != 2:
        raise RuntimeError("continuous pre-contract registry range is malformed")
    lower, upper = bounds
    lower_inclusive = normalization.get("lower_inclusive", True)
    upper_inclusive = normalization.get("upper_inclusive", True)
    if type(lower_inclusive) is not bool or type(upper_inclusive) is not bool:
        raise RuntimeError("continuous pre-contract registry inclusivity is malformed")
    if lower is not None:
        lower_value = _finite_number(lower, label="registry lower bound")
        if value < lower_value or (value == lower_value and not lower_inclusive):
            raise ValueError("continuous event is below the frozen accepted range")
    if upper is not None:
        upper_value = _finite_number(upper, label="registry upper bound")
        if value > upper_value or (value == upper_value and not upper_inclusive):
            raise ValueError("continuous event is above the frozen accepted range")
    return canonical_unit


def static_finalize_precontract(
    *,
    source_table: str,
    raw_concept: str,
    raw_value: object,
    raw_unit: object | None,
) -> FinalizationCandidate:
    """Apply only frozen, train-independent event finalization semantics."""
    if type(source_table) is not str or not source_table:
        raise ValueError("pre-contract source_table must be a non-empty string")
    if type(raw_concept) is not str or not raw_concept:
        raise ValueError("pre-contract raw_concept must be a non-empty string")
    from .registry import feature_data_v4_concept

    entry = feature_data_v4_concept(source_table, raw_concept)
    if entry is None:
        raise ValueError("pre-contract event is absent from the frozen registry")
    if raw_concept in ORDINAL_SCORE_LEVELS:
        numeric = _finite_number(raw_value, label="ordinal score")
        level = int(numeric)
        if (
            not math.isclose(numeric, level, rel_tol=0.0, abs_tol=1e-12)
            or level not in ORDINAL_SCORE_LEVELS[raw_concept]
        ):
            raise ValueError(f"invalid ordinal score level: {raw_concept}={numeric}")
        if raw_unit != "score":
            raise ValueError("ordinal score requires its frozen score unit")
        return FinalizationCandidate(
            candidate_concept=f"{raw_concept}::{level}",
            model_value=1.0,
            canonical_unit=None,
            is_continuous=False,
        )

    continuous = entry.get("is_continuous")
    if type(continuous) is not bool:
        raise RuntimeError("pre-contract registry continuity is malformed")
    if continuous:
        numeric = _finite_number(raw_value, label="continuous event value")
        unit = _validate_continuous_layer_a(
            value=numeric,
            raw_unit=raw_unit,
            entry=entry,
        )
        return FinalizationCandidate(raw_concept, numeric, unit, True)
    numeric = _finite_number(raw_value, label="presence event value")
    if numeric != 1.0 or raw_unit not in {None, ""}:
        raise ValueError("presence event must carry value one and no unit")
    return FinalizationCandidate(raw_concept, 1.0, None, False)


def finalize_source_token_precontract(token: dict[str, object]) -> dict[str, object]:
    """Adapt one source producer token through the shared static finalizer."""
    normalized = dict(token)
    raw_concept = normalized.get("model_concept")
    if type(raw_concept) is not str or not raw_concept:
        raise ValueError("source token lacks its pre-contract model concept")
    base_concept = normalized.get("concept")
    candidate = static_finalize_precontract(
        source_table=str(normalized.get("source_table") or ""),
        raw_concept=raw_concept,
        raw_value=normalized.get("model_value_num"),
        raw_unit=(
            normalized.get("model_unit")
            if "model_unit" in normalized
            else normalized.get("unit")
        ),
    )
    normalized["model_concept"] = candidate.candidate_concept
    normalized["model_value_num"] = candidate.model_value
    normalized["model_unit"] = candidate.canonical_unit
    normalized["model_is_continuous"] = candidate.is_continuous
    if type(base_concept) is str and base_concept in ORDINAL_SCORE_LEVELS:
        normalized["value_text"] = candidate.candidate_concept.rsplit("::", 1)[1]
    return normalized


def possible_static_candidates(
    *, source_table: str, raw_concept: str
) -> frozenset[str]:
    """Enumerate candidates derivable without source-train state or values."""
    from .registry import feature_data_v4_concept

    if feature_data_v4_concept(source_table, raw_concept) is None:
        raise ValueError("pre-contract event is absent from the frozen registry")
    levels = ORDINAL_SCORE_LEVELS.get(raw_concept)
    if levels is None:
        return frozenset({raw_concept})
    return frozenset(f"{raw_concept}::{level}" for level in levels)


def _all_frozen_static_candidates() -> frozenset[str]:
    from .registry import feature_data_v4_registry_payload

    payload = feature_data_v4_registry_payload()
    candidates: set[str] = set()
    for source_table, entries in payload["sources"].items():
        for entry in entries:
            raw = str(entry["raw_concept"])
            candidates.update(
                possible_static_candidates(
                    source_table=str(source_table),
                    raw_concept=raw,
                )
            )
    return frozenset(candidates)


def _all_frozen_candidate_semantics() -> dict[str, dict[str, object]]:
    """Project Layer A continuity/unit authority onto static candidates."""
    from .registry import feature_data_v4_registry_payload

    expected: dict[str, dict[str, object]] = {}
    payload = feature_data_v4_registry_payload()
    for source_table, entries in payload["sources"].items():
        for entry in entries:
            raw = str(entry["raw_concept"])
            if raw in ORDINAL_SCORE_LEVELS:
                semantics = {"canonical_unit": None, "is_continuous": False}
            else:
                continuous = entry.get("is_continuous")
                normalization = entry.get("normalization")
                if type(continuous) is not bool or not isinstance(normalization, dict):
                    raise RuntimeError("pre-contract candidate semantics are malformed")
                units = normalization.get("canonical_units")
                if not isinstance(units, list) or any(
                    type(unit) is not str or not unit for unit in units
                ):
                    raise RuntimeError("pre-contract canonical units are malformed")
                if continuous:
                    if len(units) != 1:
                        raise RuntimeError(
                            "continuous pre-contract candidate lacks one canonical unit"
                        )
                    unit: str | None = units[0]
                else:
                    if units:
                        raise RuntimeError(
                            "presence pre-contract candidate carries a canonical unit"
                        )
                    unit = None
                semantics = {
                    "canonical_unit": unit,
                    "is_continuous": continuous,
                }
            for candidate in possible_static_candidates(
                source_table=str(source_table),
                raw_concept=raw,
            ):
                if candidate in expected and expected[candidate] != semantics:
                    raise RuntimeError(
                        "static candidate has conflicting frozen semantics"
                    )
                expected[candidate] = dict(semantics)
    return expected


def finalization_contract_payload(train_contract: object) -> dict[str, object]:
    """Serialize the fitted candidate mapping without reverse vocab inference."""
    from .registry import (
        FEATURE_DATA_V4_REGISTRY_SHA256,
        FEATURE_DATA_V4_REGISTRY_VERSION,
    )
    from .treatment_contract import (
        TREATMENT_AGENT_CONTRACT_SHA256,
        TREATMENT_AGENT_CONTRACT_VERSION,
    )

    vocabulary = getattr(train_contract, "vocabulary")
    candidate_mapping = dict(vocabulary.candidate_mapping())
    semantics = getattr(train_contract, "candidate_semantics")
    downgraded = dict(getattr(train_contract, "downgraded_concepts"))
    return {
        "schema_version": FINALIZATION_CONTRACT_SCHEMA,
        "static_finalizer_version": EVENT_FINALIZER_VERSION,
        "precontract_registry_version": FEATURE_DATA_V4_REGISTRY_VERSION,
        "precontract_registry_sha256": FEATURE_DATA_V4_REGISTRY_SHA256,
        "treatment_agent_contract_version": TREATMENT_AGENT_CONTRACT_VERSION,
        "treatment_agent_contract_sha256": TREATMENT_AGENT_CONTRACT_SHA256,
        "candidate_to_model": dict(sorted(candidate_mapping.items())),
        "candidate_semantics": {
            candidate: {
                "canonical_unit": value.canonical_unit,
                "is_continuous": value.is_continuous,
            }
            for candidate, value in sorted(semantics.items())
        },
        "downgraded_concepts": dict(sorted(downgraded.items())),
    }


def validate_finalization_contract_payload(
    payload: Mapping[str, object],
    *,
    vocabulary: object,
    stats: Mapping[str, object],
) -> dict[str, object]:
    """Validate exact mapping/semantics against the final frozen vocabulary."""
    from .pretraining_contract_v3 import SPECIAL_CONCEPTS
    from .registry import (
        FEATURE_DATA_V4_REGISTRY_SHA256,
        FEATURE_DATA_V4_REGISTRY_VERSION,
    )
    from .treatment_contract import (
        TREATMENT_AGENT_CONTRACT_SHA256,
        TREATMENT_AGENT_CONTRACT_VERSION,
    )

    expected_fields = {
        "schema_version",
        "static_finalizer_version",
        "precontract_registry_version",
        "precontract_registry_sha256",
        "treatment_agent_contract_version",
        "treatment_agent_contract_sha256",
        "candidate_to_model",
        "candidate_semantics",
        "downgraded_concepts",
    }
    if not isinstance(payload, Mapping) or set(payload) != expected_fields:
        raise ValueError("finalization contract is not closed-world")
    if (
        payload.get("schema_version") != FINALIZATION_CONTRACT_SCHEMA
        or payload.get("static_finalizer_version") != EVENT_FINALIZER_VERSION
        or payload.get("precontract_registry_version")
        != FEATURE_DATA_V4_REGISTRY_VERSION
        or payload.get("precontract_registry_sha256")
        != FEATURE_DATA_V4_REGISTRY_SHA256
        or payload.get("treatment_agent_contract_version")
        != TREATMENT_AGENT_CONTRACT_VERSION
        or payload.get("treatment_agent_contract_sha256")
        != TREATMENT_AGENT_CONTRACT_SHA256
    ):
        raise ValueError("finalization contract authority mismatch")
    candidate_to_model = payload.get("candidate_to_model")
    semantics = payload.get("candidate_semantics")
    downgraded = payload.get("downgraded_concepts")
    if (
        not isinstance(candidate_to_model, dict)
        or not candidate_to_model
        or any(type(key) is not str or type(value) is not str for key, value in candidate_to_model.items())
        or not isinstance(semantics, dict)
        or not isinstance(downgraded, dict)
    ):
        raise ValueError("finalization candidate mapping is malformed")
    if set(semantics) != set(candidate_to_model):
        raise ValueError("finalization candidate semantics are not closed-world")
    if not set(candidate_to_model) <= _all_frozen_static_candidates():
        raise ValueError("finalization candidate mapping contains a non-registry raw path")
    model_concepts = {
        concept
        for concept, _concept_id in vocabulary.items()
        if concept not in SPECIAL_CONCEPTS
    }
    if set(candidate_to_model.values()) != model_concepts:
        raise ValueError("finalization mapping and vocabulary are not exact")
    normalized_semantics: dict[str, dict[str, object]] = {}
    expected_continuous: set[str] = set()
    for candidate, raw_semantics in semantics.items():
        if (
            not isinstance(raw_semantics, dict)
            or set(raw_semantics) != {"canonical_unit", "is_continuous"}
            or type(raw_semantics.get("is_continuous")) is not bool
        ):
            raise ValueError("finalization candidate semantics are malformed")
        continuous = raw_semantics["is_continuous"]
        unit = raw_semantics["canonical_unit"]
        if unit is not None and (type(unit) is not str or not unit):
            raise ValueError("finalization candidate canonical unit is malformed")
        if not continuous and unit is not None:
            raise ValueError("presence finalization candidate cannot carry a unit")
        model = candidate_to_model[candidate]
        if continuous and candidate == model:
            expected_continuous.add(model)
        normalized_semantics[candidate] = {
            "canonical_unit": unit,
            "is_continuous": continuous,
        }
    if expected_continuous != set(stats):
        raise ValueError("finalization continuity and vocabulary statistics differ")
    authoritative_semantics = _all_frozen_candidate_semantics()
    if normalized_semantics != {
        candidate: authoritative_semantics[candidate]
        for candidate in sorted(candidate_to_model)
    }:
        raise ValueError(
            "finalization candidate continuity/unit semantics differ from Layer A"
        )
    expected_downgraded = {
        candidate: model
        for candidate, model in candidate_to_model.items()
        if candidate != model
    }
    if downgraded != expected_downgraded:
        raise ValueError("finalization downgrade mapping is not exact")
    return {
        **dict(payload),
        "candidate_to_model": dict(sorted(candidate_to_model.items())),
        "candidate_semantics": dict(sorted(normalized_semantics.items())),
        "downgraded_concepts": dict(sorted(expected_downgraded.items())),
    }
