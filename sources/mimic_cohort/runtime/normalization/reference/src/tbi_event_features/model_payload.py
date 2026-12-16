"""Single frozen projection from source events to encoder model payloads."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Literal


ACTION_BY_EVENT_KIND = {
    "treatment_rate": "rate-update",
    "treatment_stop": "stop",
    "treatment_start_unquantified": "start",
    "treatment_dose": "bolus",
    "treatment_admin": "admin_unquantified",
    "treatment_admin_unquantified": "admin_unquantified",
    "invasive_ventilation_start": "start",
    "invasive_ventilation_stop": "stop",
}

PROCEDURE_CONCEPTS: dict[int, tuple[str, str]] = {
    225792: ("invasive_ventilation_order", "continuous"),
    224385: ("intubation", "instant"),
    227194: ("extubation", "instant"),
    225468: ("unplanned_extubation_patient", "instant"),
    225477: ("unplanned_extubation_nonpatient", "instant"),
}

_INSTANT_PROCEDURE_EVENT_KINDS = frozenset(
    {
        "intubation",
        "extubation",
        "unplanned_extubation_patient",
        "unplanned_extubation_nonpatient",
    }
)


class ModelPayloadError(ValueError):
    """A source event cannot be represented by the frozen encoder payload."""


@dataclass(frozen=True, slots=True)
class ProjectedModelPayload:
    model_concept: str
    model_value: float
    is_continuous: bool


@dataclass(frozen=True, slots=True)
class ModelConceptVariant:
    model_concept: str
    is_continuous: bool
    variant: str


def project_model_payload(
    *,
    concept: str,
    itemid: int | None = None,
    event_kind: str,
    value_num: float | None,
    value_text: str,
) -> ProjectedModelPayload | None:
    """Project one normalized source event into the sole encoder representation."""
    if event_kind in {"observation", "aggregated_observation"}:
        if value_num is not None and value_text:
            raise ModelPayloadError(f"mixed model payload for {concept}")
        if value_num is not None:
            return ProjectedModelPayload(concept, value_num, True)
        if value_text:
            return ProjectedModelPayload(f"{concept}::{value_text}", 1.0, False)
        raise ModelPayloadError(f"empty model payload for {concept}")
    if event_kind in ACTION_BY_EVENT_KIND:
        action = ACTION_BY_EVENT_KIND[event_kind]
        model_base = concept
        if event_kind.startswith("treatment_"):
            if itemid is not None:
                from .treatment_contract import treatment_agent

                resolved = treatment_agent(itemid)
                if resolved is None:
                    raise ModelPayloadError(
                        f"treatment itemid is absent from frozen agent ontology: {itemid}"
                    )
                model_base = resolved
            elif concept.endswith("_any") or concept == "benzodiazepine":
                raise ModelPayloadError(
                    "treatment projection requires itemid-level agent/product authority"
                )
        if action in {"rate-update", "bolus"}:
            if value_num is None:
                raise ModelPayloadError(
                    f"empty continuous treatment payload for {model_base}::{action}"
                )
            return ProjectedModelPayload(f"{model_base}::{action}", value_num, True)
        return ProjectedModelPayload(f"{model_base}::{action}", 1.0, False)
    if event_kind in _INSTANT_PROCEDURE_EVENT_KINDS:
        return ProjectedModelPayload(concept, 1.0, False)
    raise ModelPayloadError(f"unmapped event_kind for model input: {event_kind}")


def model_concept_variants(
    *,
    concept: str,
    value_kind: Literal["numeric", "categorical", "treatment", "procedure"],
    categorical_values: Iterable[str] = (),
    supports_rate: bool = False,
    itemid: int | None = None,
    procedure_kind: str | None = None,
) -> tuple[ModelConceptVariant, ...]:
    """Enumerate the exact final concepts that the source producer can emit."""
    candidates: list[tuple[str, float | None, str, str]] = []
    if value_kind == "numeric":
        candidates.append(("observation", 1.0, "", "numeric"))
    elif value_kind == "categorical":
        candidates.extend(
            ("observation", None, category, f"category:{category}")
            for category in sorted(set(categorical_values))
        )
    elif value_kind == "treatment":
        candidates.extend(
            (
                ("treatment_dose", 1.0, "", "bolus"),
                ("treatment_start_unquantified", None, "", "start"),
                ("treatment_stop", 0.0, "", "stop"),
            )
        )
        if supports_rate:
            candidates.append(("treatment_rate", 1.0, "", "rate-update"))
    elif value_kind == "procedure":
        if procedure_kind == "continuous":
            candidates.extend(
                (
                    ("invasive_ventilation_start", None, "", "start"),
                    ("invasive_ventilation_stop", 0.0, "", "stop"),
                )
            )
        elif procedure_kind == "instant":
            candidates.append((concept, None, "", "instant"))
        else:
            raise ModelPayloadError(f"unsupported procedure kind: {procedure_kind}")
    else:  # pragma: no cover - Literal plus frozen callers
        raise ModelPayloadError(f"unsupported source value kind: {value_kind}")

    variants: dict[str, ModelConceptVariant] = {}
    for event_kind, value_num, value_text, variant in candidates:
        projected = project_model_payload(
            concept=concept,
            itemid=itemid,
            event_kind=event_kind,
            value_num=value_num,
            value_text=value_text,
        )
        if projected is None:  # pragma: no cover - candidates never use excluded admin
            continue
        variants[projected.model_concept] = ModelConceptVariant(
            model_concept=projected.model_concept,
            is_continuous=projected.is_continuous,
            variant=variant,
        )
    return tuple(variants[name] for name in sorted(variants))
