"""Frozen outcome-blind source/itemid registry for the MIMIC phase."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from typing import Mapping

from .categorical import PUPIL_RESPONSE_MAP, VENTILATOR_MODE_MAP
from .model_payload import (
    PROCEDURE_CONCEPTS,
    ModelConceptVariant,
    model_concept_variants,
)
from .numeric import RULES
from .treatment import AMOUNT_RULES, RATE_RULES
from .treatment_contract import (
    TREATMENT_AGENT_CONTRACT_ROWS,
    TREATMENT_AGENT_CONTRACT_SHA256,
    TREATMENT_AGENT_CONTRACT_VERSION,
)


FEATURE_DATA_V4_REGISTRY_VERSION = (
    "tbi-feature-data-v4-outcome-blind-precontract-events-v1"
)
FEATURE_DATA_V4_SOURCE_TABLES = (
    "chartevents",
    "labevents",
    "outputevents",
    "inputevents",
    "procedureevents",
)


@dataclass(frozen=True)
class ConceptSpec:
    domain: str
    concept: str
    source_table: str
    itemids: tuple[int, ...]
    effective_time_field: str
    available_time_field: str
    value_kind: str


def _spec(
    domain: str,
    concept: str,
    source: str,
    itemids: tuple[int, ...],
    kind: str = "numeric",
) -> ConceptSpec:
    time_fields = {
        "chartevents": ("charttime", "storetime"),
        "labevents": ("charttime", "storetime"),
        "outputevents": ("charttime", "storetime"),
        "inputevents": ("starttime", "storetime"),
    }
    effective, available = time_fields[source]
    return ConceptSpec(domain, concept, source, itemids, effective, available, kind)


CONCEPT_SPECS: tuple[ConceptSpec, ...] = (
    _spec("neurologic", "gcs_eye", "chartevents", (220739,)),
    _spec("neurologic", "gcs_verbal", "chartevents", (223900,)),
    _spec("neurologic", "gcs_motor", "chartevents", (223901,)),
    _spec("neurologic", "pupil_left", "chartevents", (227288,), "categorical"),
    _spec("neurologic", "pupil_right", "chartevents", (227121,), "categorical"),
    _spec("vital", "heart_rate", "chartevents", (220045,)),
    _spec("vital", "sbp", "chartevents", (220050, 220179)),
    _spec("vital", "dbp", "chartevents", (220051, 220180)),
    _spec("vital", "map", "chartevents", (220052, 220181)),
    _spec("vital", "respiratory_rate", "chartevents", (220210,)),
    _spec("vital", "respiratory_rate_spontaneous", "chartevents", (224689,)),
    _spec("vital", "respiratory_rate_total", "chartevents", (224690,)),
    _spec("vital", "spo2", "chartevents", (220277,)),
    _spec("vital", "temperature_f", "chartevents", (223761,)),
    _spec("vital", "temperature_c", "chartevents", (223762,)),
    _spec("respiratory", "fio2", "chartevents", (223835,)),
    _spec("respiratory", "peep", "chartevents", (220339, 224700)),
    _spec("respiratory", "tidal_volume", "chartevents", (224684, 224685, 224686)),
    _spec("respiratory", "ventilator_mode", "chartevents", (223849, 229314), "categorical"),
    _spec("blood_gas", "paco2", "labevents", (50818,)),
    _spec("blood_gas", "pao2", "labevents", (50821,)),
    _spec("blood_gas", "ph", "labevents", (50820,)),
    _spec("coagulation", "aptt", "labevents", (51275, 52923)),
    _spec("coagulation", "inr", "labevents", (51237, 51675)),
    _spec("electrolyte", "bicarbonate", "labevents", (50882, 51739)),
    _spec("electrolyte", "calcium", "labevents", (50893,)),
    _spec("electrolyte", "chloride", "labevents", (50902, 52535)),
    _spec("electrolyte", "magnesium", "labevents", (50960,)),
    _spec("electrolyte", "phosphate", "labevents", (50970,)),
    _spec("electrolyte", "potassium", "labevents", (50971, 52610)),
    _spec("electrolyte", "sodium", "labevents", (50983, 52623)),
    _spec("hematology", "hematocrit", "labevents", (51221, 51638, 51639)),
    _spec("hematology", "hemoglobin", "labevents", (51222, 51640)),
    _spec("hematology", "platelet", "labevents", (51265, 53189)),
    _spec("hematology", "wbc", "labevents", (51300, 51301, 51755, 51756)),
    _spec("hepatic", "albumin", "labevents", (50862, 53085)),
    _spec("hepatic", "alt", "labevents", (50861, 53084)),
    _spec("hepatic", "ast", "labevents", (50878,)),
    _spec("hepatic", "bilirubin_total", "labevents", (50885, 53089)),
    _spec("metabolic", "anion_gap", "labevents", (50868, 52500)),
    _spec("metabolic", "glucose", "labevents", (50931, 52569)),
    _spec("perfusion", "lactate", "labevents", (50813, 52442)),
    _spec("renal", "bun", "labevents", (51006, 52647)),
    _spec("renal", "creatinine", "labevents", (50912, 52546)),
    _spec(
        "renal",
        "urine_output",
        "outputevents",
        (226557, 226558, 226559, 226560, 226561, 226563, 226564, 226565,
         226566, 226567, 226584, 226627, 226631),
    ),
    _spec("sedative", "propofol", "inputevents", (222168,), "treatment"),
    _spec("sedative", "dexmedetomidine", "inputevents", (225150, 229420), "treatment"),
    _spec("sedative", "benzodiazepine", "inputevents", (221668, 221385), "treatment"),
    _spec("opioid", "opioid_any", "inputevents", (221744, 225942, 225972, 221833, 225154), "treatment"),
    _spec("vasopressor", "vasopressor_any", "inputevents", (221906, 221749, 229632, 229631, 229630, 221289, 229617, 221662, 222315), "treatment"),
    _spec("antiepileptic", "antiepileptic_any", "inputevents", (228316, 227689, 227690), "treatment"),
    _spec("osmotherapy", "osmotherapy_any", "inputevents", (225161, 227531, 220988, 220989, 220990, 220991, 220992), "treatment"),
    _spec("transfusion", "transfusion_any", "inputevents", (225168, 220996, 220970, 226369, 227071, 225170), "treatment"),
    _spec("neuromuscular_blockade", "nmb_any", "inputevents", (221555, 229233, 222062), "treatment"),
)


_LOOKUP = {
    (spec.source_table, itemid): spec
    for spec in CONCEPT_SPECS
    for itemid in spec.itemids
}


def lookup_concept(source_table: str, itemid: int) -> ConceptSpec | None:
    return _LOOKUP.get((source_table, int(itemid)))


def _numeric_normalization(concept: str) -> dict[str, object]:
    special: dict[str, dict[str, object]] = {
        "fio2": {
            "handler": "normalize_fio2-v1",
            "accepted_value_range": [20.0, 100.0],
            "lower_inclusive": True,
            "upper_inclusive": True,
            "canonical_units": ["%"],
        },
        "temperature_f": {
            "handler": "normalize_temperature-f-v1",
            "accepted_raw_units": ["F", "FAHRENHEIT"],
            "accepted_value_range": [25.0, 45.0],
            "lower_inclusive": True,
            "upper_inclusive": True,
            "canonical_units": ["°C"],
        },
        "temperature_c": {
            "handler": "normalize_temperature-c-v1",
            "accepted_raw_units": ["C", "CELSIUS"],
            "accepted_value_range": [25.0, 45.0],
            "lower_inclusive": True,
            "upper_inclusive": True,
            "canonical_units": ["°C"],
        },
        "respiratory_rate": {
            "handler": "normalize_respiratory_rate-total-v1",
            "accepted_value_range": [1.0, 80.0],
            "lower_inclusive": True,
            "upper_inclusive": True,
            "canonical_units": ["/min"],
        },
        "respiratory_rate_total": {
            "handler": "normalize_respiratory_rate-total-v1",
            "accepted_value_range": [1.0, 80.0],
            "lower_inclusive": True,
            "upper_inclusive": True,
            "canonical_units": ["/min"],
        },
        "respiratory_rate_spontaneous": {
            "handler": "normalize_respiratory_rate-spontaneous-v1",
            "accepted_value_range": [0.0, 80.0],
            "lower_inclusive": True,
            "upper_inclusive": True,
            "canonical_units": ["/min"],
        },
        "urine_output": {
            "handler": "normalize_urine_output-v1",
            "accepted_value_range": [0.0, None],
            "lower_inclusive": True,
            "upper_inclusive": True,
            "canonical_units": ["mL"],
        },
    }
    if concept in special:
        return special[concept]
    rule = RULES[concept]
    return {
        "handler": "normalize_numeric-v1",
        "accepted_raw_units": sorted(rule.units),
        "canonical_units": [rule.canonical_unit],
        "lower": rule.lower,
        "upper": rule.upper,
        "lower_inclusive": rule.lower_inclusive,
        "upper_inclusive": rule.upper_inclusive,
    }


def _categorical_mapping(concept: str) -> dict[str, str]:
    mapping = (
        PUPIL_RESPONSE_MAP
        if concept in {"pupil_left", "pupil_right"}
        else VENTILATOR_MODE_MAP
    )
    return {key: mapping[key] for key in sorted(mapping)}


def _categorical_normalization(
    concept: str,
    variant: ModelConceptVariant,
) -> dict[str, object]:
    canonical_category = variant.model_concept.removeprefix(f"{concept}::")
    return {
        "handler": "normalize-categorical-to-presence-v2",
        "mapping": _categorical_mapping(concept),
        "canonical_category": canonical_category,
        "model_value_semantics": "presence_one",
        "canonical_units": [],
    }


def _treatment_source_normalization(spec: ConceptSpec) -> dict[str, object]:
    rate_rules = []
    amount_rules = []
    canonical_units: set[str] = set()
    for itemid in sorted(spec.itemids):
        rate = RATE_RULES.get(itemid)
        if rate is not None:
            canonical_units.add(rate.exposure_unit)
            rate_rules.append(
                {
                    "itemid": itemid,
                    "raw_unit": rate.raw_unit,
                    "factor_to_per_hour": rate.factor_to_per_hour,
                    "rate_per_hour_unit": f"{rate.exposure_unit}/hour",
                    "canonical_exposure_unit": rate.exposure_unit,
                }
            )
        for raw_unit, (factor, canonical_unit) in sorted(
            AMOUNT_RULES.get(itemid, {}).items()
        ):
            canonical_units.add(canonical_unit)
            amount_rules.append(
                {
                    "itemid": itemid,
                    "raw_unit": raw_unit,
                    "factor": factor,
                    "canonical_unit": canonical_unit,
                }
            )
    return {
        "handler": "normalize-treatment-source-v1",
        "status_semantics": {
            "continuous_rate_excluded_statuses": ["Bolus", "Rewritten"],
            "discrete_amount_excluded_statuses": ["Rewritten"],
            "non_bolus_positive_rate_is_not_discrete": True,
        },
        "requires_positive_finite_rate": True,
        "requires_positive_finite_amount": True,
        "raw_unit_matching": "strip-case-insensitive",
        "rate_rules": rate_rules,
        "amount_rules": amount_rules,
        "canonical_units": sorted(canonical_units),
    }


def _treatment_normalization(
    spec: ConceptSpec,
    variant: ModelConceptVariant,
) -> dict[str, object]:
    source = _treatment_source_normalization(spec)
    if variant.variant == "rate-update":
        units = sorted(
            {
                f"{RATE_RULES[itemid].exposure_unit}/hour"
                for itemid in spec.itemids
                if itemid in RATE_RULES
            }
        )
        return {
            "handler": "treatment-rate-update-continuous-v1",
            "model_action": variant.variant,
            "model_value_semantics": "positive_finite_rate_per_hour",
            "accepted_value_range": [0.0, None],
            "lower_inclusive": False,
            "canonical_units": units,
            "source_normalization": source,
        }
    return {
        "handler": "treatment-action-presence-v1",
        "model_action": variant.variant,
        "model_value_semantics": "presence_one",
        "canonical_units": [],
        "source_normalization": source,
    }


def _registry_entry(
    spec: ConceptSpec,
    variant: ModelConceptVariant,
) -> dict[str, object]:
    if spec.value_kind == "numeric":
        normalization = {
            **_numeric_normalization(spec.concept),
            "model_value_semantics": "continuous_numeric",
        }
    elif spec.value_kind == "categorical":
        normalization = _categorical_normalization(spec.concept, variant)
    elif spec.value_kind == "treatment":
        normalization = _treatment_normalization(spec, variant)
    else:  # pragma: no cover - the frozen registry is checked by tests
        raise ValueError(f"unsupported frozen registry value kind: {spec.value_kind}")
    effective_time_field = spec.effective_time_field
    if spec.value_kind == "treatment" and variant.variant in {"bolus", "stop"}:
        effective_time_field = "endtime"
    return {
        "domain": spec.domain,
        "source_table": spec.source_table,
        "base_concept": spec.concept,
        "raw_concept": variant.model_concept,
        "itemids": list(sorted(spec.itemids)),
        "effective_time_field": effective_time_field,
        "available_time_field": spec.available_time_field,
        "value_kind": spec.value_kind,
        "is_continuous": variant.is_continuous,
        "normalization": normalization,
    }


def _spec_variants(spec: ConceptSpec) -> tuple[ModelConceptVariant, ...]:
    if spec.value_kind == "treatment":
        raise ValueError("treatment variants require itemid-level agent authority")
    if spec.value_kind == "categorical":
        categories = set(_categorical_mapping(spec.concept).values())
    else:
        categories = set()
    return model_concept_variants(
        concept=spec.concept,
        value_kind=spec.value_kind,  # type: ignore[arg-type]
        categorical_values=categories,
        supports_rate=any(itemid in RATE_RULES for itemid in spec.itemids),
    )


def _treatment_registry_entries() -> list[dict[str, object]]:
    specs_by_itemid = {
        itemid: spec
        for spec in CONCEPT_SPECS
        if spec.source_table == "inputevents"
        for itemid in spec.itemids
    }
    grouped: dict[tuple[str, str], list[object]] = {}
    for row in TREATMENT_AGENT_CONTRACT_ROWS:
        if row.itemid not in specs_by_itemid:
            raise RuntimeError("treatment authority contains an unregistered itemid")
        grouped.setdefault((row.agent_or_product_key, row.action), []).append(row)

    entries: list[dict[str, object]] = []
    for (agent, action), untyped_rows in sorted(grouped.items()):
        rows = list(untyped_rows)
        itemids = sorted({row.itemid for row in rows})
        classes = {row.class_key for row in rows}
        if len(classes) != 1:
            raise RuntimeError("one treatment agent crosses frozen class keys")
        continuous = action in {"bolus", "rate-update"}
        if continuous:
            units = sorted({row.canonical_unit for row in rows})
            if len(units) != 1:
                raise RuntimeError("continuous treatment axis lacks one canonical unit")
            normalization = {
                "handler": f"treatment-{action}-continuous-v2",
                "model_action": action,
                "model_value_semantics": "positive_finite_canonical_quantity",
                "accepted_value_range": [0.0, None],
                "lower_inclusive": False,
                "upper_inclusive": True,
                "canonical_units": units,
                "itemid_rules": [
                    {
                        "itemid": row.itemid,
                        "raw_unit": row.raw_unit,
                        "canonical_unit": row.canonical_unit,
                        "conversion_factor": row.conversion_factor,
                    }
                    for row in sorted(rows, key=lambda value: (value.itemid, value.raw_unit))
                ],
            }
        else:
            normalization = {
                "handler": "treatment-action-presence-v2",
                "model_action": action,
                "model_value_semantics": "presence_one",
                "canonical_units": [],
            }
        entries.append(
            {
                "domain": next(iter(classes)),
                "source_table": "inputevents",
                "base_concept": agent,
                "class_key": next(iter(classes)),
                "raw_concept": f"{agent}::{action}",
                "itemids": itemids,
                "effective_time_field": (
                    "endtime" if action in {"bolus", "stop"} else "starttime"
                ),
                "available_time_field": "storetime",
                "value_kind": "treatment",
                "is_continuous": continuous,
                "normalization": normalization,
            }
        )
    return entries


def _procedure_registry_entries() -> list[dict[str, object]]:
    entries: list[dict[str, object]] = []
    for itemid, (concept, procedure_kind) in sorted(PROCEDURE_CONCEPTS.items()):
        variants = model_concept_variants(
            concept=concept,
            value_kind="procedure",
            procedure_kind=procedure_kind,
        )
        for variant in variants:
            effective_time_field = (
                "endtime"
                if procedure_kind == "continuous" and variant.variant == "stop"
                else "starttime"
            )
            entries.append(
                {
                    "domain": "procedure",
                    "source_table": "procedureevents",
                    "base_concept": concept,
                    "raw_concept": variant.model_concept,
                    "itemids": [itemid],
                    "effective_time_field": effective_time_field,
                    "available_time_field": "storetime",
                    "value_kind": "procedure",
                    "is_continuous": False,
                    "normalization": {
                        "handler": "procedure-action-presence-v1",
                        "procedure_kind": procedure_kind,
                        "model_action": variant.variant,
                        "model_value_semantics": "presence_one",
                        "canonical_units": [],
                    },
                }
            )
    return entries


def feature_data_v4_registry_payload() -> dict[str, object]:
    """Return the deterministic positive registry used by feature-data-v4."""
    sources: dict[str, list[dict[str, object]]] = {
        source: [] for source in FEATURE_DATA_V4_SOURCE_TABLES
    }
    for spec in sorted(CONCEPT_SPECS, key=lambda item: (item.source_table, item.concept)):
        if spec.value_kind == "treatment":
            continue
        sources[spec.source_table].extend(
            _registry_entry(spec, variant) for variant in _spec_variants(spec)
        )
    sources["inputevents"].extend(_treatment_registry_entries())
    sources["procedureevents"].extend(_procedure_registry_entries())
    for source in sources:
        sources[source].sort(key=lambda item: str(item["raw_concept"]))
    return {
        "registry_version": FEATURE_DATA_V4_REGISTRY_VERSION,
        "treatment_agent_contract_version": TREATMENT_AGENT_CONTRACT_VERSION,
        "treatment_agent_contract_sha256": TREATMENT_AGENT_CONTRACT_SHA256,
        "sources": sources,
    }


def _canonical_json_bytes(value: object) -> bytes:
    return (
        json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        + "\n"
    ).encode("utf-8")


FEATURE_DATA_V4_REGISTRY_SHA256 = hashlib.sha256(
    _canonical_json_bytes(feature_data_v4_registry_payload())
).hexdigest()


_FEATURE_DATA_V4_CONCEPTS: Mapping[tuple[str, str], Mapping[str, object]] = {
    (str(entry["source_table"]), str(entry["raw_concept"])): entry
    for entries in feature_data_v4_registry_payload()["sources"].values()  # type: ignore[union-attr]
    for entry in entries
}


def feature_data_v4_concept(
    source_table: str,
    raw_concept: str,
) -> Mapping[str, object] | None:
    return _FEATURE_DATA_V4_CONCEPTS.get((source_table, raw_concept))
