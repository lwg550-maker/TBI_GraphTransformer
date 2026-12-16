"""Outcome-blind numeric unit and hard-bound contracts."""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite
from numbers import Real


@dataclass(frozen=True)
class NormalizedValue:
    value: float
    unit: str


@dataclass(frozen=True)
class NumericRule:
    units: frozenset[str]
    canonical_unit: str
    lower: float
    upper: float
    lower_inclusive: bool = False
    upper_inclusive: bool = True


def _units(*values: str | None) -> frozenset[str]:
    return frozenset((value or "").strip().lower() for value in values)


RULES: dict[str, NumericRule] = {
    "gcs_eye": NumericRule(_units(None), "score", 1, 4, True, True),
    "gcs_verbal": NumericRule(_units(None), "score", 1, 5, True, True),
    "gcs_motor": NumericRule(_units(None), "score", 1, 6, True, True),
    "heart_rate": NumericRule(_units("bpm"), "bpm", 0, 300, False, False),
    "sbp": NumericRule(_units("mmHg"), "mmHg", 0, 400, False, False),
    "dbp": NumericRule(_units("mmHg"), "mmHg", 0, 300, False, False),
    "map": NumericRule(_units("mmHg"), "mmHg", 0, 300, False, False),
    "respiratory_rate": NumericRule(_units("insp/min"), "/min", 0, 70, False, False),
    "respiratory_rate_total": NumericRule(_units("insp/min"), "/min", 0, 70, False, False),
    "respiratory_rate_spontaneous": NumericRule(_units("insp/min"), "/min", 0, 80, True, True),
    "spo2": NumericRule(_units("%"), "%", 0, 100, False, True),
    "peep": NumericRule(_units("cmH2O"), "cmH2O", 0, 40, True, True),
    "tidal_volume": NumericRule(_units("mL"), "mL", 20, 2000, True, True),
    "paco2": NumericRule(_units("mm Hg"), "mmHg", 5, 250, True, True),
    "pao2": NumericRule(_units("mm Hg"), "mmHg", 5, 800, True, True),
    "ph": NumericRule(_units("units"), "pH", 6.5, 8.0, True, True),
    "aptt": NumericRule(_units("sec"), "s", 0, 500, False, True),
    "inr": NumericRule(_units(None), "ratio", 0, 50, False, True),
    "bicarbonate": NumericRule(_units("mEq/L"), "mEq/L", 0, 10000, False, True),
    "calcium": NumericRule(_units("mg/dL"), "mg/dL", 0, 10000, False, True),
    "chloride": NumericRule(_units("mEq/L"), "mEq/L", 0, 10000, False, True),
    "magnesium": NumericRule(_units("mg/dL"), "mg/dL", 0, 10000, False, True),
    "phosphate": NumericRule(_units("mg/dL"), "mg/dL", 0, 10000, False, True),
    "potassium": NumericRule(_units("mEq/L"), "mEq/L", 0, 30, False, True),
    "sodium": NumericRule(_units("mEq/L"), "mEq/L", 0, 200, False, True),
    "hematocrit": NumericRule(_units("%"), "%", 0, 10000, False, True),
    "hemoglobin": NumericRule(_units("g/dL"), "g/dL", 0, 10000, False, True),
    "platelet": NumericRule(_units("K/uL"), "K/uL", 0, 10000, False, True),
    "wbc": NumericRule(_units("K/uL"), "K/uL", 0, 10000, False, True),
    "albumin": NumericRule(_units("g/dL"), "g/dL", 0, 10, False, True),
    "alt": NumericRule(_units("IU/L"), "IU/L", 0, 100000, False, True),
    "ast": NumericRule(_units("IU/L"), "IU/L", 0, 100000, False, True),
    "bilirubin_total": NumericRule(_units("mg/dL"), "mg/dL", 0, 10000, False, True),
    "anion_gap": NumericRule(_units("mEq/L"), "mEq/L", -10000, 10000, True, True),
    "glucose": NumericRule(_units("mg/dL"), "mg/dL", 0, 10000, False, True),
    "lactate": NumericRule(_units("mmol/L"), "mmol/L", 0, 1000, False, True),
    "bun": NumericRule(_units("mg/dL"), "mg/dL", 0, 300, False, True),
    "creatinine": NumericRule(_units("mg/dL"), "mg/dL", 0, 150, False, True),
}


def normalize_numeric(
    concept: str, value: Real | None, unit: str | None
) -> NormalizedValue | None:
    rule = RULES.get(concept)
    if rule is None or value is None or isinstance(value, bool):
        return None
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return None
    if not isfinite(numeric):
        return None
    normalized_unit = (unit or "").strip().lower()
    if normalized_unit not in rule.units:
        return None
    lower_ok = numeric >= rule.lower if rule.lower_inclusive else numeric > rule.lower
    upper_ok = numeric <= rule.upper if rule.upper_inclusive else numeric < rule.upper
    if not (lower_ok and upper_ok):
        return None
    return NormalizedValue(numeric, rule.canonical_unit)
