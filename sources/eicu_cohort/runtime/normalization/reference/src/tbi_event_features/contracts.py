"""Frozen time, value, risk-set, and treatment contracts.

This module deliberately contains no outcome labels, model fitting, or
data-dependent threshold selection.
"""

from __future__ import annotations

from datetime import datetime
from math import isfinite
from numbers import Real


class ContractError(ValueError):
    """Raised when a record cannot satisfy a frozen data contract."""


def _finite_float(value: Real | None) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    return result if isfinite(result) else None


def visible_time(effective: datetime | None, available: datetime | None) -> datetime:
    """Return the first time a completed, recorded event may enter a prefix."""
    if effective is None or available is None:
        raise ContractError("effective_time and available_time are both required")
    return max(effective, available)


def visible_by_landmark(
    effective: datetime | None,
    available: datetime | None,
    landmark: datetime,
) -> bool:
    return visible_time(effective, available) <= landmark


def in_strict_risk_set(
    index_icu_outtime: datetime | None,
    deathtime: datetime | None,
    landmark: datetime,
) -> bool:
    """Alive and still in the index ICU strictly after the landmark."""
    if index_icu_outtime is None or index_icu_outtime <= landmark:
        return False
    return deathtime is None or deathtime > landmark


def normalize_age(age: Real | None) -> float | None:
    value = _finite_float(age)
    if value is None or value < 18:
        return None
    return min(value, 89.0)


def normalize_fio2(value: Real | None) -> float | None:
    """Normalize unambiguous FiO2 values to percentage points."""
    raw = _finite_float(value)
    if raw is None:
        return None
    if 0.20 <= raw <= 1.00:
        return raw * 100.0
    if 20.0 <= raw <= 100.0:
        return raw
    return None


def normalize_temperature(value: Real | None, unit: str) -> float | None:
    raw = _finite_float(value)
    if raw is None:
        return None
    normalized_unit = unit.strip().upper().replace("°", "")
    if normalized_unit in {"F", "FAHRENHEIT"}:
        if not 77.0 <= raw <= 113.0:
            return None
        return (raw - 32.0) * 5.0 / 9.0
    if normalized_unit in {"C", "CELSIUS"}:
        return raw if 25.0 <= raw <= 45.0 else None
    return None


def normalize_respiratory_rate(
    value: Real | None, *, spontaneous: bool
) -> float | None:
    raw = _finite_float(value)
    if raw is None:
        return None
    lower = 0.0 if spontaneous else 1.0
    return raw if lower <= raw <= 80.0 else None


def include_urine_item(itemid: int) -> bool:
    return int(itemid) not in {227488, 227489}


def classify_input_event(status: str | None, rate: Real | None) -> str:
    normalized_status = (status or "").strip()
    if normalized_status == "Rewritten":
        return "excluded"
    numeric_rate = _finite_float(rate)
    if normalized_status == "Bolus" or numeric_rate is None or numeric_rate <= 0:
        return "discrete"
    return "continuous"


def continuous_active_at(
    *,
    start: datetime | None,
    end: datetime | None,
    store: datetime | None,
    landmark: datetime,
    status: str | None,
    rate: Real | None,
) -> bool:
    """Evaluate a continuous segment using only times visible by landmark."""
    if classify_input_event(status, rate) != "continuous":
        return False
    if start is None or end is None or store is None:
        raise ContractError("starttime, endtime, and storetime are required")
    visible_start = max(start, store)
    visible_stop = max(end, store)
    if visible_stop < visible_start:
        raise ContractError("visible stop precedes visible start")
    return visible_start <= landmark < visible_stop
