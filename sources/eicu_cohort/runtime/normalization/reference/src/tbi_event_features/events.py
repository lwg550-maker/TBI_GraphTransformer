"""Outcome-blind conversion of raw observations into landmark event tokens."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from math import isfinite
from typing import Iterable

from .contracts import (
    ContractError,
    include_urine_item,
    normalize_fio2,
    normalize_respiratory_rate,
    normalize_temperature,
    visible_time,
)
from .categorical import normalize_pupil_response, normalize_ventilator_mode
from .numeric import normalize_numeric


@dataclass(frozen=True)
class RawEvent:
    source_table: str
    concept: str
    itemid: int
    effective_time: datetime | None
    available_time: datetime | None
    value: float | int | str | None
    unit: str
    linkorderid: int | None = None
    orderid: int | None = None
    starttime: datetime | None = None
    endtime: datetime | None = None
    statusdescription: str | None = None
    rate: float | None = None
    amount: float | None = None


@dataclass(frozen=True)
class EventToken:
    visible_time: datetime
    source_table: str
    concept: str
    itemid: int
    value: float
    unit: str
    linkorderid: int | None
    orderid: int | None
    starttime: datetime | None
    endtime: datetime | None
    statusdescription: str | None
    rate: float | None
    amount: float | None


@dataclass(frozen=True)
class CategoricalEventToken:
    visible_time: datetime
    source_table: str
    concept: str
    itemid: int
    value: str


def _finite(value: float | int | None) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return None
    return numeric if isfinite(numeric) else None


def _normalize(event: RawEvent) -> tuple[float, str] | None:
    if event.concept == "fio2":
        value = normalize_fio2(event.value)
        return None if value is None else (value, "%")
    if event.concept == "temperature_f":
        value = normalize_temperature(event.value, "F")
        return None if value is None else (value, "°C")
    if event.concept == "temperature_c":
        value = normalize_temperature(event.value, "C")
        return None if value is None else (value, "°C")
    if event.concept == "respiratory_rate_spontaneous":
        value = normalize_respiratory_rate(event.value, spontaneous=True)
        return None if value is None else (value, "/min")
    if event.concept in {"respiratory_rate", "respiratory_rate_total"}:
        value = normalize_respiratory_rate(event.value, spontaneous=False)
        return None if value is None else (value, "/min")
    if event.concept == "urine_output":
        if not include_urine_item(event.itemid):
            return None
        value = _finite(event.value)
        return None if value is None or value < 0 else (value, "mL")
    normalized = normalize_numeric(event.concept, event.value, event.unit)
    return None if normalized is None else (normalized.value, normalized.unit)


def build_event_token(event: RawEvent, *, landmark: datetime) -> EventToken | None:
    """Build one token, returning None for invisible or contract-invalid rows."""
    try:
        first_visible = visible_time(event.effective_time, event.available_time)
    except ContractError:
        return None
    if first_visible > landmark:
        return None
    normalized = _normalize(event)
    if normalized is None:
        return None
    value, unit = normalized
    return EventToken(
        visible_time=first_visible,
        source_table=event.source_table,
        concept=event.concept,
        itemid=event.itemid,
        value=value,
        unit=unit,
        linkorderid=event.linkorderid,
        orderid=event.orderid,
        starttime=event.starttime,
        endtime=event.endtime,
        statusdescription=event.statusdescription,
        rate=event.rate,
        amount=event.amount,
    )


def build_categorical_token(
    event: RawEvent, *, landmark: datetime
) -> CategoricalEventToken | None:
    """Build a token only for a value in a frozen categorical dictionary."""
    try:
        first_visible = visible_time(event.effective_time, event.available_time)
    except ContractError:
        return None
    if first_visible > landmark or not isinstance(event.value, str):
        return None
    if event.concept in {"pupil_left", "pupil_right"}:
        value = normalize_pupil_response(event.value)
    elif event.concept == "ventilator_mode":
        value = normalize_ventilator_mode(event.value)
    else:
        return None
    if value is None:
        return None
    return CategoricalEventToken(
        visible_time=first_visible,
        source_table=event.source_table,
        concept=event.concept,
        itemid=event.itemid,
        value=value,
    )


def _none_last(value: object | None) -> tuple[bool, object]:
    return (value is None, "" if value is None else value)


def _sort_key(token: EventToken) -> tuple:
    return (
        token.visible_time,
        token.source_table,
        token.itemid,
        _none_last(token.linkorderid),
        _none_last(token.orderid),
        _none_last(token.starttime),
        _none_last(token.endtime),
        _none_last(token.statusdescription),
        _none_last(token.rate),
        _none_last(token.amount),
        token.concept,
        token.value,
        token.unit,
    )


def prepare_event_tokens(
    events: Iterable[RawEvent], *, landmark: datetime
) -> list[EventToken]:
    """Normalize, exact-deduplicate, and deterministically order visible events."""
    unique: set[EventToken] = set()
    for event in events:
        token = build_event_token(event, landmark=landmark)
        if token is not None:
            unique.add(token)
    return sorted(unique, key=_sort_key)
