"""Outcome-blind row materialization for the frozen MIMIC event registry."""

from __future__ import annotations

from dataclasses import dataclass, fields
from datetime import datetime
from math import isfinite
from typing import Mapping

from .events import RawEvent, build_categorical_token, build_event_token
from .model_payload import PROCEDURE_CONCEPTS
from .registry import lookup_concept
from .treatment import normalize_administered_amount, normalize_continuous_rate


FORBIDDEN_EXPORT_FIELDS = frozenset(
    {
        "hospital_expire_flag",
        "deathtime",
        "dischtime",
        "outtime",
        "mortality",
        "death",
        "label",
        "target",
    }
)


@dataclass(frozen=True)
class MaterializedEvent:
    subject_id: int
    hadm_id: int
    stay_id: int
    source_table: str
    concept: str
    itemid: int
    event_kind: str
    effective_time: datetime
    available_time: datetime
    visible_time: datetime
    hours_from_icu: float
    bucket: str
    value_num: float | None
    value_text: str | None
    unit: str | None
    linkorderid: int | None
    orderid: int | None
    clock_policy: str = "record_availability"

    @classmethod
    def field_names(cls) -> list[str]:
        return [field.name for field in fields(cls)]


@dataclass(frozen=True)
class RiskSetRecord:
    subject_id: int
    hadm_id: int
    stay_id: int
    landmark_hour: int
    landmark_time: datetime
    period: str

    @classmethod
    def field_names(cls) -> list[str]:
        return [field.name for field in fields(cls)]


def assert_outcome_blind_columns(columns: list[str] | tuple[str, ...]) -> None:
    lowered = {str(column).strip().lower() for column in columns}
    forbidden = sorted(lowered & FORBIDDEN_EXPORT_FIELDS)
    if forbidden:
        raise ValueError(f"forbidden outcome/post-index columns: {', '.join(forbidden)}")


def _dt(value: object) -> datetime | None:
    text = "" if value is None else str(value).strip()
    if not text:
        return None
    try:
        return datetime.fromisoformat(text.replace("Z", "+00:00"))
    except ValueError:
        return None


def _int(value: object) -> int | None:
    text = "" if value is None else str(value).strip()
    if not text:
        return None
    try:
        return int(float(text))
    except (TypeError, ValueError):
        return None


def _float(value: object) -> float | None:
    text = "" if value is None else str(value).strip()
    if not text:
        return None
    try:
        number = float(text)
    except (TypeError, ValueError):
        return None
    return number if isfinite(number) else None


def time_bucket(
    visible_time: datetime, intime: datetime, *, max_hours: int = 48
) -> str | None:
    hours = (visible_time - intime).total_seconds() / 3600.0
    if max_hours not in {48, 50}:
        raise ValueError("max_hours must be 48 or 50")
    if hours < 0 or hours > max_hours:
        return None
    if hours <= 6:
        return "00_06h"
    if hours <= 12:
        return "06_12h"
    if hours <= 24:
        return "12_24h"
    if hours <= 48:
        return "24_48h"
    return "48_50h"


def _base_values(row: Mapping[str, object]) -> tuple[int, int, int, datetime] | None:
    subject_id = _int(row.get("subject_id"))
    hadm_id = _int(row.get("hadm_id"))
    stay_id = _int(row.get("stay_id"))
    intime = _dt(row.get("intime"))
    if None in {subject_id, hadm_id, stay_id, intime}:
        return None
    return subject_id, hadm_id, stay_id, intime  # type: ignore[return-value]


def _event(
    base: tuple[int, int, int, datetime],
    *,
    source_table: str,
    concept: str,
    itemid: int,
    event_kind: str,
    effective_time: datetime,
    available_time: datetime,
    visible_time: datetime,
    value_num: float | None,
    value_text: str | None,
    unit: str | None,
    linkorderid: int | None,
    orderid: int | None,
    clock_policy: str = "record_availability",
    max_hours: int = 48,
) -> MaterializedEvent | None:
    subject_id, hadm_id, stay_id, intime = base
    bucket = time_bucket(visible_time, intime, max_hours=max_hours)
    if bucket is None:
        return None
    return MaterializedEvent(
        subject_id=subject_id,
        hadm_id=hadm_id,
        stay_id=stay_id,
        source_table=source_table,
        concept=concept,
        itemid=itemid,
        event_kind=event_kind,
        effective_time=effective_time,
        available_time=available_time,
        visible_time=visible_time,
        hours_from_icu=(visible_time - intime).total_seconds() / 3600.0,
        bucket=bucket,
        value_num=value_num,
        value_text=value_text,
        unit=unit,
        linkorderid=linkorderid,
        orderid=orderid,
        clock_policy=clock_policy,
    )


def build_observation_event(
    row: Mapping[str, object], *, max_hours: int = 48
) -> tuple[MaterializedEvent | None, str | None]:
    base = _base_values(row)
    if base is None:
        return None, "missing_identity_or_intime"
    source_table = str(row.get("source_table") or "").strip()
    itemid = _int(row.get("itemid"))
    if itemid is None:
        return None, "missing_itemid"
    spec = lookup_concept(source_table, itemid)
    if spec is None or spec.value_kind == "treatment":
        return None, "unregistered_itemid"
    effective = _dt(row.get("effective_time"))
    available = _dt(row.get("available_time"))
    if effective is None or available is None:
        return None, "missing_required_time"
    first_visible = max(effective, available)
    if time_bucket(first_visible, base[3], max_hours=max_hours) is None:
        return None, f"outside_0_{max_hours}h"
    raw_value: object = row.get("value") if spec.value_kind == "categorical" else row.get("valuenum")
    raw = RawEvent(
        source_table=source_table,
        concept=spec.concept,
        itemid=itemid,
        effective_time=effective,
        available_time=available,
        value=raw_value,
        unit=str(row.get("valueuom") or ""),
    )
    horizon = base[3].replace()  # keep timezone/precision unchanged
    from datetime import timedelta

    horizon += timedelta(hours=max_hours)
    if spec.value_kind == "categorical":
        token = build_categorical_token(raw, landmark=horizon)
        if token is None:
            return None, "invalid_categorical_value"
        result = _event(
            base,
            source_table=source_table,
            concept=spec.concept,
            itemid=itemid,
            event_kind="observation",
            effective_time=effective,
            available_time=available,
            visible_time=token.visible_time,
            value_num=None,
            value_text=token.value,
            unit=None,
            linkorderid=None,
            orderid=None,
            max_hours=max_hours,
        )
    else:
        token = build_event_token(raw, landmark=horizon)
        if token is None:
            return None, "invalid_numeric_value_or_unit"
        result = _event(
            base,
            source_table=source_table,
            concept=spec.concept,
            itemid=itemid,
            event_kind="observation",
            effective_time=effective,
            available_time=available,
            visible_time=token.visible_time,
            value_num=token.value,
            value_text=None,
            unit=token.unit,
            linkorderid=None,
            orderid=None,
            max_hours=max_hours,
        )
    return (result, None) if result is not None else (None, f"outside_0_{max_hours}h")


def _rate_unit(exposure_unit: str) -> str:
    return f"{exposure_unit}/hour"


def build_treatment_events(
    row: Mapping[str, object], *, max_hours: int = 48
) -> tuple[list[MaterializedEvent], str | None]:
    base = _base_values(row)
    if base is None:
        return [], "missing_identity_or_intime"
    itemid = _int(row.get("itemid"))
    if itemid is None:
        return [], "missing_itemid"
    spec = lookup_concept("inputevents", itemid)
    if spec is None or spec.value_kind != "treatment":
        return [], "unregistered_itemid"
    start = _dt(row.get("starttime"))
    end = _dt(row.get("endtime"))
    store = _dt(row.get("storetime"))
    if start is None or end is None or store is None:
        return [], "missing_required_time"
    if end < start:
        return [], "end_before_start"
    status = str(row.get("statusdescription") or "").strip()
    if status == "Rewritten":
        return [], "rewritten_order"
    rate = _float(row.get("rate"))
    amount = _float(row.get("amount"))
    linkorderid = _int(row.get("linkorderid"))
    orderid = _int(row.get("orderid"))
    normalized_rate = normalize_continuous_rate(
        itemid, status, rate, str(row.get("rateuom") or "")
    )
    events: list[MaterializedEvent] = []
    # Left-truncate an already visible pre-ICU infusion at index-ICU entry.
    visible_start = max(start, store, base[3])
    visible_stop = max(end, store, base[3])
    if normalized_rate is not None and visible_stop > visible_start:
        start_event = _event(
            base,
            source_table="inputevents",
            concept=spec.concept,
            itemid=itemid,
            event_kind="treatment_rate",
            effective_time=start,
            available_time=store,
            visible_time=visible_start,
            value_num=normalized_rate.rate_per_hour,
            value_text=None,
            unit=_rate_unit(normalized_rate.exposure_unit),
            linkorderid=linkorderid,
            orderid=orderid,
            max_hours=max_hours,
        )
        stop_event = _event(
            base,
            source_table="inputevents",
            concept=spec.concept,
            itemid=itemid,
            event_kind="treatment_stop",
            effective_time=end,
            available_time=store,
            visible_time=visible_stop,
            value_num=0.0,
            value_text=None,
            unit=_rate_unit(normalized_rate.exposure_unit),
            linkorderid=linkorderid,
            orderid=orderid,
            max_hours=max_hours,
        )
        events.extend(event for event in (start_event, stop_event) if event is not None)
        return (events, None) if events else ([], f"outside_0_{max_hours}h")

    normalized_amount = normalize_administered_amount(
        itemid, amount, str(row.get("amountuom") or "")
    )
    if rate is not None and rate > 0 and status != "Bolus":
        start_event = _event(
            base,
            source_table="inputevents",
            concept=spec.concept,
            itemid=itemid,
            event_kind="treatment_start_unquantified",
            effective_time=start,
            available_time=store,
            visible_time=visible_start,
            value_num=None,
            value_text=status or None,
            unit=None,
            linkorderid=linkorderid,
            orderid=orderid,
            max_hours=max_hours,
        )
        stop_event = _event(
            base,
            source_table="inputevents",
            concept=spec.concept,
            itemid=itemid,
            event_kind="treatment_stop",
            effective_time=end,
            available_time=store,
            visible_time=visible_stop,
            value_num=0.0,
            value_text=status or None,
            unit=None,
            linkorderid=linkorderid,
            orderid=orderid,
            max_hours=max_hours,
        )
        events.extend(event for event in (start_event, stop_event) if event is not None)
        if normalized_amount is not None:
            admin_event = _event(
                base,
                source_table="inputevents",
                concept=spec.concept,
                itemid=itemid,
                event_kind="treatment_admin",
                effective_time=end,
                available_time=store,
                visible_time=visible_stop,
                value_num=normalized_amount.amount,
                value_text=status or None,
                unit=normalized_amount.unit,
                linkorderid=linkorderid,
                orderid=orderid,
                max_hours=max_hours,
            )
            if admin_event is not None:
                events.append(admin_event)
        return (events, None) if events else ([], f"outside_0_{max_hours}h")

    kind = "treatment_dose" if status == "Bolus" or rate is None or rate <= 0 else "treatment_admin"
    if normalized_amount is None:
        kind = "treatment_admin_unquantified"
    event = _event(
        base,
        source_table="inputevents",
        concept=spec.concept,
        itemid=itemid,
        event_kind=kind,
        effective_time=end,
        available_time=store,
        visible_time=visible_stop,
        value_num=None if normalized_amount is None else normalized_amount.amount,
        value_text=status or None,
        unit=None if normalized_amount is None else normalized_amount.unit,
        linkorderid=linkorderid,
        orderid=orderid,
        max_hours=max_hours,
    )
    return ([event], None) if event is not None else ([], f"outside_0_{max_hours}h")


def build_procedure_events(
    row: Mapping[str, object], *, max_hours: int = 48
) -> tuple[list[MaterializedEvent], str | None]:
    """Decompose procedure orders using the prespecified clinical-order clock."""
    base = _base_values(row)
    if base is None:
        return [], "missing_identity_or_intime"
    itemid = _int(row.get("itemid"))
    if itemid is None:
        return [], "missing_itemid"
    definition = PROCEDURE_CONCEPTS.get(itemid)
    if definition is None:
        return [], "unregistered_procedure_itemid"
    start = _dt(row.get("starttime"))
    end = _dt(row.get("endtime"))
    store = _dt(row.get("storetime"))
    if start is None or end is None or store is None:
        return [], "missing_required_time"
    if end < start:
        return [], "end_before_start"
    status = str(row.get("statusdescription") or "").strip()
    if status == "Rewritten":
        return [], "rewritten_order"
    concept, procedure_kind = definition
    linkorderid = _int(row.get("linkorderid"))
    orderid = _int(row.get("orderid"))
    if procedure_kind == "continuous":
        start_event = _event(
            base,
            source_table="procedureevents",
            concept=concept,
            itemid=itemid,
            event_kind="invasive_ventilation_start",
            effective_time=start,
            available_time=store,
            visible_time=max(start, base[3]),
            value_num=None,
            value_text=None,
            unit=None,
            linkorderid=linkorderid,
            orderid=orderid,
            clock_policy="clinical_order_time",
            max_hours=max_hours,
        )
        stop_event = _event(
            base,
            source_table="procedureevents",
            concept=concept,
            itemid=itemid,
            event_kind="invasive_ventilation_stop",
            effective_time=end,
            available_time=store,
            visible_time=max(end, base[3]),
            value_num=0.0,
            value_text=None,
            unit=None,
            linkorderid=linkorderid,
            orderid=orderid,
            clock_policy="clinical_order_time",
            max_hours=max_hours,
        )
        events = [event for event in (start_event, stop_event) if event is not None]
    else:
        event = _event(
            base,
            source_table="procedureevents",
            concept=concept,
            itemid=itemid,
            event_kind=concept,
            effective_time=start,
            available_time=store,
            visible_time=max(start, base[3]),
            value_num=None,
            value_text=None,
            unit=None,
            linkorderid=linkorderid,
            orderid=orderid,
            clock_policy="clinical_order_time",
            max_hours=max_hours,
        )
        events = [] if event is None else [event]
    return (events, None) if events else ([], f"outside_0_{max_hours}h")
