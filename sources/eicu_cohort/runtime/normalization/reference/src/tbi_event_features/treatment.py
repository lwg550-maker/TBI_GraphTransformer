"""Drug-specific continuous-rate contracts and visible exposure integration."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from math import isfinite
from numbers import Real

from .contracts import ContractError
from .treatment_contract import TREATMENT_AGENT_CONTRACT_ROWS


@dataclass(frozen=True)
class RateRule:
    raw_unit: str
    factor_to_per_hour: float
    exposure_unit: str


@dataclass(frozen=True)
class NormalizedRate:
    rate_per_hour: float
    exposure_unit: str


@dataclass(frozen=True)
class InputSegment:
    itemid: int
    linkorderid: int | None
    orderid: int | None
    starttime: datetime | None
    endtime: datetime | None
    storetime: datetime | None
    statusdescription: str | None
    rate: float | None
    rateuom: str | None


@dataclass(frozen=True)
class RateExposure:
    itemid: int
    linkorderid: int | None
    exposure: float
    exposure_unit: str


@dataclass(frozen=True)
class DiscreteInput:
    itemid: int
    starttime: datetime | None
    endtime: datetime | None
    storetime: datetime | None
    statusdescription: str | None
    rate: float | None
    amount: float | None
    amountuom: str | None


@dataclass(frozen=True)
class NormalizedAmount:
    amount: float
    unit: str


@dataclass(frozen=True)
class DiscreteAmountTotal:
    itemid: int
    amount: float
    unit: str


RATE_RULES: dict[int, RateRule] = {
    row.itemid: RateRule(
        row.raw_unit,
        float(row.conversion_factor),
        row.canonical_unit.removesuffix("/hour"),
    )
    for row in TREATMENT_AGENT_CONTRACT_ROWS
    if row.action == "rate-update"
}


AMOUNT_RULES: dict[int, dict[str, tuple[float, str]]] = {}
for _row in TREATMENT_AGENT_CONTRACT_ROWS:
    if _row.action == "bolus":
        AMOUNT_RULES.setdefault(_row.itemid, {})[_row.raw_unit] = (
            float(_row.conversion_factor),
            _row.canonical_unit,
        )


def normalize_continuous_rate(
    itemid: int,
    statusdescription: str | None,
    rate: Real | None,
    rateuom: str | None,
) -> NormalizedRate | None:
    if (statusdescription or "").strip() in {"Bolus", "Rewritten"}:
        return None
    rule = RATE_RULES.get(int(itemid))
    if rule is None or (rateuom or "").strip().lower() != rule.raw_unit.lower():
        return None
    if rate is None or isinstance(rate, bool):
        return None
    try:
        numeric = float(rate)
    except (TypeError, ValueError):
        return None
    if not isfinite(numeric) or numeric <= 0:
        return None
    return NormalizedRate(numeric * rule.factor_to_per_hour, rule.exposure_unit)


def normalize_discrete_amount(
    itemid: int,
    statusdescription: str | None,
    rate: Real | None,
    amount: Real | None,
    amountuom: str | None,
) -> NormalizedAmount | None:
    status = (statusdescription or "").strip()
    if status == "Rewritten":
        return None
    numeric_rate: float | None
    try:
        numeric_rate = None if rate is None else float(rate)
    except (TypeError, ValueError):
        numeric_rate = None
    if status != "Bolus" and numeric_rate is not None and numeric_rate > 0:
        return None
    return normalize_administered_amount(itemid, amount, amountuom)


def normalize_administered_amount(
    itemid: int,
    amount: Real | None,
    amountuom: str | None,
) -> NormalizedAmount | None:
    """Normalize a completed administration irrespective of rate coding.

    This is intentionally separate from ``normalize_discrete_amount``.  A
    non-whitelisted infusion can have a valid completed total even though its
    instantaneous rate must not be interpreted as a continuous exposure.
    """
    rules = AMOUNT_RULES.get(int(itemid))
    unit_rule = None if rules is None else rules.get((amountuom or "").strip().lower())
    if unit_rule is None or amount is None or isinstance(amount, bool):
        return None
    try:
        numeric_amount = float(amount)
    except (TypeError, ValueError):
        return None
    if not isfinite(numeric_amount) or numeric_amount <= 0:
        return None
    factor, canonical_unit = unit_rule
    return NormalizedAmount(numeric_amount * factor, canonical_unit)


def sum_visible_discrete_amounts(
    events: list[DiscreteInput], *, landmark: datetime
) -> list[DiscreteAmountTotal]:
    """Sum item-specific doses only after the total dose is fully visible."""
    totals: dict[tuple[int, str], float] = {}
    for event in events:
        normalized = normalize_discrete_amount(
            event.itemid,
            event.statusdescription,
            event.rate,
            event.amount,
            event.amountuom,
        )
        if normalized is None:
            continue
        if event.starttime is None or event.endtime is None or event.storetime is None:
            raise ContractError("starttime, endtime, and storetime are required")
        if event.endtime < event.starttime:
            raise ContractError("endtime precedes starttime")
        if max(event.endtime, event.storetime) > landmark:
            continue
        key = (event.itemid, normalized.unit)
        totals[key] = totals.get(key, 0.0) + normalized.amount
    return [
        DiscreteAmountTotal(itemid=itemid, amount=amount, unit=unit)
        for (itemid, unit), amount in sorted(totals.items())
    ]


@dataclass(frozen=True)
class _VisibleSegment:
    itemid: int
    linkorderid: int | None
    orderid: int | None
    start: datetime
    stop: datetime
    rate_per_hour: float
    exposure_unit: str


def _visible_segment(segment: InputSegment, landmark: datetime) -> _VisibleSegment | None:
    normalized = normalize_continuous_rate(
        segment.itemid,
        segment.statusdescription,
        segment.rate,
        segment.rateuom,
    )
    if normalized is None:
        return None
    if segment.starttime is None or segment.endtime is None or segment.storetime is None:
        raise ContractError("starttime, endtime, and storetime are required")
    if segment.endtime < segment.starttime:
        raise ContractError("endtime precedes starttime")
    start = max(segment.starttime, segment.storetime)
    stop = min(max(segment.endtime, segment.storetime), landmark)
    if stop <= start or start >= landmark:
        return None
    return _VisibleSegment(
        itemid=segment.itemid,
        linkorderid=segment.linkorderid,
        orderid=segment.orderid,
        start=start,
        stop=stop,
        rate_per_hour=normalized.rate_per_hour,
        exposure_unit=normalized.exposure_unit,
    )


def integrate_rate_exposures(
    segments: list[InputSegment], *, landmark: datetime
) -> list[RateExposure]:
    """Integrate visible intensity, with the last visible update winning overlaps.

    Integration is performed within itemid. Across overlapping orders for the
    same drug, the last visible update wins. Different drugs are never combined
    or converted to an assumed equivalent dose.
    """
    grouped: dict[int, list[_VisibleSegment]] = {}
    for segment in segments:
        visible = _visible_segment(segment, landmark)
        if visible is None:
            continue
        grouped.setdefault(visible.itemid, []).append(visible)

    result: list[RateExposure] = []
    for itemid, group in sorted(grouped.items()):
        boundaries = sorted({point for row in group for point in (row.start, row.stop)})
        total = 0.0
        for left, right in zip(boundaries, boundaries[1:]):
            if right <= left:
                continue
            active = [row for row in group if row.start <= left < row.stop]
            if not active:
                continue
            chosen = max(
                active,
                key=lambda row: (
                    row.start,
                    -1 if row.orderid is None else row.orderid,
                    row.stop,
                    row.rate_per_hour,
                ),
            )
            total += chosen.rate_per_hour * (right - left).total_seconds() / 3600.0
        if total > 0:
            linkorders = {row.linkorderid for row in group}
            result.append(
                RateExposure(
                    itemid=itemid,
                    linkorderid=next(iter(linkorders)) if len(linkorders) == 1 else None,
                    exposure=total,
                    exposure_unit=group[0].exposure_unit,
                )
            )
    return result
