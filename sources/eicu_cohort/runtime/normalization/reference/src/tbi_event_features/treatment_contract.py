"""Frozen itemid-level treatment agent/product authority.

The CSV is the sole semantic authority.  Legacy amount/rate tables are only
accepted when they are exact mechanical projections of these rows.
"""

from __future__ import annotations

import csv
import hashlib
import math
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Mapping


TREATMENT_AGENT_CONTRACT_VERSION = "treatment-agent-contract-v1"
_FIELDS = (
    "itemid",
    "class_key",
    "agent_or_product_key",
    "action",
    "raw_unit",
    "canonical_unit",
    "conversion_factor",
    "continuous_allowed",
    "exclusion_reason",
)
_PRESENCE_ACTIONS = frozenset({"start", "stop", "admin_unquantified"})
_CONTINUOUS_ACTIONS = frozenset({"bolus", "rate-update"})
_PHYSICAL_QUANTITY_BY_UNIT = {
    "g": "mass",
    "mg": "mass",
    "mcg": "mass",
    "mL": "volume",
    "units": "biological_activity",
    "mg/kg": "mass_per_body_mass",
    "mcg/kg": "mass_per_body_mass",
    "g/hour": "mass_rate",
    "mg/hour": "mass_rate",
    "mcg/hour": "mass_rate",
    "mL/hour": "volume_rate",
    "units/hour": "biological_activity_rate",
    "mg/kg/hour": "mass_per_body_mass_rate",
    "mcg/kg/hour": "mass_per_body_mass_rate",
}
_CONTRACT_PATH = (
    Path(__file__).parents[2] / "contracts" / "TREATMENT_AGENT_CONTRACTS.csv"
)


@dataclass(frozen=True, slots=True)
class TreatmentAgentContractRow:
    itemid: int
    class_key: str
    agent_or_product_key: str
    action: str
    raw_unit: str
    canonical_unit: str
    conversion_factor: float | None
    continuous_allowed: bool
    exclusion_reason: str
    physical_quantity: str


def _load_contract(path: Path) -> tuple[TreatmentAgentContractRow, ...]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        if tuple(reader.fieldnames or ()) != _FIELDS:
            raise RuntimeError("treatment agent contract fields are not frozen")
        raw_rows = list(reader)
    if not raw_rows:
        raise RuntimeError("treatment agent contract must not be empty")

    rows: list[TreatmentAgentContractRow] = []
    identities: set[tuple[int, str, str]] = set()
    item_authority: dict[int, tuple[str, str]] = {}
    for line_number, raw in enumerate(raw_rows, 2):
        try:
            itemid = int(raw["itemid"])
        except (TypeError, ValueError) as exc:
            raise RuntimeError(
                f"treatment agent contract itemid is malformed at line {line_number}"
            ) from exc
        if str(itemid) != raw["itemid"] or itemid <= 0:
            raise RuntimeError("treatment agent contract itemid must be an exact integer")
        class_key = raw["class_key"]
        agent = raw["agent_or_product_key"]
        action = raw["action"]
        raw_unit = raw["raw_unit"]
        canonical_unit = raw["canonical_unit"]
        exclusion_reason = raw["exclusion_reason"]
        if not class_key or not agent or agent.endswith("_any"):
            raise RuntimeError("treatment agent contract requires a real agent/product key")
        if action not in _PRESENCE_ACTIONS | _CONTINUOUS_ACTIONS:
            raise RuntimeError("treatment agent contract action is not frozen")
        authority = (class_key, agent)
        if item_authority.setdefault(itemid, authority) != authority:
            raise RuntimeError("one treatment itemid maps to multiple agents/products")
        identity = (itemid, action, raw_unit)
        if identity in identities:
            raise RuntimeError("duplicate treatment agent contract row")
        identities.add(identity)

        continuous_text = raw["continuous_allowed"]
        if continuous_text not in {"true", "false"}:
            raise RuntimeError("treatment continuous_allowed must be exact boolean text")
        continuous_allowed = continuous_text == "true"
        factor_text = raw["conversion_factor"]
        if action in _PRESENCE_ACTIONS:
            if (
                continuous_allowed
                or raw_unit
                or canonical_unit
                or factor_text
                or not exclusion_reason
            ):
                raise RuntimeError("presence treatment action carries continuous semantics")
            factor = None
            physical_quantity = "presence"
        else:
            if not continuous_allowed or exclusion_reason or not raw_unit or not canonical_unit:
                raise RuntimeError("continuous treatment row is incomplete")
            try:
                factor = float(factor_text)
            except (TypeError, ValueError) as exc:
                raise RuntimeError("treatment conversion factor is malformed") from exc
            if not math.isfinite(factor) or factor <= 0:
                raise RuntimeError("treatment conversion factor must be positive and finite")
            try:
                physical_quantity = _PHYSICAL_QUANTITY_BY_UNIT[canonical_unit]
            except KeyError as exc:
                raise RuntimeError("treatment canonical unit has no physical quantity") from exc
        rows.append(
            TreatmentAgentContractRow(
                itemid=itemid,
                class_key=class_key,
                agent_or_product_key=agent,
                action=action,
                raw_unit=raw_unit,
                canonical_unit=canonical_unit,
                conversion_factor=factor,
                continuous_allowed=continuous_allowed,
                exclusion_reason=exclusion_reason,
                physical_quantity=physical_quantity,
            )
        )

    actions_by_item: dict[int, set[str]] = {}
    for row in rows:
        actions_by_item.setdefault(row.itemid, set()).add(row.action)
    for itemid, actions in actions_by_item.items():
        if not _PRESENCE_ACTIONS <= actions:
            raise RuntimeError(
                f"treatment itemid {itemid} lacks frozen presence actions"
            )

    axes: dict[tuple[str, str], set[tuple[str, str]]] = {}
    for row in rows:
        if row.continuous_allowed:
            axes.setdefault((row.agent_or_product_key, row.action), set()).add(
                (row.physical_quantity, row.canonical_unit)
            )
    if any(len(quantity_units) != 1 for quantity_units in axes.values()):
        raise RuntimeError(
            "continuous treatment axis mixes physical quantities or canonical units"
        )
    return tuple(rows)


TREATMENT_AGENT_CONTRACT_ROWS = _load_contract(_CONTRACT_PATH)
TREATMENT_AGENT_CONTRACT_SHA256 = hashlib.sha256(
    _CONTRACT_PATH.read_bytes()
).hexdigest()
TREATMENT_AGENT_BY_ITEMID: Mapping[int, str] = MappingProxyType(
    {
        row.itemid: row.agent_or_product_key
        for row in TREATMENT_AGENT_CONTRACT_ROWS
    }
)
TREATMENT_CLASS_BY_ITEMID: Mapping[int, str] = MappingProxyType(
    {row.itemid: row.class_key for row in TREATMENT_AGENT_CONTRACT_ROWS}
)


def treatment_agent(itemid: int) -> str | None:
    return TREATMENT_AGENT_BY_ITEMID.get(int(itemid))


def treatment_rows(
    *, itemid: int | None = None, action: str | None = None
) -> tuple[TreatmentAgentContractRow, ...]:
    return tuple(
        row
        for row in TREATMENT_AGENT_CONTRACT_ROWS
        if (itemid is None or row.itemid == itemid)
        and (action is None or row.action == action)
    )
