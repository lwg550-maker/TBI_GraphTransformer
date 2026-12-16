"""Define continuous IV order proxies for the frozen eICU GNN cohort."""
from dataclasses import dataclass
import re


# Each active ingredient has an independent course. The vocabulary decides
# which family boundaries are eligible to become GNN tokens.
FAMILIES = {
    "vasopressor_any": {
        "norepinephrine": r"norepinephrine|noradrenaline|levophed",
        "epinephrine": r"epinephrine|adrenalin(?:e)?",
        "dopamine": r"dopamine|intropin",
        "phenylephrine": r"phenylephrine|neo[- ]?synephrine",
        "vasopressin": r"vasopressin|pitressin|vasostrict",
    },
    "antiepileptic_any": {
        "fosphenytoin": r"fosphenytoin|cerebyx",
        "levetiracetam": r"levetiracetam|keppra",
        "phenytoin": r"phenytoin|dilantin",
    },
    "benzodiazepine": {"lorazepam": r"lorazepam|ativan", "midazolam": r"midazolam|versed"},
    "dexmedetomidine": {"dexmedetomidine": r"dexmedetomidine|precedex"},
    "nmb_any": {
        "cisatracurium": r"cisatracurium|nimbex", "rocuronium": r"rocuronium|zemuron",
        "vecuronium": r"vecuronium|norcuron",
    },
    "opioid_any": {
        "fentanyl": r"fentanyl|sublimaze", "hydromorphone": r"hydromorphone|dilaudid", "morphine": r"morphine",
    },
    "osmotherapy_any": {
        "mannitol": r"mannitol|osmitrol",
        "hypertonic_saline_3_percent": r"(?<![\d.])3(?:\.0)?\s*%",
    },
    "propofol": {"propofol": r"propofol|diprivan"},
    "transfusion_any": {
        "packed_red_blood_cells": r"packed red blood cells?|packed rbcs?|prbcs?|red blood cells?",
        "fresh_frozen_plasma": r"fresh frozen plasma|ffp",
        "platelets": r"platelets?|platelet pheresis",
    },
}
AGENT_LOOKUP = {agent: (family, re.compile(r"\b(?:" + aliases + r")\b", re.I))
                for family, group in FAMILIES.items() for agent, aliases in group.items()
                if agent != "hypertonic_saline_3_percent"}
SQL_DRUG_NAMES = "|".join(regex.pattern.replace(r"\b", r"\y") for _, regex in AGENT_LOOKUP.values())
SQL_DRUG_NAMES += r"|hypertonic|(?:saline|sodium chloride|\ynacl\y).*3[ .]*%|3[ .]*%.*(?:saline|sodium chloride|\ynacl\y)"
HTS = re.compile(r"(?<![\d.])3(?:\.0)?\s*%")
SALINE = re.compile(r"\b(?:sodium chloride|nacl|saline|hypertonic)\b")
COMPOUND_OR_LOCAL = re.compile(r"\b(?:epipen|racemic|bupivacaine|tetracaine|lidocaine|ropivacaine|"
                              r"epidural|nasal|ophthalmic|patch|transdermal)\b")
NONCONTINUOUS = re.compile(r"\b(?:iv\s*p(?:ush|b)|push|bolus|loading(?:\s+dose)?|intermittent|piggy\s*back|"
                           r"pca|prn|as\s+needed|once|one[ -]time|single[ -]dose|stat|on call|"
                           r"every|b\.?i\.?d\.?|t\.?i\.?d\.?|q\.?i\.?d\.?|"
                           r"q\.?d\.?|q\.?h\.?s\.?|daily|nightly|weekly|x\s*1|1\s*x|"
                           r"q\s*\d+\s*(?:h|hr|hour|min|m)?|h\d+|m\d+)\b")
IV = re.compile(r"(?:^|[\s(])(?:iv|intravenous)(?:\b|$)")
NON_IV = re.compile(r"\b(?:oral|po|rectal|enteral|intramuscular|im|subcutaneous|sc|"
                    r"subcut|sq|inhaled|nebulized|ophthalmic|epidural|intrathecal|irrigation)\b")
CONTINUOUS = re.compile(r"\b(?:continuous|continuously|cont\.?\b|drip|gtt|titrate|titrated|titration)\b")
AMOUNT = r"(?:\d[\d,]*(?:\.\d*)?|\.\d+)(?:e[+-]?\d+)?"
UNIT = r"(?:mcg|ug|mg|ng|g|ml|l|units?(?:\(s\))?|iu|mu|u|meq)"
DOSE = re.compile(rf"^(?P<lo>{AMOUNT})(?:\s*(?:-|to)\s*(?P<hi>{AMOUNT}))?\s*(?P<unit>{UNIT})?(?![a-z0-9])")
RATE = re.compile(r"^\s*(?:(?:/|per\s+)\s*kg\s*)?(?:/|per\s+)\s*(?:h|hr|hrs|hour|hours|min|mins|minute|minutes)\b")
CONCENTRATION = re.compile(rf"^\s*(?:/|\bin\b|\bper\b)\s*(?:{AMOUNT}\s*)?(?:ml|l)\b")
MINUTE_CONFIRM = 60


def normalized(value):
    return " ".join((value or "").casefold().replace("µ", "u").replace("μ", "u")
                    .replace("–", "-").replace("—", "-").split())


def classify_agent(name):
    name = normalized(name)
    if COMPOUND_OR_LOCAL.search(name):
        return None
    matches = [(family, agent) for agent, (family, regex) in AGENT_LOOKUP.items() if regex.search(name)]
    if ("%" in name and HTS.search(name) and SALINE.search(name)
            and not re.search(r"\b(?:dextrose|potassium|irrigation|flush)\b", name)):
        matches.append(("osmotherapy_any", "hypertonic_saline_3_percent"))
    return matches[0] if len(matches) == 1 else None


def positive_order_dose(dosage):
    dose = normalized(dosage)
    found = DOSE.match(dose)
    if found is None:
        return None, False
    lo = float(found["lo"].replace(",", ""))
    hi = float(found["hi"].replace(",", "")) if found["hi"] is not None else lo
    rest = dose[found.end():]
    if not found["unit"] and rest.strip():
        return None, False
    if "%" in rest or CONCENTRATION.match(rest):
        return None, False
    if not 0 < lo <= hi < float("inf"):
        return False, False
    return True, bool(found["unit"] and RATE.match(rest))


def qualify(name, entered, start, stop, cancelled, route, frequency, prn, dosage, censor):
    label = classify_agent(name)
    if label is None:
        return "outside_gnn_drug_dictionary", None
    if normalized(cancelled) not in {"no", "n", "0", "false"}:
        return "cancelled_or_unverified", None
    prn_value = normalized(prn)
    if prn_value not in {"", "no", "n", "0", "false"}:
        return "prn_or_unverified", None
    route, frequency = normalized(route), normalized(frequency)
    if not IV.search(route) or NON_IV.search(route):
        return "route_not_unambiguously_iv", None
    if any(NONCONTINUOUS.search(normalized(field)) for field in (name, route, frequency, dosage)):
        return "push_intermittent_or_prn_description", None
    positive, rate = positive_order_dose(dosage)
    if positive is None:
        return "dose_missing_or_uninterpretable", None
    if not positive:
        return "zero_or_inconsistent_dose", None
    evidence = "route" if CONTINUOUS.search(route) else "frequency" if CONTINUOUS.search(frequency) else "dose_rate" if rate else None
    if evidence is None:
        return "continuous_evidence_missing", None
    if entered is None or start is None or stop is None or stop <= start:
        return "incomplete_or_invalid_offsets", None
    if entered > censor or start > censor or stop <= 0:
        return "outside_observed_scope", None
    return "qualified", (*label, evidence)


@dataclass(frozen=True, slots=True)
class Order:
    start: int
    stop: int
    available: int
    order_id: int


def components(orders):
    group, end = [], None
    for item in sorted(orders, key=lambda o: (o.start, o.stop, o.available, o.order_id)):
        if group and item.start > end:
            yield group[0].start, end, group
            group, end = [], None
        group.append(item)
        end = item.stop if end is None else max(end, item.stop)
    if group:
        yield group[0].start, end, group


def interval_proof(start, end, orders):
    """Find the earliest available set of orders covering an interval without a gap."""
    relevant = [o for o in orders if o.start < end and o.stop > start]
    by_start = sorted(relevant, key=lambda o: (o.start, -o.stop, o.available, o.order_id))

    def covers(by):
        covered, proof = start, []
        for order in by_start:
            if order.start > covered:
                break
            if order.available <= by and order.stop > covered:
                covered = order.stop
                proof.append(order)
                if covered >= end:
                    return proof
        return None

    availability = sorted({o.available for o in relevant})
    lo, hi = 0, len(availability)
    while lo < hi:
        midpoint = (lo + hi) // 2
        if covers(availability[midpoint]) is None:
            lo = midpoint + 1
        else:
            hi = midpoint
    if lo == len(availability):
        return None
    latest = availability[lo]
    proof = covers(latest)
    return latest, [order.order_id for order in proof]


def first_hour_proof(start, orders):
    end = start + MINUTE_CONFIRM
    proof = interval_proof(start, end, orders)
    if proof is None:
        return None
    latest, ids = proof
    return max(end, latest), latest, ids


def final_courses(orders, censor):
    for start, stop, group in components(orders):
        proof = first_hour_proof(start, group)
        if proof is not None and proof[0] <= censor:
            confirmation, latest, proof_ids = proof
            yield {"start_min": start, "stop_min": stop, "effective_end_min": min(stop, censor),
                   "first_60_min": start + MINUTE_CONFIRM, "last_required_order_min": latest,
                   "C_order_min": confirmation, "proof_order_ids": proof_ids,
                   "order_ids": sorted(o.order_id for o in group), "stop_observed_in_scope": stop <= censor}


def asof_boundaries(orders, censor):
    """Publish append-only boundaries using only orders visible at each decision time."""
    times = sorted({time for order in orders for time in (order.available, order.start + MINUTE_CONFIRM, order.stop)
                    if time <= censor} | {0})
    starts, stops = set(), set()
    in_order = sorted(orders, key=lambda o: (o.available, o.order_id))
    seen = []
    idx = 0
    for now in times:
        while idx < len(in_order) and in_order[idx].available <= now:
            seen.append(in_order[idx])
            idx += 1
        for start, stop, group in components(seen):
            if now < start + MINUTE_CONFIRM or stop - start < MINUTE_CONFIRM:
                continue
            has_start = any(start <= occurrence < stop for occurrence in starts)
            has_stop = stop in stops
            if has_start and (now < stop or has_stop):
                continue
            confirmation, latest, proof_ids = first_hour_proof(start, group)
            if not has_start:
                if confirmation != now:
                    raise ValueError("Order start was not emitted at its earliest qualifying time")
                starts.add(start)
                if start >= 0:
                    yield {"action": "start", "occurred_min": start, "available_min": confirmation,
                           "C_order_min": confirmation, "first_60_min": start + MINUTE_CONFIRM,
                           "last_required_order_min": latest, "proof_order_ids": proof_ids}
            if now >= stop and not has_stop:
                # The final order's start/stop pair has to be known as of the
                # closure. A newer order already visible here may extend it.
                stops.add(stop)
                closure_latest, closure_ids = interval_proof(start, stop, group)
                if now != max(stop, confirmation, closure_latest):
                    raise ValueError("Order stop was not emitted at its earliest qualifying time")
                yield {"action": "stop", "occurred_min": stop, "available_min": now,
                       "C_order_min": confirmation, "first_60_min": start + MINUTE_CONFIRM,
                       "last_required_order_min": latest,
                       "proof_order_ids": proof_ids, "closure_latest_order_min": closure_latest,
                       "closure_order_ids": closure_ids}
