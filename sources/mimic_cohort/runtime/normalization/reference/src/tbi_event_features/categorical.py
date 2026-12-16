"""Frozen categorical dictionaries derived without outcome access."""

from __future__ import annotations


PUPIL_RESPONSE_MAP = {
    "brisk": "reactive",
    "sluggish": "reactive",
    "non-reactive": "nonreactive",
}


VENTILATOR_MODE_MAP = {
    "cmv/assist/autoflow": "controlled_assist",
    "cmv/assist": "controlled_assist",
    "cmv/autoflow": "controlled_assist",
    "cmv": "controlled_assist",
    "pcv+assist": "controlled_assist",
    "pcv+": "controlled_assist",
    "p-cmv": "controlled_assist",
    "apv (cmv)": "controlled_assist",
    "prvc/ac": "controlled_assist",
    "vol/ac": "controlled_assist",
    "cpap/psv": "spontaneous_support",
    "psv/sbt": "spontaneous_support",
    "cpap/pps": "spontaneous_support",
    "cpap/psv+apnvol": "spontaneous_support",
    "cpap/psv+apnpres": "spontaneous_support",
    "spont": "spontaneous_support",
    "cpap": "spontaneous_support",
    "pcv+/psv": "spontaneous_support",
    "simv/psv/autoflow": "mixed_support",
    "simv/psv": "mixed_support",
    "mmv/psv/autoflow": "mixed_support",
    "mmv/psv": "mixed_support",
    "mmv": "mixed_support",
    "p-simv": "mixed_support",
    "aprv": "aprv",
    "asv": "asv",
    "standby": "standby",
    "ambient": "standby",
    "niv": "noninvasive",
}


def _key(value: str | None) -> str:
    return (value or "").strip().lower()


def normalize_pupil_response(value: str | None) -> str | None:
    return PUPIL_RESPONSE_MAP.get(_key(value))


def normalize_ventilator_mode(value: str | None) -> str | None:
    return VENTILATOR_MODE_MAP.get(_key(value))
