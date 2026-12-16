"""Read and validate the explicit target columns for the early event Transformer."""

from dataclasses import dataclass
import json
import math
from pathlib import Path


REMOVED_OBSERVATIONS = {"obs:calcium:mg/dL", "obs:magnesium:mg/dL", "obs:phosphate:mg/dL"}
TREATMENT_CONCEPTS = {
    "therapy:osmotherapy_any:dose:mL",
    "therapy:osmotherapy_any:rate:mL",
    "therapy:transfusion_any:dose:mL",
    "therapy:vasopressor_any:rate:mcg/kg",
    "therapy:vasopressor_any:rate:units",
}
AGGREGATES = {
    "physiology": {"min", "max", "last"},
    "treatment": {"sum", "max"},
    "ratio": {"fraction"},
    "occurrence": {"any", "new_course", "terminal_stop"},
    "duration": {"continuation_hours"},
    "categorical": {"pupil_category"},
    "mortality": {"hospital_flag"},
}


@dataclass(frozen=True, slots=True)
class TargetSpec:
    key: str
    family: str
    concepts: tuple[str, ...]
    aggregate: str
    unit: str
    description: str
    rationale: str
    lower: float | None = None
    upper: float | None = None
    min_count: int = 1
    requires_full_window: bool = False
    tail_hours: float | None = None


def validate_row(spec, vocabulary):
    if spec.aggregate not in AGGREGATES.get(spec.family, ()):
        raise ValueError(f"Unsupported aggregate for {spec.key}")
    if set(spec.concepts) - vocabulary or len(spec.concepts) != len(set(spec.concepts)):
        raise ValueError(f"Unexpected source concepts for {spec.key}")
    if spec.family == "mortality":
        if spec.concepts:
            raise ValueError(f"Mortality must come from the label table: {spec.key}")
    elif not spec.concepts or (spec.family in ("physiology", "treatment", "ratio") and len(spec.concepts) != 1):
        raise ValueError(f"Wrong number of source concepts for {spec.key}")
    if type(spec.min_count) is not int or spec.min_count < 1 or type(spec.requires_full_window) is not bool:
        raise ValueError(f"Invalid label support rule for {spec.key}")
    bounds = [value for value in (spec.lower, spec.upper) if value is not None]
    if spec.family == "ratio":
        if (not bounds or not all(math.isfinite(v) for v in bounds)
                or (len(bounds) == 2 and spec.lower >= spec.upper)
                or spec.min_count < 3 or not spec.requires_full_window):
            raise ValueError(f"Invalid abnormal fraction rule for {spec.key}")
    elif bounds:
        raise ValueError(f"Thresholds are reserved for fraction labels: {spec.key}")
    if spec.tail_hours is not None and (spec.aggregate != "last" or not 0 < spec.tail_hours <= 24):
        raise ValueError(f"Invalid end-of-window support for {spec.key}")
    if spec.aggregate == "sum" and not spec.requires_full_window:
        raise ValueError(f"Recorded volume sums require a complete window: {spec.key}")


def load_targets(path, vocabulary):
    """Return ordered target columns. Concept IDs continue to come from the full input vocabulary."""
    rows = json.loads(Path(path).read_bytes())["targets"]
    specs = tuple(TargetSpec(**{**row, "concepts": tuple(row["concepts"])}) for row in rows)
    vocab = set(vocabulary)
    if len(specs) != len({s.key for s in specs}) or any(not s.key for s in specs):
        raise ValueError("Duplicate or empty target key")
    for spec in specs:
        validate_row(spec, vocab)
    observation_codes = {name for name in vocab if name.startswith("obs:")
                         and not name.startswith(("obs:pupil_", "obs:ventilator_mode:"))}
    observation_codes.difference_update(REMOVED_OBSERVATIONS)
    observed = {s.concepts[0] for s in specs if s.family == "physiology"}
    last = [s.concepts[0] for s in specs if s.family == "physiology" and s.aggregate == "last"]
    treatment = [s.concepts[0] for s in specs if s.family == "treatment"]
    if len(observed) != 39 or observed != observation_codes or len(last) != 39 or set(last) != observed:
        raise ValueError("Expected all 39 retained observation codes, each with one last-value target")
    if len(treatment) != 5 or set(treatment) != TREATMENT_CONCEPTS:
        raise ValueError("Expected exactly the five retained quantitative treatment codes")
    if (len(specs) != 109
            or [s.key for s in specs if s.aggregate == "new_course"]
            != ["transfusion_new_start", "vasopressor_new_start", "osmotherapy_new_start"]
            or [s.key for s in specs if s.family == "duration"] != ["vasopressor_continuation_hours"]
            or [s.key for s in specs if s.family == "categorical"] != ["pupil_reactivity"]
            or [s.key for s in specs if s.aggregate == "terminal_stop"] != ["invasive_ventilation_stop"]):
        raise ValueError("Expected the reviewed 109 label columns, including duration and pupil class")
    if sum(s.family == "mortality" for s in specs) != 1 or specs[-1].family != "mortality":
        raise ValueError("Expected one hospital mortality target as the final column")
    return specs
