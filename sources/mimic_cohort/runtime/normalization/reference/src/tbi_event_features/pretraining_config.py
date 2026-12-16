"""Strict loader for the frozen source-pretraining-v3 configuration."""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class PretrainingConfig:
    split_namespace: str
    landmarks: tuple[int, ...]
    future_hours: int
    audit_bucket: int
    validation_bucket: int
    special_tokens: tuple[str, ...]
    pad_id: int
    unk_id: int
    landmark_id: int
    main_seed: int
    stability_seeds: tuple[int, ...]
    continuous_min_train_tokens: int
    presence_min_positive_expected: float
    value_min_observed_expected: float
    presence_cell_min_weight: float
    presence_cell_min_positive: float
    presence_cell_min_negative: float
    jeffreys_alpha: float
    probability_clip: float
    value_cell_min_observed: float
    huber_delta: float
    huber_bisection_iterations: int
    high_frequency_bin_minutes: int
    fallback_bin_minutes: int
    max_tokens_per_prefix: int
    max_effective_batch_stays: int
    microbatch_attention_budget: int
    hidden_dim: int
    value_time_mlp_hidden: int
    transformer_layers: int
    attention_heads: int
    ffn_dim: int
    dropout: float
    model_parameter_limit: int
    learning_rate: float
    adam_beta1: float
    adam_beta2: float
    adam_epsilon: float
    weight_decay: float
    gradient_clip_norm: float
    max_epochs: int
    patience: int
    bootstrap_replicates: int
    bootstrap_seed: int
    pca_components: int
    pca_namespace: str
    float_dtype: str

    @property
    def split_buckets(self) -> dict[int, str]:
        """Return the frozen non-training bucket mapping."""
        return {
            self.audit_bucket: "pretrain_audit",
            self.validation_bucket: "pretrain_validation",
        }


_TUPLE_INT_FIELDS = {"landmarks", "stability_seeds"}
_TUPLE_STRING_FIELDS = {"special_tokens"}
_INT_FIELDS = {
    "future_hours",
    "audit_bucket",
    "validation_bucket",
    "pad_id",
    "unk_id",
    "landmark_id",
    "main_seed",
    "continuous_min_train_tokens",
    "huber_bisection_iterations",
    "high_frequency_bin_minutes",
    "fallback_bin_minutes",
    "max_tokens_per_prefix",
    "max_effective_batch_stays",
    "microbatch_attention_budget",
    "hidden_dim",
    "value_time_mlp_hidden",
    "transformer_layers",
    "attention_heads",
    "ffn_dim",
    "model_parameter_limit",
    "max_epochs",
    "patience",
    "bootstrap_replicates",
    "bootstrap_seed",
    "pca_components",
}
_FLOAT_FIELDS = {
    "presence_min_positive_expected",
    "value_min_observed_expected",
    "presence_cell_min_weight",
    "presence_cell_min_positive",
    "presence_cell_min_negative",
    "jeffreys_alpha",
    "probability_clip",
    "value_cell_min_observed",
    "huber_delta",
    "dropout",
    "learning_rate",
    "adam_beta1",
    "adam_beta2",
    "adam_epsilon",
    "weight_decay",
    "gradient_clip_norm",
}


def _read_json(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"cannot read config JSON: {path}") from exc
    if not isinstance(value, dict):
        raise ValueError("config JSON must contain an object")
    return value


def _validate_scalar_types(data: dict[str, Any]) -> None:
    for name in _INT_FIELDS:
        value = data[name]
        if not isinstance(value, int) or isinstance(value, bool):
            raise ValueError(f"config key {name!r} must be an integer")
    for name in _FLOAT_FIELDS:
        value = data[name]
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(f"config key {name!r} must be a number")
        if not math.isfinite(float(value)):
            raise ValueError(f"config key {name!r} must be finite")
    for name in ("split_namespace", "pca_namespace", "float_dtype"):
        if not isinstance(data[name], str):
            raise ValueError(f"config key {name!r} must be a string")

    for name in _TUPLE_INT_FIELDS:
        value = data[name]
        if (
            not isinstance(value, list)
            or not value
            or any(not isinstance(item, int) or isinstance(item, bool) for item in value)
        ):
            raise ValueError(f"config key {name!r} must be a non-empty integer list")
    value = data["special_tokens"]
    if (
        not isinstance(value, list)
        or not value
        or any(not isinstance(item, str) for item in value)
    ):
        raise ValueError("config key 'special_tokens' must be a non-empty string list")


def load_pretraining_config(path: Path) -> PretrainingConfig:
    """Load and validate a complete frozen configuration, failing closed."""
    path = Path(path)
    data = _read_json(path)
    expected = {field.name for field in fields(PretrainingConfig)}
    actual = set(data)
    unknown = sorted(actual - expected)
    if unknown:
        raise ValueError(f"unknown config keys: {', '.join(unknown)}")
    missing = sorted(expected - actual)
    if missing:
        raise ValueError(f"missing config keys: {', '.join(missing)}")
    _validate_scalar_types(data)

    for name in _TUPLE_INT_FIELDS | _TUPLE_STRING_FIELDS:
        data[name] = tuple(data[name])
    return PretrainingConfig(**data)


def load_pretraining_config_bytes(data: bytes) -> PretrainingConfig:
    """Load the frozen configuration from caller-snapshotted exact bytes."""
    if not isinstance(data, bytes):
        raise TypeError("config data must be exact bytes")
    try:
        value = json.loads(data.decode("utf-8"))
    except (UnicodeError, json.JSONDecodeError) as exc:
        raise ValueError("cannot read config JSON bytes") from exc
    if not isinstance(value, dict):
        raise ValueError("config JSON must contain an object")
    expected = {field.name for field in fields(PretrainingConfig)}
    actual = set(value)
    unknown = sorted(actual - expected)
    if unknown:
        raise ValueError(f"unknown config keys: {', '.join(unknown)}")
    missing = sorted(expected - actual)
    if missing:
        raise ValueError(f"missing config keys: {', '.join(missing)}")
    _validate_scalar_types(value)
    for name in _TUPLE_INT_FIELDS | _TUPLE_STRING_FIELDS:
        value[name] = tuple(value[name])
    return PretrainingConfig(**value)


def config_sha256(path: Path) -> str:
    """Return the SHA-256 digest of the exact configuration file bytes."""
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()
