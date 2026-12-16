"""Identity of each feature matrix and its frozen input version."""
from dataclasses import dataclass
import re

import numpy as np

from common import keys_digest, require

MODELS = ("M0", "M1", "M2", "M3")
VERSIONS = ("shared", "expanded")


def model_parts(model):
    require(isinstance(model, str), "Model identity must be a string")
    identifier, sep, version = model.partition("/")
    require(sep and identifier in MODELS and version in VERSIONS
            and (identifier != "M0" or version == "shared"), f"Invalid model identity: {model}")
    return identifier, version


def is_sha(value):
    return isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value) is not None


def verify_stamp(stamp, database, hour, model, variant):
    kind, _ = model_parts(model)
    require(database in ("eicu", "mimic") and hour in (12, 24) and
            variant in ("formal", "nursing_only") and (database == "eicu" or variant == "formal"),
            "Invalid matrix scope")
    require((stamp["database"], stamp["hour"], stamp["model"], stamp["variant"]) ==
            (database, hour, model, variant), "Matrix model, landmark, database or GCS version differs")
    require(all(is_sha(stamp[k]) for k in ("source_sha256", "events_sha256", "matrix_sha256", "windows_sha256")),
            "Unbound predictor matrix")
    frozen = (stamp["encoder_sha256"], stamp["vector_sha256"])
    require(frozen == (None, None) if kind == "M0" else all(is_sha(v) for v in frozen),
            "Frozen encoder or vector provenance differs")


def input_stamp(database, hour, model, variant, windows, source, events, matrix, encoder=None, vector=None):
    out = {"database": database, "hour": hour, "model": model, "variant": variant,
           "source_sha256": source, "events_sha256": events, "matrix_sha256": matrix,
           "windows_sha256": keys_digest(windows), "encoder_sha256": encoder, "vector_sha256": vector}
    verify_stamp(out, database, hour, model, variant)
    return out


@dataclass(frozen=True)
class PreparedInput:
    window_ids: np.ndarray
    x: np.ndarray
    columns: tuple[str, ...]
    keep_raw: tuple[str, ...]
    index: dict[str, np.ndarray]
    study_role: str
    stamp: dict

    def checked(self, database, hour, model, variant):
        verify_stamp(self.stamp, database, hour, model, variant)
        require(self.study_role == ("development" if database == "eicu" else "external_validation"),
                "Wrong matrix analysis role")
        width = 129 if model == "M0/shared" else 135
        require(self.window_ids.ndim == 1 and len(self.window_ids) == len(set(self.window_ids))
                and all(isinstance(k, str) and k for k in self.window_ids)
                and self.stamp["windows_sha256"] == keys_digest(self.window_ids)
                and self.x.shape == (len(self.window_ids), width) and len(self.columns) == width
                and not np.isinf(self.x).any(), "Invalid matrix shape or window identity")
        require(all(v.shape == self.window_ids.shape for v in self.index.values()),
                "Matrix index row count differs")
        require("y" in self.index if database == "eicu"
                else "y" not in self.index and "outcome_known" not in self.index,
                "Incorrect label availability for matrix")
        return self
