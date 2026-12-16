"""Read the frozen eICU data with the confirmed continuous-order medication view."""
import json
from pathlib import Path

import numpy as np

from aligned_data import BASE, PROXY_CONCEPTS, EicuGnnData, load_supplements
from probe_sources import digest, frozen_roster


PARENT = BASE.parent.parent / "organ_gnn_aligned_600h"
PARENT_SHA = "14c561042dc8212aef17ab5a2a3d83e82d48a386a9b0f7e8d40148233efa404e"
ORDER_FORMAT = "eicu_frozen_organ_gnn_continuous_order_proxy"

# These eICU base slots come from single-point infusion records. The previously
# supplemented I&O and airway evidence are in the separate overlay and are kept.
POINT_ACTIVITY = tuple(f"therapy:{family}:dose_unquantified" for family in (
    "benzodiazepine", "dexmedetomidine", "nmb_any", "opioid_any", "propofol", "transfusion_any", "vasopressor_any"
))


def dropped_from_base(vocabulary):
    return [name for name in vocabulary
            if name in PROXY_CONCEPTS or name in POINT_ACTIVITY
            or (name.startswith("therapy:") and ":rate:" in name)]


class OrderProxyEicuData(EicuGnnData):
    """Extend the prior verified eICU reader without editing its data or loader."""

    def __init__(self, path):
        super().__init__(PARENT)
        if self.manifest_digest != PARENT_SHA:
            raise ValueError("The prior eICU alignment changed")
        self.path = Path(path).resolve(strict=True)
        index = self.path / "manifest.json"
        updated = json.loads(index.read_bytes())
        kept = ("vocabulary", "mimic_input_scaling", "base_manifest_sha256", "base_sha256",
                "source_checkpoint_archive_sha256", "source_checkpoint_sha256", "roster_file_sha256",
                "time", "targets", "cohort", "fixed_validation_seed")
        if (updated["format"] != ORDER_FORMAT or updated["parent_alignment_sha256"] != PARENT_SHA
                or any(updated[name] != self.manifest[name] for name in kept)
                or updated["drop_from_base"] != dropped_from_base(self.vocabulary)
                or updated["data_loader_sha256"] != digest(Path(__file__))):
            raise ValueError("The new ordered data use a different frozen cohort or model input contract")
        for name, expected in updated["order_artifact_sha256"].items():
            if digest(self.path / name) != expected:
                raise ValueError(f"Ordered data file differs: {name}")
        self.dropped = np.isin(self.vocabulary, updated["drop_from_base"])
        self.support = {int(hospital): np.isin(self.vocabulary, concepts) for hospital, concepts in
                        updated["train_recorded_concepts_by_hospital"].items()}
        self.supplements, _ = load_supplements(self.path / "supplement.parquet", frozen_roster(), self.vocabulary)
        self.manifest = updated
        self.manifest_digest = digest(index)
