# TBI Graph Transformer

**Development and External Validation of a Graph Transformer for In-Hospital Mortality After Traumatic Brain Injury With Pretraining in Other ICU Populations**

This repository contains the research code for predicting death during the remainder of the hospital stay in adults with traumatic brain injury (TBI) under monitored care 24 hours after first physical ICU admission. The 12-hour analysis uses the same model type with separately fitted coefficients, calibration and risk cutoffs.

The study compared a structured summary (M0) with three frozen representations learned in eICU patients without TBI. The selected model combined seven clinical features with 128 Graph Transformer features from the 40 shared clinical variables. MIMIC-IV was the primary external cohort. SICdb provided an additional, exploratory evaluation. The code is intended for research. The risk groups do not define treatment thresholds.

## What you can run

| Materials available | What can be checked |
|---|---|
| This checkout | Input rules, feature construction, risk group boundaries, model development and evaluation routines on simulated data |
| Checkout and the manuscript's Supplementary Data 1 | M0 predictions from cleaned events, M3 downstream calculations from prepared features, and validation from saved probabilities |
| All of the above and authorized access to the frozen M3 checkpoint | Prediction from cleaned timestamped events through the encoder, regression, calibration and fixed group assignment |
| Credentialed source data and a compatible private analysis workspace | Cohort reconstruction and study-level analyses. The [source guide](REPRODUCTION.md) identifies additional dependencies and the limits of the public release. |

**[Checkpoint and data access](ACCESS.md)** explains how to contact the corresponding author. Patient data, learned weights, and private run outputs are excluded. A checksum verifies a file already in hand. Computing the learned features requires the weights.

## Quick start

Run from the repository root. The first command needs only Python. The statistical tests use NumPy, SciPy and scikit-learn. The tested downstream environment used Python 3.14.4. See [environment details](REPRODUCTION.md#environment).

```sh
python -B -I test_scoring.py
python -m pip install -r requirements.txt
python -B -I test_analysis.py
python -B -I validate_mimic.py --demo --hour 24
```

The test output distinguishes completed checks from checks skipped because files were unavailable. The validation demo generates fictional outcomes, predictions and cutoffs. It does not reproduce a cohort result.

### Check the article's parameters

Store the journal supplement outside the repository. Replace the example file paths below with local paths. The first command verifies the supplementary files and checks M0 and the final M3 regression step. The second scores the 24-hour synthetic example with M0.

```sh
python -B test_scoring.py --parameters ../Supplementary_Data_1_Model_Parameters.zip
python -B score.py examples/window_24h.json --parameters ../Supplementary_Data_1_Model_Parameters.zip
```

### Check the full M3 prediction with authorized weights

Install a compatible CPU build of PyTorch. The verified runtime used torch 2.15.0+cpu. Supply the authorized encoder.pt or a ZIP with encoder.pt at its root. The loader verifies its SHA-256 digest and uses the inference code in this checkout.

```sh
python -B test_scoring.py --parameters ../Supplementary_Data_1_Model_Parameters.zip --checkpoint ../encoder.pt
python -B score.py examples/window_24h.json --parameters ../Supplementary_Data_1_Model_Parameters.zip --checkpoint ../encoder.pt
python -B score.py examples/window_12h.json --parameters ../Supplementary_Data_1_Model_Parameters.zip --checkpoint ../encoder.pt
python -B score.py examples/window_24h_expanded.json --parameters ../Supplementary_Data_1_Model_Parameters.zip --checkpoint ../encoder.pt --expanded
```

The [synthetic examples](examples) include expected probabilities. For the 24-hour example the shared-input M3 probability is 0.14112026 (Q4). The 12-hour example yields 0.09787355 (Q3). These examples are independent illustrations. They do not represent a patient trajectory. The expanded comparator has no fixed risk groups.

## Where to look

- [Independent scoring](score.py), [input units](spec/concepts.json), [risk head column order](sources/study/feature_order.json), [organ graph](spec/organ_graph.json).
- [Pretraining](pretraining), [training settings](spec/training.json), [frozen inference implementations](encoders).
- [eICU](sources/eicu_cohort), [MIMIC-IV](sources/mimic_cohort), [SICdb](sources/study/SICdb%20validation), [final eICU clinical input rules](sources/study/gcs_1213).
- [Model development and evaluation](sources/study/prefit_1213_v4), [analysis settings](sources/study/prefit_1213_v4/policy.json), [manuscript analyses and figure source](sources/study/manuscript_1214).
- [Reproduction guide](REPRODUCTION.md), [access conditions](ACCESS.md), [checksums of released files](SHA256SUMS).

Use the revision cited in the paper when reproducing its analyses. The [MIT license](LICENSE) covers repository code. Source database terms govern access to restricted materials.
