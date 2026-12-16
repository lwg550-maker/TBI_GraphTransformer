# Reproducing predictions and analyses

The runnable examples start with a cleaned patient window or a matrix of saved predictions. The study sources document the preceding database and training work. Their original integrity checks bind private manifests, intermediate files and model artifacts. A new work environment needs its own authorized inputs and provenance records.

## Environment

The downstream checks were run with Python 3.14.4 on Windows. Use `requirements.txt` for the numerical and statistical tests. The scoring checks without a checkpoint use only the Python standard library. M3 was checked on the CPU with PyTorch 2.15.0+cpu, one thread and the model in evaluation mode. Use a compatible PyTorch build for the device in use. Never substitute the pretraining mortality output for the downstream regression.

Other study sources use pandas 2.3.3, Matplotlib 3.11.0, Pillow 12.2.0, psycopg 3.3.6, psycopg2-binary 2.9.12, and Numba 0.66.0. The pretraining pipeline also uses PyArrow, PostgreSQL client utilities and a compatible GPU runtime. The downstream environment is sufficient for the public statistical tests. It does not specify the original GPU environment. Run database scripts only in a separate, access-controlled environment.

For a byte-level check of the publication source, use an LF checkout and run `sha256sum -c SHA256SUMS` from the repository root. SHA256SUMS excludes itself. The files in [spec](spec) also identify the checkpoint and supplement inputs used for inference.

## 1. Verify one prediction

Start with [window_24h.json](examples/window_24h.json). This synthetic record contains a motor assessment, an eye assessment and a blood pressure reading. Hours are measured from the first physical ICU admission. Pass a JSON object with the following fields.

| Field | Required interpretation |
|---|---|
| landmark_h | 12 or 24 |
| age | Adult age in years as prepared for the study |
| sex | Female −1, male +1, unknown 0 |
| events | Complete, cleaned and source-resolved list at that landmark, before periodic subsampling. An empty list is allowed. |
| concept, value | Exact [concept and canonical unit](spec/concepts.json). Use a number for a measurement and JSON null for a flag without a measurement. |
| occurred_s, recorded_s | Elapsed seconds. Require 0 ≤ occurred_s ≤ recorded_s ≤ 3600 × landmark_h. Apply the database-specific clock rules first. |
| source | Source name. Preserve vitalPeriodic for eICU periodic observations and data_float_h for SICdb hourly observations. For the latter also supply the integer DataID as code. |
| unit | Optional. If provided, it must equal the canonical unit. No implicit conversion occurs. |

The input contract presumes clinical validity checks, unit conversion, time alignment, version adjudication, removal of duplicates and resolution of source conflicts. Use the source adapters for these operations. In eICU, nursing GCS takes priority for each component and purpose window. Use a qualifying scored examination only to fill a gap. Physical examination chart time serves as a proxy for assessment time. Do not replace an unassessable component with its lowest score. Keep independent records that are available at the respective landmarks.

1. `score.features` builds the 129 M0 columns from the unthinned window. The seven shared columns are age, sex, recent motor score, hours since that assessment, the motor missingness flag, recent eye score and the eye missingness flag. Recent observations are taken from hours 12–24 or 0–12 respectively, including both endpoints.
2. The encoder path applies the study's source-specific thinning of continuous observations and passes the retained sequence to the [M3 implementation](encoders/M3/inference.py). Scaling comes from the authenticated checkpoint and is applied once. The inference code uses the 128 features from the encoder with the auxiliary mortality head disabled.
3. `score.probability` accepts either 129 M0 features or the seven fields followed by all 128 M3 features in [column order](sources/study/feature_order.json). The program checks the SHA-256 of each required supplement member. For continuous inputs, use the training median for missing values before centering and scaling. Leave sex and missingness flags unscaled. Compute the linear predictor, apply the deployment calibration intercept and slope, then the inverse logit.
4. Apply the three landmark-specific fixed cutoffs to the full-precision shared-input M3 probability. Equality belongs to the lower group. Only the selected model has fixed groups. For the 24-hour expanded comparator, keep its risk head even when there are no additional events.

The head-only example in [expected.json](examples/expected.json) uses 128 artificial zeros solely to check the regression arithmetic. An empty clinical window must be passed through the encoder. Never replace an unavailable embedding with zeros. The check uses an absolute tolerance of 1e-10 for the fixed regression examples and 1e-6 for event-to-probability tests.

## 2. Inspect how the study inputs were constructed

| Stage | Main sources and dependencies |
|---|---|
| eICU cohort and measurements | [Cohort code](sources/eicu_cohort), including prepare_eicu_physical_landmarks.py, audit, refresh_eicu_shared.py and refresh_eicu_expansion.py. Historical directory names such as private/reference contain source only. |
| Final eICU inputs | [Clinical preparation](sources/study/gcs_1213). extract.py and airway.py supply candidates. gcs.py resolves revisions, assessment status and source priority. vitals.py implements the two monitoring segments. assemble.py builds the two GCS versions. See expanded_mapping.json for the seven additional markers. |
| MIMIC-IV | [Extraction and cleaning](sources/mimic_cohort), including physical ICU landmarks, outcome adjudication, event mapping and normalization contracts. Use the study-level feature order when constructing the analysis matrix. |
| SICdb | [SICdb source](sources/study/SICdb%20validation). extract.py collects candidates. timeline.py and build.py apply the physical ICU definition and event rules. The sensitivity folder contains alternative eligibility modules for use with the common study scripts. |
| Harmonization | [M0 source](sources/eicu_cohort/m0_122.py) with both recent GCS options enabled in score.py. The [129-field schema](sources/study/SICdb%20validation/schema.json) and [column order](sources/study/feature_order.json) identify the final inputs regardless of historical filenames. |

The adapters accept site-local read-only database connection settings through TBI_EICU_DSN, TBI_MIMIC_DSN and TBI_SICDB_DSN. Do not put values in version control. The study was implemented with local PostgreSQL imports, specific schemas and staged CSV, JSONL, Parquet and NumPy files. The original stage scripts contain integrity checks against the study's private files. A public clone cannot run the database workflow unchanged. Follow the mappings and inspection code to create local stage inputs and retain their checksums separately. Do not bypass a failed identity check and describe the resulting run as the original study.

## 3. Distinguish training from inference

[Training settings](spec/training.json) map M1, M2 and M3 to their run directories under [pretraining](pretraining). Each experiment used code/train_scratch.py. The additional train.py and reference modules support the implementation. The three runs used seed 20260926 and selected epoch 8 of 10 by event prediction loss on a separate validation sample. Mortality contributed an auxiliary training loss. The original training file hashes in the settings refer to the research environment before adaptation of local paths. Use SHA256SUMS for the released code.

The source includes the eICU landmark, rolling-window and aligned event preparation modules. Repeating pretraining requires the authorized non-TBI roster, source catalogs, training and validation partitions, aligned event shards, scaling and protocol files, and corresponding integrity records. The restricted run directories are not supplied. Training a replacement model does not reproduce the frozen feature coordinates by construction. Independent scoring of the selected model requires only the matching M3 checkpoint, its public implementation, prepared events, seven clinical inputs and the article's Supplementary Data 1.

## 4. Reproduce the statistical steps

[Analysis source](sources/study/prefit_1213_v4) preserves the hospital-level splits, nested fitting, calibration, paired comparisons, model selection and evaluation code. The tested public entry point `test_analysis.py` runs these routines on generated hospital data without the private file dependencies. See [synthetic_checks.py](sources/study/prefit_1213_v4/synthetic_checks.py) and [policy.json](sources/study/prefit_1213_v4/policy.json).

- In fit_entry.py, round1 compares M0 and the three shared-input encoders. The next stage evaluates the extended inputs for eligible encoders. The 12-hour fit inherits the selected model type and input version and estimates its own parameters. The original model lock precedes external scoring.
- risk_core.py, selection.py, calibration_eval.py and decision_curve.py implement risk estimation, selection, calibration and net benefit. Hospital resampling within outer folds applies to eICU. External analyses use patient resampling. The study policy specifies 2,000 draws and seed 20261207.
- [Supplementary analyses](sources/study/prefit_1213_v4/runs/tbi_20261213/supplementary.py) include the GCS sensitivity analysis, representation and graph diagnostics, and validation subgroups.
- [Plotting source](sources/study/manuscript_1214) includes revision/graphs.py for Figures 1, 3 and 5, revision/v6/stats.py and plot.py for Figure 2, and figure4.py for Figure 4. Figure 4 plots the study's aggregate values. The other analyses use private staged predictions and summary results. The study-relative working directory for manuscript scripts is sources/study.

### External analysis from local MIMIC-IV predictions

Pass one UTF-8 CSV per landmark in cohort order. Supply exactly the columns shown below. Use a unique row per patient, no identifiers, the observed outcome (0, 1 or blank for unknown), and full-precision predicted probabilities. Leave failed scores blank. Labeling, cohort selection and application of the locked models must be completed upstream.

```text
12 h    hospital_death,M0/shared,M3/shared
24 h    hospital_death,M0/shared,M3/shared,M3/expanded
```

```sh
python -B -I validate_mimic.py --hour 24 --predictions ../private_predictions_24h.csv --parameters ../Supplementary_Data_1_Model_Parameters.zip
```

The program reports aggregate performance, calibration, paired comparisons, the fixed risk groups and decision curves. It uses the original evaluation functions and obtains cutoffs from the supplement. It does not refit the models. The input file is the user's responsibility. The command cannot verify patient eligibility or the provenance of predictions.

## 5. Verification performed for this release

With authorized local data, the publication scoring code was compared with prepared study features at 12 and 24 hours in eICU, MIMIC-IV and SICdb. Across 12,252 patient–landmark windows the 129-column summaries agreed within numerical tolerance and the maximum absolute difference in shared-input M3 features was below 1e-6. In 5,401 external windows, the maximum absolute difference in shared-input M3 probability was below 3.5e-7 and all fixed groups agreed. Counts refer to windows and include patients eligible at both landmarks. These checks establish implementation agreement on the tested inputs. They do not evaluate clinical effectiveness or reproduce outcome analyses from raw data.
