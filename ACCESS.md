# Access to the model and study data

## Requesting information about the checkpoint

For an inquiry about the **frozen M3 Graph Transformer checkpoint**, email the corresponding author at the address on the article's title page. During peer review, the editorial office can forward an inquiry if needed. Use the subject **TBI Graph Transformer – M3 checkpoint access**.

Include your affiliation, intended research use, the repository revision, and whether you hold current authorization to use the eICU Collaborative Research Database. The authors can advise on the applicable repository procedure and any further permissions. Do not send credentials, agreements containing personal information or patient records. Do not open a public issue to request controlled material.

The study team retains the checkpoint. Any distribution is subject to applicable source data and repository requirements. An inquiry does not guarantee access. There is no public weight download or approved checkpoint accession linked here. The authors will identify a permitted route if one is available. The [checkpoint digests](spec/encoder_sha256.json) identify the original artifacts. Use the entry named **Graph Transformer** for M3.

## What each source provides

| Location | Available material |
|---|---|
| GitHub | Analysis source, event and feature definitions, encoder implementation, settings, synthetic checks and expected results |
| Supplementary Data 1 submitted with the article | Input order, preprocessing, coefficients, intercepts, recalibration, fixed shared-input M3 cutoffs at each landmark, graph definitions and encoder hashes |
| Restricted model artifacts | Learned encoder weights for transforming event sequences into embeddings. Only the M3 checkpoint is required for the selected model. Repeating the entire candidate comparison also requires M1 and M2. |
| Source repositories | Credentialed clinical records, subject to each database's terms |

The journal supplement supports M0 and shared-input M3 at 12 and 24 hours and expanded-input M3 at 24 hours. It contains no individual records or encoder weights. The article's regression coefficients act on the exact features in the specified order. A newly trained encoder can produce a different feature space even if the output width is 128.

## Requesting access to clinical data

Apply separately through the relevant PhysioNet project pages for [eICU](https://physionet.org/content/eicu-crd/), [MIMIC-IV](https://physionet.org/content/mimiciv/) and [SICdb](https://physionet.org/content/sicdb/). Follow each project's credentialing, training and data use requirements. The authors do not redistribute these data, patient-level embeddings, cohort rosters, predictions or resampling records.

Keep extracts and all derived patient data in an authorized private environment. Use a separate working copy outside any public repository for the database and analysis scripts. Never commit credentials, personal details or sensitive logs.
