# CS550 revised presentation

12 presentation-ready slides, one hidden Results working slide, and three reference/source appendix slides. Speaking assignments are tentative. Suggested narration: 840 seconds. The PDF preview includes the hidden slide for editing review.

## 1. Title

Tentative speaker: Veda; confirm with the group. Suggested time: 25 seconds.

Real observed GOES-19 C13 image: August 20, 2026, scan start 22:56:17 UTC. Data acquisition is finished; model comparisons are in progress.

Preserved source explanations (reference only):
Title

Tentative speaker: Veda. Suggested time: 25 seconds.

Introduce the group and distinguish the completed data contribution from the planned forecasting comparison. This is a research draft, not a report of trained-model performance. The title follows the original revised proposal.

Sources:

- https://github.com/mehulkhajuria/Weather-Forecasting-550-final-project-/tree/4d9ec4f

Sources:
https://github.com/mehulkhajuria/Weather-Forecasting-550-final-project-/tree/4d9ec4f
paper/evidence.json

## 2. Introduction

Tentative speaker: Veda; confirm with the group. Suggested time: 65 seconds.

Observed one-hour rainfall ending August 21 at 00:00 UTC, the +1h target for issuance August 20 at 23:00 UTC. Selected by largest mean +1h rain in the original figure script. This is neither a forecast nor a representative-case claim.

Preserved source explanations (reference only):
Motivation and research question

Tentative speaker: Veda. Suggested time: 65 seconds.

Explain why a satellite-only comparison is necessary but insufficient: adding any station information might improve predictions. The key comparison is overlay versus direct features. The overlay contains numerical-model predictions of future precipitation, not observed future MRMS labels. Short-term rain forecasting motivates the study; no operational deployment or model advantage has been demonstrated.

Sources:

- https://arxiv.org/abs/2306.06079
- https://github.com/mehulkhajuria/Weather-Forecasting-550-final-project-/tree/4d9ec4f

Sources:
https://github.com/mehulkhajuria/Weather-Forecasting-550-final-project-/tree/4d9ec4f

## 3. Project Goal

Tentative speaker: Veda; confirm with the group. Suggested time: 65 seconds.

The direct-feature control isolates the value of the intermediate rainfall representation. A satellite-only comparison instead tests whether numerical information helps at all. Overlays contain predictions, never observed future targets.

Preserved source explanations (reference only):
Motivation and research question

Tentative speaker: Veda. Suggested time: 65 seconds.

Explain why a satellite-only comparison is necessary but insufficient: adding any station information might improve predictions. The key comparison is overlay versus direct features. The overlay contains numerical-model predictions of future precipitation, not observed future MRMS labels. Short-term rain forecasting motivates the study; no operational deployment or model advantage has been demonstrated.

Sources:

- https://arxiv.org/abs/2306.06079
- https://github.com/mehulkhajuria/Weather-Forecasting-550-final-project-/tree/4d9ec4f

Direct fusion versus learned overlay

Tentative speaker: Angelo. Suggested time: 90 seconds.

Start with satellite only. Direct fusion appends 15 physical numerical-history channels to three GOES channels. The overlay model instead appends two numerical-model forecasts to three GOES channels. These are predicted future rainfall maps; no observed future MRMS may be included. Current experimental overlay code uses 8 channels because masks are interleaved with the three satellite frames. Do not confuse that implementation count with the 5 physical channels here. Confirm final mask/normalization handling, actual satellite-only training entry point and direct-fusion implementation. The paper separates these proposed architectures from completed experiments.

Sources:

- https://github.com/mehulkhajuria/Weather-Forecasting-550-final-project-/tree/0438d76
- paper/main.tex, Section 5
- paper/completion_checklist.md

Sources:
paper/main.tex, Sections 1 and 5

## 4. Related Work

Tentative speaker: Veda; confirm with the group. Suggested time: 65 seconds.

Four concise references are on screen. FNO and AFNO remain distinct. Johncox retrieves current rainfall, while we forecast future hourly amounts. SEVIR, NowcastNet, AFNO and Latent-EnSF remain in the paper and reference appendix.

Preserved source explanations (reference only):
Related work

Tentative speaker: Veda. Suggested time: 55 seconds.

FNO is the planned backbone; AFNO and FourCastNet are related architectures, not interchangeable names. Johncox is the closest satellite-FNO reference but performs retrieval rather than forecasting. SEVIR uses radar VIL, which is not our hourly-mm target, and is not the actual dataset. MetNet-3 learns from sparse and dense observations. NowcastNet uses radar and physics-conditional learning. Latent-EnSF is an additional sparse-assimilation reference in the paper. Avoid comparing published scores across incompatible datasets.

Sources:

- https://arxiv.org/abs/2010.08895
- https://arxiv.org/abs/2111.13587
- https://arxiv.org/abs/2202.11214
- https://doi.org/10.1029/2024JH000531
- https://proceedings.neurips.cc/paper_files/paper/2020/hash/fa78a16157fed00d7a80515818432169-Abstract.html
- https://arxiv.org/abs/2306.06079
- https://doi.org/10.1038/s41586-023-06184-4

Sources:
https://arxiv.org/abs/2010.08895
https://arxiv.org/abs/2202.11214
https://doi.org/10.1029/2024JH000531
https://arxiv.org/abs/2306.06079

## 5. Data Sources

Tentative speaker: Mehul; confirm with the group. Suggested time: 70 seconds.

Domain and station coordinates are unchanged. GOES product is ABI-L2-CMIPC C13. MRMS is MultiSensor_QPE_01H_Pass2. Numerical feature order is temperature_c, dewpoint_c, humidity_pct, wind_speed_mps, pressure_hpa. Irradiance is absent. The map is an original project figure using actual station coordinates and attributed Census boundaries.

Preserved source explanations (reference only):
Weather sources and geography

Tentative speaker: Mehul. Suggested time: 65 seconds.

Use the map to locate TTN at 40.2768 N, 74.8159 W and EWR at 40.6827 N, 74.1693 W. Five numerical features are in fixed order: temperature C, dewpoint C, humidity percent, wind m/s, pressure hPa. Solar irradiance was discussed in the proposal but is absent from the verified dataset. The surrounding domain includes offshore and neighboring areas. Boundaries are Census 2025; station coordinates come from the actual cached CSV.

Sources:

- https://registry.opendata.aws/noaa-goes/
- https://mesonet.agron.iastate.edu/request/download.phtml
- https://www.nssl.noaa.gov/projects/mrms/operational/tables.php
- https://www.census.gov/geographies/mapping-files/time-series/geo/cartographic-boundary.2025.html

Sources:
https://registry.opendata.aws/noaa-goes/
https://mesonet.agron.iastate.edu/request/download.phtml
https://www.nssl.noaa.gov/projects/mrms/operational/tables.php
https://www.census.gov/geographies/mapping-files/time-series/geo/cartographic-boundary.2025.html

## 6. Data Collection and Preprocessing

Tentative speaker: Mehul; confirm with the group. Suggested time: 80 seconds.

Redrawn from the existing pipeline figure for projection. Preserve the acquisition, cache, projection, temporal and unit details from the source notes. MRMS stays labels only. +3h is the hour (t+2h,t+3h], not three-hour cumulative rain. Inputs and labels may cross the study boundaries.

Preserved source explanations (reference only):
Completed forecasting data pipeline

Tentative speaker: Mehul. Suggested time: 60 seconds.

Walk through the three source paths. Causal GOES and ASOS histories are inputs; future MRMS is supervision only. The source-to-tensor pipeline is complete, but arrows do not imply models have been trained. All grids have the same coordinates; masks preserve missing measurements. Acquisition, projection, temporal alignment and tensors were left unchanged in this writing task.

Sources:

- https://github.com/mehulkhajuria/Weather-Forecasting-550-final-project-/tree/4d9ec4f
- docs/REAL_DATA_VERIFICATION.json
- paper/main.tex, Section 3

Preprocessing and quality verification

Tentative speaker: Mehul. Suggested time: 65 seconds.

Numerical processing is past-only selection and feature-specific inverse-distance interpolation within 110 km. GOES uses native projection metadata, bilinear sampling and contributing-pixel DQF zero. MRMS uses verified GRIB identity and nearest-neighbor resampling. The existing 57 tests passed during draft preparation. The prior raw verifier reported 6,468 GOES and 6,456 MRMS point comparisons across 4,308 referenced raw files: three locations each, not every pixel. The raw verifier was not rerun for this writing task. The 12- and 72-sample regression results are recorded unchanged. Rainy means any positive pixel across either future target map, not a storm count.

Sources:

- https://github.com/mehulkhajuria/Weather-Forecasting-550-final-project-/tree/4d9ec4f
- docs/RAW_ALIGNMENT_VERIFICATION.json
- docs/REAL_DATA_VERIFICATION.json
- paper/evidence.json

Tensor contract and architecture interface

Tentative speaker: Angelo. Suggested time: 60 seconds.

N is 2,123. The stored time and feature axes are unchanged; a 2D model folds them into channels without rewriting the dataset. Matching Boolean masks and UTC source timestamps accompany these arrays. Current branch wrappers interleave masks with physical channels: 30 numerical, 6 GOES and 4 value/mask output channels. Only two physical target maps exist. They are distinct one-hour amounts, not a three-hour sum or an output temporal-convolution axis. Model output normalization and inverse transforms remain to be confirmed.

Sources:

- https://github.com/mehulkhajuria/Weather-Forecasting-550-final-project-/tree/4d9ec4f
- https://github.com/mehulkhajuria/Weather-Forecasting-550-final-project-/tree/0438d76
- paper/main.tex, Table 1 and Section 5

Sources:
paper/figures/pipeline.pdf
paper/main.tex, Section 3
https://github.com/mehulkhajuria/Weather-Forecasting-550-final-project-/tree/4d9ec4f

## 7. Dataset

Tentative speaker: Mehul; confirm with the group. Suggested time: 70 seconds.

Each bar is one actual day, with its exact fraction of retained hourly issuances blue and excluded hours amber. This simplifies the original hourly coverage chart and does not locate the specific rejected UTC hours. Monthly denominators and counts are computed from the verified JSON. The missing September 31 bar is not a calendar day. Exclusions remain 53 MRMS, 8 causal GOES, 24 GOES quality. Rainy/dry definitions and the 16 exact gaps are unchanged.

Preserved source explanations (reference only):
Study-period coverage

Tentative speaker: Mehul. Suggested time: 65 seconds.

Read the coverage image as a day-by-UTC-hour calendar. The full candidate interval ends November 1 at 00:00 exclusive. Retained issuance coverage begins August 1 00:00 and ends October 31 23:00. There are 16 exact missing intervals, recorded in the manifest; the gray September 31 column is not a day. Rejected-hour counts differ from missing-source counts because sources support overlapping samples. Boundary requests include July 31 history and targets through November 1 02:00.

Sources:

- https://github.com/mehulkhajuria/Weather-Forecasting-550-final-project-/tree/4d9ec4f
- docs/REAL_DATA_VERIFICATION.json: coverage.hours and missing_intervals

Preprocessing and quality verification

Tentative speaker: Mehul. Suggested time: 65 seconds.

Numerical processing is past-only selection and feature-specific inverse-distance interpolation within 110 km. GOES uses native projection metadata, bilinear sampling and contributing-pixel DQF zero. MRMS uses verified GRIB identity and nearest-neighbor resampling. The existing 57 tests passed during draft preparation. The prior raw verifier reported 6,468 GOES and 6,456 MRMS point comparisons across 4,308 referenced raw files: three locations each, not every pixel. The raw verifier was not rerun for this writing task. The 12- and 72-sample regression results are recorded unchanged. Rainy means any positive pixel across either future target map, not a storm count.

Sources:

- https://github.com/mehulkhajuria/Weather-Forecasting-550-final-project-/tree/4d9ec4f
- docs/RAW_ALIGNMENT_VERIFICATION.json
- docs/REAL_DATA_VERIFICATION.json
- paper/evidence.json

Sources:
docs/REAL_DATA_VERIFICATION.json: coverage.hours
https://github.com/mehulkhajuria/Weather-Forecasting-550-final-project-/tree/4d9ec4f

## 8. Data Validation

Tentative speaker: Mehul; confirm with the group. Suggested time: 65 seconds.

Integrity findings, not forecast scores. The 57 tests passed with warnings as errors in the original session; editorial changes do not alter them. The 12,924 raw checks are recorded results, not rerun here. They cover three locations in each of 4,308 referenced files. The pilot and 72-sample regression references stay unchanged.

Preserved source explanations (reference only):
Preprocessing and quality verification

Tentative speaker: Mehul. Suggested time: 65 seconds.

Numerical processing is past-only selection and feature-specific inverse-distance interpolation within 110 km. GOES uses native projection metadata, bilinear sampling and contributing-pixel DQF zero. MRMS uses verified GRIB identity and nearest-neighbor resampling. The existing 57 tests passed during draft preparation. The prior raw verifier reported 6,468 GOES and 6,456 MRMS point comparisons across 4,308 referenced raw files: three locations each, not every pixel. The raw verifier was not rerun for this writing task. The 12- and 72-sample regression results are recorded unchanged. Rainy means any positive pixel across either future target map, not a storm count.

Sources:

- https://github.com/mehulkhajuria/Weather-Forecasting-550-final-project-/tree/4d9ec4f
- docs/RAW_ALIGNMENT_VERIFICATION.json
- docs/REAL_DATA_VERIFICATION.json
- paper/evidence.json

Sources:
docs/REAL_DATA_VERIFICATION.json
docs/RAW_ALIGNMENT_VERIFICATION.json

## 9. Model Architecture

Tentative speaker: Angelo; confirm with the group. Suggested time: 100 seconds.

GOES history has 3 physical channels; 3×5 numerical history gives 15. Direct fusion has 18 physical channels and overlay fusion 5 before masks. The stored tensors remain unchanged. The numerical-only model predicts the two future maps; it never receives future MRMS predictors. Both satellite FNO variants output +1h and +3h hourly rain maps. Mask interleaving yields 6 GOES, 30 numerical and 8 experimental overlay inputs. Confirm the current model implementation rather than treat these routes as trained systems. Checklist concerns about normalization, masking and OOF remain unresolved.

Preserved source explanations (reference only):
Tensor contract and architecture interface

Tentative speaker: Angelo. Suggested time: 60 seconds.

N is 2,123. The stored time and feature axes are unchanged; a 2D model folds them into channels without rewriting the dataset. Matching Boolean masks and UTC source timestamps accompany these arrays. Current branch wrappers interleave masks with physical channels: 30 numerical, 6 GOES and 4 value/mask output channels. Only two physical target maps exist. They are distinct one-hour amounts, not a three-hour sum or an output temporal-convolution axis. Model output normalization and inverse transforms remain to be confirmed.

Sources:

- https://github.com/mehulkhajuria/Weather-Forecasting-550-final-project-/tree/4d9ec4f
- https://github.com/mehulkhajuria/Weather-Forecasting-550-final-project-/tree/0438d76
- paper/main.tex, Table 1 and Section 5

Direct fusion versus learned overlay

Tentative speaker: Angelo. Suggested time: 90 seconds.

Start with satellite only. Direct fusion appends 15 physical numerical-history channels to three GOES channels. The overlay model instead appends two numerical-model forecasts to three GOES channels. These are predicted future rainfall maps; no observed future MRMS may be included. Current experimental overlay code uses 8 channels because masks are interleaved with the three satellite frames. Do not confuse that implementation count with the 5 physical channels here. Confirm final mask/normalization handling, actual satellite-only training entry point and direct-fusion implementation. The paper separates these proposed architectures from completed experiments.

Sources:

- https://github.com/mehulkhajuria/Weather-Forecasting-550-final-project-/tree/0438d76
- paper/main.tex, Section 5
- paper/completion_checklist.md

Sources:
paper/main.tex, Section 5
paper/completion_checklist.md

## 10. Training and Evaluation

Tentative speaker: Angelo; confirm with the group. Suggested time: 105 seconds.

Conceptual blocks, not final split dates. A is warm-up and excluded from overlay-stage fitting. Purge shared histories and targets, including station lookback, and require earlier fitting labels to have become available. Pass2 delay is not reconstructed and needs a documented rule. Use matched post-warm-up fitting samples and held-out targets for all variants. Keep episodes together. Preserve train-only transforms and masked loss checks. Final splits, thresholds, parameters, hardware and checkpoint evidence remain unconfirmed.

Preserved source explanations (reference only):
Chronological overlays and split leakage

Tentative speaker: Angelo. Suggested time: 80 seconds.

Explain the first fold: train a numerical predictor on warm-up A, then predict B. Train a new eligible earlier-only predictor for C, and so on. A has no leakage-free second-stage training predictions and is excluded. All baselines should use the same post-warm-up fitting samples for a matched comparison. Eligibility includes target end plus defensible publication delay, not merely issuance order. MRMS Pass2 is delayed, so online first-stage retraining and persistence require explicit availability treatment. Keep whole episodes together where feasible and purge shared input/target windows including station lookback. Current branch code does not establish this orchestration.

Sources:

- https://github.com/mehulkhajuria/Weather-Forecasting-550-final-project-/tree/0438d76
- paper/main.tex, Section 6

Experimental design and evaluation

Tentative speaker: Angelo. Suggested time: 70 seconds.

Compare causal reference, numerical only, satellite only, direct fusion, and learned overlay. MAE and RMSE remain in mm after inverse transforms. CSI needs predefined hourly-mm thresholds and empty-denominator rules. Pixel-average errors may reward almost-zero predictions when dry cells dominate, so report rainy/dry and episode-specific behavior. If causal rainfall persistence cannot be supported by the existing archive, disclose that limitation and use a clearly labeled zero-rain or training-only climatology control. Neither reference has been evaluated here. Final hyperparameters, epochs, optimizer, seeds, hardware and checkpoint policy need execution records, not copied code defaults.

Sources:

- paper/main.tex, Sections 6–7
- https://github.com/mehulkhajuria/Weather-Forecasting-550-final-project-/tree/0438d76

Sources:
paper/main.tex, Sections 6–7
paper/completion_checklist.md

## 11. Results (working slide / appendix)

Tentative speaker: Veda; confirm with the group. Suggested time: 0 seconds.

Hidden, editable working slide. Replace the two regions with measured held-out results and genuine forecast comparisons. The detailed metrics table remains in the paper. Do not unhide until results exist.

Preserved source explanations (reference only):
Results placeholder

Tentative speaker: Veda. Suggested time: 45 seconds.

Do not narrate a winner or read pending entries as zero. Replace the native editable table with actual matched held-out metrics. Add same-case forecast and error maps with common units and color scales. Report precision/recall, rainy/dry and episode-level results alongside the main table. Final discussion must assess overlay versus direct fusion and uncertainty, not only satellite-only improvement. This slide intentionally stays provisional until training and evaluation are complete.

Sources:

- paper/main.tex, Section 8 and Table 3

Sources:
paper/main.tex, Section 8

## 12. Limitations

Tentative speaker: Veda; confirm with the group. Suggested time: 65 seconds.

The map averages actual Boolean numerical masks across retained samples, history times and five features at each node. It is not an invented station-support footprint. Numerical validity remains 79.06%. The episode rule requires 24 consecutive fully valid dry hours and can bridge gaps. IDs are retrospective evaluation labels, not model features. ASOS ten-minute latency is assumed, irradiance is absent, and MRMS/GOES have measurement and resampling limits.

Preserved source explanations (reference only):
Limitations and discussion

Tentative speaker: Veda. Suggested time: 55 seconds.

The 2,123 examples overlap in time and are not independent trials. Episode labels use any positive target pixel and require 24 consecutive fully valid dry hours to end an episode; missing intervals can bridge groups. The 39 dry calendar labels are not 39 independent events. Two-station IDW cannot reconstruct a full atmosphere. Irradiance is absent. A single infrared channel is indirect evidence of surface rainfall. Sensor quality and integrity checks do not establish forecast skill. The overlay could help task-oriented compression or discard useful information; both remain hypotheses.

Sources:

- https://github.com/mehulkhajuria/Weather-Forecasting-550-final-project-/tree/4d9ec4f
- paper/main.tex, Section 9

Sources:
presentation/make_visuals.py
https://github.com/mehulkhajuria/Weather-Forecasting-550-final-project-/tree/4d9ec4f

## 13. Conclusion

Tentative speaker: Veda; confirm with the group. Suggested time: 65 seconds.

State the completed data work and the research question, not a performance winner. Update Results, abstract, discussion and conclusion after the actual evaluation. Speaking assignments remain tentative.

Preserved source explanations (reference only):
Conclusion and references

Tentative speaker: Veda. Suggested time: 40 seconds.

Return to the central question: does a leakage-safe learned numerical rainfall overlay improve over direct access to the same features? The data contribution can be stated now; the performance answer cannot. Confirm speaking roles before rehearsing. The draft has 14 minutes of planned narration plus about one minute for transitions. Update the abstract, results, discussion, conclusion and slides 12–14 after actual evaluation; do not rewrite already supported source methodology unless implementation changes.

Sources:

- https://arxiv.org/abs/2010.08895
- https://openreview.net/forum?id=EXHG-A3jlM
- https://arxiv.org/abs/2202.11214
- https://doi.org/10.1029/2024JH000531
- https://proceedings.neurips.cc/paper_files/paper/2020/hash/fa78a16157fed00d7a80515818432169-Abstract.html
- https://arxiv.org/abs/2306.06079
- https://doi.org/10.1038/s41586-023-06184-4
- https://proceedings.iclr.cc/paper_files/paper/2025/hash/ecc276bd799a37e9b66508ed8f609d3d-Abstract-Conference.html

Sources:
paper/completion_checklist.md

## 14. References (1/2) (working slide / appendix)

Tentative speaker: Group; confirm with the group. Suggested time: 0 seconds.

Reference appendix, outside timed narration. Full author lists are in the paper bibliography.

Preserved source explanations (reference only):


Sources:
https://arxiv.org/abs/2010.08895
https://openreview.net/forum?id=EXHG-A3jlM
https://arxiv.org/abs/2202.11214
https://doi.org/10.1029/2024JH000531

## 15. References (2/2) (working slide / appendix)

Tentative speaker: Group; confirm with the group. Suggested time: 0 seconds.

Reference appendix, outside timed narration. Full author lists are in the paper bibliography.

Preserved source explanations (reference only):


Sources:
https://proceedings.neurips.cc/paper_files/paper/2020/hash/fa78a16157fed00d7a80515818432169-Abstract.html
https://arxiv.org/abs/2306.06079
https://doi.org/10.1038/s41586-023-06184-4
https://proceedings.iclr.cc/paper_files/paper/2025/hash/ecc276bd799a37e9b66508ed8f609d3d-Abstract-Conference.html

## 16. Sources and Design (working slide / appendix)

Tentative speaker: Group; confirm with the group. Suggested time: 0 seconds.

The public Slidesgo page and indexed preview descriptions identify a light-blue/dark-blue scientific theme with geometric accents. Editable download and preview-image requests returned HTTP 403; browser access was unavailable. Exact template layouts could not be visually inspected or imported. This deck uses an original restrained academic layout based on the accessible broad direction, not template assets. No promotional preview is a background. The free-template credits requirement is noted on the public page; no actual template is used here, but its design reference is credited. All weather images are observations, never generated or predicted weather.

Preserved source explanations (reference only):


Sources:
https://slidesgo.com/theme/scientific-research-thesis-defense
https://registry.opendata.aws/noaa-goes/
https://mesonet.agron.iastate.edu/request/download.phtml
https://mtarchive.geol.iastate.edu/2026/
https://www.nssl.noaa.gov/projects/mrms/operational/tables.php
https://www.census.gov/geographies/mapping-files/time-series/geo/cartographic-boundary.2025.html
https://github.com/mehulkhajuria/Weather-Forecasting-550-final-project-/tree/4d9ec4f
