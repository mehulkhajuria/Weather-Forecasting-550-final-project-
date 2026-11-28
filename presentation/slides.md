# CS550 presentation draft: outline and speaker notes

Speaking assignments are suggestions, not final responsibilities. The content totals 840 seconds; reserve about one minute for transitions. All forecast results remain pending.

## 1. Title

Tentative speaker: Veda. Suggested time: 25 seconds.

Introduce the group and distinguish the completed data contribution from the planned forecasting comparison. This is a research draft, not a report of trained-model performance. The title follows the original revised proposal.

Sources:

- https://github.com/mehulkhajuria/Weather-Forecasting-550-final-project-/tree/4d9ec4f

## 2. Motivation and research question

Tentative speaker: Veda. Suggested time: 65 seconds.

Explain why a satellite-only comparison is necessary but insufficient: adding any station information might improve predictions. The key comparison is overlay versus direct features. The overlay contains numerical-model predictions of future precipitation, not observed future MRMS labels. Short-term rain forecasting motivates the study; no operational deployment or model advantage has been demonstrated.

Sources:

- https://arxiv.org/abs/2306.06079
- https://github.com/mehulkhajuria/Weather-Forecasting-550-final-project-/tree/4d9ec4f

## 3. Related work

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

## 4. Completed forecasting data pipeline

Tentative speaker: Mehul. Suggested time: 60 seconds.

Walk through the three source paths. Causal GOES and ASOS histories are inputs; future MRMS is supervision only. The source-to-tensor pipeline is complete, but arrows do not imply models have been trained. All grids have the same coordinates; masks preserve missing measurements. Acquisition, projection, temporal alignment and tensors were left unchanged in this writing task.

Sources:

- https://github.com/mehulkhajuria/Weather-Forecasting-550-final-project-/tree/4d9ec4f
- docs/REAL_DATA_VERIFICATION.json
- paper/main.tex, Section 3

## 5. Weather sources and geography

Tentative speaker: Mehul. Suggested time: 65 seconds.

Use the map to locate TTN at 40.2768 N, 74.8159 W and EWR at 40.6827 N, 74.1693 W. Five numerical features are in fixed order: temperature C, dewpoint C, humidity percent, wind m/s, pressure hPa. Solar irradiance was discussed in the proposal but is absent from the verified dataset. The surrounding domain includes offshore and neighboring areas. Boundaries are Census 2025; station coordinates come from the actual cached CSV.

Sources:

- https://registry.opendata.aws/noaa-goes/
- https://mesonet.agron.iastate.edu/request/download.phtml
- https://www.nssl.noaa.gov/projects/mrms/operational/tables.php
- https://www.census.gov/geographies/mapping-files/time-series/geo/cartographic-boundary.2025.html

## 6. Study-period coverage

Tentative speaker: Mehul. Suggested time: 65 seconds.

Read the coverage image as a day-by-UTC-hour calendar. The full candidate interval ends November 1 at 00:00 exclusive. Retained issuance coverage begins August 1 00:00 and ends October 31 23:00. There are 16 exact missing intervals, recorded in the manifest; the gray September 31 column is not a day. Rejected-hour counts differ from missing-source counts because sources support overlapping samples. Boundary requests include July 31 history and targets through November 1 02:00.

Sources:

- https://github.com/mehulkhajuria/Weather-Forecasting-550-final-project-/tree/4d9ec4f
- docs/REAL_DATA_VERIFICATION.json: coverage.hours and missing_intervals

## 7. Preprocessing and quality verification

Tentative speaker: Mehul. Suggested time: 65 seconds.

Numerical processing is past-only selection and feature-specific inverse-distance interpolation within 110 km. GOES uses native projection metadata, bilinear sampling and contributing-pixel DQF zero. MRMS uses verified GRIB identity and nearest-neighbor resampling. The existing 57 tests passed during draft preparation. The prior raw verifier reported 6,468 GOES and 6,456 MRMS point comparisons across 4,308 referenced raw files: three locations each, not every pixel. The raw verifier was not rerun for this writing task. The 12- and 72-sample regression results are recorded unchanged. Rainy means any positive pixel across either future target map, not a storm count.

Sources:

- https://github.com/mehulkhajuria/Weather-Forecasting-550-final-project-/tree/4d9ec4f
- docs/RAW_ALIGNMENT_VERIFICATION.json
- docs/REAL_DATA_VERIFICATION.json
- paper/evidence.json

## 8. Tensor contract and architecture interface

Tentative speaker: Angelo. Suggested time: 60 seconds.

N is 2,123. The stored time and feature axes are unchanged; a 2D model folds them into channels without rewriting the dataset. Matching Boolean masks and UTC source timestamps accompany these arrays. Current branch wrappers interleave masks with physical channels: 30 numerical, 6 GOES and 4 value/mask output channels. Only two physical target maps exist. They are distinct one-hour amounts, not a three-hour sum or an output temporal-convolution axis. Model output normalization and inverse transforms remain to be confirmed.

Sources:

- https://github.com/mehulkhajuria/Weather-Forecasting-550-final-project-/tree/4d9ec4f
- https://github.com/mehulkhajuria/Weather-Forecasting-550-final-project-/tree/0438d76
- paper/main.tex, Table 1 and Section 5

## 9. Direct fusion versus learned overlay

Tentative speaker: Angelo. Suggested time: 90 seconds.

Start with satellite only. Direct fusion appends 15 physical numerical-history channels to three GOES channels. The overlay model instead appends two numerical-model forecasts to three GOES channels. These are predicted future rainfall maps; no observed future MRMS may be included. Current experimental overlay code uses 8 channels because masks are interleaved with the three satellite frames. Do not confuse that implementation count with the 5 physical channels here. Confirm final mask/normalization handling, actual satellite-only training entry point and direct-fusion implementation. The paper separates these proposed architectures from completed experiments.

Sources:

- https://github.com/mehulkhajuria/Weather-Forecasting-550-final-project-/tree/0438d76
- paper/main.tex, Section 5
- paper/completion_checklist.md

## 10. Chronological overlays and split leakage

Tentative speaker: Angelo. Suggested time: 80 seconds.

Explain the first fold: train a numerical predictor on warm-up A, then predict B. Train a new eligible earlier-only predictor for C, and so on. A has no leakage-free second-stage training predictions and is excluded. All baselines should use the same post-warm-up fitting samples for a matched comparison. Eligibility includes target end plus defensible publication delay, not merely issuance order. MRMS Pass2 is delayed, so online first-stage retraining and persistence require explicit availability treatment. Keep whole episodes together where feasible and purge shared input/target windows including station lookback. Current branch code does not establish this orchestration.

Sources:

- https://github.com/mehulkhajuria/Weather-Forecasting-550-final-project-/tree/0438d76
- paper/main.tex, Section 6

## 11. Experimental design and evaluation

Tentative speaker: Angelo. Suggested time: 70 seconds.

Compare causal reference, numerical only, satellite only, direct fusion, and learned overlay. MAE and RMSE remain in mm after inverse transforms. CSI needs predefined hourly-mm thresholds and empty-denominator rules. Pixel-average errors may reward almost-zero predictions when dry cells dominate, so report rainy/dry and episode-specific behavior. If causal rainfall persistence cannot be supported by the existing archive, disclose that limitation and use a clearly labeled zero-rain or training-only climatology control. Neither reference has been evaluated here. Final hyperparameters, epochs, optimizer, seeds, hardware and checkpoint policy need execution records, not copied code defaults.

Sources:

- paper/main.tex, Sections 6–7
- https://github.com/mehulkhajuria/Weather-Forecasting-550-final-project-/tree/0438d76

## 12. Results placeholder

Tentative speaker: Veda. Suggested time: 45 seconds.

Do not narrate a winner or read pending entries as zero. Replace the native editable table with actual matched held-out metrics. Add same-case forecast and error maps with common units and color scales. Report precision/recall, rainy/dry and episode-level results alongside the main table. Final discussion must assess overlay versus direct fusion and uncertainty, not only satellite-only improvement. This slide intentionally stays provisional until training and evaluation are complete.

Sources:

- paper/main.tex, Section 8 and Table 3

## 13. Limitations and discussion

Tentative speaker: Veda. Suggested time: 55 seconds.

The 2,123 examples overlap in time and are not independent trials. Episode labels use any positive target pixel and require 24 consecutive fully valid dry hours to end an episode; missing intervals can bridge groups. The 39 dry calendar labels are not 39 independent events. Two-station IDW cannot reconstruct a full atmosphere. Irradiance is absent. A single infrared channel is indirect evidence of surface rainfall. Sensor quality and integrity checks do not establish forecast skill. The overlay could help task-oriented compression or discard useful information; both remain hypotheses.

Sources:

- https://github.com/mehulkhajuria/Weather-Forecasting-550-final-project-/tree/4d9ec4f
- paper/main.tex, Section 9

## 14. Conclusion and references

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
