# CS550 final working presentation

16 main slides plus three reference/source appendix slides. All 19 slides are visible. Slides 9–11, 13–14 reserve editable space for unfinished model work and results; slide 16 reserves the final takeaway. Speaking assignments are tentative. The suggested completed-talk timing is 875 seconds plus transitions.

## 1. Title

Suggested speaker: Veda; 20 seconds when complete.

Introduce the project and group. The GOES field is an observed C13 image from August 20, 2026, scan start 22:56:17 UTC. We have finished the data pipeline; model experiments and conclusions remain open.

Sources:

- https://github.com/mehulkhajuria/Weather-Forecasting-550-final-project-/tree/4d9ec4f
- paper/evidence.json

## 2. The Forecasting Problem

Suggested speaker: Veda; 50 seconds when complete.

Rainfall can move, strengthen or weaken over a few hours. Cloud-top infrared structure is indirect evidence of surface precipitation, while stations are local. The image is observed MRMS rainfall for the hour ending August 21 at 00:00 UTC, not a prediction. It is the +1h label of the selected August 20 23:00 issuance; selection by maximum mean target rainfall is documented in the figure script.

Sources:

- https://www.nssl.noaa.gov/projects/mrms/operational/tables.php
- https://github.com/mehulkhajuria/Weather-Forecasting-550-final-project-/tree/4d9ec4f
- paper/evidence.json

## 3. Why Combine the Observations?

Suggested speaker: Veda; 45 seconds when complete.

GOES supplies cloud patterns across the domain. TTN/EWR supply local surface measurements, including temperature, dew point, humidity, wind and pressure. Interpolating two stations does not create a dense atmospheric analysis. This motivates fusion but is not evidence of improved forecasts. MetNet-3 provides broader context for combining sparse and dense observations.

Sources:

- https://arxiv.org/abs/2306.06079
- https://registry.opendata.aws/noaa-goes/
- https://mesonet.agron.iastate.edu/request/download.phtml

## 4. Previous Work with Fourier Models

Suggested speaker: Veda; 70 seconds when complete.

Li motivates Fourier-space spatial operators; Guibas introduces the distinct AFNO token mixer. FourCastNet uses AFNO for dense global reanalysis forecasting. Johncox connects GOES observations with FNO, but retrieves contemporaneous rainfall rather than future accumulations. Our planned satellite backbone is a 2D FNO, not an interchangeable AFNO or generic Fourier neural network. MetNet-3, SEVIR and NowcastNet remain related context in the paper and appendix.

Sources:

- https://arxiv.org/abs/2010.08895
- https://openreview.net/forum?id=EXHG-A3jlM
- https://arxiv.org/abs/2202.11214
- https://doi.org/10.1029/2024JH000531

## 5. Our Research Question

Suggested speaker: Veda; 55 seconds when complete.

Does a numerical predictor help by turning historical measurements into two predicted future rainfall maps, beyond direct access to those measurements? Satellite only controls for adding numerical information; direct fusion controls for the learned representation. No observed future MRMS map is an input. These are proposed comparisons, not completed experiments.

Sources:

- paper/main.tex, Sections 1 and 5

## 6. The Weather Data

Suggested speaker: Mehul; 65 seconds when complete.

GOES-19 ABI-L2-CMIPC C13 supplies brightness temperature in K. IEM TTN/EWR ASOS supplies temperature C, dew point C, humidity %, wind m/s and pressure hPa, in that order. NOAA MRMS MultiSensor_QPE_01H_Pass2 supplies separate hourly rainfall labels in mm. The shared grid is 32×32 over 39.2–41.2 N and 75.3–73.0 W. TTN is (40.2768,-74.8159), EWR (40.6827,-74.1693). Solar irradiance is absent. Boundaries are from the Census Bureau.

Sources:

- https://registry.opendata.aws/noaa-goes/
- https://mesonet.agron.iastate.edu/request/download.phtml
- https://www.nssl.noaa.gov/projects/mrms/operational/tables.php
- https://www.census.gov/geographies/mapping-files/time-series/geo/cartographic-boundary.2025.html

## 7. Building the Dataset

Suggested speaker: Mehul; 75 seconds when complete.

This pipeline is implemented. Cached source files are reused in bounded batches. GOES must be published by each historical tick and no more than 20 minutes old; native projection and bilinear sampling require all contributing DQF values to be zero. ASOS selects reports 10–90 minutes before each tick, converts units and applies feature-specific IDW within 110 km. MRMS checks GRIB2 identity, geometry and valid time before nearest-neighbor sampling. History is t−2h,t−1h,t. Targets cover (t,t+1h] and (t+2h,t+3h], never a three-hour sum. Missing values have masks and zero placeholders. Input history and labels may cross study boundaries.

Sources:

- https://github.com/mehulkhajuria/Weather-Forecasting-550-final-project-/tree/4d9ec4f
- paper/main.tex, Section 3

## 8. Dataset and Validation

Suggested speaker: Mehul; 85 seconds when complete.

The study spans August 1 through October 31, 2026: 2,208 possible hourly issuances, all attempted; 2,123 retained and 85 excluded. Exclusions are 53 unavailable MRMS targets, 8 unavailable causal GOES histories and 24 GOES quality failures across 16 gaps. Rainy/dry counts are 923/1,200; rainy means any positive valid target pixel at either horizon. Numerical validity is 79.06%; retained GOES and targets are 100% valid. Daily bars preserve the existing verified counts. The 57 tests and 12,924 raw-point checks are recorded validation, not new forecast scores or rerun in this slide revision. Raw checks cover three locations per referenced file: 6,468 GOES and 6,456 MRMS. All original 12- and 72-sample regression records remain unchanged.

Sources:

- https://github.com/mehulkhajuria/Weather-Forecasting-550-final-project-/tree/4d9ec4f
- docs/REAL_DATA_VERIFICATION.json
- docs/RAW_ALIGNMENT_VERIFICATION.json

## 9. Preparing Inputs for the Models

Suggested speaker: Angelo / Veda; 30 seconds when complete.

Reserved for confirmed modeling preprocessing, separate from completed acquisition. The stored arrays remain X_goes (N,3,1,32,32), X_numerical (N,3,5,32,32), Y_rain_mm (N,2,32,32). A 2D approach can fold history into 3 satellite and 15 numerical physical channels; masks add channels. Do not describe train-only normalization, mask handling, embeddings, additional transforms or actual final input shapes as implemented until confirmed. Preserve the checklist questions about interleaved masks, appended overlay normalization, inverse transforms, test normalizers and masked-loss numerator.

Sources:

- paper/main.tex, Sections 5–6
- paper/completion_checklist.md

## 10. The Numerical Forecasting Model

Suggested speaker: Angelo; 40 seconds when complete.

Reserved for the numerical-only predictor: historical numerical observations lead to two predicted hourly rainfall maps ending at +1h and +3h. It is both a baseline and the first stage of the overlay. The diagram area deliberately contains no final layers, dimensions, Fourier modes, hyperparameters or checkpoint claims. Confirm the architecture, valid-mask convention, normalization and physical-unit inverse transform from the actual run.

Sources:

- paper/main.tex, Section 5
- paper/completion_checklist.md

## 11. Satellite and Fusion Models

Suggested speaker: Veda; 55 seconds when complete.

Three editable rows await confirmed diagrams. Satellite only uses the GOES history; direct fusion adds historical numerical fields; learned fusion adds the numerical model’s two predicted future rainfall maps. Physical-channel concepts are 3,18,5 respectively before masks, not finalized input counts. Store histories unchanged and reshape only on the model side. Actual layer counts, channels, embeddings, masks and trained configurations must come from the model authors. Future MRMS remains labels only.

Sources:

- paper/main.tex, Section 5
- paper/completion_checklist.md

## 12. Training and Evaluation

Suggested speaker: Angelo; 90 seconds when complete.

The chronology diagram is a proposed forward-chaining scheme, not selected dates. A is warm-up and has no second-stage training overlays. To predict a block, fit the numerical model on earlier eligible blocks only; fitting labels must have ended and become available before that cutoff. Purge overlapping history/target windows including station lookback, and keep whole episodes together where feasible. Use matched post-warm-up examples and forecast horizons across baselines, train-only normalization, and mask-aware losses. Pass2 label latency is not reconstructed; causal persistence cannot assume delayed rainfall was available at issuance. Report MAE/RMSE in mm and CSI, precision/recall with predefined thresholds and empty-denominator rules; include rainy/dry and episode analyses. Normalizers, dates, settings and run records remain unconfirmed.

Sources:

- paper/main.tex, Sections 6–7
- paper/completion_checklist.md

## 13. Results

Suggested speaker: Group; 45 seconds when complete.

Reserved for a measured performance table and a real same-case forecast comparison. Include the causal reference, numerical only, satellite only, direct fusion and learned overlay. All entries must come from matched held-out evaluation in physical units. No scores, plots, predicted maps or winning method are supplied now. Both editable areas remain visible so the team can fill them.

Sources:

- paper/main.tex, Section 8

## 14. Analysis

Suggested speaker: Group; 45 seconds when complete.

Reserved for interpretation after evaluation: which method performs better, whether overlay improves over direct fusion, +1h versus +3h behavior, rain-event performance, failures and tradeoffs. Do not preselect a winner. Separate interpretation from the Results table and account for overlapping hours and episode-group uncertainty.

Sources:

- paper/main.tex, Sections 8–9

## 15. Limitations

Suggested speaker: Veda; 55 seconds when complete.

The existing image averages numerical-mask validity over samples, history and features; it is observed coverage metadata, not a forecast or invented support map. Two stations are sparse; missingness and quality filtering may affect the weather represented. The study covers one region and three months. Thirteen reproducible episode groups do not prove independence; groups end after 24 fully valid dry hours and can bridge missing gaps. ASOS ten-minute latency is an assumption; irradiance is absent and MRMS has measurement and latency limitations. Add model-specific limitations only after evaluation.

Sources:

- https://github.com/mehulkhajuria/Weather-Forecasting-550-final-project-/tree/4d9ec4f
- paper/main.tex, Section 9

## 16. Why This Comparison Matters

Suggested speaker: Veda; 50 seconds when complete.

We investigate whether local surface observations help Fourier-based models use satellite imagery for regional short-term rainfall forecasting. Data acquisition and alignment are finished, so the variants can be compared on the same historical examples. The research value is learning whether an intermediate rainfall forecast adds useful structure beyond directly combining the inputs. This contributes to how observation-based forecasting methods are designed and evaluated; it is not a claim of improved accuracy. Fill the small takeaway area only after the measured comparison supports a conclusion.

Sources:

- paper/main.tex, Sections 1, 9–10

## 17. References (1/2)

Suggested speaker: Group; 0 seconds when complete.

Reference appendix: FNO, AFNO, FourCastNet and GOES/FNO retrieval. Full titles are retained from the corrected source and full author lists are in the paper.

Sources:

- https://arxiv.org/abs/2010.08895
- https://openreview.net/forum?id=EXHG-A3jlM
- https://arxiv.org/abs/2202.11214
- https://doi.org/10.1029/2024JH000531

## 18. References (2/2)

Suggested speaker: Group; 0 seconds when complete.

Reference appendix: SEVIR, MetNet-3, NowcastNet and Latent-EnSF. SEVIR VIL is not our hourly rainfall target; these sources motivate related observation-based work, not scores for our experiments.

Sources:

- https://proceedings.neurips.cc/paper_files/paper/2020/hash/fa78a16157fed00d7a80515818432169-Abstract.html
- https://arxiv.org/abs/2306.06079
- https://doi.org/10.1038/s41586-023-06184-4
- https://proceedings.iclr.cc/paper_files/paper/2025/hash/ecc276bd799a37e9b66508ed8f609d3d-Abstract-Conference.html

## 19. Sources and Design

Suggested speaker: Group; 0 seconds when complete.

Weather maps and masks come from the verified project data; Census boundaries and data providers are attributed. Conceptual diagrams are original. This revision imports the user-supplied corrected PowerPoint, preserving its images, layouts and style. Slidesgo is only the earlier design reference and is not scientific evidence or an imported third-party template.

Sources:

- https://registry.opendata.aws/noaa-goes/
- https://mesonet.agron.iastate.edu/request/download.phtml
- https://www.nssl.noaa.gov/projects/mrms/operational/tables.php
- https://www.census.gov/geographies/mapping-files/time-series/geo/cartographic-boundary.2025.html
- https://mtarchive.geol.iastate.edu/2026/
- https://slidesgo.com/theme/scientific-research-thesis-defense
