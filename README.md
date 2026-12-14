# Weather Forecasting with FNOs - Regional Rainfall

[![Python: 3.13](https://img.shields.io/badge/Python-3.13-3776AB?style=flat-square&logo=python&logoColor=white)](#setup)
[![Model: 2D FNO](https://img.shields.io/badge/Model-2D_FNO-74639a?style=flat-square)](#models)
[![Dataset: 2,123 samples](https://img.shields.io/badge/Dataset-2%2C123_samples-168b99?style=flat-square)](#data)
[![Forecast: +1h / +3h](https://img.shields.io/badge/Forecast-%2B1h_%2F_%2B3h-6854a3?style=flat-square)](#models)
[![Study: Aug–Oct 2026](https://img.shields.io/badge/Study-Aug%E2%80%93Oct_2026-345c86?style=flat-square)](#data)
[![License: PolyForm Noncommercial](https://img.shields.io/badge/License-PolyForm_Noncommercial-orange?style=flat-square)](LICENSE.txt)

<p align="center">
  <img src="docs/readme/banner.png" alt="Weather Forecasting with FNOs" width="100%">
</p>

This repo has the data and model code we used for our Rutgers CS550 Group 14 project. We combine GOES-19 imagery with station observations and compare four FNO input setups for +1h and +3h rainfall prediction on a 32x32 grid.

The final dataset has 2,123 hourly samples from August through October 2026. The code here builds that dataset, trains the models, loads checkpoints and runs the comparison.

The [final report](paper/ProjectPaper.pdf) and [presentation](presentation/Massive%20Data%20Mining%20Final%20Presentation.pptx) are included in the repo. The report includes each member's contribution. [Download Group14_FinalProject.zip](https://github.com/mehulkhajuria/Weather-Forecasting-550-final-project-/releases/download/v1/Group14_FinalProject.zip) for the combined report, slides and code.

---

## Models

| Model | Input channels, including masks | Main entry point |
|---|---:|---|
| Numerical only | 30 | `scripts/train_numerical_fnn_with_validity.py` |
| GOES only | 6 | `scripts/train_goes_fnn_with_validity.py` |
| GOES + direct numerical | 36 | `scripts/train_direct_fusion.py` |
| GOES + predicted rainfall | 10 | `scripts/train_goes_overlaid_numerical.py` |

The overlay uses two rainfall maps predicted by earlier numerical models, not the observed future rainfall. We use four causal out-of-fold (OOF) numerical fits to build those inputs. The implementation is NeuralOperator FNO, not AFNO.

![Direct fusion and learned overlay](docs/readme/model_comparison.png)

Direct fusion and learned-overlay inputs from our final presentation.

### Training settings

| Setting | Value |
|---|---|
| Model | 2D FNO |
| Fourier modes | `(12, 12)` |
| Hidden channels | `32` |
| Positional embedding | grid |
| Output | 4 interleaved channels / 2 rainfall maps |
| Optimizer | AdamW |
| Learning rate | `0.003` |
| Weight decay | `0.0001` |
| Batch size | `8` |
| Epochs | `100` |
| Scheduler | CosineAnnealingLR |
| Scheduler T_max | `100` |
| Minimum learning rate | `0.00003` |
| Seed | `550` |
| Checkpoint choice | lowest normalized validation MSE |
| Normalization | fit using training rows only |

The main comparison uses 1,405 training, 192 validation and 493 test examples, with 33 boundary exclusions. The three GOES-based models use the same 779-example training subset after the OOF warm-up/boundary exclusions. The original comparison settings and sample indices are in `experiments/comparison_manifest.json`. We left that file unchanged.

---

## Data

We attempted every hourly issuance from August 1, 2026 00:00 UTC through November 1, 2026 00:00 UTC, exclusive. That gives 2,208 attempted hours: 2,123 usable samples and 85 excluded hours. The usable samples include 923 rainy and 1,200 dry hours.

![Dataset pipeline](docs/readme/dataset_pipeline.png)

Data pipeline used to build supervised.npz from GOES-19, ASOS and MRMS.

![Dataset counts](docs/readme/dataset_counts.png)

| Array | Shape | Contents |
|---|---|---|
| `X_numerical` | `(2123,3,5,32,32)` | temperature, dew point, humidity, wind speed, pressure |
| `X_goes` | `(2123,3,1,32,32)` | Band 13 brightness temperature in K |
| `Y_rain_mm` | `(2123,2,32,32)` | one-hour rainfall accumulations in mm |

The numerical units are C, C, %, m/s and hPa, in that order. Inputs are at t-2h, t-1h and t. Targets end at t+1h and t+3h; the second target is not cumulative three-hour rain. Matching masks, UTC timestamps, coordinates and episode labels are included. A zero with a false mask is missing data, not a measurement.

The grid covers 39.2-41.2 N and -75.3 to -73.0 longitude. Numerical grids come from TTN/EWR station observations, so they do not provide the coverage of a full atmospheric reanalysis. Station selection assumes a 10-minute reporting delay.

![Example inputs and targets](docs/readme/example_sample.png)

One sample from the final dataset: current GOES/numerical inputs and the two rainfall targets. The banner uses the current GOES frame from the same sample with an infrared color scale.

Put the dataset at `data/processed/supervised.npz`, or pass its location with `--data`. Its SHA-256 is:

```text
f1490d9d1acb3d11027f24c33b05d313574b5a6cf52541feaffcab35bc87e842
```

---

## Setup

Use Python 3.11 or newer. We used Python 3.13 for the Windows checks. Create a local environment:

```powershell
py -3.13 -m venv .venv
```
Activate it if necessary:
```powershell
.\.venv\Scripts\activate1.psh
.\.venv\Scripts\python.exe -m pip install -e ".[all]"
.\.venv\Scripts\python.exe -m pip install -r requirements-numerical.txt
.\.venv\Scripts\python.exe -m pip check
```

Install the PyTorch build that fits your CPU/CUDA setup first if needed. The model code uses torch 2.14.0 and neuraloperator 2.0.0; CUDA setup depends on the machine. On Linux, use `python3 -m venv .venv` and `.venv/bin/python` instead. The Windows acquisition lock file is separate from the modeling requirements.

## Build the dataset

The full dataset is not in Git because it is large. These scripts download GOES, ASOS and MRMS, cache the files, align the grids/times and build the tensors. A full rebuild is large and slow, so it is not needed just to inspect the code. Run it in a fresh checkout or back up existing data first.

```powershell
# List a small source sample without downloading weather arrays:
.\.venv\Scripts\weather550.exe fetch-sample --at 2026-10-20T18:00:00Z --list-only

# Download and build the August-October dataset:
.\.venv\Scripts\python.exe scripts/build_delivery.py --periods scripts/collection_periods.json --fetch --workers 4
.\.venv\Scripts\python.exe scripts/verify_real_alignment.py --dataset data/processed/supervised.npz --workers 4
.\.venv\Scripts\python.exe scripts/load_dataset.py data/processed/supervised.npz
```

Without `--fetch`, the builder uses cached sources. Missing files and rejected hours are recorded rather than filled in. Raw-alignment checks need the cached source files. `scripts/regenerate_real_subset.ps1` runs the full Windows sequence; despite its name, its default is now the continuous study period. `--selected` chooses the older short periods.

## Quick model check

Run this after placing the dataset:

```powershell
.\.venv\Scripts\python.exe scripts/run_comparison_local.py --smoke `
  --data data/processed/supervised.npz `
  --output data/runs/submission-smoke --device cpu
```

The smoke run is just a quick check that training, parameter updates, checkpoint loading and inference work. It runs one epoch on small subsets, connects the four causal folds to the overlay, and calls the evaluation code. It does not rerun the project results. Use `--resume` to reuse the same run.

## Train the full comparison

If you already have the original numerical checkpoint and its companion files, pass their directory with `--reference-dir`:

```powershell
.\.venv\Scripts\python.exe scripts/run_comparison_local.py --full `
  --data data/processed/supervised.npz --output data/runs/new-comparison `
  --reference-dir data/runs/numerical-fix/job-64567986 --device cpu
```

That directory needs `model.pt`, `model.report.json`, `model.epochs.jsonl` and `test-predictions.npz`. To train a new numerical reference too, use:

```powershell
.\.venv\Scripts\python.exe scripts/run_comparison_local.py --full --train-reference `
  --data data/processed/supervised.npz `
  --output data/runs/new-reference-comparison --device cpu
```

These commands run the full training budget. Use a new output directory and `--device cuda` only with a working CUDA environment. The runner prepares inputs, builds OOF predictions, trains the GOES/direct/overlay models and runs inference/evaluation. It stops if a required reference is missing. `--resume` checks that the inputs, settings and code still match.

## Other model / preprocessing code

Veda's optional feature-processing code is under `scripts/`. It adds hour/day-of-year encodings, observation-age features, optional age filtering and training-range statistics. These extras were not used in the main 30/6/36/10 comparison. Their output stays separate from `supervised.npz`.

```powershell
$env:WEATHER550_NPZ = 'data/processed/supervised.npz'
.\.venv\Scripts\python.exe scripts/prepare_inputs.py --out data/processed/model_inputs.npz --time --doy --obs-age
```

That script leaves the arrays unnormalized. Fit statistics on training rows only. `--log-rain` calculates log1p statistics but does not transform the saved targets.

Angelo's direct-numerical trainer is `scripts/train_goes_with_raw_numerical.py`. The main comparison code under `scripts/` uses a manual loop with normalization saved in the checkpoint. The two paths have different input ordering and checkpoint assumptions, so their checkpoints are not interchangeable. Use `NumericalPredictor.load()` for the main-run checkpoints. Longer development notes are in `HOW_TO_TRAIN.md`.

---

## Project layout

```text
src/weather550/   Data download, preprocessing, alignment and tensors
scripts/          Dataset tools, main model runtime, local/Amarel runners
paper/            Final report PDF
presentation/     Final presentation
experiments/      Original comparison settings and indices
tests/            Data and model checks
docs/readme/      README images and source notes
```

New runs write their own input caches, checkpoints, histories and prediction arrays under the chosen output directory. Smoke runs also write `smoke_report.json`.

Build the code ZIP with:

```powershell
.\.venv\Scripts\python.exe scripts/build_code_submission.py
```

It writes `artifacts/CS550_Group14_Code.zip` with the code, tests, settings, training notes and README images. Data, checkpoints, environments, caches, logs, paper and presentation files are left out.

To package the report, slides and code together for Group 14's final submission:

```powershell
.\.venv\Scripts\python.exe scripts/build_final_submission.py
```

Run this from a Git checkout. It writes `artifacts/Group14_FinalProject.zip` with the complete committed repository inside `Weather-Forecasting-550-final-project-/`, plus another copy of the README, final report PDF and PowerPoint at the top level. The large dataset and checkpoints stay outside Git and the ZIP; the commands above rebuild the data and run the models.

## Tests

```powershell
.\.venv\Scripts\python.exe -m pytest -q -W error
```

Data tests are offline. Model tests need the numerical dependencies. Two expected failures document shared-normalizer behavior; the main runtime uses a separate wrapper for those cases.

## Notes

Data and checkpoints stay outside Git. The earlier numerical run had already used the test interval before the four-model comparison, so the later comparison is not independent confirmation. Keep chronological splits and whole episodes together; episode labels do not prove independent storms. The OOF code also applies the original 24-hour label-availability embargo.

Amarel is optional for local use. Its scripts use allocated SLURM compute nodes, and `CS550_PYTHON` can change the Python executable. The README images can be rebuilt with `python scripts/build_readme_figures.py --data data/processed/supervised.npz`.

## License

The project code uses the [PolyForm Noncommercial License 1.0.0](LICENSE.txt). It allows noncommercial use under the terms in that file. Third-party dependencies, source data and the bundled [Barlow font](docs/readme/fonts/OFL.txt) keep their own terms.

## Data sources

- [NOAA/NESDIS/STAR: GOES-19 Band 13](https://www.star.nesdis.noaa.gov/GOES/conus_band.php?sat=G19&band=13&length=24)
- [NOAA/NSSL: MRMS product tables](https://www.nssl.noaa.gov/projects/mrms/operational/tables.php), including MultiSensor_QPE_01H_Pass2
- [Iowa Environmental Mesonet: ASOS/METAR archive](https://mesonet.agron.iastate.edu/request/download.phtml)
- [NeuralOperator: FNO library](https://neuraloperator.github.io/dev/modules/generated/neuralop.models.FNO.html)

README weather images are samples from the project dataset. GOES imagery is from NOAA/NESDIS and rainfall targets are from NOAA MRMS. They show observations and targets, not model predictions.
