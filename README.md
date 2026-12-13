# CS550 Weather Forecasting

This repository contains Group 14's data and model code for Fourier-Based Weather Prediction by Combining Satellite Imagery and Numerical Observations. We collect GOES imagery, station observations and hourly rainfall, align them on one grid, and compare four FNO configurations using the same forecast times. The original team trainers and the later fixed comparison runtime are both included.

## Models

| Frozen comparison | Interleaved input channels | Entry point |
|---|---:|---|
| Numerical only | 30 | `scripts/train_numerical_fnn_with_validity.py` |
| GOES only | 6 | `scripts/train_goes_fnn_with_validity.py` |
| GOES + direct numerical observations | 36 | `scripts/train_direct_fusion.py` |
| GOES + predicted numerical rainfall overlay | 10 | `scripts/train_goes_overlaid_numerical.py` |

Each value channel has a validity channel. The models store four output channels, of which two are physical rainfall maps: one-hour accumulation ending at +1h and at +3h. The second map is not cumulative three-hour rainfall. Predicted mask channels are not used as ground-truth validity. These are NeuralOperator FNOs, not AFNOs.

The fixed comparison uses 2D FNOs with modes (12,12), width 32, seed 550, batch 8, AdamW at 0.003, weight decay 0.0001 and a 100-epoch cosine schedule. It uses four causal numerical fits for overlay generation. The three satellite variants share 779 post-warm-up training examples. The outer split contains 1,405 training, 192 validation and 493 test examples, with 33 boundary exclusions. Exact indices and settings are in `experiments/comparison_manifest.json`.

## Data

The study interval is August 1, 2026 00:00 UTC through November 1, 2026 00:00 UTC, exclusive. Of 2,208 possible hourly issuances, 2,123 were retained: 923 rainy and 1,200 dry. The 85 exclusions are recorded in the original data verification reports on `main`.

| Array | Shape | Units |
|---|---|---|
| `X_numerical` | `(2123,3,5,32,32)` | C, C, %, m/s, hPa |
| `X_goes` | `(2123,3,1,32,32)` | Kelvin |
| `Y_rain_mm` | `(2123,2,32,32)` | mm |

The numerical order is temperature, dew point, relative humidity, wind speed and pressure. Inputs use t-2h, t-1h and t. Corresponding masks, UTC timestamps, coordinates, episode labels and source metadata are stored with the arrays. Missing zero placeholders are not measured zeros.

Place the dataset at `data/processed/supervised.npz`, or pass `--data` to the local runner. Its SHA-256 is:

```text
f1490d9d1acb3d11027f24c33b05d313574b5a6cf52541feaffcab35bc87e842
```

The sources are GOES-19 ABI-L2-CMIPC Band 13, IEM ASOS/METAR from TTN and EWR, and NOAA MRMS MultiSensor_QPE_01H_Pass2. The 32x32 grid covers 39.2-41.2 N and -75.3 to -73.0 longitude. Station features are interpolated observations from two stations, not a complete atmospheric reanalysis. ASOS selection assumes a 10-minute reporting delay. MRMS Pass2 is used for labels only.

## Setup

Use Python 3.11 or newer. Python 3.13 was used for Windows acquisition and local checks. Create an environment on each machine; do not copy a virtual environment from another computer.

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[all]"
.\.venv\Scripts\python.exe -m pip install -r requirements-numerical.txt
.\.venv\Scripts\python.exe -m pip check
```

Install the appropriate PyTorch build for your CPU/CUDA environment before the numerical requirements if needed. The tested modeling interface uses torch 2.14.0 and neuraloperator 2.0.0; CUDA installation is hardware-specific. On Linux, use `python3 -m venv .venv` and `.venv/bin/python` for the same commands. The Windows acquisition lock file is separate from the modeling requirements.

## Reproduce the data

The continuous collection and assembly code is retained from `main`. Requests are bounded by day, cached and resumable. A complete rebuild is large and writes into `data/raw`, `data/processed` and the data-verification reports. Use a fresh checkout or preserve existing artifacts first; a rebuild is not needed just to inspect the submission.

```powershell
# List a bounded source sample without downloading its weather arrays:
.\.venv\Scripts\weather550.exe fetch-sample --at 2026-10-20T18:00:00Z --list-only

# Acquire and assemble the configured August-October study:
.\.venv\Scripts\python.exe scripts/build_delivery.py --periods scripts/collection_periods.json --fetch --workers 4
.\.venv\Scripts\python.exe scripts/verify_real_alignment.py --dataset data/processed/supervised.npz --workers 4
.\.venv\Scripts\python.exe scripts/load_dataset.py data/processed/supervised.npz
```

The full Windows sequence is also in `scripts/regenerate_real_subset.ps1`; despite its original name, it defaults to the continuous study configuration. `--selected` explicitly selects the older short periods. Without `--fetch`, the delivery builder assembles cached sources. Missing source files and rejected hours are recorded rather than filled with fabricated observations. Raw alignment verification requires the original cached GOES and MRMS sources. The code ZIP omits the large historical verification reports; the scripts can create them again in `docs/`.

## Check the models

After placing the original dataset, run the bounded check:

```powershell
.\.venv\Scripts\python.exe scripts/run_comparison_local.py --smoke --data data/processed/supervised.npz --output data/runs/submission-smoke --device cpu
```

Smoke mode validates the dataset, trains one epoch on small permitted subsets, checks numerical/GOES/direct/overlay inputs, generates four causal fold artifacts, saves and reloads checkpoints, and invokes evaluation on diagnostic predictions. It uses the existing training functions. Its logs and predictions are reproducibility checks, not project results. It does not regenerate historical performance tables. Use `--resume` to reuse an unchanged smoke run.

## Run the full comparison

Only run this when you intend to train a new comparison. It is not required for the submission smoke check.

```powershell
# Reuse the exact original numerical reference, if you have its local artifacts:
.\.venv\Scripts\python.exe scripts/run_comparison_local.py --full --data data/processed/supervised.npz --output data/runs/new-comparison --reference-dir data/runs/numerical-fix/job-64567986 --device cpu

# Or explicitly train a NEW numerical reference as part of a new run:
.\.venv\Scripts\python.exe scripts/run_comparison_local.py --full --train-reference --data data/processed/supervised.npz --output data/runs/new-reference-comparison --device cpu
```

Use `--device cuda` only with a working CUDA environment. The runner prepares inputs, trains or reuses the numerical reference, generates causal numerical predictions, trains the three satellite configurations, and runs inference/comparison through the existing modules. A historical reference must contain `model.pt`, `model.report.json`, `model.epochs.jsonl` and `test-predictions.npz`. Its checksum, source dataset and split are checked. If it is missing, the runner stops instead of training a replacement automatically. A new reference is never labeled job 64567986.

`--resume` requires the same run signature and code. A different configuration needs a new directory. Historical comparison/reference directories are protected. `--reference-dir` also works on the existing `comparison_experiments.py --stage summary` interface, without changing the provenance path in the frozen manifest.

## Team preprocessing and model scripts

Veda's `scripts/feature_processing.py`, `scripts/prepare_inputs.py`, `scripts/check_alignment.py` and `tests/test_feature_processing.py` are preserved from commit e85d1b9. They support local-time/day-of-year encoding, observation ages, optional age filtering, training-range statistics, channel names and model-ready inputs. These optional features were not inputs to the frozen 30/6/36/10 comparison. Their output is separate from `supervised.npz`.

```powershell
$env:WEATHER550_NPZ = 'data/processed/supervised.npz'
.\.venv\Scripts\python.exe scripts/prepare_inputs.py --out data/processed/model_inputs.npz --time --doy --obs-age
```

The preparation script leaves data unnormalized. Fit/apply statistics on the permitted training rows only. `--log-rain` calculates statistics on log1p rainfall; it does not transform the saved targets.

Angelo's original FNO/Trainer/DefaultDataProcessor implementations are in `team_models/`, with the original filenames and training notes. The shared loader additions and `scripts/train_goes_with_raw_numerical.py` from 39a15eb are also present. `scripts/train_numerical_fnn.py` remains as the earlier numerical implementation. These are team implementations, not replacements for the fixed comparison runtime. The original GOES experiment still loads numerical tensors; the supported six-channel GOES path is the entry point in the Models table. The original direct trainer puts numerical channels before GOES, while the frozen direct path puts GOES before numerical. Their checkpoints should not be interchanged.

The fixed runtime uses a manual loop and saves fitted normalization with its checkpoints. Original Trainer scripts retain their own preprocessing/checkpoint assumptions, including the shared-normalizer issues documented by expected-failure tests. Load fixed-runtime checkpoints through `NumericalPredictor.load()`. Source commits, file mappings and compatibility edits are recorded in `docs/CODE_PROVENANCE.json`. Team comments and original trainer sources have not been polished or relabeled as obsolete.

## Outputs

Each new run gets its own prepared-input cache, source metadata, numerical fold directories, checkpoints with normalization state, histories, prediction arrays and completion receipts. Full runs can produce comparison summaries in their own output directory. Smoke runs produce `smoke_report.json` and diagnostic prediction files instead. Historical results stay at their original locations and are not refreshed by smoke mode.

## Tests

```powershell
.\.venv\Scripts\python.exe -m pytest -q -W error
```

Acquisition tests are offline. Modeling tests require the numerical dependencies. Veda's feature-processing tests are included. Two expected failures retain the known shared-normalizer issues; the fixed runtime uses its tested wrapper rather than changing those shared functions.

## Repository layout

```text
src/weather550/       Source acquisition, preprocessing, alignment and tensors
scripts/              Collection, fixed model runtime, inference and local/SLURM runners
team_models/          Angelo's original Trainer implementations and matching helpers
experiments/          Frozen comparison manifest
tests/               Data, feature-processing and model contract tests
docs/                 Provenance and historical verification records
```

Build the code-only submission with:

```powershell
.\.venv\Scripts\python.exe scripts/build_code_submission.py
```

The output is `artifacts/CS550_Group14_Code.zip`. It includes code, tests, configuration, README and the frozen manifest, with per-file checksums. It excludes datasets, checkpoints, environments, caches, SLURM logs, large historical verification exports, paper and presentation. Exclusion from the ZIP does not delete anything from the repository.

## Notes

Large data and model artifacts are outside Git. The frozen manifest preserves historical paths and settings; local overrides do not rewrite it. Historical numerical job 64567986 evaluated this test interval before the matched comparison, so the later comparison is not independent confirmation. Episode labels do not establish independent storms. Normalization uses training rows only, and overlay fitting/selection obeys the causal fold boundaries and assumed 24-hour label-availability embargo.

Amarel support is optional for local users. Its batch scripts remain available; `CS550_PYTHON` overrides the executable in `scripts/amarel_comparisons.sbatch`. All heavy cluster work belongs on allocated SLURM compute nodes. A smoke pass establishes that the code path runs, not that the model has forecasting skill.
