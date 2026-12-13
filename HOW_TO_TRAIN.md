The committed comparison manifest is historical provenance. For cluster reconciliation, use a runtime copy with --manifest rather than updating that committed file.

For the submission setup and local smoke/full runner, start with README.md. The detailed notes below retain the earlier numerical/comparison workflow; the original team Trainer notes are also preserved in team_models/HOW_TO_TRAIN.md.

# Numerical training on `numerical-fix`

The numerical model still takes 30 interleaved value/mask channels and returns four channels: +1h value/mask, then +3h value/mask. There are two physical rainfall maps. GOES-only remains six channels and the overlay remains ten. This branch does not change either satellite script or the shared preprocessing helpers.

The old inference call reversed the target and prediction, so it could select predicted masks. Inference also skipped normalization. NeuralOperator 2.0.0's default processor computes training loss in normalized space and evaluation loss in physical space, so those numbers cannot be compared directly. The old testing normalizers were fitted and overwritten locally but never used by the training processor. They have been removed from the numerical path. We could not reconstruct Angelo's earlier 5,000-epoch measurements or his uncommitted scheduler setting. A compute-node replay also exposed cuDNN's TF32 default: numerical training and inference now explicitly use IEEE FP32. The inference helper restores the caller's precision settings afterward. See [PyTorch's precision controls](https://docs.pytorch.org/docs/stable/notes/cuda.html#tensorfloat-32-tf32-on-ampere-and-later-devices).

`numerical_runtime.py` uses the shared training-only statistics, preserves binary masks exactly and leaves missing input placeholders at zero after transformation. Constant training channels use unit scale. It stores fitted means/scales, model weights/configuration, feature/channel order, units, checksum, split, versions and run settings in one `.pt` bundle. Legacy weight-only checkpoints lack this information and are rejected rather than silently refitting on inference data. The four-output FNO architecture is preserved, but the new bundle is loaded through `NumericalPredictor.load`, not `FNO.from_checkpoint`.

The shared `provide_normalizer()` returns `UnitGaussianNormalizer`, whose additive epsilon slightly rescales odd mask channels. Its generic transform also shifts invalid zero measurements. The owner-review expected-failure test demonstrates the first issue; numerical tests verify the isolated wrapper fixes both. No patch to the shared file is included. The current shared `MaskedMSELoss` already masks its numerator and is reused. Numerical scoring rejects all-invalid labels instead of reporting a misleading zero error.

## Local diagnostic and inference

From the repository root, use a dedicated environment. Keep acquisition dependencies in the existing `.venv` if preferred.

```powershell
py -3.13 -m venv .venv-numerical
.\.venv-numerical\Scripts\python.exe -m pip install -r requirements-numerical.txt
.\.venv-numerical\Scripts\python.exe scripts/train_numerical_fnn_with_validity.py 478 479 478 479 data/runs/numerical-fix/one-sample.pt 500 --diagnostic-overlap --batch-size 1
.\.venv-numerical\Scripts\python.exe scripts/test_inference.py 478 data/runs/numerical-fix/one-sample.pt --reference data/runs/numerical-fix/one-sample.reference.npz --output data/runs/numerical-fix/reloaded.json --plot data/runs/numerical-fix/rainfall.png
.\.venv-numerical\Scripts\python.exe -m pytest tests/test_numerical_runtime.py -q -W error
```

Sample 478 is the rainy 2026-08-20 22:00 UTC issuance. Shared training/validation data are intentional only in this one-sample diagnostic, not a forecasting evaluation. Start with 200 epochs when investigating another environment. Check the report, actual maps, gradient/update norms, pre-save prediction reference and fresh-process reload. Loss reduction alone is insufficient. Errors named `normalized_mse` are dimensionless; physical MSE is mm², RMSE/MAE are mm. The cosine schedule decays once over the requested epoch count instead of cycling every 30 epochs. AdamW and the original FNO configuration are retained.

## Amarel setup and provisional study run

Use the existing `amarel` shortcut, NetID and key. Its HostName is now `amarel-new.hpc.rutgers.edu`. Both SSH files were backed up before that one-line edit. Strict checking matched an already-stored key; no changed key was accepted or removed. That does not constitute new OARC confirmation. Never disable host-key checking or overwrite the Stockvick project/environment.

The dedicated directory is `/scratch/mk2147/cs550-numerical-fix`. Its dataset is the unchanged verified original (SHA-256 `f1490d9d1acb3d11027f24c33b05d313574b5a6cf52541feaffcab35bc87e842`). Veda's rebuilt schema has not been found or approved. Any study run here is provisional, not the final post-processed experiment.

The November 29 run `64567986` completed 100 epochs on an L40S in `gpuk010`, then kept epoch 2 by validation loss. Its 493 held-out examples gave MSE 0.5022 mm² and RMSE 0.7086 mm, compared with 0.5563 mm² and 0.7459 mm for zero rain. MAE was worse: 0.2185 versus 0.1136 mm. The model misses localized intense rain and predicts some rain on dry cases. These are provisional numerical-only results, not a completed model comparison. The full record is in `docs/NUMERICAL_MODEL_VERIFICATION.json`; retrieved files are in `data/runs/numerical-fix/job-64567986/`, including the checkpoint, readable normalization/configuration manifest, scores, predictions, figures and logs. Windows replay of every saved test prediction passed with maximum difference 0.000000536 mm. The original NPZ is also archived at `data/runs/numerical-fix/source-supervised.npz` so later dataset rebuilding does not erase this run's reference.

Local transfer, after secure SSH works:

```powershell
scp scripts/numerical_runtime.py scripts/numerical_splits.py scripts/train_numerical_fnn_with_validity.py scripts/test_inference.py scripts/inspect_processed_data.py scripts/amarel_numerical.sbatch scripts/amarel_numerical_setup.sbatch amarel:/scratch/mk2147/cs550-numerical-fix/scripts/
scp requirements-numerical.txt amarel:/scratch/mk2147/cs550-numerical-fix/
scp data/processed/supervised.npz amarel:/scratch/mk2147/cs550-numerical-fix/data/processed/
```

On Amarel, submit setup and the smoke test to compute nodes. Python 3.12 is available at `/usr/bin/python3.12`; current partition names include `main` and `gpu`. Inspect `sinfo` before selecting resources. GPU setup installs a dedicated environment on its allocated node, then checks imports, loading, gradients, training, checkpoint saving and a separate inference process. CPU setup uses the same script without the GPU flags. Do not install/build expensive dependencies or run training on login nodes. `adalovelace` is the observed feature on L40S node `gpu030`, compatible with the tested CUDA 13 build.

Direct wheel downloads on compute nodes were too slow. The Linux CPython 3.12 wheel set is also staged locally at `data/runs/numerical-fix/wheels`, outside Git, including Linux-only CUDA dependencies and `SHA256SUMS`. Transfer that directory to the project's `wheels/` directory and add `CS550_WHEELHOUSE=$PWD/wheels` to the exported setup variables below. The allocated job verifies all wheel checksums and installs with `--no-index`; no expensive setup moves to a login node. The normal index-based command remains available when network access is adequate.

```bash
cd /scratch/mk2147/cs550-numerical-fix
sbatch --partition=gpu --constraint=adalovelace --gres=gpu:1 --mem=12G --time=00:20:00 \
  --export=ALL,CS550_INSTALL_GPU=1,CS550_ENV_DIR=$PWD/.venv-gpu scripts/amarel_numerical_setup.sbatch
```

After a successful smoke test, use the provisional chronological cutoffs October 1 and October 11. They retain two rainfall groups each for validation and testing, including rainy and dry hours. The dates were fixed before study training or model evaluation. Whole episode groups crossing a cutoff are excluded. Window purging includes t−2h−90min through t+3h plus a declared 24-hour label-availability embargo. This is a retrospective precaution, not reconstructed MRMS Pass2 delivery latency. Thirteen episode labels do not prove statistical independence. This split retains 1,405 training (778 rainy), 192 validation (60 rainy) and 493 test (83 rainy) examples, with 33 additional exclusions. The rainfall groups are separated 9/2/2; two held-out groups still provide limited evidence about storm generalization.

```powershell
.\.venv-numerical\Scripts\python.exe scripts/numerical_splits.py --train-before 2026-10-01T00:00:00Z --validation-before 2026-10-11T00:00:00Z --target-embargo-hours 24 --output data/runs/numerical-fix/provisional-splits.json
scp data/runs/numerical-fix/provisional-splits.json amarel:/scratch/mk2147/cs550-numerical-fix/
```

Submit the provisional 100-epoch run only after checking smoke logs and `sacct` status. The held-out test is not used for fitting normalization or selecting the checkpoint. Evaluation uses the validation-selected checkpoint and reports +1h/+3h MSE, RMSE, MAE, zero-rain errors, rainy/dry subsets and pixel event counts/CSI/precision/recall at predeclared 0.1, 1 and 5 mm thresholds. Undefined event ratios are null, not invented zeros.

```bash
cd /scratch/mk2147/cs550-numerical-fix
export CS550_PYTHON=$PWD/.venv-gpu/bin/python CS550_MODE=full CS550_DEVICE=cuda
export CS550_SPLIT_FILE=$PWD/provisional-splits.json CS550_EPOCHS=100 CS550_LR=0.003
export CS550_APPROVED_SHA256=f1490d9d1acb3d11027f24c33b05d313574b5a6cf52541feaffcab35bc87e842
sbatch --partition=gpu --constraint=adalovelace --gres=gpu:1 --mem=12G --time=00:45:00 scripts/amarel_numerical.sbatch
squeue -u mk2147
# Replace JOB_ID with the actual submitted ID:
sacct -j JOB_ID --format=JobID,State,ExitCode,Elapsed,NodeList,AllocTRES
```

Each run writes `data/runs/job-JOB_ID/`: the self-contained checkpoint, fitted preprocessing/configuration inside it, epoch JSONL, dataset/split checksums, validation predictions saved before checkpoint loading, physical test metrics, dependency freeze, hardware/run metadata and SLURM logs. Retrieve that directory with SCP. Check local versus cluster validation predictions before trusting the checkpoint. For a GPU/CPU comparison, investigate discrepancies before adjusting the default 1e-5 absolute/relative tolerances.

```powershell
scp -r amarel:/scratch/mk2147/cs550-numerical-fix/data/runs/job-JOB_ID data/runs/numerical-fix/
.\.venv-numerical\Scripts\python.exe scripts/test_inference.py 0 data/runs/numerical-fix/job-JOB_ID/model.pt --data data/runs/numerical-fix/source-supervised.npz --split-file data/runs/numerical-fix/job-JOB_ID/splits.json --reference data/runs/numerical-fix/job-JOB_ID/test-predictions.npz --output data/runs/numerical-fix/job-JOB_ID/local-test.json
```

`NumericalPredictor.predict(x)` returns `rain_mm` shaped `(N,2,32,32)`, explicit `valid` masks, support counts and the validity-rule description. Prediction masks are not learned confidence. The provisional rule requires finite outputs and at least one valid historical numerical feature at a pixel; it still needs validation. `overlay_interleaved` contains four physical prediction/mask channels, with unsupported values set to zero. A future consumer can append these to the six GOES channels, preserving ten channels. Do not use the model's unsupervised mask outputs as confidence. The existing overlay script still bypasses checkpoint normalization and forces masks to one; it has deliberately not been integrated here. Do not use in-sample numerical forecasts to train the final overlay. Chronological out-of-fold generation remains a separate team task.

## Forecasting comparisons

The `forecasting-comparisons` branch adds a frozen experiment plan in `experiments/comparison_manifest.json`. It starts from `numerical-fix` e0a92f9, which already includes models 61615c1. The original numerical checkpoint and results stay unchanged. Veda's finalized replacement NPZ was not available during the audit, so these comparisons use the original verified dataset and remain provisional.

The satellite entry point now loads GOES rather than numerical observations. The three satellite backbones use 6, 36 and 10 interleaved value/mask channels: satellite only, GOES plus historical numerical observations, and GOES plus two predicted rainfall maps. Direct fusion contains 18 physical channels; overlay contains five. Four output channels preserve checkpoint compatibility, but only two are physical rainfall predictions. The output masks are unsupervised and are never used as ground-truth validity. Targets remain separate hourly accumulations ending at +1h and +3h.

All three variants use the same 779 training examples, 192 validation examples and 493 test examples. The October 1/October 11 cutoffs, whole-episode exclusions and 24-hour label-availability embargo come from the numerical split. Of its 1,405 training rows, 626 are warm-up or OOF-boundary exclusions for the matched comparison. The 33 outer-boundary exclusions are separate. Test includes only two rain episodes, and its previous numerical evaluation is disclosed. It is not independent confirmation after unlimited model tuning.

Three numerical fits predict later training blocks. Their fit/selection/prediction counts are 342/224/383, 596/353/286 and 979/256/110. A fourth fit uses 1,059 earlier training rows and 316 internal selection rows to predict outer validation and test. Both fitting and checkpoint-selection labels precede the prediction block's earliest history, with the 24-hour availability embargo. Episode groups are excluded across boundaries. The original checkpoint used outer validation to select epoch 2, so it cannot supply clean outer-validation overlays. These new fits serve OOF construction, not a repeat of that completed numerical experiment.

`InterleavedNormalizer` fits only the declared training rows, excludes invalid measurements, preserves binary masks and zero placeholders, and guards near-constant scales. Each compute-node fit first checks real inputs, gradients, optimizer updates and checkpoint reload. Every selected checkpoint is then replayed against its saved validation predictions. Numerical prediction masks mean finite output with at least one supported historical numerical feature at a pixel. This is an explicit, unvalidated support rule, not a learned or calibrated uncertainty estimate.

The fixed default is a 2D FNO with modes (12,12), hidden width 32, four outputs, grid position embedding, seed 550, batch 8, AdamW at 0.003 with weight decay 0.0001, and 100 epochs. Cosine decay runs once over those epochs to 0.00003. Checkpoints are selected by normalized validation MSE. All inputs and targets use training-fitted statistics; reported rainfall errors use inverse-transformed millimeters. No hyperparameter search or extra seeds are scheduled.

### Submit and resume

Run locally on Windows using the existing numerical environment. The plan is already frozen; do not rerun `comparison_plan.py` over a submitted manifest. The coordinator transfers a versioned source snapshot and submits dependent SLURM jobs. It does not install software or run model computation on login nodes. The existing `.venv-gpu` environment is reused. Array concurrency is capped at one GPU.

```powershell
# Initial submission only, if the manifest has no submitted stages:
.\.venv-numerical\Scripts\python.exe scripts/submit_comparisons.py

# One reconciliation at a meaningful phase boundary; no polling loop:
.\.venv-numerical\Scripts\python.exe scripts/submit_comparisons.py --reconcile
```

The accepted initial chain is input job 64569488, numerical-fold array 64569489 (tasks 0?3), comparison array 64569490 (tasks 0?2: satellite/direct/overlay), and evaluation job 64569491. Each depends on successful completion of its predecessor. CPU preparation uses `main`; training and evaluation use `gpu` with an L40S-compatible `adalovelace` request. Submitted jobs are not recorded as completed until receipts and artifacts have been checked.

Remote outputs are under `/scratch/mk2147/cs550-numerical-fix/experiments/comparison-v1/`. Logs are in its `logs/` directory. Stage folders contain checkpoints, fitted normalization, training history, validation replay checks, smoke reports and completion receipts. Fold NPZs include prediction indices, UTC issuances, horizons, source/checkpoint checksums, physical predictions and explicit masks. The manifest records fitting, selection, prediction and excluded indices, code versions, job IDs and dependencies.

If a stage fails, read its existing log before retrying. Fix the cause, then use `--resume --correction "description of the actual fix"`. Completed fits and stages are reused. Only dependency-pending jobs made impossible by a failed prerequisite can be cancelled for a corrected resume. Queued or running valid jobs are left alone. Resume never starts duplicate active jobs.

When every stage completes, one `--reconcile` retrieves the results into `data/runs/comparisons/comparison-v1/` and verifies transferred artifact hashes. Then replay the three model checkpoints on Windows:

```powershell
.\.venv-numerical\Scripts\python.exe scripts/submit_comparisons.py --reconcile
.\.venv-numerical\Scripts\python.exe scripts/verify_comparison_replay.py
```

The replay uses the preserved original `data/runs/numerical-fix/source-supervised.npz`, checks target values/masks/timestamps against cluster outputs and compares all test predictions with rtol 0.0001 and atol 0.00001 mm. Success writes `local-replay.json`. Do not substitute a rebuilt dataset without separately verifying its schema and provenance.

### Results for the report

Evaluation uses identical test indices, target masks and horizons for all models. The original numerical predictions are reused. Zero rain and a per-pixel, per-horizon climatology fitted on the 779 matching training rows are included. Causal persistence is unavailable because the archive does not establish real-time MRMS Pass2 receipt.

The summary stage writes `results.json`, `performance.csv`, `performance.tex`, `oof-verification.json`, `numerical-development-review.json`, matched rainy/dry forecast PNG/PDFs and `paper_presentation_updates.txt`. Scores include physical MSE, RMSE and MAE, CSI/precision/recall at 0.1, 1 and 5 mm per hour, false alarms, misses, rainy/dry subsets and individual held-out episodes. Undefined ratios remain null. Model configuration, epoch selection, hardware, training time and inference costs are recorded. Overlay first-stage and second-stage costs are identified separately.

The development review uses only original training/validation labels and history to investigate early checkpoint selection and weak intense-rain detection. No checkpoint is reselected using test performance. Report updates must retain the original-dataset, two-episode, prior-test-exposure and retrospective-latency limitations. Source datasets, environments, weights and large logs remain outside Git. The paper and presentation branches are not changed by these scripts.

<h1>Preparing inputs (scripts/prepare_inputs.py)</h1>

Builds model-ready inputs from `supervised.npz` without training anything:

```
python ./scripts/prepare_inputs.py --out data/processed/model_inputs.npz [--time] [--doy] [--obs-age] [--max-obs-age MIN] [--stats-range L R] [--log-rain]
```

The output file holds `X_numerical_model` (N, 30, 32, 32), `X_goes_model` (N, 6, 32, 32) and `Y_rain_model` (N, 4, 32, 32) in the same value/validity layout as `inspect_processed_data.py`, plus a name for every channel. `--time` adds hour-of-day sin/cos channels in NJ local time (+4 per input); `--obs-age` adds the age of the newest station reading (+6 numerical channels). `--stats-range L R` saves per-channel mean/std fitted on training samples [L, R) over valid cells only (`numerical_mean`, `numerical_std`, `goes_mean`, `goes_std`, `rain_mean`, `rain_std`); the data itself is left unnormalized. Validity and time channels have mean 0 and std 1.

Check how old the station readings are with `python ./scripts/check_alignment.py --plot ages.png`.
