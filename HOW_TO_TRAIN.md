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

## Earlier GOES/overlay instructions

The numerical instructions above replace the older weight-only path below. The satellite/overlay code is outside this patch.

<h1>Step-By-Step Training Instructions</h1>
1) Download the dataset.<br>
2) Run
pip install -r requirements-lock-windows-py313.txt
<br>
    - This is to install neuraloperator, pytorch, etc.<br>
3) There are 3 important files:
    <br>-   scripts/train_numerical_fnn_with_validity.py
    <br>-   scripts/train_goes_fnn_with_validity.py
    <br>-   scripts/train_goes_overlaid_numerical.py
    <br>-   scripts/inspect_processed_data.py.



inspect_processed_data.py is where all of the loading and processing action really is!

4) Invoke numerical model training using the command
```
python ./scripts/train_numerical_fnn_with_validity.py [left train sampling bound] [right train sampling bound] [left test sampling bound] [right test sampling bound] [checkpoint saving directory] [epochs]
```

Parameters are as such:
<ul>
<li> [left train sampling bound] </li>
<li>[right train sampling bound] - What range of samples will be used for training a model </l1>
<li>[left test sampling bound] </li>
<li>[right test sampling bound] - What range of samples will be used on the test data </li>
<li> [checkpoint saving path] - The path/filename to which a model will be saved </li> 
<li>[epochs] - How many epochs the model will be trained for </li>
</ul>

i.e.
```
python ./scripts/train_numerical_fnn_with_validity.py 0 80 80 100 ./models/mymodel2 20 > out.json
```

You can invoke GOES model training similarly
```
python ./scripts/train_goes_fnn_with_validity.py [left train sampling bound] [right train sampling bound] [left test sampling bound] [right test sampling bound] [checkpoint saving directory] [epochs]
```

5) Invoke GOES + numerical overlay training using
```
python ./scripts/train_goes_overlaid_model.py [numerical_model_checkpoint_path] [left train sampling bound] [right train sampling bound] [left test sampling bound] [right test sampling bound] [checkpoint saving directory] [epochs]
```
Only one additional parameter
<ul>
<li> [numerical_model_checkpoint_path] - The path/filename where the numerical model is located </li> 
</ul>

i.e.

```
python ./scripts/train_goes_overlaid_numerical.py ./models/mymodel2 300 375 375 400 ./models/overlaid_model 20
```
The numerical model must be trained first before using the overlay model!

<h1>Possible Points of Error</h1>
<h2>Loss function calculation in MaskedMSE</h2>
<ul>
    <li>Currently loss is calculated with a custom class MaskedMeanSquaredError, which is a copy of neuralop.MeanSquaredError that takes into account interleaved masks in the channel axis.
    </l1>
    <li> This loss function may not be sufficient for our purposes - maybe use a different lossf
    </li>
    <li> The use of the validity mask may be incorrect - it is taken out of the predict/truth y-tensors when calculating MSE, and it is primarily used so that its sum (how many 1s there are) can divide each MSE
    </li>
</ul>
<h2>Validity mask usage</h2>
<ul>
    <li>The validity mask is provided to the model directly, it is folded directly into the input channel. The model must "learn" the use of the validity mask
    </l1>
    <li> The use of the validity mask must not be normalized when fed into both input and output tensors
    </li>
</ul>
<h2>Pre-Training Data Preprocessing</h2>
<ul>
    <li>Normalization must be applied to the input and output tensors AND it must not take into account or normalize validity masks
    <li> Need to take a look at provide_normalizer() - it may be taking into accoun the validity mask for normalization
</ul>
<h2>Model Configuration</h2>
<ul>
    <li>Current optimizer is AdamW; Scheduler is CosineAnnealingLR (i don't really know what those are)</li>
    <li>We are basically running the default settings on FNO</li>
</ul>
