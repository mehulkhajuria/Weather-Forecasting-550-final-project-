# Finishing the research draft

The paper source is `paper/main.tex`, with references in `paper/references.bib`. The compiled draft is `paper/cs550_paper_draft.pdf`. The editable deck is `presentation/cs550_presentation_draft.pptx`; `presentation/slides.md` contains the slide outline, notes, timing, and tentative speaking assignments. Every missing experimental fact uses `[PENDING: ...]` or a clearly labeled Pending table entry.

| Status | Evidence or confirmation needed | Update location |
|---|---|---|
| Written and supported | Research question and revised local `proposal_v2.pdf`; verified literature | Paper 1–2; slides 2–3 |
| Written and supported | Exact products, units, causal selection, interpolation, grid, masks, exclusions, episodes | Paper 3–4; slides 4–8 |
| Written and supported | 2,123 retained of 2,208 attempted; 923 rainy/1,200 dry; 13 episode groups; 79.06% numerical validity | Paper 3–4; slides 6–7, 13 |
| Written and supported | 57 offline tests rerun; checksum/arrays/coverage checked; 12,924 raw checks reported from the existing verifier, not rerun | Paper 4; slide 7 |
| Proposed, needs Angelo | Numerical-only architecture, trained checkpoint, output convention, feature/mask ordering, inverse transforms | Paper 5–6; slides 8–11 |
| Proposed, needs Veda | Actual satellite-only 2D FNO, direct-feature model, overlay model, modes/width/layers and masks | Paper 5–6; slides 8–11 |
| Needs both model developers | Fixed split dates, whole-episode allocation, overlapping-window embargo, target availability, causal baseline | Paper 6–7; slides 10–11 |
| Needs both model developers | Training-only statistics; forward-chained out-of-fold overlays; warm-up exclusion; matched post-warm-up fitting samples | Paper 6; slides 10–11 |
| Needs run records | Hyperparameters, optimizer, epochs, seeds, hardware, training duration, parameter count, checkpoint selection | Paper 6; slide notes 11 |
| Needs measured results | MAE/RMSE/CSI, precision/recall, both horizons, thresholds, aggregation rules, rainy/dry and episode counts | Paper 7–8 and Table 3; slide 12 |
| Needs measured results | Same-case forecast maps with true hourly units and matched scales; error maps, uncertainty, episode-level behavior | Paper 8–9; slides 12–13 |
| Needs evidence-based interpretation | Overlay versus direct-fusion differences, limitations, final abstract/conclusion | Paper abstract, 8–10; slides 12–14 |

Speaking assignments in the slide notes are suggestions only. Confirm them with the group before rehearsing. Current content takes about 14 minutes, leaving roughly one minute for transitions. Replace placeholder results with actual analysis rather than filling time with unsupported claims.

## Model-side audit to confirm before reporting results

Read-only reference: `origin/models` at `0438d760bae258f411c694dc8396c64754462077`, inspected November 28, 2026. No modeling file was executed for training or modified. Later branch updates need a fresh review.

- The current helpers return rainfall arrays; the old README's `exit(0)` warning refers to an older commit and is not copied into the paper.
- `train_goes_fnn_with_validity.py` currently uses the numerical loader and numerical channel count. Confirm the actual satellite-only entry point with Veda.
- The overlay helper appends two physical predictions to six interleaved satellite value/mask channels. `provide_normalizer` assumes even channels are values and odd channels are masks. This does not describe the last two unpaired overlay channels correctly. Confirm the corrected ordering and training-only normalization before interpreting any overlay run.
- `MaskedMSELoss` divides the squared-error sum by the mask sum but does not multiply the numerator by the mask. Current retained target masks are all true; the general mask-aware claim still needs confirmation or a model-side correction. This writing task leaves that code unchanged.
- The scripts contain test-set normalizer construction; confirm that saved training statistics are actually reused for validation/test. Construction alone is not evidence that a completed run used those statistics.
- The overlay script loads one numerical checkpoint and predicts selected index ranges. A checkpoint must not be assumed to provide chronological out-of-fold training overlays. Supply fold membership, fitting windows, label-availability constraints, and checkpoint provenance.
- No completed direct-concatenation experiment, trained forecast score, or approved final split was established by this audit. Code defaults are not experimental results.

## Rebuilding the writing artifacts

From the repository root, with NumPy and Matplotlib available in a document-building Python environment:

```powershell
py -3.13 paper/generate_figures.py
Set-Location paper
New-Item -ItemType Directory -Force .build | Out-Null
pdflatex '-interaction=nonstopmode' '-halt-on-error' '-output-directory=.build' main.tex
bibtex '.build/main'
pdflatex '-interaction=nonstopmode' '-halt-on-error' '-output-directory=.build' main.tex
pdflatex '-interaction=nonstopmode' '-halt-on-error' '-output-directory=.build' main.tex
Copy-Item .build/main.pdf cs550_paper_draft.pdf
Set-Location ..
```

The figure script reads the local, Git-excluded `data/processed/supervised.npz`, cached station CSV, and checked-in reports. It verifies the dataset checksum and writes both vector PDF and PNG figures. `paper/figures/boundaries.json` is the attributed Census boundary subset, so map generation requires no network. `paper/evidence.json` records the selected real weather example and audited commit hashes. Reproduction does not download weather data or alter the dataset.

The PowerPoint builder uses `@oai/artifact-tool` from the supplied document runtime. Set `ARTIFACT_NODE_MODULES` to the directory containing `@oai/artifact-tool`, and run `node presentation/build_slides.mjs` using that runtime's Node. On this machine:

```powershell
$docRuntime = Join-Path $env:USERPROFILE '.cache/codex-runtimes/codex-primary-runtime/dependencies'
$env:ARTIFACT_NODE_MODULES = Join-Path $docRuntime 'node/node_modules'
& (Join-Path $docRuntime 'node/bin/node.exe') presentation/build_slides.mjs
```

The builder writes an editable candidate and slide renders under `presentation/.build`, plus the final deck, notes, and slide PDF. On this Windows runtime the optional native PDF renderer lacks a Web Worker, so the preview PDF uses the exact reviewed slide images; the PPTX remains editable. The fallback uses ReportLab in the supplied document Python. Set `ARTIFACT_PYTHON` and `ARTIFACT_FONT_DIR` when that Python or the Arial font files are in a different location.

Optional `PRESENTATION_SKILL_DIR` enables the supplied package/layout finalizer; the authoring session used that validation, successful re-import, and visual review of every slide. Set `PPTX_OUTPUT` to a new filename when rerunning the finalizer, since it preserves existing output files. Validation receipts stay privately under `paper/.build`, outside the final deck folder. No acquisition or training dependency is changed.
