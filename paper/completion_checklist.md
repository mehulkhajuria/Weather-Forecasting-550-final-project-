# Completing the revised paper and slides

Revised paper: `paper/main.tex` and `paper/cs550_paper_revised.pdf`, with `paper/references.bib`. Revised deck: `presentation/cs550_presentation_revised.pptx` and its PDF preview. `presentation/slides.md` contains updated speaking notes. The original PDFs/PPTX remain at their existing `*_draft` paths; original sources and notes are also preserved in each folder's `original/` directory.

The paper has nine pages. The deck has 12 presentation-ready slides, one hidden Results working slide (11), and three reference/source appendix slides (14?16). The preview PDF deliberately includes the hidden working slide. Speaking assignments are tentative; narration totals 840 seconds, leaving time for transitions.

| Needed | Who confirms it | Where to update |
|---|---|---|
| Numerical predictor, checkpoint, channel order and inverse transforms | Angelo | Paper 5?6; slides 9?10 |
| Satellite-only, direct-fusion and overlay implementations | Veda, with Angelo for the interface | Paper 5?6; slide 9 |
| Chronological dates, episode allocation, overlap purge and label availability | Both model developers | Paper 6; slide 10 |
| Training-only statistics, mask handling and forward-chained overlays | Both model developers | Paper 5?6; slides 9?10 |
| Actual hyperparameters, seeds, hardware, optimizer, epochs and checkpoint selection | Run owners | Paper 6; speaker notes 10 |
| Both-horizon metrics, declared thresholds, rainy/dry and held-out-episode behavior | Evaluation owners | Paper 7?9 and Table 3; working slide 11 |
| Matched forecast plots and conclusions supported by measurements | Group | Abstract; paper 8?10; slides 11?13 |

The dataset methods, validation facts and literature are written. Do not replace the Results placeholders with illustrative numbers. Confirm the checks below before treating experimental code as a completed comparison.

## Model-side audit to confirm before reporting results

Read-only reference: `origin/models` at `0438d760bae258f411c694dc8396c64754462077`, inspected November 28, 2026. No modeling file was executed for training or modified. Later branch updates need a fresh review.

- The current helpers return rainfall arrays; the old README's `exit(0)` warning refers to an older commit and is not copied into the paper.
- `train_goes_fnn_with_validity.py` currently uses the numerical loader and numerical channel count. Confirm the actual satellite-only entry point with Veda.
- The overlay helper appends two physical predictions to six interleaved satellite value/mask channels. `provide_normalizer` assumes even channels are values and odd channels are masks. This does not describe the last two unpaired overlay channels correctly. Confirm the corrected ordering and training-only normalization before interpreting any overlay run.
- `MaskedMSELoss` divides the squared-error sum by the mask sum but does not multiply the numerator by the mask. Current retained target masks are all true; the general mask-aware claim still needs confirmation or a model-side correction. This writing task leaves that code unchanged.
- The scripts contain test-set normalizer construction; confirm that saved training statistics are actually reused for validation/test. Construction alone is not evidence that a completed run used those statistics.
- The overlay script loads one numerical checkpoint and predicts selected index ranges. A checkpoint must not be assumed to provide chronological out-of-fold training overlays. Supply fold membership, fitting windows, label-availability constraints, and checkpoint provenance.
- No completed direct-concatenation experiment, trained forecast score, or approved final split was established by this audit. Code defaults are not experimental results.

## Rebuilding the revised artifacts

From the repository root, in the same document-building environment (NumPy/Matplotlib, MiKTeX and the supplied Artifact Tool runtime):

```powershell
Set-Location paper
New-Item -ItemType Directory -Force .build | Out-Null
pdflatex '-interaction=nonstopmode' '-halt-on-error' '-output-directory=.build' main.tex
bibtex '.build/main'
pdflatex '-interaction=nonstopmode' '-halt-on-error' '-output-directory=.build' main.tex
pdflatex '-interaction=nonstopmode' '-halt-on-error' '-output-directory=.build' main.tex
Copy-Item .build/main.pdf cs550_paper_revised.pdf
Set-Location ..
py -3.13 presentation/make_visuals.py
$docRuntime = Join-Path $env:USERPROFILE '.cache/codex-runtimes/codex-primary-runtime/dependencies'
$env:ARTIFACT_NODE_MODULES = Join-Path $docRuntime 'node/node_modules'
& (Join-Path $docRuntime 'node/bin/node.exe') presentation/build_slides.mjs
```

`paper/generate_figures.py` still reproduces the original seven figures; it was not changed or rerun for this patch. The new slide visuals read the unchanged NPZ and verify its checksum. Coverage bars read the existing hourly manifest. No weather data are downloaded.

The builder writes the revised PPTX, speaker notes and a 16-page raster PDF preview from the exact high-resolution slide renders. The PPTX's text, chronology, coverage bars and model diagrams remain native editable objects. Raster maps preserve the actual 32?32 source resolution. `ARTIFACT_PYTHON` can point to the document Python with ReportLab. Optional `PRESENTATION_SKILL_DIR` enables the supplied layout/package/re-import validator; set `PPTX_OUTPUT` to a fresh path when using it, since validated outputs and their private receipts are not overwritten. Receipts stay under `paper/.build`; slide renders stay under `presentation/.build/revised`.
