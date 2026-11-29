# Completing the revised paper and slides

Reference paper: `paper/cs550_paper_revised.pdf`, copied unchanged from the supplied corrected paper. `paper/main.tex` and `paper/references.bib` are retained without edits. Final working deck: `presentation/cs550_presentation_final.pptx` and `presentation/cs550_presentation_final.pdf`. `presentation/slides.md` contains the same concise speaking notes as the PPTX. Earlier draft/revision artifacts and the `original/` directories remain available for comparison.

The paper has nine pages. The deck has 16 main slides and three reference/source appendix slides. All 19 slides are visible in both the PPTX and the native PowerPoint PDF. Slides 9-11, 13 and 14 reserve editable space for model preparation, architectures, results and analysis. Slide 16 is mostly written, with a small area for the final experimental takeaway. Speaking assignments are tentative; the suggested completed-talk timing is 875 seconds plus transitions.

| Needed | Who confirms it | Where to update |
|---|---|---|
| Numerical predictor, checkpoint, channel order and inverse transforms | Angelo | Paper 5-6; slides 9-10 |
| Satellite-only, direct-fusion and overlay implementations | Veda, with Angelo for the interface | Paper 5-6; slides 9 and 11 |
| Chronological dates, episode allocation, overlap purge and label availability | Both model developers | Paper 6; slide 12 |
| Training-only statistics, mask handling and forward-chained overlays | Both model developers | Paper 5-6; slides 9 and 12 |
| Actual hyperparameters, seeds, hardware, optimizer, epochs and checkpoint selection | Run owners | Paper 6; notes for slides 10-12 |
| Both-horizon metrics, declared thresholds, rainy/dry and held-out-episode behavior | Evaluation owners | Paper 7-9 and Table 3; slides 13-14 |
| Matched forecast plots and conclusions supported by measurements | Group | Abstract; paper 8-10; slides 13-16 |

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

## Rebuilding the final presentation

From the repository root, with Microsoft PowerPoint installed and the supplied Artifact Tool runtime:

```powershell
$docRuntime = Join-Path $env:USERPROFILE '.cache/codex-runtimes/codex-primary-runtime/dependencies'
$env:ARTIFACT_NODE_MODULES = Join-Path $docRuntime 'node/node_modules'
& (Join-Path $docRuntime 'node/bin/node.exe') presentation/build_slides.mjs
```

The builder imports `presentation/source/CS550_Final_Presentation.pptx`, the corrected PowerPoint supplied by the group. It preserves the source's real weather images, map, coverage bars and visual style, then applies the final slide order and editable working areas. It replaces speaker notes and writes `presentation/slides.md`. No dataset, model or paper source is changed; no weather download or figure regeneration is needed.

`presentation/export_pdf.ps1` exports the final PPTX directly through PowerPoint to a 19-page PDF with selectable text. The build fails if that export fails; it does not fall back to a PDF assembled from images. Text, diagrams, layout guides and notes remain editable in the PPTX. Native QA renders stay under `presentation/.build/final/native`.

Optional `PRESENTATION_SKILL_DIR` points to the installed Presentations skill and enables package, geometry, font and re-import validation. The builder gives each validation run a fresh private filename; receipts stay under `paper/.build`. `ARTIFACT_PYTHON` can override the validator's Python runtime. The seven original reproducible figures and their scripts remain unchanged.
