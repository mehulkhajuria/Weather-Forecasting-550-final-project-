# Earlier editorial revision

Based on `report-draft` at `9c54d12`; revised on `report-editorial`.

The paper now uses shorter sentences, active descriptions of what we did, and fewer repeated cautions. Related Work reads as continuous paragraphs. Model plans remain in future tense, and pending measurements are concentrated in Results and the completion checklist. We kept the detailed preprocessing, mathematical notation and two-column layout. The PDF went from 10 pages / 5,978 extracted words to 9 pages / 5,221 words, including figures and references. We also protected bibliography capitalization and kept both checksum lines together.

The deck now has 12 presentation-ready slides, a hidden Results working slide, and three reference/source appendix slides. Conventional titles replace the sentence headlines. The cover uses a real GOES field; the source slide gives the map more space. Daily editable coverage bars replace the crowded hourly image. Validation findings are prominent, the fusion diagram separates raw features from predicted rainfall, and forward chaining uses two simple chronological folds. Speaker notes retain the technical explanations and tentative assignments. No fabricated scores or forecast maps were added.

The [Slidesgo reference](https://slidesgo.com/theme/scientific-research-thesis-defense) was accessible as page text and indexed preview descriptions, but download and preview-image requests returned HTTP 403 and browser access was unavailable. We could not inspect exact editable layouts or import its PPTX. The redesign uses the accessible blue scientific direction with original layouts and a design-reference credit. No Slidesgo artwork, promotional background, logo or proprietary template asset is included.

Equations, all three table bodies, citation calls, the seven original figures, verification records and dataset checksum are unchanged. Counts, units, history/target definitions, physical versus mask channels, and model-side normalization/masking/out-of-fold concerns were preserved. The original artifacts remain at their `*_draft` paths; original sources and notes are also in `paper/original/` and `presentation/original/`.

We inspected all nine final paper pages and all 16 slides, including renders imported from the saved PPTX. Package, layout, font-declaration and re-import checks passed. Editing and exporting a native textbox succeeded in a private copy. The final deck was not changed by that check. The 57 passing tests and 12,924 source-point comparisons remain the original recorded results; they were not rerun for this writing-only patch. Native Microsoft PowerPoint UI testing was unavailable.

Remaining work is in `paper/completion_checklist.md`: confirm model implementations, splits, train-only transforms, mask handling and chronological overlays; then add measured metrics, forecasts and conclusions.

## Final presentation integration

The final working deck starts from the corrected PowerPoint supplied in `CS550_Codex_Source_Files.zip`. Its editable baseline is retained at `presentation/source/CS550_Final_Presentation.pptx`; the ZIP and temporary extraction files are excluded from this change. The corrected nine-page paper replaces `paper/cs550_paper_revised.pdf` byte for byte. Its extracted text matches the previous paper, and the LaTeX source and bibliography are unchanged.

The story now runs from the forecasting problem and complementary observations through Fourier research, the research question, completed data work, model preparation, architectures, experimental design, results, analysis and significance. There are 16 main slides and three appendix slides. All are visible. The supplied PPTX's hidden Results slide was absent from its 15-page PDF; Results and Analysis now have separate, spacious editable areas. Slides 9-11 also reserve space for the model team's confirmed work. No scores, forecasts, model settings or winning method were invented.

`presentation/build_slides.mjs` regenerates the final PPTX and concise notes from the corrected baseline. `presentation/export_pdf.ps1` produces `presentation/cs550_presentation_final.pdf` through native Microsoft PowerPoint, retaining selectable text rather than rasterizing the slides. The final PPTX is `presentation/cs550_presentation_final.pptx`.

We reviewed every final slide's native PowerPoint render, compared PDF renders with the PPTX renders, and checked all 19 PDF pages for order and selectable text. Package, geometry, font and re-import checks passed. The corrected paper and original weather-image bytes were preserved. Dataset statistics, provenance, citations and the model-side concerns in the completion checklist remain intact. The recorded 57 tests and 12,924 source-point comparisons were not rerun for this presentation revision. Earlier artifacts remain available at their existing draft/revision paths.
