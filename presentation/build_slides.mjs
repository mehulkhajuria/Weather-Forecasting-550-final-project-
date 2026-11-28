// Editable slide authoring; no model or acquisition code is executed.
// Uses the supplied @oai/artifact-tool runtime, not an acquisition dependency.
import fs from 'node:fs/promises';
import path from 'node:path';
import os from 'node:os';
import {spawnSync} from 'node:child_process';
import {fileURLToPath, pathToFileURL} from 'node:url';
const HERE=path.dirname(fileURLToPath(import.meta.url));
const ROOT=path.dirname(HERE);
const DEP=path.join(os.homedir(),'.cache/codex-runtimes/codex-primary-runtime/dependencies');
const MODULES=process.env.ARTIFACT_NODE_MODULES ?? path.join(DEP,'node/node_modules');
process.env.RUNTIME_NODE_MODULES ??= MODULES;
const {Presentation,PresentationFile,registerPdfFontFace}=await import(pathToFileURL(path.join(MODULES,'@oai/artifact-tool/dist/artifact_tool.mjs')).href);
const fontDir=process.env.ARTIFACT_FONT_DIR??path.join(process.env.WINDIR??'C:/Windows','Fonts');
for(const [filename,weight] of [['arial.ttf',400],['arialbd.ttf',700]]){
 try{registerPdfFontFace({family:'Arial',weight,source:new Uint8Array(await fs.readFile(path.join(fontDir,filename)))});}catch{/* PPTX remains available when PDF fonts are absent. */}
}
const BUILD=path.join(HERE,'.build');await fs.mkdir(BUILD,{recursive:true});
const p=Presentation.create({slideSize:{width:1280,height:720}});
const C={navy:'#142D46',teal:'#087F8C',purple:'#7356A5',muted:'#526578',red:'#9F3736',pale:'#EAF3F4',white:'#FFFFFF',line:'#CED8DF'};
let number=0;
const outline=[];
function text(s,str,x,y,w,h,size=21,color=C.navy,bold=false){
 const a=s.shapes.add({geometry:'textbox',name:str.slice(0,60),position:{left:x,top:y,width:w,height:h},fill:'none',line:{fill:'none',width:0}});
 a.text=str;a.text.insets=0;a.text.style={fontFamily:'Arial',fontSize:`${size}pt`,color,bold};return a;
}
function rect(s,x,y,w,h,fill=C.pale){return s.shapes.add({geometry:'rect',position:{left:x,top:y,width:w,height:h},fill,line:{fill:'none',width:0}});}
function box(s,str,x,y,w,h,fill=C.teal,size=19){rect(s,x,y,w,h,fill);text(s,str,x+16,y+16,w-32,h-20,size,C.white,true);}
function arrow(s,x,y,w=55){const a=s.shapes.add({geometry:'rightArrow',position:{left:x,top:y,width:w,height:24},fill:C.navy,line:{fill:'none',width:0}});return a;}
function slide(title,tag='RESEARCH DRAFT'){
 const s=p.slides.add();s.background.fill=C.white;number++;
 rect(s,0,0,1280,10,C.teal);text(s,tag,56,31,1168,24,11,C.teal,true);
 text(s,title,56,75,1168,95,30,C.navy,true);
 rect(s,56,670,1168,1,C.line);text(s,'CS550 • Rutgers–New Brunswick | Dataset verified; forecast results pending',56,684,1090,20,10,C.muted);
 text(s,String(number).padStart(2,'0'),1178,680,50,24,12,C.muted);return s;
}
function note(s,title,speaker,seconds,content,sources=[]){
 const notes=`Tentative speaker: ${speaker}. Confirm with the group. Suggested time: ${seconds} seconds.\n\n${content}\n\nSources:\n${sources.join('\n')}`;
 s.speakerNotes.text=notes;outline.push({number,title,speaker,seconds,content,sources});
}
async function figure(s,name,x,y,w,h){const b=await fs.readFile(path.join(ROOT,'paper/figures',`${name}.png`));s.images.add({blob:b.buffer.slice(b.byteOffset,b.byteOffset+b.byteLength),contentType:'image/png',alt:`${name}: reproducible research figure; source in paper/generate_figures.py`,fit:'contain',position:{left:x,top:y,width:w,height:h}});}
function lines(s,items,x,y,w,step=95,size=21){items.forEach((v,i)=>{text(s,String(i+1).padStart(2,'0'),x,y+i*step,45,35,14,C.teal,true);text(s,v,x+60,y+i*step,w-60,step-10,size);});}
const repo='https://github.com/mehulkhajuria/Weather-Forecasting-550-final-project-/tree/4d9ec4f';
const model='https://github.com/mehulkhajuria/Weather-Forecasting-550-final-project-/tree/0438d76';

// 1
{
const s=slide('Fourier-Based Weather Prediction','CS550 FINAL PROJECT • DRAFT / NOVEMBER 28, 2026');
text(s,'Combining Satellite Imagery\nand Numerical Observations',56,180,1100,125,34,C.navy,true);
rect(s,56,345,7,190,C.teal);
text(s,'Angelo Tolentino\nMehul Khajuria\nVeda Yakkali',82,350,560,135,23);
text(s,'Rutgers University–New Brunswick',82,510,900,45,22,C.muted);
text(s,'Completed: verified data pipeline\nPending: matched model experiments and final findings',730,365,480,130,21,C.teal,true);
note(s,'Title','Veda',25,'Introduce the group and distinguish the completed data contribution from the planned forecasting comparison. This is a research draft, not a report of trained-model performance. The title follows the original revised proposal.',[repo]);
}
// 2
{
const s=slide('Does a learned overlay help beyond direct fusion?');
text(s,'Same observations. Same targets.\nTwo ways to supply numerical information.',56,190,1150,100,29,C.navy,true);
box(s,'Direct fusion\nHistorical station features + satellite frames',56,340,545,150,C.teal,23);
box(s,'Learned overlay\nPredicted rainfall maps + satellite frames',645,340,579,150,C.purple,23);
text(s,'Cloud imagery supplies spatial context; station measurements add local surface conditions.\nThe direct-feature control separates extra information from the value of the two-stage design.',56,535,1145,100,20);
note(s,'Motivation and research question','Veda',65,'Explain why a satellite-only comparison is necessary but insufficient: adding any station information might improve predictions. The key comparison is overlay versus direct features. The overlay contains numerical-model predictions of future precipitation, not observed future MRMS labels. Short-term rain forecasting motivates the study; no operational deployment or model advantage has been demonstrated.',['https://arxiv.org/abs/2306.06079',repo]);
}
// 3
{
const s=slide('Prior work motivates the ingredients, not our result');
const rows=[['FNO / AFNO / FourCastNet','Spectral spatial mixing; global reanalysis forecasting differs from this regional dataset.'],['Johncox et al. (2025)','FNO + GOES for contemporaneous precipitation retrieval, rather than future rainfall.'],['SEVIR / MetNet-3 / NowcastNet','Aligned sensors, sparse observations, and precipitation nowcasting provide complementary context.'],['Our proposed comparison','Hold the data and backbone consistent; compare direct features with out-of-fold rainfall overlays.']];
rows.forEach((r,i)=>{text(s,r[0],56,185+i*109,330,90,21,C.teal,true);text(s,r[1],420,185+i*109,790,95,21);if(i<3)rect(s,56,281+i*109,1168,1,C.line);});
note(s,'Related work','Veda',55,'FNO is the planned backbone; AFNO and FourCastNet are related architectures, not interchangeable names. Johncox is the closest satellite-FNO reference but performs retrieval rather than forecasting. SEVIR uses radar VIL, which is not our hourly-mm target, and is not the actual dataset. MetNet-3 learns from sparse and dense observations. NowcastNet uses radar and physics-conditional learning. Latent-EnSF is an additional sparse-assimilation reference in the paper. Avoid comparing published scores across incompatible datasets.', ['https://arxiv.org/abs/2010.08895','https://arxiv.org/abs/2111.13587','https://arxiv.org/abs/2202.11214','https://doi.org/10.1029/2024JH000531','https://proceedings.neurips.cc/paper_files/paper/2020/hash/fa78a16157fed00d7a80515818432169-Abstract.html','https://arxiv.org/abs/2306.06079','https://doi.org/10.1038/s41586-023-06184-4']);
}
// 4: native editable pipeline
{
const s=slide('A completed pipeline keeps predictors and labels separate','COMPLETED DATA ENGINEERING');
box(s,'GOES-19 C13\nBrightness temperature',56,190,310,110,C.navy);
box(s,'Causal scan + quality\nProjection + resampling',435,190,360,110);arrow(s,375,231);arrow(s,807,231);
box(s,'Historical satellite\n3 × 1 × 32 × 32',875,190,349,110);
box(s,'TTN / EWR ASOS\n5 numerical features',56,345,310,110,C.navy);
box(s,'Past reports + units\nDistance-weighted grid',435,345,360,110);arrow(s,375,386);arrow(s,807,386);
box(s,'Historical numerical\n3 × 5 × 32 × 32',875,345,349,110);
box(s,'MRMS Pass2\nHourly precipitation',56,500,310,110,C.purple);
box(s,'GRIB2 checks\nMatching target grid',435,500,360,110,C.purple);arrow(s,375,541);arrow(s,807,541);
box(s,'Future labels only\n+1h and +3h: 2 maps',875,500,349,110,C.purple);
note(s,'Completed forecasting data pipeline','Mehul',60,'Walk through the three source paths. Causal GOES and ASOS histories are inputs; future MRMS is supervision only. The source-to-tensor pipeline is complete, but arrows do not imply models have been trained. All grids have the same coordinates; masks preserve missing measurements. Acquisition, projection, temporal alignment and tensors were left unchanged in this writing task.',[repo,'docs/REAL_DATA_VERIFICATION.json','paper/main.tex, Section 3']);
}
// 5
{
const s=slide('Three products, two stations, one regional grid','VERIFIED SOURCES');
await figure(s,'region',625,170,580,460);
lines(s,['GOES-19 ABI-L2-CMIPC C13\nInfrared brightness temperature (K).','IEM ASOS: TTN and EWR\nTemperature, dew point, humidity, wind, pressure.','NOAA MRMS Pass2, via IEM archive\nSeparate one-hour rainfall targets (mm).'],56,190,550,135,20);
text(s,'39.2–41.2°N, 75.3–73.0°W • 32 × 32 grid\nStation-derived features are not a dense reanalysis field.',56,597,1160,57,17,C.muted);
note(s,'Weather sources and geography','Mehul',65,'Use the map to locate TTN at 40.2768 N, 74.8159 W and EWR at 40.6827 N, 74.1693 W. Five numerical features are in fixed order: temperature C, dewpoint C, humidity percent, wind m/s, pressure hPa. Solar irradiance was discussed in the proposal but is absent from the verified dataset. The surrounding domain includes offshore and neighboring areas. Boundaries are Census 2025; station coordinates come from the actual cached CSV.', ['https://registry.opendata.aws/noaa-goes/','https://mesonet.agron.iastate.edu/request/download.phtml','https://www.nssl.noaa.gov/projects/mrms/operational/tables.php','https://www.census.gov/geographies/mapping-files/time-series/geo/cartographic-boundary.2025.html']);
}
// 6
{
const s=slide('All 2,208 hourly issuances were attempted','AUGUST 1–OCTOBER 31, 2026 • UTC');
await figure(s,'coverage',56,170,1168,385);
text(s,'2,123 retained',56,572,350,50,28,C.teal,true);
text(s,'85 excluded',450,572,320,50,28,C.red,true);
text(s,'0 unattempted',840,572,360,50,28,C.navy,true);
text(s,'53 MRMS unavailable • 8 causal GOES histories unavailable • 24 GOES quality exclusions',56,630,1168,30,16,C.muted);
note(s,'Study-period coverage','Mehul',65,'Read the coverage image as a day-by-UTC-hour calendar. The full candidate interval ends November 1 at 00:00 exclusive. Retained issuance coverage begins August 1 00:00 and ends October 31 23:00. There are 16 exact missing intervals, recorded in the manifest; the gray September 31 column is not a day. Rejected-hour counts differ from missing-source counts because sources support overlapping samples. Boundary requests include July 31 history and targets through November 1 02:00.',[repo,'docs/REAL_DATA_VERIFICATION.json: coverage.hours and missing_intervals']);
}
// 7
{
const s=slide('Integrity is verified; predictive skill is still unknown','COMPLETED QUALITY ASSURANCE');
await figure(s,'composition',56,174,1168,340);
text(s,'57 tests passed',56,535,350,50,27,C.teal,true);
text(s,'12,924 raw-point checks',475,535,725,50,27,C.navy,true);
text(s,'Tests rerun with warnings as errors. Raw checks are recorded results: three locations per source file.\n79.06% numerical validity; GOES and target validity are 100% among retained examples.',56,596,1168,66,17,C.muted);
note(s,'Preprocessing and quality verification','Mehul',65,'Numerical processing is past-only selection and feature-specific inverse-distance interpolation within 110 km. GOES uses native projection metadata, bilinear sampling and contributing-pixel DQF zero. MRMS uses verified GRIB identity and nearest-neighbor resampling. The existing 57 tests passed during draft preparation. The prior raw verifier reported 6,468 GOES and 6,456 MRMS point comparisons across 4,308 referenced raw files: three locations each, not every pixel. The raw verifier was not rerun for this writing task. The 12- and 72-sample regression results are recorded unchanged. Rainy means any positive pixel across either future target map, not a storm count.',[repo,'docs/RAW_ALIGNMENT_VERIFICATION.json','docs/REAL_DATA_VERIFICATION.json','paper/evidence.json']);
}
// 8
{
const s=slide('The data contract preserves history and physical units');
const labels=[['GOES','(N, 3, 1, 32, 32)','3 physical channels for a 2D FNO'],['Numerical','(N, 3, 5, 32, 32)','15 physical channels after model-side flattening'],['Targets','(N, 2, 32, 32)','2 one-hour rainfall maps, in mm']];
labels.forEach((r,i)=>{text(s,r[0],56,185+i*100,220,50,23,C.teal,true);text(s,r[1],285,185+i*100,450,50,24,C.navy,true);text(s,r[2],730,185+i*100,490,85,19);});
['t−2h','t−1h','t','t+1h','t+3h'].forEach((v,i)=>{box(s,v,70+i*235,510,200,62,i<3?C.teal:C.purple,23);if(i<4)arrow(s,277+i*235,529,22);});
text(s,'Historical input ticks',100,598,550,40,19,C.teal,true);
text(s,'Labels: (t,t+1h] and (t+2h,t+3h]',730,598,510,48,19,C.purple,true);
note(s,'Tensor contract and architecture interface','Angelo',60,'N is 2,123. The stored time and feature axes are unchanged; a 2D model folds them into channels without rewriting the dataset. Matching Boolean masks and UTC source timestamps accompany these arrays. Current branch wrappers interleave masks with physical channels: 30 numerical, 6 GOES and 4 value/mask output channels. Only two physical target maps exist. They are distinct one-hour amounts, not a three-hour sum or an output temporal-convolution axis. Model output normalization and inverse transforms remain to be confirmed.',[repo,model,'paper/main.tex, Table 1 and Section 5']);
}
// 9
{
const s=slide('Direct features versus predicted precipitation overlays','PROPOSED COMPARISON • IMPLEMENTATION CONFIRMATION PENDING');
await figure(s,'architectures',56,165,1168,465);
text(s,'Masks and coordinate embeddings are additional channels; final ordering must be confirmed.',56,631,1160,30,16,C.muted);
note(s,'Direct fusion versus learned overlay','Angelo',90,'Start with satellite only. Direct fusion appends 15 physical numerical-history channels to three GOES channels. The overlay model instead appends two numerical-model forecasts to three GOES channels. These are predicted future rainfall maps; no observed future MRMS may be included. Current experimental overlay code uses 8 channels because masks are interleaved with the three satellite frames. Do not confuse that implementation count with the 5 physical channels here. Confirm final mask/normalization handling, actual satellite-only training entry point and direct-fusion implementation. The paper separates these proposed architectures from completed experiments.',[model,'paper/main.tex, Section 5','paper/completion_checklist.md']);
}
// 10
{
const s=slide('Train overlays on earlier data, predict the next block','PROPOSED LEAKAGE PREVENTION');
await figure(s,'forward_chaining',56,180,1168,365);
text(s,'No in-sample overlays. No random temporal folds.',56,558,1168,45,25,C.purple,true);
text(s,'Purge shared histories/targets; wait for labels to become available.\nTen-minute ASOS reporting delay is assumed; MRMS Pass2 delay is not reconstructed.',56,612,1168,53,17,C.muted);
note(s,'Chronological overlays and split leakage','Angelo',80,'Explain the first fold: train a numerical predictor on warm-up A, then predict B. Train a new eligible earlier-only predictor for C, and so on. A has no leakage-free second-stage training predictions and is excluded. All baselines should use the same post-warm-up fitting samples for a matched comparison. Eligibility includes target end plus defensible publication delay, not merely issuance order. MRMS Pass2 is delayed, so online first-stage retraining and persistence require explicit availability treatment. Keep whole episodes together where feasible and purge shared input/target windows including station lookback. Current branch code does not establish this orchestration.',[model,'paper/main.tex, Section 6']);
}
// 11
{
const s=slide('A fair experiment fixes the comparison before testing');
lines(s,['Same chronological splits, target maps and valid pixels for every model.\nKeep complete episodes together; use matched post-warm-up training samples.','Fit normalization on valid training entries only.\nUse mask-aware inputs and losses; save transforms with checkpoints.','Report +1h and +3h MAE, RMSE and thresholded CSI.\nAdd precision/recall, rainy/dry and held-out-episode analyses.','Confirm a causally valid reference.\nDelayed MRMS Pass2 cannot automatically be used for persistence.'],56,181,1168,110,20);
text(s,'[PENDING: Split dates, thresholds, hyperparameters, hardware and checkpoints]',56,632,1168,30,16,C.red,true);
note(s,'Experimental design and evaluation','Angelo',70,'Compare causal reference, numerical only, satellite only, direct fusion, and learned overlay. MAE and RMSE remain in mm after inverse transforms. CSI needs predefined hourly-mm thresholds and empty-denominator rules. Pixel-average errors may reward almost-zero predictions when dry cells dominate, so report rainy/dry and episode-specific behavior. If causal rainfall persistence cannot be supported by the existing archive, disclose that limitation and use a clearly labeled zero-rain or training-only climatology control. Neither reference has been evaluated here. Final hyperparameters, epochs, optimizer, seeds, hardware and checkpoint policy need execution records, not copied code defaults.', ['paper/main.tex, Sections 6–7',model]);
}
// 12 native editable result table
{
const s=slide('Forecast measurements will replace these pending entries','RESULTS NOT YET AVAILABLE');
const values=[['Model','+1h\nMAE','+1h\nRMSE','+1h\nCSI','+3h\nMAE','+3h\nRMSE','+3h\nCSI'],['Causal reference','Pending','Pending','Pending','Pending','Pending','Pending'],['Numerical only','Pending','Pending','Pending','Pending','Pending','Pending'],['Satellite only','Pending','Pending','Pending','Pending','Pending','Pending'],['Direct fusion','Pending','Pending','Pending','Pending','Pending','Pending'],['Learned overlay','Pending','Pending','Pending','Pending','Pending','Pending']];
const t=s.tables.add({rows:6,columns:7,left:56,top:190,width:1168,height:330,columnWidths:[328,140,140,140,140,140,140],values});
for(let r=0;r<6;r++){for(let c=0;c<7;c++){const cell=t.getCell(r,c);cell.fill=r===0?C.navy:(r%2===0?C.pale:C.white);cell.text.style={fontFamily:'Arial',fontSize:r===0?'17pt':'18pt',color:r===0?C.white:(c===0?C.navy:C.red),bold:r===0||c===0};}}
text(s,'[PENDING: Forecast comparison figures and measured findings]',56,560,1168,46,22,C.red,true);
text(s,'MAE / RMSE: mm • CSI: declared threshold • No illustrative or fabricated scores',56,621,1168,35,17,C.muted);
note(s,'Results placeholder','Veda',45,'Do not narrate a winner or read pending entries as zero. Replace the native editable table with actual matched held-out metrics. Add same-case forecast and error maps with common units and color scales. Report precision/recall, rainy/dry and episode-level results alongside the main table. Final discussion must assess overlay versus direct fusion and uncertainty, not only satellite-only improvement. This slide intentionally stays provisional until training and evaluation are complete.', ['paper/main.tex, Section 8 and Table 3']);
}
// 13
{
const s=slide('The dataset supports a study, with explicit limits');
const xs=[56,458,860];['2 stations','3 months','13 episodes'].forEach((v,i)=>{text(s,v,xs[i],190,370,60,35,C.teal,true);});
text(s,'Sparse station support',56,265,370,60,21,C.navy,true);text(s,'One region and season',458,265,370,60,21,C.navy,true);text(s,'Not proof of independence',860,265,370,70,21,C.navy,true);
lines(s,['Numerical validity is 79.06%; masks preserve missing observations and unsupported cells.','Archive gaps and quality exclusions may change which weather conditions are represented.','ASOS receipt times are unavailable; the ten-minute latency is a retrospective assumption.','MRMS is estimated rainfall; aligned/resampled grids do not remove sensor uncertainty.'],56,365,1168,66,20);
note(s,'Limitations and discussion','Veda',55,'The 2,123 examples overlap in time and are not independent trials. Episode labels use any positive target pixel and require 24 consecutive fully valid dry hours to end an episode; missing intervals can bridge groups. The 39 dry calendar labels are not 39 independent events. Two-station IDW cannot reconstruct a full atmosphere. Irradiance is absent. A single infrared channel is indirect evidence of surface rainfall. Sensor quality and integrity checks do not establish forecast skill. The overlay could help task-oriented compression or discard useful information; both remain hypotheses.', [repo,'paper/main.tex, Section 9']);
}
// 14
{
const s=slide('The data foundation is complete; the hypothesis is open');
text(s,'Ready now',56,185,340,45,25,C.teal,true);
text(s,'Verified data, source provenance, masks, aligned hourly targets,\nand a reproducible comparison protocol.',420,185,800,100,23);
text(s,'To finish',56,325,340,45,25,C.purple,true);
text(s,'[PENDING: Confirmed models, matched evaluation,\nforecast figures and evidence-based conclusions]',420,325,800,115,23,C.red,true);
rect(s,56,480,1168,1,C.line);
text(s,'Selected references • full bibliography and source links in the paper and speaker notes',56,500,1168,28,15,C.muted,true);
text(s,'Li et al., FNO (ICLR 2021) • Guibas et al., AFNO (ICLR 2022)\nPathak et al., FourCastNet (2022) • Johncox et al., GOES/FNO retrieval (2025)\nVeillette et al., SEVIR (2020) • Andrychowicz et al., MetNet-3 (2023)\nZhang et al., NowcastNet (Nature 2023) • Si & Chen, Latent-EnSF (ICLR 2025)',56,545,1168,110,15);
note(s,'Conclusion and references','Veda',40,'Return to the central question: does a leakage-safe learned numerical rainfall overlay improve over direct access to the same features? The data contribution can be stated now; the performance answer cannot. Confirm speaking roles before rehearsing. The draft has 14 minutes of planned narration plus about one minute for transitions. Update the abstract, results, discussion, conclusion and slides 12–14 after actual evaluation; do not rewrite already supported source methodology unless implementation changes.', ['https://arxiv.org/abs/2010.08895','https://openreview.net/forum?id=EXHG-A3jlM','https://arxiv.org/abs/2202.11214','https://doi.org/10.1029/2024JH000531','https://proceedings.neurips.cc/paper_files/paper/2020/hash/fa78a16157fed00d7a80515818432169-Abstract.html','https://arxiv.org/abs/2306.06079','https://doi.org/10.1038/s41586-023-06184-4','https://proceedings.iclr.cc/paper_files/paper/2025/hash/ecc276bd799a37e9b66508ed8f609d3d-Abstract-Conference.html']);
}

const markdown='# CS550 presentation draft: outline and speaker notes\n\n'+
 'Speaking assignments are suggestions, not final responsibilities. The content totals '+outline.reduce((a,b)=>a+b.seconds,0)+' seconds; reserve about one minute for transitions. All forecast results remain pending.\n\n'+
 outline.map(o=>`## ${o.number}. ${o.title}\n\nTentative speaker: ${o.speaker}. Suggested time: ${o.seconds} seconds.\n\n${o.content}\n\nSources:\n\n${o.sources.map(x=>'- '+x).join('\n')}\n`).join('\n');
await fs.writeFile(path.join(HERE,'slides.md'),markdown);
for(const [i,s] of p.slides.items.entries()){
 const png=await p.export({slide:s,format:'png',scale:1});await fs.writeFile(path.join(BUILD,`slide-${String(i+1).padStart(2,'0')}.png`),new Uint8Array(await png.arrayBuffer()));
}
const candidate=path.join(BUILD,'candidate.pptx');await(await PresentationFile.exportPptx(p)).save(candidate);
const finalPath=path.resolve(HERE,process.env.PPTX_OUTPUT??'cs550_presentation_draft.pptx');
if(process.env.PRESENTATION_SKILL_DIR){
 const SK=process.env.PRESENTATION_SKILL_DIR;
 const {finalizePresentation}=await import(pathToFileURL(path.join(SK,'container_tools/artifact_tool_utils.mjs')).href);
 await finalizePresentation({workspaceDir:ROOT,candidatePath:candidate,finalPath,
  explicitTotalSlideCount:14,requiredNativeTableOwnerSlides:[12],requiredNativeChartOwnerSlides:[],
  pythonExecutable:process.env.ARTIFACT_PYTHON??path.join(DEP,'python/python.exe'),
  integrityValidatorPath:path.join(SK,'container_tools/inspect_presentation_package_integrity.py'),
  layoutValidatorPath:path.join(SK,'container_tools/inspect_presentation_layout_geometry.py'),
  layoutArgs:['--expected-slide-size-emu','12192000,6858000','--validate-bullet-geometry','--validate-heading-fit','--require-native-table-slide','12'],
  fontPolicy:{basis:'design',families:['Arial']},verifyArtifactToolImport:true,
  receiptPath:path.join(ROOT,'paper/.build',path.basename(finalPath)+'.validation.json')});
}else{await fs.copyFile(candidate,finalPath);}
try{const pdf=await p.export({format:'pdf'});await fs.writeFile(path.join(HERE,'cs550_presentation_draft.pdf'),new Uint8Array(await pdf.arrayBuffer()));}catch(e){
 // Some Windows runtimes lack the PDF renderer's Web Worker. Preserve the exact
 // visually reviewed slides in a raster preview PDF; the PPTX stays editable.
 const code=`from reportlab.pdfgen import canvas\nfrom pathlib import Path\nimport sys\nb=Path(sys.argv[1]);c=canvas.Canvas(sys.argv[2],pagesize=(960,540))\nc.setTitle('CS550 presentation draft')\nc.setAuthor('Angelo Tolentino; Mehul Khajuria; Veda Yakkali')\nc.setSubject('Rendered slide preview; editable source is the accompanying PPTX')\nfor i in range(1,15):\n c.drawImage(str(b/f'slide-{i:02d}.png'),0,0,width=960,height=540);c.showPage()\nc.save()\n`;
 const result=spawnSync(process.env.ARTIFACT_PYTHON??path.join(DEP,'python/python.exe'),['-c',code,BUILD,path.join(HERE,'cs550_presentation_draft.pdf')],{encoding:'utf8'});
 if(result.status!==0)throw new Error(result.stderr||'Slide preview PDF failed');
 console.log(`Created rendered-slide PDF preview (native PDF export: ${e.message}).`);
}
console.log(`Created ${finalPath}; ${outline.length} slides; notes ${outline.reduce((a,b)=>a+b.seconds,0)} seconds.`);
