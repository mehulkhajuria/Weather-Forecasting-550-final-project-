// Reconcile the supplied corrected PowerPoint, preserving its layouts and images.
// No acquisition, dataset processing, model fitting or paper rewriting occurs here.
import fs from 'node:fs/promises';
import path from 'node:path';
import os from 'node:os';
import {spawnSync} from 'node:child_process';
import {createHash} from 'node:crypto';
import {fileURLToPath,pathToFileURL} from 'node:url';
const HERE=path.dirname(fileURLToPath(import.meta.url)),ROOT=path.dirname(HERE);
const DEP=path.join(os.homedir(),'.cache/codex-runtimes/codex-primary-runtime/dependencies');
const MODULES=process.env.ARTIFACT_NODE_MODULES??path.join(DEP,'node/node_modules');
process.env.RUNTIME_NODE_MODULES??=MODULES;
const {PresentationFile,FileBlob}=await import(pathToFileURL(path.join(MODULES,'@oai/artifact-tool/dist/artifact_tool.mjs')).href);
const BUILD=path.join(HERE,'.build/final');await fs.mkdir(BUILD,{recursive:true});
const source=path.join(HERE,'source/CS550_Final_Presentation.pptx');
const sourceSha=createHash('sha256').update(await fs.readFile(source)).digest('hex');
const p=await PresentationFile.importPptx(await FileBlob.load(source));
const base=p.slides.items.slice(),order=[],notes=[];
if(base.length!==16)throw new Error('Expected the supplied corrected 16-slide source, including its hidden Results slide.');
const C={ink:'#14395B',blue:'#367FA9',light:'#EAF3F9',pale:'#F6F9FC',gray:'#536777',line:'#C4D6E4',purple:'#6D568D'};
const repo='https://github.com/mehulkhajuria/Weather-Forecasting-550-final-project-/tree/4d9ec4f';
const urls={fno:'https://arxiv.org/abs/2010.08895',afno:'https://openreview.net/forum?id=EXHG-A3jlM',fourcast:'https://arxiv.org/abs/2202.11214',goesfno:'https://doi.org/10.1029/2024JH000531',metnet:'https://arxiv.org/abs/2306.06079',goes:'https://registry.opendata.aws/noaa-goes/',asos:'https://mesonet.agron.iastate.edu/request/download.phtml',mrms:'https://www.nssl.noaa.gov/projects/mrms/operational/tables.php',census:'https://www.census.gov/geographies/mapping-files/time-series/geo/cartographic-boundary.2025.html'};
async function snap(s){const a=await p.inspect({select:'$.slides[*]',include:['id','elements.id','elements.kind','elements.text','elements.position']});return a.records.find(x=>p.resolve(x.id).id===s.id);}
async function edit(s,old,value){const a=await snap(s),hits=a.elements.filter(x=>x.text===old);if(!hits.length)throw new Error(`Missing source text: ${old}`);for(const x of hits)p.resolve(x.id).text=value;}
async function heading(s,value){const a=await snap(s),x=a.elements.find(x=>x.kind==='textbox'&&x.position?.top===48);if(!x)throw new Error('Source title missing');p.resolve(x.id).text=value;}
function tx(s,text,x,y,w,h,size=22,color=C.ink,bold=false){const a=s.shapes.add({name:text.slice(0,65),geometry:'textbox',position:{left:x,top:y,width:w,height:h},fill:'none',line:{fill:'none',width:0}});a.text=text;a.text.insets=0;a.text.style={fontFamily:'Arial',fontSize:`${size}pt`,color,bold};return a;}
function guide(s,x,y,w,h,label){s.shapes.add({name:'Editable diagram area',geometry:'rect',position:{left:x,top:y,width:w,height:h},fill:'none',line:{fill:C.line,width:1,style:'dashed'}});if(label)tx(s,label,x+18,y+16,w-36,35,15,C.gray);}
async function blank(title){const s=p.slides.addCopy(base[15].copy());const a=await snap(s);p.delete(a.elements.filter(x=>!(x.kind==='textbox'&&(x.position?.top===48||x.position?.top>=670))).map(x=>x.id));await heading(s,title);s.hidden=false;return s;}
async function use(i,title){const s=base[i];if(title)await heading(s,title);s.hidden=false;return s;}
function keep(s,title,speaker,seconds,body,sources=[]){s.hidden=false;order.push(s);const full=`Suggested speaker: ${speaker} (tentative). Target time when completed: ${seconds} seconds.\n\n${body}\n\nSources:\n${sources.join('\n')}`;s.speakerNotes.text=full;notes.push({number:order.length,title,speaker,seconds,body,sources});}

// 1: retain the supplied cover, including its corrected Fall 2026 date.
keep(await use(0),'Title','Veda',20,'Introduce the project and group. The GOES field is an observed C13 image from August 20, 2026, scan start 22:56:17 UTC. We have finished the data pipeline; model experiments and conclusions remain open.',[repo,'paper/evidence.json']);

// 2: establish the problem before presenting either fusion route.
{
const s=await use(1,'The Forecasting Problem');
await edit(s,'Short-term rainfall','Changing rainfall');
await edit(s,'Clouds move and change.\nCloud-top temperature does not directly measure surface rain.','Location and intensity change quickly.\nInfrared imagery shows clouds, not surface rain.');
await edit(s,'Complementary observations','Sparse surface measurements');
await edit(s,'Satellite images show regional structure.\nStations add local surface conditions.','Stations measure local conditions.\nCoverage is limited between sites.');
keep(s,'The Forecasting Problem','Veda',50,'Rainfall can move, strengthen or weaken over a few hours. Cloud-top infrared structure is indirect evidence of surface precipitation, while stations are local. The image is observed MRMS rainfall for the hour ending August 21 at 00:00 UTC, not a prediction. It is the +1h label of the selected August 20 23:00 issuance; selection by maximum mean target rainfall is documented in the figure script.',[urls.mrms,repo,'paper/evidence.json']);
}

// 3: a source-complementarity slide, distinct from the research question.
{
const s=p.slides.addCopy(base[2].copy());await heading(s,'Why Combine the Observations?');
await edit(s,'Does a learned rainfall overlay help more than direct numerical features?','The sources describe different parts of the same weather system.');
await edit(s,'Direct fusion','Satellite imagery');await edit(s,'Historical numerical fields','Cloud structure across the region');
// Same original text occurs in both columns: replace each through its position.
const a=await snap(s);for(const x of a.elements.filter(x=>x.text==='+ GOES history'))p.resolve(x.id).text=x.position.left<600?'Indirect evidence of surface rainfall':'Limited coverage between stations';
await edit(s,'Learned overlay','Station observations');await edit(s,'Predicted rainfall maps','Local temperature, humidity, wind and pressure');
await edit(s,'Same observations, targets and evaluation periods','We test how to use these complementary observations.');
keep(s,'Why Combine the Observations?','Veda',45,'GOES supplies cloud patterns across the domain. TTN/EWR supply local surface measurements, including temperature, dew point, humidity, wind and pressure. Interpolating two stations does not create a dense atmospheric analysis. This motivates fusion but is not evidence of improved forecasts. MetNet-3 provides broader context for combining sparse and dense observations.',[urls.metnet,urls.goes,urls.asos]);
}

// 4: retain the corrected four-entry layout, with the requested Fourier progression.
{
const s=await use(3,'Previous Work with Fourier Models');
await edit(s,'FourCastNet','Adaptive Fourier Operators');await edit(s,'AFNO weather forecasts from reanalysis.\nPathak et al. (2022)','Adaptive spectral token mixing (AFNO).\nGuibas et al. (2022)');
await edit(s,'GOES precipitation retrieval','FourCastNet');await edit(s,'FNO estimates contemporaneous rainfall.\nJohncox et al. (2025)','AFNO weather forecasts from reanalysis.\nPathak et al. (2022)');
await edit(s,'MetNet-3','GOES precipitation retrieval');await edit(s,'Forecasting from dense and sparse sensors.\nAndrychowicz et al. (2023)','FNO estimates contemporaneous rainfall.\nJohncox et al. (2025)');
keep(s,'Previous Work with Fourier Models','Veda',70,'Li motivates Fourier-space spatial operators; Guibas introduces the distinct AFNO token mixer. FourCastNet uses AFNO for dense global reanalysis forecasting. Johncox connects GOES observations with FNO, but retrieves contemporaneous rainfall rather than future accumulations. Our planned satellite backbone is a 2D FNO, not an interchangeable AFNO or generic Fourier neural network. MetNet-3, SEVIR and NowcastNet remain related context in the paper and appendix.',[urls.fno,urls.afno,urls.fourcast,urls.goesfno]);
}

// 5: all three conceptual comparisons, before any implementation details.
{
const s=await use(2,'Our Research Question');
tx(s,'Satellite-only baseline: GOES history without numerical features',64,550,1150,40,18,C.gray);
keep(s,'Our Research Question','Veda',55,'Does a numerical predictor help by turning historical measurements into two predicted future rainfall maps, beyond direct access to those measurements? Satellite only controls for adding numerical information; direct fusion controls for the learned representation. No observed future MRMS map is an input. These are proposed comparisons, not completed experiments.',['paper/main.tex, Sections 1 and 5']);
}

// 6–8: completed data engineering, preserving the actual corrected map and bars.
keep(await use(4,'The Weather Data'),'The Weather Data','Mehul',65,'GOES-19 ABI-L2-CMIPC C13 supplies brightness temperature in K. IEM TTN/EWR ASOS supplies temperature C, dew point C, humidity %, wind m/s and pressure hPa, in that order. NOAA MRMS MultiSensor_QPE_01H_Pass2 supplies separate hourly rainfall labels in mm. The shared grid is 32×32 over 39.2–41.2 N and 75.3–73.0 W. TTN is (40.2768,-74.8159), EWR (40.6827,-74.1693). Solar irradiance is absent. Boundaries are from the Census Bureau.',[urls.goes,urls.asos,urls.mrms,urls.census]);
{
const s=await use(5,'Building the Dataset');
tx(s,'Download and cache, align the grid, then match the time windows.',64,140,1150,40,19,C.gray);
keep(s,'Building the Dataset','Mehul',75,'This pipeline is implemented. Cached source files are reused in bounded batches. GOES must be published by each historical tick and no more than 20 minutes old; native projection and bilinear sampling require all contributing DQF values to be zero. ASOS selects reports 10–90 minutes before each tick, converts units and applies feature-specific IDW within 110 km. MRMS checks GRIB2 identity, geometry and valid time before nearest-neighbor sampling. History is t−2h,t−1h,t. Targets cover (t,t+1h] and (t+2h,t+3h], never a three-hour sum. Missing values have masks and zero placeholders. Input history and labels may cross study boundaries.',[repo,'paper/main.tex, Section 3']);
}
{
const s=await use(6,'Dataset and Validation');
tx(s,'57 offline tests · 12,924 recorded source-point checks',64,311,1150,32,18,C.gray);
keep(s,'Dataset and Validation','Mehul',85,'The study spans August 1 through October 31, 2026: 2,208 possible hourly issuances, all attempted; 2,123 retained and 85 excluded. Exclusions are 53 unavailable MRMS targets, 8 unavailable causal GOES histories and 24 GOES quality failures across 16 gaps. Rainy/dry counts are 923/1,200; rainy means any positive valid target pixel at either horizon. Numerical validity is 79.06%; retained GOES and targets are 100% valid. Daily bars preserve the existing verified counts. The 57 tests and 12,924 raw-point checks are recorded validation, not new forecast scores or rerun in this slide revision. Raw checks cover three locations per referenced file: 6,468 GOES and 6,456 MRMS. All original 12- and 72-sample regression records remain unchanged.',[repo,'docs/REAL_DATA_VERIFICATION.json','docs/RAW_ALIGNMENT_VERIFICATION.json']);
}

// 9–11: actual visible editable space for unfinished model work.
{
const s=await blank('Preparing Inputs for the Models');
guide(s,64,185,1152,395,'Model-side input preparation: insert the confirmed diagram or example');
tx(s,'Normalization · validity masks · time-to-channel arrangement',64,620,1150,35,17,C.gray);
keep(s,'Preparing Inputs for the Models','Angelo / Veda',30,'Reserved for confirmed modeling preprocessing, separate from completed acquisition. The stored arrays remain X_goes (N,3,1,32,32), X_numerical (N,3,5,32,32), Y_rain_mm (N,2,32,32). A 2D approach can fold history into 3 satellite and 15 numerical physical channels; masks add channels. Do not describe train-only normalization, mask handling, embeddings, additional transforms or actual final input shapes as implemented until confirmed. Preserve the checklist questions about interleaved masks, appended overlay normalization, inverse transforms, test normalizers and masked-loss numerator.',['paper/main.tex, Sections 5–6','paper/completion_checklist.md']);
}
{
const s=await blank('The Numerical Forecasting Model');
guide(s,64,185,1152,420,'Insert the numerical model architecture after implementation is confirmed');
keep(s,'The Numerical Forecasting Model','Angelo',40,'Reserved for the numerical-only predictor: historical numerical observations lead to two predicted hourly rainfall maps ending at +1h and +3h. It is both a baseline and the first stage of the overlay. The diagram area deliberately contains no final layers, dimensions, Fourier modes, hyperparameters or checkpoint claims. Confirm the architecture, valid-mask convention, normalization and physical-unit inverse transform from the actual run.',['paper/main.tex, Section 5','paper/completion_checklist.md']);
}
{
const s=await blank('Satellite and Fusion Models');
for(const [i,label] of ['Satellite only','Direct feature fusion','Learned overlay'].entries()){
 tx(s,label,64,206+i*145,260,90,21,C.ink,true);guide(s,350,180+i*145,866,120,'');
}
tx(s,'Overlay concept: numerical rainfall predictions join the historical GOES channels.',64,635,1150,33,16,C.gray);
keep(s,'Satellite and Fusion Models','Veda',55,'Three editable rows await confirmed diagrams. Satellite only uses the GOES history; direct fusion adds historical numerical fields; learned fusion adds the numerical model’s two predicted future rainfall maps. Physical-channel concepts are 3,18,5 respectively before masks, not finalized input counts. Store histories unchanged and reshape only on the model side. Actual layer counts, channels, embeddings, masks and trained configurations must come from the model authors. Future MRMS remains labels only.',['paper/main.tex, Section 5','paper/completion_checklist.md']);
}

// 12: proposed experimental controls, not a completed training report.
{
const s=await use(9,'Training and Evaluation');
tx(s,'Final split dates and training settings: to be confirmed',64,133,1150,30,15,C.gray);
keep(s,'Training and Evaluation','Angelo',90,'The chronology diagram is a proposed forward-chaining scheme, not selected dates. A is warm-up and has no second-stage training overlays. To predict a block, fit the numerical model on earlier eligible blocks only; fitting labels must have ended and become available before that cutoff. Purge overlapping history/target windows including station lookback, and keep whole episodes together where feasible. Use matched post-warm-up examples and forecast horizons across baselines, train-only normalization, and mask-aware losses. Pass2 label latency is not reconstructed; causal persistence cannot assume delayed rainfall was available at issuance. Report MAE/RMSE in mm and CSI, precision/recall with predefined thresholds and empty-denominator rules; include rainy/dry and episode analyses. Normalizers, dates, settings and run records remain unconfirmed.',['paper/main.tex, Sections 6–7','paper/completion_checklist.md']);
}

// 13–14: visible working slides; blank content is intentional.
{
const s=await blank('Results');
guide(s,64,185,545,420,'+1h and +3h model comparison');
guide(s,665,185,551,420,'Predicted versus observed rainfall');
keep(s,'Results','Group',45,'Reserved for a measured performance table and a real same-case forecast comparison. Include the causal reference, numerical only, satellite only, direct fusion and learned overlay. All entries must come from matched held-out evaluation in physical units. No scores, plots, predicted maps or winning method are supplied now. Both editable areas remain visible so the team can fill them.', ['paper/main.tex, Section 8']);
}
{
const s=await blank('Analysis');
guide(s,64,185,1152,420,'Interpret the measured comparison here');
tx(s,'Overlay vs direct fusion · forecast horizons · rainy cases · failure modes',64,635,1150,33,16,C.gray);
keep(s,'Analysis','Group',45,'Reserved for interpretation after evaluation: which method performs better, whether overlay improves over direct fusion, +1h versus +3h behavior, rain-event performance, failures and tradeoffs. Do not preselect a winner. Separate interpretation from the Results table and account for overlapping hours and episode-group uncertainty.', ['paper/main.tex, Sections 8–9']);
}

// 15–16: known limitations and a partially written scientific conclusion.
keep(await use(10,'Limitations'),'Limitations','Veda',55,'The existing image averages numerical-mask validity over samples, history and features; it is observed coverage metadata, not a forecast or invented support map. Two stations are sparse; missingness and quality filtering may affect the weather represented. The study covers one region and three months. Thirteen reproducible episode groups do not prove independence; groups end after 24 fully valid dry hours and can bridge missing gaps. ASOS ten-minute latency is an assumption; irradiance is absent and MRMS has measurement and latency limitations. Add model-specific limitations only after evaluation.',[repo,'paper/main.tex, Section 9']);
{
const s=await use(11,'Why This Comparison Matters');
await edit(s,'Completed','What we completed');await edit(s,'Aligned dataset\nHistorical inputs and hourly targets\nMasks, timestamps and provenance','Aligned observations and rainfall targets\nThe same historical examples for every model');
await edit(s,'Still to test','What the comparison tests');await edit(s,'Satellite-only and numerical baselines\nDirect fusion versus learned overlay\nLeakage-safe held-out evaluation','Whether a learned rainfall representation\nadds value beyond direct feature fusion');
await edit(s,'Does the learned overlay improve the forecast?','Understanding how local measurements support satellite-based rainfall forecasting.');
const a=await snap(s),x=a.elements.find(x=>x.text==='Understanding how local measurements support satellite-based rainfall forecasting.');const sh=p.resolve(x.id);sh.position={left:64,top:490,width:1000,height:85};sh.text.style={fontFamily:'Arial',fontSize:'23pt',color:C.blue,bold:true};
guide(s,64,609,1152,47,'Final experimental takeaway:');
keep(s,'Why This Comparison Matters','Veda',50,'We investigate whether local surface observations help Fourier-based models use satellite imagery for regional short-term rainfall forecasting. Data acquisition and alignment are finished, so the variants can be compared on the same historical examples. The research value is learning whether an intermediate rainfall forecast adds useful structure beyond directly combining the inputs. This contributes to how observation-based forecasting methods are designed and evaluated; it is not a claim of improved accuracy. Fill the small takeaway area only after the measured comparison supports a conclusion.', ['paper/main.tex, Sections 1, 9–10']);
}

// Keep the supplied scientific references and separate design/source credits.
keep(await use(12),'References (1/2)','Group',0,'Reference appendix: FNO, AFNO, FourCastNet and GOES/FNO retrieval. Full titles are retained from the corrected source and full author lists are in the paper.',[urls.fno,urls.afno,urls.fourcast,urls.goesfno]);
keep(await use(13),'References (2/2)','Group',0,'Reference appendix: SEVIR, MetNet-3, NowcastNet and Latent-EnSF. SEVIR VIL is not our hourly rainfall target; these sources motivate related observation-based work, not scores for our experiments.',['https://proceedings.neurips.cc/paper_files/paper/2020/hash/fa78a16157fed00d7a80515818432169-Abstract.html',urls.metnet,'https://doi.org/10.1038/s41586-023-06184-4','https://proceedings.iclr.cc/paper_files/paper/2025/hash/ecc276bd799a37e9b66508ed8f609d3d-Abstract-Conference.html']);
{
const s=await use(14);await edit(s,'Slidesgo: Scientific Research Thesis Defense.\nOriginal redesign; no template file or third-party artwork imported.','Slidesgo: Scientific Research Thesis Defense (visual reference).\nNo Slidesgo template or artwork used.');
keep(s,'Sources and Design','Group',0,'Weather maps and masks come from the verified project data; Census boundaries and data providers are attributed. Conceptual diagrams are original. This revision imports the user-supplied corrected PowerPoint, preserving its images, layouts and style. Slidesgo is only the earlier design reference and is not scientific evidence or an imported third-party template.',[urls.goes,urls.asos,urls.mrms,urls.census,'https://mtarchive.geol.iastate.edu/2026/','https://slidesgo.com/theme/scientific-research-thesis-defense']);
}

// Resolve order through inspected canonical IDs. Remove only unused imported slides.
let records=(await p.inspect({select:'$.slides[*]',include:['id']})).records;
const ids=order.map(s=>records.find(x=>p.resolve(x.id).id===s.id).id);
p.slides.keep(ids);p.slides.reorder(ids);
for(const [i,s] of order.entries()){
 s.hidden=false;
 const a=await snap(s);for(const x of a.elements.filter(x=>x.kind==='textbox'&&x.position?.top>=670&&x.position?.left>=1100))p.resolve(x.id).text=i<16?String(i+1).padStart(2,'0'):`Appendix ${String.fromCharCode(65+i-16)}`;
}
const markdown='# CS550 final working presentation\n\n16 main slides plus three reference/source appendix slides. All 19 slides are visible. Slides 9–11, 13–14 reserve editable space for unfinished model work and results; slide 16 reserves the final takeaway. Speaking assignments are tentative. The suggested completed-talk timing is '+notes.reduce((a,b)=>a+b.seconds,0)+' seconds plus transitions.\n\n'+notes.map(n=>`## ${n.number}. ${n.title}\n\nSuggested speaker: ${n.speaker}; ${n.seconds} seconds when complete.\n\n${n.body}\n\nSources:\n\n${n.sources.map(x=>'- '+x).join('\n')}\n`).join('\n');
await fs.writeFile(path.join(HERE,'slides.md'),markdown);
const candidate=path.join(BUILD,'candidate.pptx');await(await PresentationFile.exportPptx(p)).save(candidate);
const finalPath=path.join(HERE,'cs550_presentation_final.pptx');
if(process.env.PRESENTATION_SKILL_DIR){
 const SK=process.env.PRESENTATION_SKILL_DIR;const {finalizePresentation}=await import(pathToFileURL(path.join(SK,'container_tools/artifact_tool_utils.mjs')).href);
 const staged=path.join(BUILD,`validated-${Date.now()}.pptx`);
 await finalizePresentation({workspaceDir:ROOT,candidatePath:candidate,finalPath:staged,explicitTotalSlideCount:19,requiredNativeTableOwnerSlides:[],requiredNativeChartOwnerSlides:[],pythonExecutable:process.env.ARTIFACT_PYTHON??path.join(DEP,'python/python.exe'),integrityValidatorPath:path.join(SK,'container_tools/inspect_presentation_package_integrity.py'),layoutValidatorPath:path.join(SK,'container_tools/inspect_presentation_layout_geometry.py'),layoutArgs:['--expected-slide-size-emu','12192000,6858000','--validate-bullet-geometry','--validate-heading-fit'],fontPolicy:{basis:'reference',families:['Arial'],referencePath:source,referenceSha256:sourceSha},verifyArtifactToolImport:true,receiptPath:path.join(ROOT,'paper/.build',path.basename(staged)+'.validation.json')});
 await fs.copyFile(staged,finalPath);
}else await fs.copyFile(candidate,finalPath);
// Native Office export: never substitute a PDF assembled from slide images.
const result=spawnSync('powershell.exe',['-NoProfile','-STA','-ExecutionPolicy','Bypass','-File',path.join(HERE,'export_pdf.ps1'),'-InputPptx',finalPath,'-OutputPdf',path.join(HERE,'cs550_presentation_final.pdf'),'-RenderDirectory',path.join(BUILD,'native')],{encoding:'utf8',windowsHide:true});
if(result.status!==0)throw new Error(result.stderr||result.stdout||'Native PowerPoint export failed');
console.log(result.stdout.trim());console.log('Created 19 visible editable slides, concise notes and native PowerPoint PDF.');
