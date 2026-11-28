// Editorial redesign. Original builder and artifacts are preserved in original/.
import fs from 'node:fs/promises';
import path from 'node:path';
import os from 'node:os';
import {spawnSync} from 'node:child_process';
import {fileURLToPath,pathToFileURL} from 'node:url';
const HERE=path.dirname(fileURLToPath(import.meta.url)), ROOT=path.dirname(HERE);
const DEP=path.join(os.homedir(),'.cache/codex-runtimes/codex-primary-runtime/dependencies');
const MODULES=process.env.ARTIFACT_NODE_MODULES??path.join(DEP,'node/node_modules');
process.env.RUNTIME_NODE_MODULES??=MODULES;
const {Presentation,PresentationFile}=await import(pathToFileURL(path.join(MODULES,'@oai/artifact-tool/dist/artifact_tool.mjs')).href);
const BUILD=path.join(HERE,'.build/revised');await fs.mkdir(BUILD,{recursive:true});
const p=Presentation.create({slideSize:{width:1280,height:720}});
const C={ink:'#14395B',blue:'#367FA9',light:'#EAF3F9',pale:'#F6F9FC',gray:'#536777',line:'#C4D6E4',amber:'#B2682D',purple:'#6D568D',white:'#FFFFFF'};
let num=0;const notes=[];
const manifest=JSON.parse(await fs.readFile(path.join(ROOT,'docs/REAL_DATA_VERIFICATION.json'),'utf8'));
const originalNotes=await fs.readFile(path.join(HERE,'original/slides.md'),'utf8');
const oldNote=n=>originalNotes.split(`## ${n}. `)[1]?.split(/\n## \d+\./)[0]?.trim()??'';
function rect(s,x,y,w,h,fill=C.light,edge='none'){return s.shapes.add({geometry:'rect',position:{left:x,top:y,width:w,height:h},fill,line:{fill:edge,width:edge==='none'?0:1.5}});}
function tx(s,str,x,y,w,h,size=23,color=C.ink,bold=false){const a=s.shapes.add({geometry:'textbox',name:str.slice(0,60),position:{left:x,top:y,width:w,height:h},fill:'none',line:{fill:'none',width:0}});a.text=str;a.text.insets=0;a.text.style={fontFamily:'Arial',fontSize:`${size}pt`,color,bold};return a;}
function line(s,x,y,w,color=C.line){rect(s,x,y,w,1.5,color);}
function arr(s,x,y,w=48,color=C.blue){s.shapes.add({geometry:'rightArrow',position:{left:x,top:y,width:w,height:14},fill:color,line:{fill:'none',width:0}});}
function block(s,str,x,y,w,h,color=C.ink){rect(s,x,y,w,h,C.white,color);tx(s,str,x+15,y+15,w-30,h-20,21,color,true);}
function mesh(s,x,y){for(let i=0;i<4;i++)for(let j=0;j<4;j++){rect(s,x+i*26,y+j*26,4,4,C.line);if(i<3)rect(s,x+i*26+4,y+j*26+1,22,1,C.line);if(j<3)rect(s,x+i*26+1,y+j*26+4,1,22,C.line);}}
function slide(title,{bg=C.white,appendix=false,hidden=false}={}){const s=p.slides.add();s.background.fill=bg;num++;s.hidden=hidden;tx(s,title,64,48,1152,88,32,C.ink,true);tx(s,appendix?`Appendix · ${num}`:String(num).padStart(2,'0'),1115,678,105,22,11,C.gray);return s;}
function cite(s,str){tx(s,str,64,646,1100,32,14,C.gray);}
async function pic(s,rel,x,y,w,h){const b=await fs.readFile(path.join(ROOT,rel));s.images.add({blob:b.buffer.slice(b.byteOffset,b.byteOffset+b.byteLength),contentType:'image/png',alt:rel,fit:'contain',position:{left:x,top:y,width:w,height:h}});}
function note(s,title,speaker,seconds,body,olds=[],sources=[],backup=false){const full=`Tentative speaker: ${speaker}; confirm with the group. Suggested time: ${seconds} seconds.\n\n${body}\n\nPreserved source explanations (reference only):\n${olds.map(oldNote).join('\n\n')}\n\nSources:\n${sources.join('\n')}`;s.speakerNotes.text=full;notes.push({number:num,title,speaker,seconds,body,full,sources,backup});}
function item(s,label,body,x,y,w){tx(s,label,x,y,w,46,24,C.ink,true);tx(s,body,x,y+57,w,100,22,C.gray);}
const repo='https://github.com/mehulkhajuria/Weather-Forecasting-550-final-project-/tree/4d9ec4f';

{
const s=slide('',{bg:C.light});mesh(s,1080,42);
tx(s,'Fourier-Based\nWeather Prediction',64,115,665,160,36,C.ink,true);
tx(s,'Combining Satellite Imagery\nand Numerical Observations',64,300,650,115,26);
tx(s,'Angelo Tolentino · Mehul Khajuria\nVeda Yakkali',64,465,650,90,21);
tx(s,'Rutgers University–New Brunswick\nCS550 · November 2026',64,580,650,70,18,C.gray);
await pic(s,'presentation/figures/goes_observed.png',730,125,500,500);
note(s,'Title','Veda',25,'Real observed GOES-19 C13 image: August 20, 2026, scan start 22:56:17 UTC. Data acquisition is finished; model comparisons are in progress.',[1],[repo,'paper/evidence.json']);
}
{
const s=slide('Introduction');await pic(s,'presentation/figures/rain_observed.png',64,150,550,480);
item(s,'Short-term rainfall','Clouds move and change.\nCloud-top temperature does not directly measure surface rain.',680,185,525);
item(s,'Complementary observations','Satellite images show regional structure.\nStations add local surface conditions.',680,395,525);
cite(s,'Observed MRMS hourly rainfall · NOAA / IEM');
note(s,'Introduction','Veda',65,'Observed one-hour rainfall ending August 21 at 00:00 UTC, the +1h target for issuance August 20 at 23:00 UTC. Selected by largest mean +1h rain in the original figure script. This is neither a forecast nor a representative-case claim.',[2],[repo]);
}
{
const s=slide('Project Goal',{bg:C.pale});
tx(s,'Does a learned rainfall overlay help more than direct numerical features?',64,160,1120,100,27);
rect(s,640,300,1,230,C.line);
tx(s,'Direct fusion',90,310,480,55,28,C.blue,true);tx(s,'Historical numerical fields',90,397,480,55,23);tx(s,'+ GOES history',90,480,480,45,22,C.gray);
tx(s,'Learned overlay',725,310,480,55,28,C.purple,true);tx(s,'Predicted rainfall maps',725,397,480,55,23);tx(s,'+ GOES history',725,480,480,45,22,C.gray);
tx(s,'Same observations, targets and evaluation periods',64,595,1130,55,22,C.ink,true);
note(s,'Project Goal','Veda',65,'The direct-feature control isolates the value of the intermediate rainfall representation. A satellite-only comparison instead tests whether numerical information helps at all. Overlays contain predictions, never observed future targets.',[2,9],['paper/main.tex, Sections 1 and 5']);
}
{
const s=slide('Related Work');
item(s,'Fourier Neural Operator','Spectral mixing between spatial fields.\nLi et al. (2021)',64,185,515);
item(s,'FourCastNet','AFNO weather forecasts from reanalysis.\nPathak et al. (2022)',690,185,515);line(s,64,392,1140);
item(s,'GOES precipitation retrieval','FNO estimates contemporaneous rainfall.\nJohncox et al. (2025)',64,440,515);
item(s,'MetNet-3','Forecasting from dense and sparse sensors.\nAndrychowicz et al. (2023)',690,440,515);
note(s,'Related Work','Veda',65,'Four concise references are on screen. FNO and AFNO remain distinct. Johncox retrieves current rainfall, while we forecast future hourly amounts. SEVIR, NowcastNet, AFNO and Latent-EnSF remain in the paper and reference appendix.',[3],['https://arxiv.org/abs/2010.08895','https://arxiv.org/abs/2202.11214','https://doi.org/10.1029/2024JH000531','https://arxiv.org/abs/2306.06079']);
}
{
const s=slide('Data Sources');await pic(s,'paper/figures/region.png',60,147,630,490);
item(s,'GOES-19 C13','Infrared brightness temperature (K)',750,165,460);
item(s,'TTN / EWR ASOS','Temperature, dew point, humidity,\nwind speed and pressure',750,325,460);
item(s,'MRMS Pass2','Hourly precipitation targets (mm)',750,505,460);
cite(s,'NOAA · Iowa Environmental Mesonet · U.S. Census Bureau (2025 boundaries)');
note(s,'Data Sources','Mehul',70,'Domain and station coordinates are unchanged. GOES product is ABI-L2-CMIPC C13. MRMS is MultiSensor_QPE_01H_Pass2. Numerical feature order is temperature_c, dewpoint_c, humidity_pct, wind_speed_mps, pressure_hpa. Irradiance is absent. The map is an original project figure using actual station coordinates and attributed Census boundaries.',[5],['https://registry.opendata.aws/noaa-goes/','https://mesonet.agron.iastate.edu/request/download.phtml','https://www.nssl.noaa.gov/projects/mrms/operational/tables.php','https://www.census.gov/geographies/mapping-files/time-series/geo/cartographic-boundary.2025.html']);
}
{
const s=slide('Data Collection and Preprocessing');const ys=[200,365,530];
[['GOES','Causal scans\nProjection + DQF'],['ASOS','Past reports + units\nIDW within 110 km'],['MRMS','GRIB2 checks\nNearest neighbor']].forEach((r,i)=>{tx(s,r[0],65,ys[i],190,50,26,C.ink,true);arr(s,260,ys[i]+26);tx(s,r[1],350,ys[i],420,96,22);});
arr(s,790,226);arr(s,790,391);arr(s,790,556,48,C.purple);
rect(s,863,190,3,270,C.blue);tx(s,'Historical inputs',900,240,315,50,24,C.blue,true);tx(s,'t−2h, t−1h, t',900,320,315,50,23);
tx(s,'Hourly targets',900,530,315,50,24,C.purple,true);tx(s,'+1h and +3h',900,588,315,50,23,C.purple);
cite(s,'Common 32 × 32 grid · matching coordinates and validity masks');
note(s,'Data Collection and Preprocessing','Mehul',80,'Redrawn from the existing pipeline figure for projection. Preserve the acquisition, cache, projection, temporal and unit details from the source notes. MRMS stays labels only. +3h is the hour (t+2h,t+3h], not three-hour cumulative rain. Inputs and labels may cross the study boundaries.',[4,7,8],['paper/figures/pipeline.pdf','paper/main.tex, Section 3',repo]);
}
{
const s=slide('Dataset');tx(s,'2,123',64,150,350,85,47,C.ink,true);tx(s,'usable of 2,208 hourly issuances',64,241,570,75,21);
tx(s,'85',820,150,310,85,47,C.amber,true);tx(s,'excluded hours',820,241,400,75,21);
for(const [j,m] of [8,9,10].entries()){
 const a=manifest.coverage.hours.filter(x=>Number(x.time.slice(5,7))===m),days=m===9?30:31,y=355+j*70;
 tx(s,['Aug','Sep','Oct'][j],64,y-4,100,42,21,C.ink,true);
 for(let d=1;d<=days;d++){const n=a.filter(x=>Number(x.time.slice(8,10))===d&&x.status==='success').length,x=200+(d-1)*27;
 rect(s,x,y,22,35,n===24?C.blue:C.amber);if(n<24&&n>0)rect(s,x,y+35-(35*n/24),22,35*n/24,C.blue);}
 tx(s,`${a.filter(x=>x.status==='success').length} / ${a.length}`,1065,y-2,150,42,20,C.gray);
}
[1,8,15,22,29].forEach(d=>tx(s,String(d),200+(d-1)*27,565,40,28,14,C.gray));
rect(s,64,612,12,12,C.blue);tx(s,'Retained hours',88,604,240,40,17,C.gray);rect(s,340,612,12,12,C.amber);tx(s,'Excluded hours',364,604,250,40,17,C.gray);
tx(s,'923 rainy / 1,200 dry',770,605,450,45,23,C.ink,true);
note(s,'Dataset','Mehul',70,'Each bar is one actual day, with its exact fraction of retained hourly issuances blue and excluded hours amber. This simplifies the original hourly coverage chart and does not locate the specific rejected UTC hours. Monthly denominators and counts are computed from the verified JSON. The missing September 31 bar is not a calendar day. Exclusions remain 53 MRMS, 8 causal GOES, 24 GOES quality. Rainy/dry definitions and the 16 exact gaps are unchanged.',[6,7],['docs/REAL_DATA_VERIFICATION.json: coverage.hours',repo]);
}
{
const s=slide('Data Validation',{bg:C.pale});
tx(s,'57',64,173,440,100,55,C.ink,true);tx(s,'passing offline tests',64,280,520,50,24);tx(s,'Warnings treated as errors',64,345,530,40,19,C.gray);
tx(s,'12,924',700,173,510,100,55,C.ink,true);tx(s,'recorded source-point checks',700,280,510,70,24);tx(s,'Three locations per raw file',700,375,520,40,19,C.gray);line(s,64,455,1150);
tx(s,'Validity among retained examples',64,467,1100,30,16,C.gray);
[['Numerical',79.06],['GOES',100],['Targets',100]].forEach(([lab,v],i)=>{const y=515+i*48;tx(s,lab,64,y,230,35,19);rect(s,320,y+5,700,15,C.line);rect(s,320,y+5,700*v/100,15,C.blue);tx(s,`${v}%`,1055,y,160,40,20,C.ink,true);});
note(s,'Data Validation','Mehul',65,'Integrity findings, not forecast scores. The 57 tests passed with warnings as errors in the original session; editorial changes do not alter them. The 12,924 raw checks are recorded results, not rerun here. They cover three locations in each of 4,308 referenced files. The pilot and 72-sample regression references stay unchanged.',[7],['docs/REAL_DATA_VERIFICATION.json','docs/RAW_ALIGNMENT_VERIFICATION.json']);
}
{
const s=slide('Model Architecture');tx(s,'Direct fusion',64,165,1130,50,25,C.blue,true);
block(s,'GOES history\n+ numerical history',64,245,355,110);arr(s,440,290);block(s,'2D FNO',515,245,270,110);arr(s,810,290);tx(s,'+1h / +3h\nrainfall maps',915,250,300,100,23);
tx(s,'Learned overlay',64,405,1130,50,25,C.purple,true);
block(s,'Numerical\nhistory',64,485,220,110,C.purple);arr(s,302,530,38,C.purple);block(s,'Numerical\nmodel',360,485,220,110,C.purple);arr(s,595,530,38,C.purple);
block(s,'2 predicted rain maps\n+ 3 GOES frames',651,485,330,110,C.purple);arr(s,995,530,38,C.purple);block(s,'2D FNO\n2 maps',1050,485,170,110,C.purple);
tx(s,'Baselines: satellite only · numerical only',64,640,850,35,20,C.gray);tx(s,'Proposed comparisons',917,640,310,35,16,C.gray);
note(s,'Model Architecture','Angelo',100,'GOES history has 3 physical channels; 3×5 numerical history gives 15. Direct fusion has 18 physical channels and overlay fusion 5 before masks. The stored tensors remain unchanged. The numerical-only model predicts the two future maps; it never receives future MRMS predictors. Both satellite FNO variants output +1h and +3h hourly rain maps. Mask interleaving yields 6 GOES, 30 numerical and 8 experimental overlay inputs. Confirm the current model implementation rather than treat these routes as trained systems. Checklist concerns about normalization, masking and OOF remain unresolved.',[8,9],['paper/main.tex, Section 5','paper/completion_checklist.md']);
}
{
const s=slide('Training and Evaluation');const xs=[280,580,880];['Earlier block A','Next block B','Later block C'].forEach((v,i)=>tx(s,v,xs[i],173,270,45,21,C.ink,true));
[['Fold 1',['Fit','Predict','—']],['Fold 2',['Fit','Fit','Predict']]].forEach(([label,acts],j)=>{tx(s,label,64,270+j*110,190,45,22,C.ink,true);acts.forEach((a,i)=>{const x=xs[i],y=255+j*110;rect(s,x,y,270,68,a==='Fit'?C.ink:a==='Predict'?C.light:C.white,a==='Predict'?C.blue:'none');tx(s,a,x+20,y+18,230,45,22,a==='Fit'?C.white:C.ink,true);});});
tx(s,'Fit on earlier eligible labels; predict the next block.',64,505,1150,55,23,C.ink,true);
tx(s,'Chronological splits · training-only normalization · whole episodes',64,575,1150,45,20,C.gray);
tx(s,'MAE · RMSE · CSI · precision / recall    |    +1h and +3h',64,628,1150,40,20,C.blue,true);
note(s,'Training and Evaluation','Angelo',105,'Conceptual blocks, not final split dates. A is warm-up and excluded from overlay-stage fitting. Purge shared histories and targets, including station lookback, and require earlier fitting labels to have become available. Pass2 delay is not reconstructed and needs a documented rule. Use matched post-warm-up fitting samples and held-out targets for all variants. Keep episodes together. Preserve train-only transforms and masked loss checks. Final splits, thresholds, parameters, hardware and checkpoint evidence remain unconfirmed.',[10,11],['paper/main.tex, Sections 6–7','paper/completion_checklist.md']);
}
{
const s=slide('Results',{hidden:true});tx(s,'[PENDING: Matched model evaluation]',64,157,1140,60,25,C.amber,true);
rect(s,64,270,530,300,C.pale,C.line);rect(s,650,270,565,300,C.pale,C.line);
tx(s,'Metric comparison',88,296,480,50,24,C.ink,true);tx(s,'MAE / RMSE / CSI\n+1h and +3h',88,385,480,100,23,C.gray);
tx(s,'Forecast comparison',678,296,510,50,24,C.ink,true);tx(s,'Same issuance · same color scale\nObserved and predicted rainfall',678,385,505,110,22,C.gray);
tx(s,'Working slide · hidden until results are available',64,622,1150,50,18,C.gray);
note(s,'Results','Veda',0,'Hidden, editable working slide. Replace the two regions with measured held-out results and genuine forecast comparisons. The detailed metrics table remains in the paper. Do not unhide until results exist.',[12],['paper/main.tex, Section 8'],true);
}
{
const s=slide('Limitations');item(s,'Sparse station coverage','Two stations supply the numerical fields.',64,190,610);
item(s,'Missingness and filtering','Masks retain gaps; some source hours are excluded.',64,345,610);
item(s,'Limited study scope','One region, three months.\n13 episodes do not imply independence.',64,500,610);
await pic(s,'presentation/figures/numerical_validity.png',705,165,520,475);
note(s,'Limitations','Veda',65,'The map averages actual Boolean numerical masks across retained samples, history times and five features at each node. It is not an invented station-support footprint. Numerical validity remains 79.06%. The episode rule requires 24 consecutive fully valid dry hours and can bridge gaps. IDs are retrospective evaluation labels, not model features. ASOS ten-minute latency is assumed, irradiance is absent, and MRMS/GOES have measurement and resampling limits.',[13],['presentation/make_visuals.py',repo]);
}
{
const s=slide('Conclusion',{bg:C.light});mesh(s,1090,490);
tx(s,'Completed',64,185,500,55,28,C.ink,true);tx(s,'Aligned dataset\nHistorical inputs and hourly targets\nMasks, timestamps and provenance',64,285,565,160,25);
tx(s,'Still to test',720,185,480,55,28,C.ink,true);tx(s,'Satellite-only and numerical baselines\nDirect fusion versus learned overlay\nLeakage-safe held-out evaluation',720,285,485,190,24);
tx(s,'Does the learned overlay improve the forecast?',64,565,1120,75,28,C.blue,true);
note(s,'Conclusion','Veda',65,'State the completed data work and the research question, not a performance winner. Update Results, abstract, discussion and conclusion after the actual evaluation. Speaking assignments remain tentative.',[14],['paper/completion_checklist.md']);
}

const refs=[
['Li, Z., et al. (2021). Fourier Neural Operator for Parametric Partial Differential Equations. ICLR.','https://arxiv.org/abs/2010.08895'],
['Guibas, J., et al. (2022). Efficient Token Mixing for Transformers via Adaptive Fourier Neural Operators. ICLR.','https://openreview.net/forum?id=EXHG-A3jlM'],
['Pathak, J., et al. (2022). FourCastNet: A Global Data-driven High-resolution Weather Model using Adaptive Fourier Neural Operators. arXiv:2202.11214.','https://arxiv.org/abs/2202.11214'],
['Johncox, M., Pu, Z., & Zhe, S. (2025). Using the Fourier Neural Operator and Real-Time GOES-R Satellite Data for Precipitation Retrievals in the Southern Great Plains. JGR: Machine Learning and Computation, 2, e2024JH000531.','https://doi.org/10.1029/2024JH000531'],
['Veillette, M., Samsi, S., & Mattioli, C. (2020). SEVIR: A Storm Event Imagery Dataset for Deep Learning Applications in Radar and Satellite Meteorology. NeurIPS, 33.','https://proceedings.neurips.cc/paper_files/paper/2020/hash/fa78a16157fed00d7a80515818432169-Abstract.html'],
['Andrychowicz, M., et al. (2023). Deep Learning for Day Forecasts from Sparse Observations. arXiv:2306.06079.','https://arxiv.org/abs/2306.06079'],
['Zhang, Y., et al. (2023). Skilful Nowcasting of Extreme Precipitation with NowcastNet. Nature, 619, 526–532.','https://doi.org/10.1038/s41586-023-06184-4'],
['Si, P., & Chen, P. (2025). Latent-EnSF: A Latent Ensemble Score Filter for High-Dimensional Data Assimilation with Sparse Observation Data. ICLR.','https://proceedings.iclr.cc/paper_files/paper/2025/hash/ecc276bd799a37e9b66508ed8f609d3d-Abstract-Conference.html']];
for(let j=0;j<2;j++){const s=slide(`References (${j+1}/2)`,{appendix:true});refs.slice(j*4,j*4+4).forEach(([entry],i)=>{tx(s,entry,64,158+i*122,1150,112,19);if(i<3)line(s,64,270+i*122,1150);});note(s,`References (${j+1}/2)`,'Group',0,'Reference appendix, outside timed narration. Full author lists are in the paper bibliography.',[],refs.slice(j*4,j*4+4).map(x=>x[1]),true);}
{
const s=slide('Sources and Design',{appendix:true});
item(s,'Weather and geography','NOAA GOES; IEM ASOS/METAR and MRMS archive.\nNOAA NSSL MRMS product table; Census Bureau 2025 boundaries.',64,160,1150);
item(s,'Original project visuals','Weather maps, validity and coverage use the verified dataset.\nPipeline and proposed-model diagrams are original project figures.',64,343,1150);
item(s,'Design reference','Slidesgo: Scientific Research Thesis Defense.\nOriginal redesign; no template file or third-party artwork imported.',64,524,1150);
note(s,'Sources and Design','Group',0,'The public Slidesgo page and indexed preview descriptions identify a light-blue/dark-blue scientific theme with geometric accents. Editable download and preview-image requests returned HTTP 403; browser access was unavailable. Exact template layouts could not be visually inspected or imported. This deck uses an original restrained academic layout based on the accessible broad direction, not template assets. No promotional preview is a background. The free-template credits requirement is noted on the public page; no actual template is used here, but its design reference is credited. All weather images are observations, never generated or predicted weather.',[],['https://slidesgo.com/theme/scientific-research-thesis-defense','https://registry.opendata.aws/noaa-goes/','https://mesonet.agron.iastate.edu/request/download.phtml','https://mtarchive.geol.iastate.edu/2026/','https://www.nssl.noaa.gov/projects/mrms/operational/tables.php','https://www.census.gov/geographies/mapping-files/time-series/geo/cartographic-boundary.2025.html',repo],true);
}

const totalSeconds=notes.reduce((a,b)=>a+b.seconds,0);
await fs.writeFile(path.join(HERE,'slides.md'),'# CS550 revised presentation\n\n12 presentation-ready slides, one hidden Results working slide, and three reference/source appendix slides. Speaking assignments are tentative. Suggested narration: '+totalSeconds+' seconds. The PDF preview includes the hidden slide for editing review.\n\n'+notes.map(n=>`## ${n.number}. ${n.title}${n.backup?' (working slide / appendix)':''}\n\n${n.full}\n`).join('\n'));
for(const [i,s] of p.slides.items.entries()){
 const png=await p.export({slide:s,format:'png',scale:1.5});await fs.writeFile(path.join(BUILD,`slide-${String(i+1).padStart(2,'0')}.png`),new Uint8Array(await png.arrayBuffer()));
}
const candidate=path.join(BUILD,'candidate.pptx');await(await PresentationFile.exportPptx(p)).save(candidate);
const finalPath=path.resolve(HERE,process.env.PPTX_OUTPUT??'cs550_presentation_revised.pptx');
if(process.env.PRESENTATION_SKILL_DIR){
 const SK=process.env.PRESENTATION_SKILL_DIR;
 const {finalizePresentation}=await import(pathToFileURL(path.join(SK,'container_tools/artifact_tool_utils.mjs')).href);
 await finalizePresentation({workspaceDir:ROOT,candidatePath:candidate,finalPath,
  explicitTotalSlideCount:16,requiredNativeTableOwnerSlides:[],requiredNativeChartOwnerSlides:[],
  pythonExecutable:process.env.ARTIFACT_PYTHON??path.join(DEP,'python/python.exe'),
  integrityValidatorPath:path.join(SK,'container_tools/inspect_presentation_package_integrity.py'),
  layoutValidatorPath:path.join(SK,'container_tools/inspect_presentation_layout_geometry.py'),
  layoutArgs:['--expected-slide-size-emu','12192000,6858000','--validate-bullet-geometry','--validate-heading-fit'],
  fontPolicy:{basis:'design',families:['Arial']},verifyArtifactToolImport:true,
  receiptPath:path.join(ROOT,'paper/.build',path.basename(finalPath)+'.validation.json')});
}else{await fs.copyFile(candidate,finalPath);}
 const code=`from reportlab.pdfgen import canvas\nfrom pathlib import Path\nimport sys\nb=Path(sys.argv[1]);c=canvas.Canvas(sys.argv[2],pagesize=(960,540))\nc.setTitle('CS550 presentation draft')\nc.setAuthor('Angelo Tolentino; Mehul Khajuria; Veda Yakkali')\nc.setSubject('Rendered slide preview; editable source is the accompanying PPTX')\nfor i in range(1,17):\n c.drawImage(str(b/f'slide-{i:02d}.png'),0,0,width=960,height=540);c.showPage()\nc.save()\n`;
 const result=spawnSync(process.env.ARTIFACT_PYTHON??path.join(DEP,'python/python.exe'),['-c',code,BUILD,path.join(HERE,'cs550_presentation_revised.pdf')],{encoding:'utf8'});
 if(result.status!==0)throw new Error(result.stderr||'Slide preview PDF failed');
console.log('Created high-resolution rendered-slide PDF preview.');
console.log(`Created ${finalPath}; ${notes.length} slides; notes ${notes.reduce((a,b)=>a+b.seconds,0)} seconds.`);
