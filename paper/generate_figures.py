"""Rebuild evidence figures from the unchanged local dataset and checked-in reports.

Run from the repository root: py -3.13 paper/generate_figures.py
Requires numpy and matplotlib in the document-building environment, not acquisition.
The checked-in Census boundary subset makes the map reproducible without network.
"""
from pathlib import Path
import hashlib
import json
import subprocess
import calendar
from datetime import datetime
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Polygon, FancyBboxPatch
from matplotlib.colors import ListedColormap, BoundaryNorm

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'paper' / 'figures'
OUT.mkdir(exist_ok=True)
M = json.loads((ROOT/'docs/REAL_DATA_VERIFICATION.json').read_text())
R = json.loads((ROOT/'docs/RAW_ALIGNMENT_VERIFICATION.json').read_text())
P = ROOT/'data/processed/supervised.npz'
sha = hashlib.sha256(P.read_bytes()).hexdigest()
assert sha == M['dataset_sha256'] == R['dataset_sha256']
Z = np.load(P, allow_pickle=False)
assert Z['X_goes'].shape == tuple(M['shape_X_goes'])
assert Z['X_numerical'].shape == tuple(M['shape_X_num'])
assert Z['Y_rain_mm'].shape == tuple(M['shape_Y_rain_mm'])
assert len(np.unique(Z['issuance_times_utc'])) == 2123
assert all(a < b for a,b in zip(Z['issuance_times_utc'][:-1],Z['issuance_times_utc'][1:]))
navy, teal, amber, purple, red = '#142D46','#087F8C','#D88B16','#7356A5','#BD4A49'
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,
 'axes.spines.right':False,'pdf.fonttype':42,'ps.fonttype':42,'savefig.facecolor':'white'})
def save(fig, name):
    for ext in ['pdf','png']:
        fig.savefig(OUT/f'{name}.{ext}',dpi=230,bbox_inches='tight',pad_inches=.12)
    plt.close(fig)
def box(ax,x,y,w,h,text,color=teal,fs=12):
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0.008,rounding_size=0.018',
        facecolor=color,edgecolor='none'))
    ax.text(x+w/2,y+h/2,text,ha='center',va='center',color=navy if color=='#E9EDF0' else 'white',fontsize=fs)
def arrow(ax,a,b,label=None):
    ax.annotate('',xy=b,xytext=a,arrowprops={'arrowstyle':'->','color':navy,'lw':1.5})
    if label: ax.text((a[0]+b[0])/2,(a[1]+b[1])/2+.025,label,ha='center',fontsize=8)

# Completed acquisition and supervision are distinct from proposed modeling.
f,ax=plt.subplots(figsize=(12,3.7)); ax.set(xlim=(0,1),ylim=(0,1));ax.axis('off')
for y,text in [(.72,'GOES-19 C13\nbrightness temperature (K)'),(.40,'TTN + EWR ASOS\n5 measured variables'),(.08,'MRMS Pass2\nhourly accumulation (mm)')]:
    box(ax,.01,y,.23,.20,text,navy)
box(ax,.31,.72,.29,.20,'Causal scan selection + DQF\nCF projection + bilinear sampling')
box(ax,.31,.40,.29,.20,'Past reports + unit conversion\n110 km inverse-distance gridding')
box(ax,.31,.08,.29,.20,'GRIB2 identity/time/units checks\nNearest-neighbor sampling',purple)
for y in [.82,.50,.18]:arrow(ax,(.24,y),(.30,y))
box(ax,.69,.58,.30,.32,'HISTORICAL INPUTS\n3 times: t−2h, t−1h, t\n32 × 32 fields + validity masks')
box(ax,.69,.08,.30,.28,'FUTURE LABELS ONLY\n(t, t+1h] and (t+2h, t+3h]\nSeparate hourly rainfall maps',purple)
arrow(ax,(.60,.82),(.68,.78));arrow(ax,(.60,.50),(.68,.67));arrow(ax,(.60,.18),(.68,.22))
ax.text(.5,.99,'Completed source-to-tensor pipeline',ha='center',va='top',weight='bold',color=navy,fontsize=13)
save(f,'pipeline')

# Actual station metadata used by the acquisition parser; checked from cached CSV.
import csv
stations={}
with next((ROOT/'data/processed').glob('stations_*.csv')).open() as fp:
    for row in csv.DictReader(fp):
        stations[row['station']]=(float(row['longitude']),float(row['latitude']))
assert set(stations)=={'TTN','EWR'}
B=json.loads((OUT/'boundaries.json').read_text())
f,ax=plt.subplots(figsize=(5.8,5.2));ax.set_facecolor('#EFF7FA')
for state in B['states']:
    for ring in state['rings']:
        ax.add_patch(Polygon(ring,facecolor='#E8EDF0' if state['name']!='New Jersey' else '#D2E6E6',edgecolor='#7C8992',lw=.65))
ax.add_patch(Rectangle((-75.3,39.2),2.3,2,fill=False,ec=teal,lw=2))
lat,lon=Z['lat_grid'],Z['lon_grid']
ax.scatter(lon[::4,::4],lat[::4,::4],s=5,c=teal,alpha=.45,label='Every fourth grid node')
for name,(x,y) in stations.items():
    ax.scatter(x,y,s=72,c=red,edgecolor='white',zorder=4)
    ax.annotate(name,(x,y),xytext=(7,8 if name=='EWR' else -17),textcoords='offset points',fontsize=11,weight='bold')
ax.text(-75.45,40.75,'PA',color='#627381');ax.text(-74.75,41.35,'NY',color='#627381')
ax.text(-74.55,39.65,'NEW JERSEY',rotation=40,color=navy,fontsize=11)
ax.set(xlim=(-75.65,-72.8),ylim=(38.95,41.5),xlabel='Longitude (degrees east)',ylabel='Latitude (degrees north)')
ax.set_aspect(1/np.cos(np.deg2rad(40.2)));ax.grid(alpha=.15);ax.legend(loc='lower left',fontsize=8)
save(f,'region')

# All 2,208 records, including each specific failed issuance.
hours=M['coverage']['hours']; assert len(hours)==2208
code={'success':0,'mrms:http_404':1,'goes_no_causal_scan_within_20min':2,'goes_quality_below_threshold':3}
colors=[teal,purple,red,amber,'#EEEEEE']
f,axes=plt.subplots(3,1,figsize=(12,5.3),sharex=True)
counts={}
for month,ax in zip([8,9,10],axes):
    a=np.full((24,31),4)
    for h in hours:
        t=datetime.fromisoformat(h['time'])
        if t.month==month:
            reason=h.get('reason','success') if h['status']!='success' else 'success'
            a[t.hour,t.day-1]=code[reason];counts[reason]=counts.get(reason,0)+1
    ax.imshow(a,origin='lower',aspect='auto',interpolation='none',extent=(.5,31.5,-.5,23.5),cmap=ListedColormap(colors),norm=BoundaryNorm(np.arange(-.5,5.5),5))
    ax.set_yticks([0,6,12,18,23]);ax.set_ylabel(calendar.month_abbr[month]+'\nUTC hour')
axes[-1].set_xticks(range(1,32,2));axes[-1].set_xlabel('Day of month, 2026')
from matplotlib.patches import Patch
f.legend(handles=[Patch(color=c,label=l) for c,l in zip(colors[:4],['Retained (2,123)','MRMS missing (53)','Causal GOES missing (8)','GOES quality (24)'])],loc='upper center',ncol=4,frameon=False,bbox_to_anchor=(.5,1.03))
f.tight_layout();save(f,'coverage')
assert sum(counts.values())==2208 and counts['success']==2123

f,axes=plt.subplots(1,2,figsize=(10,3.4),gridspec_kw={'width_ratios':[1,1.3]})
ax=axes[0];vals=[M['rainy_samples'],M['dry_samples']]
bars=ax.bar(['Rainy','Dry'],vals,color=[teal,navy],width=.55)
for b,n in zip(bars,vals):ax.text(b.get_x()+b.get_width()/2,n+30,f'{n:,}\n({n/2123:.1%})',ha='center')
ax.set_ylim(0,1450);ax.set_ylabel('Retained issuance samples');ax.set_title('Target-based composition')
ax=axes[1];v=M['valid_fraction_per_numerical_feature'];labels=['Temperature','Dew point','Humidity','Wind speed','Pressure']
ax.barh(labels,np.array(list(v.values()))*100,color=teal);ax.invert_yaxis();ax.set_xlim(0,105);ax.set_xlabel('Valid numerical cells (%)')
for i,x in enumerate(v.values()):ax.text(x*100+1,i,f'{x*100:.2f}%',va='center',fontsize=9)
ax.set_title('Masks retain missingness');f.tight_layout();save(f,'composition')

f,ax=plt.subplots(figsize=(12,5));ax.set(xlim=(0,1),ylim=(0,1));ax.axis('off')
ax.text(.01,.98,'Proposed comparisons: physical channels shown; masks are additional',weight='bold',fontsize=13,color=navy)
for y,lab in [(.72,'Satellite only'),(.40,'Direct fusion'),(.07,'Learned overlay')]:ax.text(.01,y+.12,lab,weight='bold',color=navy,fontsize=11)
box(ax,.18,.72,.29,.17,'3 historical GOES channels');box(ax,.60,.72,.18,.17,'2D FNO');box(ax,.87,.72,.12,.17,'2 maps')
arrow(ax,(.47,.805),(.59,.805));arrow(ax,(.78,.805),(.86,.805))
box(ax,.18,.40,.29,.17,'3 GOES + 15 numerical = 18');box(ax,.60,.40,.18,.17,'2D FNO');box(ax,.87,.40,.12,.17,'2 maps')
arrow(ax,(.47,.485),(.59,.485));arrow(ax,(.78,.485),(.86,.485))
box(ax,.18,.05,.17,.19,'15 numerical\nchannels');box(ax,.40,.05,.16,.19,'Numerical model\n2 predicted maps',purple,11)
box(ax,.61,.05,.17,.19,'+ 3 GOES = 5\n2D FNO');box(ax,.87,.05,.12,.19,'2 maps')
arrow(ax,(.35,.145),(.39,.145));arrow(ax,(.56,.145),(.60,.145));arrow(ax,(.78,.145),(.86,.145))
ax.text(.48,.285,'Training overlays must be out of fold and chronological',color=purple,ha='center',fontsize=10)
save(f,'architectures')

f,ax=plt.subplots(figsize=(12,3.6));ax.set(xlim=(0,1),ylim=(0,1));ax.axis('off')
ax.text(.01,.96,'Proposed forward-chaining overlays (conceptual blocks, not final split dates)',weight='bold',color=navy,fontsize=12)
xs=[.25,.425,.60,.775];w=.16
for x,lab in zip(xs,['A: warm-up','B','C','D']):ax.text(x+w/2,.80,lab,ha='center',color=navy)
for y,lab,n in [(.57,'Fold 1',1),(.34,'Fold 2',2),(.11,'Fold 3',3)]:
    ax.text(.02,y+.06,lab,color=navy,weight='bold')
    for i,x in enumerate(xs):
        c=navy if i<n else teal if i==n else '#E9EDF0'
        box(ax,x,y,w,.15,'Fit earlier' if i<n else 'Predict only' if i==n else 'Not used',c,12)
    ax.text(xs[n]-.009,y+.075,'|',ha='center',color=red,fontsize=20)
ax.text(.01,.015,'Red boundary: purge overlapping windows and wait for training-label availability. A has no training overlay.',fontsize=9,color=red)
save(f,'forward_chaining')

# Select a real rainy case by largest domain-mean +1h target, reproducibly.
idx=int(np.argmax(Z['Y_rain_mm'][:,0].mean(axis=(1,2))))
t=str(Z['issuance_times_utc'][idx]); y=Z['Y_rain_mm'][idx]
f,axes=plt.subplots(1,5,figsize=(13,3.2),layout='constrained')
extent=(float(lon.min()),float(lon.max()),float(lat.min()),float(lat.max()))
for j in range(3):
    a=np.ma.masked_where(~Z['X_goes_mask'][idx,j,0],Z['X_goes'][idx,j,0])
    im=axes[j].imshow(a,extent=extent,origin='upper',vmin=200,vmax=310,cmap='inferno_r')
    axes[j].set_title(['t−2h','t−1h','t'][j]+' GOES',fontsize=10)
for j in range(2):
    q=axes[j+3].imshow(np.ma.masked_where(~Z['Y_rain_mask'][idx,j],y[j]),extent=extent,origin='upper',vmin=0,vmax=float(y.max()),cmap='YlGnBu')
    axes[j+3].set_title(['+1h observed label','+3h observed label'][j],fontsize=10)
for ax in axes:
    ax.set_xticks([-75,-74]);ax.set_yticks([39.5,40.5]);ax.tick_params(labelsize=8)
f.colorbar(im,ax=axes[:3],label='Brightness temperature (K)',shrink=.7,location='bottom',pad=.05)
f.colorbar(q,ax=axes[3:],label='Hourly precipitation (mm)',shrink=.7,location='bottom',pad=.05)
f.suptitle('Observed inputs and future labels | issuance '+t+' | no model forecasts',fontsize=12,color=navy,y=1.10)
save(f,'weather_example')

e={'main_commit':subprocess.check_output(['git','rev-parse','main'],cwd=ROOT,text=True).strip(),
 'models_reference_commit':subprocess.check_output(['git','rev-parse','origin/models'],cwd=ROOT,text=True).strip(),
 'audited_on':'2026-11-28','proposal':'Downloads/proposal_v2.pdf (local original, not redistributed)',
 'dataset_sha256':sha,'dataset_bytes':P.stat().st_size,'coverage_counts':counts,
 'stations':stations,'weather_example':{'index':idx,'issuance_utc':t,'goes_scan_times_utc':Z['goes_scan_times_utc'][idx].tolist(),'rain_valid_end_times_utc':Z['rain_valid_end_times_utc'][idx].tolist()},
 'raw_verification':{'goes_checks':R['goes_count'],'mrms_checks':R['count'],'scope':R['method']},
 'figure_sources':{'coverage':'docs/REAL_DATA_VERIFICATION.json:coverage.hours','composition':'same manifest; array masks cross-checked','region':'cached stations CSV and figures/boundaries.json','weather_example':'unchanged supervised.npz; maximum mean +1h rainfall','diagrams':'authors; proposed methodology explicitly labeled'},
 'numerical_valid_fraction':float(Z['X_num_mask'].mean()),'goes_valid_fraction':float(Z['X_goes_mask'].mean()),'rain_valid_fraction':float(Z['Y_rain_mask'].mean())}
assert abs(e['numerical_valid_fraction']-M['valid_fraction_numerical'])<1e-12
(ROOT/'paper/evidence.json').write_text(json.dumps(e,indent=2)+'\n')
print(json.dumps(e,indent=2))
