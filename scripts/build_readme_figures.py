"""Draw README figures from the original observations and targets, without model inference."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch

ROOT=Path(__file__).resolve().parents[1]
DATA_SHA='f1490d9d1acb3d11027f24c33b05d313574b5a6cf52541feaffcab35bc87e842'
BLUE='#345c86'
PURPLE='#74639a'
GRAY='#737985'


def field(values,mask):
    return np.ma.array(values,mask=~mask.astype(bool))


def banner(out,goes,goes_mask,rain,rain_mask,stamp):
    fig=plt.figure(figsize=(15.6,3.9),facecolor='white')
    fig.text(.035,.71,'CS550 Weather\nForecasting',fontsize=27,weight='bold',color='#243449',linespacing=1.15)
    fig.text(.035,.34,'GOES + numerical observations\n→ +1h / +3h rainfall',fontsize=14,color='#4c596b',linespacing=1.5)
    fig.text(.035,.105,stamp+' UTC\n32×32 grids · observed inputs and targets',fontsize=10,color=GRAY,linespacing=1.5)
    fig.text(.32,.89,'GOES-19 Band 13',fontsize=15,weight='bold',color=BLUE)
    for i,label in enumerate(['t−2h','t−1h','t']):
        ax=fig.add_axes([.32+i*.16,.20,.145,.58])
        ax.imshow(field(goes[i,0],goes_mask[i,0]),cmap='gray_r',vmin=200,vmax=300,interpolation='nearest',aspect='auto')
        ax.set_title(label,fontsize=11,pad=6);ax.set_xticks([]);ax.set_yticks([])
        for spine in ax.spines.values(): spine.set_color('#cbd0d8')
    fig.text(.32,.11,'Brightness temperature: 200 K (cold) → 300 K (warm)',fontsize=10,color=GRAY)
    ax=fig.add_axes([.82,.20,.145,.58])
    ax.imshow(field(rain[0],rain_mask[0]),cmap='Blues',vmin=0,vmax=max(1.,float(rain.max())),interpolation='nearest',aspect='auto')
    ax.set_title('MRMS +1h target',fontsize=12,color=BLUE,pad=12);ax.set_xticks([]);ax.set_yticks([])
    for spine in ax.spines.values():spine.set_color('#cbd0d8')
    fig.text(.82,.11,f'Hourly rainfall: 0–{rain.max():.1f} mm',fontsize=10,color=GRAY)
    fig.savefig(out/'banner.png',dpi=100);plt.close(fig)


def example(out,goes,goes_mask,numerical,num_mask,rain,rain_mask,lat,lon,stamp):
    fig,axes=plt.subplots(1,4,figsize=(14.4,4.7),layout='constrained')
    rain_max=max(1.,float(rain.max()))
    panels=[('GOES Band 13 at t',goes[-1,0],goes_mask[-1,0],'gray_r','K',None,None),
            ('Temperature at t',numerical[-1,0],num_mask[-1,0],'viridis','°C',None,None),
            ('Rain ending at +1h',rain[0],rain_mask[0],'Blues','mm',0,rain_max),
            ('Rain ending at +3h',rain[1],rain_mask[1],'Blues','mm',0,rain_max)]
    for i,(title,values,mask,cmap,units,low,high) in enumerate(panels):
        ax=axes[i];colors=plt.get_cmap(cmap).copy();colors.set_bad('#d9dde2')
        image=ax.pcolormesh(lon,lat,field(values,mask),shading='auto',cmap=colors,vmin=low,vmax=high,antialiased=False)
        ax.set_title(title,fontsize=13,pad=12);ax.set_xlabel('Longitude',fontsize=11)
        ax.set_xticks([-75,-74,-73]);ax.set_yticks([39.5,40,40.5,41]);ax.tick_params(labelsize=10)
        if i==0:ax.set_ylabel('Latitude',fontsize=11)
        else:ax.tick_params(labelleft=False)
        fig.colorbar(image,ax=ax,orientation='horizontal',fraction=.07,pad=.15,label=units)
    fig.suptitle(stamp+' UTC · one sample, observations and rainfall targets',fontsize=16)
    fig.supxlabel('Gray cells have no valid measurement. Both rainfall panels use the same scale.',fontsize=10,color=GRAY)
    fig.savefig(out/'example_sample.png',dpi=110);plt.close(fig)


def counts(out,rainy,dry,excluded,attempted):
    fig,ax=plt.subplots(figsize=(10,3.5),layout='constrained')
    values=[rainy,dry,excluded]
    ax.barh([2,1,0],values,color=[BLUE,PURPLE,'#aab0b8'],height=.55)
    ax.set_yticks([2,1,0],['Rainy usable hours','Dry usable hours','Excluded hours'],fontsize=12)
    ax.set_xlim(0,max(values)*1.16);ax.set_xlabel('Hourly issuance times',fontsize=11)
    ax.set_title(f'{attempted:,} attempted hours → {rainy+dry:,} usable samples',loc='left',fontsize=16,pad=16)
    for y,value in zip([2,1,0],values):ax.text(value+16,y,f'{value:,}',va='center',fontsize=13)
    for side in ['top','right','left']:ax.spines[side].set_visible(False)
    ax.tick_params(axis='y',length=0);ax.set_xticks([0,400,800,1200])
    fig.supxlabel('Excluded hours are not part of the usable dataset.',fontsize=11,color=GRAY)
    fig.savefig(out/'dataset_counts.png',dpi=120);plt.close(fig)


def flow(out):
    fig,ax=plt.subplots(figsize=(14.4,7),layout='constrained');ax.axis('off');ax.set_xlim(0,1);ax.set_ylim(0,1)
    def label(x,y,text,size=13,color='#243449',weight='normal',ha='center'):
        ax.text(x,y,text,fontsize=size,color=color,weight=weight,ha=ha,va='center',linespacing=1.35)
    def arrow(a,b,color=GRAY,style='-'):
        ax.add_patch(FancyArrowPatch(a,b,arrowstyle='->',mutation_scale=16,lw=1.3,color=color,linestyle=style))
    label(.5,.97,'From weather observations to rainfall forecasts',20,weight='bold')
    label(.17,.86,'GOES-19\nBand 13 imagery',color=BLUE)
    label(.49,.86,'TTN / EWR ASOS\nFive surface variables',color=BLUE)
    label(.83,.86,'MRMS hourly rainfall\nFuture labels only',color=PURPLE)
    arrow((.17,.80),(.35,.73));arrow((.49,.80),(.43,.73));arrow((.83,.80),(.67,.73),PURPLE)
    label(.5,.69,'Aligned 32×32 dataset',16,weight='bold')
    label(.5,.64,'Historical X: t−2h, t−1h, t   |   Target Y: one-hour rain ending at +1h and +3h',12)
    label(.025,.55,'Four input setups',13,weight='bold',ha='left')
    rows=[(.47,'Numerical only · 30 channels'),(.36,'GOES only · 6 channels'),
          (.25,'GOES + numerical · 36 channels'),(.10,'GOES + predicted rain · 10 channels')]
    for y,text in rows:
        label(.025,y,text,13,ha='left');arrow((.43,y),(.52,y),BLUE)
        label(.59,y,'2D FNO',14,weight='bold');arrow((.67,y),(.75,y),BLUE)
        label(.86,y,'+1h / +3h rainfall maps',12)
    label(.025,.145,'Earlier numerical fits → later-block rain predictions (causal OOF)',11,PURPLE,ha='left')
    label(.5,.015,'Channels include value/mask pairs. MRMS labels are used for training and evaluation, not as historical inputs.',11,color=GRAY)
    fig.savefig(out/'model_flow.png',dpi=110);plt.close(fig)


def main():
    parser=argparse.ArgumentParser(__doc__)
    parser.add_argument('--data',type=Path,default=ROOT/'data/processed/supervised.npz')
    parser.add_argument('--sample-index',type=int,default=478)
    parser.add_argument('--out',type=Path,default=ROOT/'docs/readme')
    args=parser.parse_args()
    with args.data.open('rb') as source:checksum=hashlib.file_digest(source,'sha256').hexdigest()
    if checksum!=DATA_SHA:raise ValueError('Use the original project dataset for README figures')
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'axes.spines.top':False,'axes.spines.right':False})
    with np.load(args.data,allow_pickle=False) as data:
        index=args.sample_index
        goes=data['X_goes'][index];gm=data['X_goes_mask'][index]
        numerical=data['X_numerical'][index];nm=data['X_num_mask'][index]
        rain=data['Y_rain_mm'][index];rm=data['Y_rain_mask'][index]
        lat,lon=data['lat_grid'],data['lon_grid'];stamp=str(data['issuance_times_utc'][index]).replace('T',' ').removesuffix('Z')
        all_rain=data['Y_rain_mm'];all_mask=data['Y_rain_mask']
        rainy=int(((all_rain>0)&all_mask).any((1,2,3)).sum());usable=len(all_rain);dry=usable-rainy
        if not all_mask.all():raise ValueError('Retained target masks differ from the expected dataset')
    study=json.loads((ROOT/'scripts/collection_periods.json').read_text())['study']
    attempted=int((np.datetime64(study['end'].removesuffix('Z'))-np.datetime64(study['start'].removesuffix('Z')))/np.timedelta64(1,'h'))
    args.out.mkdir(parents=True,exist_ok=True)
    banner(args.out,goes,gm,rain,rm,stamp);example(args.out,goes,gm,numerical,nm,rain,rm,lat,lon,stamp)
    counts(args.out,rainy,dry,attempted-usable,attempted);flow(args.out)
    notes={'dataset_sha256':checksum,'sample_index':index,'issuance_utc':stamp.replace(' ','T')+'Z',
        'weather_figures':'Observed GOES and ASOS inputs; observed MRMS future targets only. No model or smoke predictions.',
        'numerical_panel':'temperature_c at t; invalid cells are masked gray',
        'counts':{'attempted':attempted,'usable':usable,'rainy':rainy,'dry':dry,'excluded':attempted-usable},
        'source_links':{'goes':'https://www.star.nesdis.noaa.gov/GOES/conus_band.php?sat=G19&band=13&length=24',
          'mrms':'https://www.nssl.noaa.gov/projects/mrms/operational/tables.php',
          'asos':'https://mesonet.agron.iastate.edu/request/download.phtml',
          'fno':'https://neuraloperator.github.io/dev/modules/generated/neuralop.models.FNO.html'},
        'regenerate':'python scripts/build_readme_figures.py --data data/processed/supervised.npz'}
    (args.out/'source_notes.json').write_text(json.dumps(notes,indent=2)+'\n',encoding='utf-8')
    print('Created four README figures from sample',index)


if __name__=='__main__':main()
