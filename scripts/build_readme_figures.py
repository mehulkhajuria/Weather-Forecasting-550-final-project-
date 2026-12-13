"""Draw README figures from the original observations and targets, without model inference."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from matplotlib.font_manager import FontProperties

ROOT=Path(__file__).resolve().parents[1]
DATA_SHA='f1490d9d1acb3d11027f24c33b05d313574b5a6cf52541feaffcab35bc87e842'
BLUE='#345c86'
PURPLE='#74639a'
GRAY='#737985'


def field(values,mask):
    return np.ma.array(values,mask=~mask.astype(bool))


def banner(out,goes,goes_mask,rain,rain_mask,stamp):
    fig=plt.figure(figsize=(16,4.3),facecolor='none')
    ax=fig.add_axes([0,0,1,1]);ax.set_xlim(0,1600);ax.set_ylim(0,430);ax.axis('off')
    clip=FancyBboxPatch((8,8),1584,414,boxstyle='round,pad=0,rounding_size=30',
                       facecolor='none',edgecolor='none')
    ax.add_patch(clip)
    colors=plt.get_cmap('inferno').copy();colors.set_bad('#091b30')
    image=ax.imshow(field(goes[-1,0],goes_mask[-1,0]),cmap=colors,vmin=200,vmax=300,
                    interpolation='nearest',aspect='auto',extent=(8,1592,8,422))
    image.set_clip_path(clip)
    # A translucent navy tint keeps the title readable over the observed pixels.
    tint=np.zeros((2,1600,4));tint[:,:,:3]=[9/255,27/255,48/255]
    tint[:,:,3]=np.linspace(.76,.12,1600)
    shade=ax.imshow(tint,extent=(8,1592,8,422),aspect='auto',interpolation='bilinear')
    shade.set_clip_path(clip)
    font_path=Path('C:/Windows/Fonts/bahnschrift.ttf')
    title_font=FontProperties(fname=font_path) if font_path.exists() else FontProperties(
        family='DejaVu Sans',weight='bold',stretch='condensed')
    ax.text(78,330,'CS550',fontsize=33,fontproperties=title_font,color='#f3f8ff')
    ax.text(75,235,'Weather Forecasting',fontsize=49,fontproperties=title_font,color='#9aeeee')
    ax.text(80,155,'GOES-19 + numerical observations → +1h / +3h rainfall',
            fontsize=16,color='#f1f6fb')
    ax.text(80,65,'Rutgers CS550 · Fall 2026',fontsize=13,color='#d9e7f3')
    ax.text(1550,32,'Observed GOES-19 · Band 13',ha='right',fontsize=10,color='#e4ecf4')
    fig.savefig(out/'banner.png',dpi=100,transparent=True);plt.close(fig)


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


def main():
    parser=argparse.ArgumentParser(__doc__)
    parser.add_argument('--data',type=Path,default=ROOT/'data/processed/supervised.npz')
    parser.add_argument('--sample-index',type=int,default=478)
    parser.add_argument('--out',type=Path,default=ROOT/'docs/readme')
    parser.add_argument('--banner-only',action='store_true')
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
    banner(args.out,goes,gm,rain,rm,stamp)
    if args.banner_only:
        print("Updated banner from observed sample",index)
        return
    example(args.out,goes,gm,numerical,nm,rain,rm,lat,lon,stamp)
    counts(args.out,rainy,dry,attempted-usable,attempted)
    notes={'dataset_sha256':checksum,'sample_index':index,'issuance_utc':stamp.replace(' ','T')+'Z',
        'weather_figures':'Observed GOES and ASOS inputs; observed MRMS future targets only. No model or smoke predictions.',
        'numerical_panel':'temperature_c at t; invalid cells are masked gray',
        'counts':{'attempted':attempted,'usable':usable,'rainy':rainy,'dry':dry,'excluded':attempted-usable},
        'source_links':{'goes':'https://www.star.nesdis.noaa.gov/GOES/conus_band.php?sat=G19&band=13&length=24',
          'mrms':'https://www.nssl.noaa.gov/projects/mrms/operational/tables.php',
          'asos':'https://mesonet.agron.iastate.edu/request/download.phtml',
          'fno':'https://neuraloperator.github.io/dev/modules/generated/neuralop.models.FNO.html'},
        'regenerate':'python scripts/build_readme_figures.py --data data/processed/supervised.npz'}
    notes['banner']='Current observed GOES frame from the same sample; inferno color scale, 200–300 K.'
    notes['presentation_figures']={}
    for source,name in [('slide6_readme_crop.png','dataset_pipeline.png'),
                        ('slide14_readme_crop.png','model_comparison.png')]:
        image=args.out/name
        if image.exists():
            notes['presentation_figures'][name]={'supplied_asset':source,
                'sha256':hashlib.sha256(image.read_bytes()).hexdigest(),
                'changes':'None; copied directly from the supplied presentation crop.'}
    (args.out/'source_notes.json').write_text(json.dumps(notes,indent=2)+'\n',encoding='utf-8')
    print('Created three data-derived README figures from sample',index)


if __name__=='__main__':main()
