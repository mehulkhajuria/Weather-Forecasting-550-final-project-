"""Render the unchanged project's observed fields for the revised slides.

Run from the repository root: py -3.13 presentation/make_visuals.py
These are observations and mask statistics, never model forecasts.
"""
from pathlib import Path
import json
import hashlib
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

root = Path(__file__).resolve().parents[1]
out = root/'presentation/figures'
out.mkdir(exist_ok=True)
e = json.loads((root/'paper/evidence.json').read_text())
dataset = root/'data/processed/supervised.npz'
assert hashlib.sha256(dataset.read_bytes()).hexdigest() == e['dataset_sha256']
with np.load(dataset, allow_pickle=False) as z:
    i = e['weather_example']['index']
    assert str(z['issuance_times_utc'][i]) == e['weather_example']['issuance_utc']
    extent = (float(z['lon_grid'].min()), float(z['lon_grid'].max()),
              float(z['lat_grid'].min()), float(z['lat_grid'].max()))
    fields = [
        ('goes_observed', z['X_goes'][i,2,0], z['X_goes_mask'][i,2,0],
         'GOES-19 C13 · 20 Aug 2026, 22:56 UTC', 'Brightness temperature (K)', 'inferno_r', 200, 310),
        ('rain_observed', z['Y_rain_mm'][i,0], z['Y_rain_mask'][i,0],
         'MRMS · hour ending 21 Aug 2026, 00:00 UTC', 'Hourly rainfall (mm)', 'YlGnBu', 0, float(z['Y_rain_mm'][i,0].max())),
        ('numerical_validity', z['X_num_mask'].mean(axis=(0,1,2))*100,
         np.ones((32,32),bool), 'Numerical validity across the dataset', 'Valid numerical entries (%)', 'Blues', 0, 100),
    ]
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':14,'axes.spines.top':False,'axes.spines.right':False})
    for name, a, mask, title, unit, cmap, lo, hi in fields:
        fig, ax = plt.subplots(figsize=(5.8,5.5),layout='constrained')
        im = ax.imshow(np.ma.masked_where(~mask,a),origin='upper',extent=extent,
                       vmin=lo,vmax=hi,cmap=cmap,interpolation='nearest')
        ax.set_xticks([-75,-74]); ax.set_yticks([39.5,40.5])
        ax.set_xlabel('Longitude (°E)');ax.set_ylabel('Latitude (°N)')
        ax.set_title(title,fontsize=12,pad=12)
        fig.colorbar(im,ax=ax,orientation='horizontal',pad=.09,shrink=.92,label=unit)
        fig.savefig(out/f'{name}.png',dpi=240,bbox_inches='tight',facecolor='white')
        plt.close(fig)
print('Rendered three evidence-based slide visuals; dataset checksum unchanged.')
