"""Map archived validation-selected rank midpoints in Australia and Sweden.
Requires matplotlib, numpy, pandas and GDAL's gdaltransform in PATH.
"""
from pathlib import Path
from io import StringIO
import subprocess
import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib import colors
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

ROOT = Path(__file__).resolve().parents[1]
mpl.rcParams.update({'font.size':9,'font.family':'DejaVu Sans','pdf.fonttype':42})
def to_geographic(xx,yy):
    """Transform corners in native Eckert IV to geographical plot coordinates."""
    pairs = np.column_stack((xx.ravel(), yy.ravel()))
    points = StringIO()
    np.savetxt(points,pairs,fmt='%.2f')
    proc = subprocess.run(
        ['gdaltransform','-s_srs','ESRI:54012','-t_srs','EPSG:4326'],
        input=points.getvalue(),text=True,stdout=subprocess.PIPE,check=True)
    # Rectangular envelopes include some unused locations outside the projection.
    out=np.loadtxt(StringIO(proc.stdout))
    return out[:,0].reshape(xx.shape),out[:,1].reshape(yy.shape)

cmap=colors.ListedColormap(['#1c565d','#659d9e','#b5ced0','#e1eaeb'])
bounds=[0,.2,.4,.6,1.00001]
fig,axes=plt.subplots(1,2,figsize=(7.7,3.8),gridspec_kw={'width_ratios':[1.65,1]})
fig.subplots_adjust(left=.075,right=.98,top=.90,bottom=.26,wspace=.27)
for ax,country,extent,g in zip(axes,['Australia','Sweden'],[(112,155,-45,-9),(10,25,55,70)],[59,34]):
    ranks=pd.read_csv(ROOT/'data'/f'{country.lower()}_global_spatial_rank.csv.gz')
    pts=pd.read_csv(ROOT/'data'/f'{country.lower()}_global_spatial_occurrences.csv')
    assert len(set(pts.group))==g
    step=25000
    xs=np.arange(ranks.x.min(),ranks.x.max()+1,step)
    ys=np.arange(ranks.y.min(),ranks.y.max()+1,step)
    c=np.full((len(ys),len(xs)),np.nan)
    xi=((ranks.x-xs[0])/step).astype(int); yi=((ranks.y-ys[0])/step).astype(int)
    c[yi,xi]=ranks.area_rank_midpoint
    ex=np.r_[xs,xs[-1]+step]-step/2
    ey=np.r_[ys,ys[-1]+step]-step/2
    xgrid,ygrid=np.meshgrid(ex,ey)
    lon,lat=to_geographic(xgrid,ygrid)
    ax.pcolormesh(lon,lat,np.ma.masked_invalid(c),cmap=cmap,
                  norm=colors.BoundaryNorm(bounds,cmap.N),shading='flat',rasterized=True)
    px,py=to_geographic(pts.px.to_numpy(),pts.py.to_numpy())
    ax.scatter(px,py,facecolor='#f8ce6b',edgecolor='#2e2024',linewidth=.53,s=12)
    ax.set_xlim(extent[0:2]);ax.set_ylim(extent[2:])
    ax.set_aspect(1/np.cos(np.deg2rad(np.mean(extent[2:]))))
    ticksx=([120,135,150] if country=='Australia' else [12,18,24])
    ticksy=([-40,-30,-20,-10] if country=='Australia' else [56,60,64,68])
    ax.set_xticks(ticksx,labels=[f'{v}°E' for v in ticksx])
    ax.set_yticks(ticksy,labels=[f'{abs(v)}°'+('S' if v<0 else 'N') for v in ticksy])
    ax.tick_params(labelsize=8,length=2,color='#78848b',labelcolor='#35424b')
    for sp in ax.spines.values():sp.set_color('#c4cfd0')
    ax.set_title(f'{country}  ·  {g} groups',fontsize=10.5,loc='left')
handles=[Patch(fc=cmap(i),label=k) for i,k in enumerate(['0–20%','20–40%','40–60%','60–100%'])]
handles.append(Line2D([],[],linestyle='none',marker='o',ms=5,mfc='#f8ce6b',mec='#2e2024',mew=.6,label='Occurrence record'))
fig.legend(handles=handles,loc='lower center',bbox_to_anchor=(.50,0),ncol=5,frameon=False,
           title='Cumulative eligible area, highest-ranked first',handletextpad=.5,columnspacing=1.4)
fig.savefig(ROOT/'figures'/'external_maps.pdf',bbox_inches='tight',pad_inches=.07,dpi=300)
