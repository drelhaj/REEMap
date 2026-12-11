"""Render the study-design map from included Natural Earth v5.1.2 country polygons."""
from pathlib import Path
import json
import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.path import Path as MplPath
from matplotlib.patches import PathPatch, Patch

ROOT = Path(__file__).resolve().parents[1]
mpl.rcParams.update({'font.size': 9, 'font.family': 'DejaVu Sans', 'pdf.fonttype': 42})
source = json.loads((ROOT / 'data' / 'natural_earth_admin0_110m.geojson').read_text())
colours = {'development': '#006a68', 'transfer': '#5987b5', 'audit': '#e8b760', 'other': '#e2e6e7'}
classes = {**dict.fromkeys(('CHN', 'KAZ', 'MNG'), 'development'),
           **dict.fromkeys(('AUS', 'BRA', 'CAN', 'RUS', 'SWE', 'USA'), 'transfer'),
           **dict.fromkeys(('IND', 'VNM'), 'audit')}

def project(lon, lat):
    """Mollweide projection on the unit sphere; solve for auxiliary latitude."""
    lam = np.radians(np.asarray(lon))
    phi = np.radians(np.clip(lat, -89.999, 89.999))
    theta = np.array(phi, copy=True)
    for _ in range(20):
        theta -= (2*theta + np.sin(2*theta) - np.pi*np.sin(phi)) / (2 + 2*np.cos(2*theta))
    return 2*np.sqrt(2)*lam*np.cos(theta)/np.pi, np.sqrt(2)*np.sin(theta)

fig, ax = plt.subplots(figsize=(8.4, 4.75))
fig.subplots_adjust(left=.005, right=.995, top=.99, bottom=.13)
ax.set_aspect('equal')
ax.axis('off')
for lon in np.arange(-180, 181, 60):
    lat = np.linspace(-57, 84, 100)
    ax.plot(*project(np.full_like(lat, lon), lat), color='#e1e6e7', linewidth=.4, zorder=0)
for lat in np.arange(-30, 81, 30):
    lon = np.linspace(-180,180,240)
    ax.plot(*project(lon, np.full_like(lon,lat)), color='#e1e6e7', linewidth=.4,zorder=0)
for feature in source['features']:
    code = feature['properties']['ADM0_A3']
    if code == 'ATA':
        continue
    geom = feature['geometry']
    polys = geom['coordinates'] if geom['type'] == 'MultiPolygon' else [geom['coordinates']]
    for polygon in polys:
        vertices, codes = [], []
        for ring in polygon:
            lon, lat = np.asarray(ring).T[:2]
            xy = np.column_stack(project(lon,lat))
            vertices.extend(xy)
            codes.extend([MplPath.MOVETO] + [MplPath.LINETO]*(len(xy)-2) + [MplPath.CLOSEPOLY])
        ax.add_patch(PathPatch(MplPath(vertices,codes), fc=colours[classes.get(code, 'other')],
                               ec='white', lw=.30, joinstyle='round', zorder=1))
anchors = {'CAN':(-107,58),'USA':(-102,37),'BRA':(-53,-11),'AUS':(134,-25),
           'RUS':(96,62),'SWE':(15.4,62),'KAZ':(65.8,48.4),'MNG':(103.5,47.5),
           'CHN':(101,34),'IND':(79,24),'VNM':(108,15.4)}
for code,(lon,lat) in anchors.items():
    loc = project(lon,lat)
    if code in ('SWE','VNM'):
        offset = (-31,6) if code=='SWE' else (15,-5)
        ax.annotate(code,loc,xytext=offset,textcoords='offset points',ha='center',va='center',
                    fontsize=8.5,fontweight='bold',color='#26333c',zorder=4,
                    arrowprops=dict(arrowstyle='-',color='#435863',shrinkA=2,shrinkB=0,lw=.65))
    else:
        colour = '#493610' if classes[code] == 'audit' else 'white'
        ax.text(*loc,code,ha='center',va='center',fontsize=8.5,fontweight='bold',color=colour,zorder=4)
ax.set_ylim(-1.06,1.40)
ax.set_xlim(-2.87,2.87)
ax.legend(handles=[Patch(facecolor=colours[k],label=v) for k,v in [
    ('development','Asian development'),('transfer','External hard-rock test'),('audit','Additional pilot cases')]],
    loc='upper center',bbox_to_anchor=(.5,-.045),ncol=3,fontsize=9.0,frameon=False,
    columnspacing=2,handlelength=1.4)
fig.savefig(ROOT/'figures'/'world.pdf',bbox_inches='tight',pad_inches=.035)
