"""Global REE spatial transfer, multiscale geology and train-only fusion.
Run as a standalone process. No network/downloads, no new MLM training.
All metrics are recorded-occurrence recovery versus area, not deposit probabilities.
"""
import torch  # MUST precede numpy/pandas on this Windows installation
import argparse, json, time, re, shutil, hashlib, traceback, itertools, sys
from pathlib import Path
from datetime import datetime
from collections import defaultdict
import numpy as np
import pandas as pd
import geopandas as gpd
import pyogrio
from pyproj import CRS, Transformer
from scipy import sparse
from scipy.optimize import minimize
from scipy.special import logsumexp
from sklearn.cluster import DBSCAN
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize
from sklearn.ensemble import HistGradientBoostingClassifier
from threadpoolctl import threadpool_limits

P=argparse.ArgumentParser();P.add_argument('--root',default=r'C:\minerals-vietnam');P.add_argument('--glim');P.add_argument('--usgs');P.add_argument('--borders');P.add_argument('--threads',type=int,default=4);P.add_argument('--bootstrap',type=int,default=2000);P.add_argument('--no-bert',action='store_true',help='CPU diagnostic only');P.add_argument('--resume',help='Existing output directory, reuse validated map caches only');args=P.parse_args()
ROOT=Path(args.root); START=time.time(); PRO=ROOT/'GeoCorpus/processed'; ORIG=ROOT/'GeoCorpus/models/Canadian_DistilBERT'; RUN=ROOT/'GeoCorpus/nlp_experiments/mega_regional_dapt'; OUT=Path(args.resume) if args.resume else ROOT/('REE_GLOBAL_'+datetime.now().strftime('%Y%m%d_%H%M%S'));OUT.mkdir(parents=True,exist_ok=bool(args.resume)); CACHE=OUT/'map_cache';CACHE.mkdir(exist_ok=True)
OLD=['China','Kazakhstan','Mongolia','India','Vietnam']; DEV=OLD[:3]; SEED=20261202; PIX=5000; SUPPORTS={25:(1,3,7),50:(1,3,5)}; RIDGE=.1; MIN_TRAIN=20; MIN_TEST=30; MIN_COVER=.9; MIN_PLACER_COVER=.7
D1=dict(zip('su ss py sm sc ev va vi vb pa pi pb mt wb ig nd'.split(),['unconsolidated sediments','siliciclastic sedimentary rocks','pyroclastic rocks','mixed sedimentary rocks','carbonate sedimentary rocks','evaporites','acid volcanic rocks','intermediate volcanic rocks','basic volcanic rocks','acid plutonic rocks','intermediate plutonic rocks','basic plutonic rocks','metamorphic rocks','water bodies','ice and glaciers','no data']))
D2=dict(zip('ad ds lo la or mx sh ss am gr pu py'.split(),['alluvial deposits','dune sands','loess','laterites','organic sediment','mixed grain size','fine grained','coarse grained','mafic metamorphic rocks mentioned','greenstone mentioned','pure carbonate','pyroclastic rocks mentioned']));D2['__']='second level not specified'
D3=dict(zip('bs cl ch fe ph pt gl mt ev vr pr sr su we'.split(),['black shale mentioned','fossil plant organic material mentioned','chert mentioned','iron minerals mentioned','phosphorus rich minerals mentioned','pyrite mentioned','glacial influence mentioned','metamorphic influence mentioned','subordinate evaporites mentioned','subordinate volcanic rocks mentioned','subordinate plutonic rocks mentioned','subordinate sedimentary rocks mentioned','subordinate unconsolidated sediments mentioned','intensive weathering mentioned']));D3['__']='third level not specified'
POLICIES=['strict_hardrock','inclusive_hardrock','strict_all','strict_carbonatite_alkaline','strict_carbonatite','strict_alkaline','strict_placer']
PHASE=[]
def log(x):print(x,flush=True)
def save(x,n):pd.DataFrame(x).to_csv(OUT/n,index=False,encoding='utf-8-sig')
def status(phase,state,detail):PHASE.append(dict(phase=phase,status=state,detail=str(detail),elapsed_seconds=round(time.time()-START,2)));save(PHASE,'00_status.csv');log(PHASE[-1])
def norm(s):return re.sub(r'[^a-z0-9]','',str(s).casefold())
def col(d,*names):
    m={norm(c):c for c in d.columns}
    return next((m[norm(n)] for n in names if norm(n) in m),None)
def label(s):
    a={re.sub(r'\s+','',v).upper() for v in re.split('[,;]',str(s))};return 'explicit' if 'REE' in a else 'uncertain' if a&{'REE(?)','REE?'} else 'other'
def dep(s):
    t=str(s).strip().casefold()
    if ';' in t:return 'mixed'
    if 'placer' in t:return 'placer'
    if 'carbonatite' in t:return 'carbonatite'
    if 'alkaline igneous' in t:return 'alkaline'
    if 'other igneous' in t:return 'other_igneous'
    if 'supergene' in t or 'bauxite' in t:return 'secondary'
    if any(x in t for x in ['hydrothermal','iron oxide','metamorphic']):return 'other_hardrock'
    return 'other'
def keep(d,p):
    h=d.deposit.isin(['carbonatite','alkaline','other_igneous','other_hardrock']);s=d.label.eq('explicit')
    if p=='strict_hardrock':return s&h
    if p=='inclusive_hardrock':return h
    if p=='strict_all':return s
    if p=='strict_carbonatite_alkaline':return s&d.dep_raw.isin(['carbonatite','carbonatite with residual enrichment','alkaline igneous'])
    if p=='strict_carbonatite':return s&d.dep_raw.isin(['carbonatite','carbonatite with residual enrichment'])
    if p=='strict_alkaline':return s&d.dep_raw.eq('alkaline igneous')
    if p=='strict_placer':return s&d.deposit.eq('placer')
    raise ValueError(p)
def getlayer(explicit,name,files):
    paths=[Path(explicit)] if explicit else files
    for p in paths:
        try:
            layers=[str(x[0]) for x in pyogrio.list_layers(p)]
            hit=next((x for x in layers if x.casefold()==name.casefold()),None)
            if hit:return p,hit
        except Exception as e:log(f'Layer inspection skipped {p}: {e}')
    raise FileNotFoundError(f'Layer {name} not found; pass its original geodatabase path explicitly.')
def find_border():
    if args.borders:return Path(args.borders)
    for patt in ['ne_10m_admin_0_countries.shp','ne_10m_admin_0_countries.gpkg','ne_10m_admin_0_countries.zip']:
        hits=sorted(ROOT.rglob(patt))
        if hits:return hits[0]
    raise FileNotFoundError('Original Natural Earth 10m countries boundary not found; use --borders PATH. No download attempted.')
def readborder(p):return gpd.read_file('zip://'+str(p) if p.suffix.lower()=='.zip' else p)
def decode(c):return '. '.join([D1[c[:2]],D2[c[2:4]],D3[c[4:6]]])+'.'
def validcode(c):return len(c)==6 and c[:2] in D1 and c[:2] not in ['wb','ig','nd'] and c[2:4] in D2 and c[4:6] in D3

def main():
    if not args.no_bert:
        if not torch.cuda.is_available():raise RuntimeError('CUDA unavailable. Check PyTorch in a fresh subprocess before running global mapping.')
        required=[ORIG/'config.json',ORIG/'pytorch_model.bin']+[RUN/f'{a}_seed{sd}'/'best_state.pt' for a in ['Asia','NorthAmerica_balanced','AllRegions_balanced'] for sd in [42,123]]
        missing=[str(x) for x in required if not x.is_file()]
        if missing:raise FileNotFoundError('Missing original checkpoints: '+ '; '.join(missing))
        log('GPU: '+torch.cuda.get_device_name(0))
    # Discover original complete data, never substitute the five-country extract.
    gdbs=sorted(p for p in ROOT.rglob('*.gdb') if p.is_dir()); gp,gl=getlayer(args.glim,'GLiM_export',gdbs); up,ul=getlayer(args.usgs,'Global_REE',gdbs); bp=find_border();info=pyogrio.read_info(gp,layer=gl); src=CRS.from_user_input(info['crs']); crs=CRS.from_user_input('ESRI:54012');
    if not src.equals(crs,ignore_axis_order=True):raise ValueError(f'Expected original equal-area Eckert IV GLiM (ESRI:54012), got {src}. Refusing unsafe rasterisation.')
    log(f'GLiM {gp} | USGS {up} | borders {bp}');status('source_discovery','COMPLETE',f'{gp}; {up}; {bp}')
    attr=pyogrio.read_dataframe(gp,layer=gl,columns=['Litho','xx'],read_geometry=False);raw_codes=attr.Litho.fillna('').astype(str).str.lower().str.strip(); raw_broad=attr.xx.fillna('').astype(str).str.lower().str.strip(); ok=raw_codes.map(validcode)&raw_codes.str[:2].eq(raw_broad);codes=sorted(raw_codes[ok].unique());K=len(codes);ci={c:i+1 for i,c in enumerate(codes)};texts=[decode(c) for c in codes];save([dict(code=c,description=t) for c,t in zip(codes,texts)],'01_code_dictionary.csv');save(attr.assign(decoded_eligible=ok).value_counts(dropna=False).reset_index(name='polygons'),'02_global_code_audit.csv');del attr,raw_codes,raw_broad,ok
    assert K>0 and K<32767
    b=readborder(bp);admin=col(b,'ADMIN','NAME','SOVEREIGNT');cont=col(b,'CONTINENT');assert admin and cont and b.crs
    b=b[[admin,cont,'geometry']].rename(columns={admin:'country',cont:'continent'});b=b[b.geometry.notna()&~b.geometry.is_empty].copy();b=b.dissolve(by='country',as_index=False,aggfunc='first').reset_index(drop=True);b=b.to_crs(4326);b['bid']=np.arange(len(b));bproj=b.to_crs(crs)
    raw=pyogrio.read_dataframe(up,layer=ul,read_geometry=False);required=['Country','Latitude','Longitude','Commods','Dep_Type'];assert all(x in raw for x in required),raw.columns.tolist();raw=raw.reset_index(drop=True);raw['row_id']=np.arange(len(raw));raw['country_source']=raw.Country.fillna('').astype(str).str.strip();raw['label']=raw.Commods.map(label);raw['dep_raw']=raw.Dep_Type.fillna('').astype(str).str.strip().str.casefold();raw['deposit']=raw.dep_raw.map(dep);raw['lat']=pd.to_numeric(raw.Latitude,errors='coerce');raw['lon']=pd.to_numeric(raw.Longitude,errors='coerce');raw['valid_coords']=raw.lat.between(-90,90)&raw.lon.between(-180,180)&~((raw.lat==0)&(raw.lon==0))
    # Source-country names first; spatial fallback only for unmapped labels with a unique polygon.
    lookup={norm(c):c for c in b.country};aliases={'unitedstates':'United States of America','usa':'United States of America','us':'United States of America','russianfederation':'Russia','viet nam':'Vietnam','burma':'Myanmar','czechrepublic':'Czechia','democraticrepublicofthecongo':'Democratic Republic of the Congo','congo(kinshasa)':'Democratic Republic of the Congo','republicofcongo':'Republic of the Congo','southkorea':'South Korea','northkorea':'North Korea','ivorycoast':'Ivory Coast','unitedkingdom':'United Kingdom','tanzania':'United Republic of Tanzania','swaziland':'eSwatini','turkey':'Turkey','iran':'Iran','laos':'Laos'}
    for k,v in aliases.items():
        if v in set(b.country):lookup[norm(k)]=v
    raw['country']=raw.country_source.map(lambda x:lookup.get(norm(x),''));raw['mapping']='source_name_or_alias';raw.loc[raw.country.eq(''),'mapping']='unmapped';p=gpd.GeoDataFrame(raw.loc[raw.valid_coords,['row_id','country']],geometry=gpd.points_from_xy(raw.loc[raw.valid_coords,'lon'],raw.loc[raw.valid_coords,'lat']),crs=4326);j=gpd.sjoin(p,b[['country','geometry']].rename(columns={'country':'boundary_country'}),how='left',predicate='intersects');hits=j.groupby('row_id').boundary_country.agg(lambda a:sorted(set(a.dropna()))).to_dict();raw['boundary_match']=False
    for i in raw.index[raw.valid_coords]:
        h=hits.get(i,[]);c=raw.at[i,'country']
        if not c and len(h)==1:raw.at[i,'country']=h[0];raw.at[i,'mapping']='coordinate_fallback_unmapped_source';c=h[0]
        raw.at[i,'boundary_match']=c in h
    raw['continent']=raw.country.map(b.set_index('country').continent);raw['group']='';v=raw.valid_coords;raw.loc[v,'group']=[f'G{x:06d}' for x in DBSCAN(eps=10/6371.0088,min_samples=1,metric='haversine',algorithm='ball_tree').fit_predict(np.radians(raw.loc[v,['lat','lon']].to_numpy()))];cross=raw[v&raw.country.ne('')].groupby('group').country.nunique();cross=set(cross[cross>1].index);raw['cross_border_group']=raw.group.isin(cross);save(raw,'03_global_source_records_and_audit.csv');save(raw.groupby(['country_source','country','mapping','label','deposit'],dropna=False).size().reset_index(name='records'),'04_country_label_inventory.csv')
    # Candidate maps selected from counts alone, before looking at any model scores.
    base=raw[v&raw.country.ne('')&~raw.cross_border_group].copy();pre=[]
    for pol in POLICIES:
        for c,d in base[keep(base,pol)].groupby('country'):pre.append(dict(policy=pol,country=c,valid_groups=d.group.nunique(),source_boundary_groups=d[d.boundary_match].group.nunique()))
    pre=pd.DataFrame(pre);save(pre,'05_pre_mapping_group_counts.csv');candidate=sorted(set(pre.loc[pre.valid_groups>=MIN_TRAIN,'country'])|set(OLD)&set(b.country));log(f'Candidate countries ({len(candidate)}): {candidate}');status('global_inventory','COMPLETE',f'{len(raw)} source records; {len(candidate)} candidate maps; {len(cross)} cross-border groups excluded')
    # The country mask is independent of occurrence points; source-map reading uses whole national domains.
    # Disk cache includes source fingerprints, projection, code dictionary and country geometry hash.
    try:
        from rasterio.features import rasterize
        from rasterio.transform import from_origin
        raster_backend='rasterio'
    except ImportError:
        # Exact same centre-sampling and last-shape-wins semantics; slower but no installation.
        import shapely
        from shapely.strtree import STRtree
        raster_backend='shapely_center_samples'
        def from_origin(x,y,dx,dy):return (x,y,dx,dy)
        def rasterize(shapes,out_shape,transform,fill=0,all_touched=False,dtype='uint16'):
            pairs=list(shapes);a=np.full(out_shape,fill,dtype=dtype)
            if not pairs:return a
            h,w=out_shape;x,y,dx,dy=transform;rr,cc=np.indices((h,w));pts=shapely.points(x+(cc.ravel()+.5)*dx,y-(rr.ravel()+.5)*dy);tree=STRtree([v[0] for v in pairs]);ix=tree.query(pts,predicate='intersects')
            if ix.shape[1]:
                maxidx=np.full(h*w,-1,dtype=int);np.maximum.at(maxidx,ix[0],ix[1]);ok=maxidx>=0;a.ravel()[ok]=np.asarray([v[1] for v in pairs],dtype=dtype)[maxidx[ok]]
            return a
    log('Raster backend: '+raster_backend)
    from shapely.geometry import box
    fingerprint=hashlib.sha256(json.dumps(dict(glim=str(gp),layers=[gl,ul],borders=str(bp),files=[(x.name,x.stat().st_size,x.stat().st_mtime_ns) for x in sorted(gp.iterdir()) if x.is_file()] if gp.is_dir() else [(gp.name,gp.stat().st_size,gp.stat().st_mtime_ns)],codes=codes,pixel=PIX,projection=crs.to_wkt()),sort_keys=True).encode()).hexdigest()
    maps={};coverage=[];matches=[];cache_fail=[];geo_index=bproj.set_index('country')
    for c in candidate:
        log('Mapping '+c);geom=geo_index.loc[c,'geometry'];sig=hashlib.sha256((fingerprint+geom.wkb_hex).encode()).hexdigest();cp=CACHE/(norm(c)+'.npz')
        try:
            if cp.exists():
                z=np.load(cp,allow_pickle=False);assert str(z['signature'])==sig,'Cache signature mismatch; use new run';arr=z['arr'];x0=float(z['x0']);y1=float(z['y1']);country_pixels=int(z['country_pixels']);z.close()
            else:
                xmin,ymin,xmax,ymax=geom.bounds;unit=50000;x0=np.floor(xmin/unit)*unit;y0=np.floor(ymin/unit)*unit;x1=np.ceil(xmax/unit)*unit;y1=np.ceil(ymax/unit)*unit;nx=int(round((x1-x0)/PIX));ny=int(round((y1-y0)/PIX));assert nx>0 and ny>0 and nx*ny<30_000_000
                arr=np.zeros((ny,nx),dtype=np.uint16);country_pixels=0;tile=240 # 1200 km
                for r in range(0,ny,tile):
                    for q in range(0,nx,tile):
                        h=min(tile,ny-r);w=min(tile,nx-q);left=x0+q*PIX;top=y1-r*PIX;bounds=(left,top-h*PIX,left+w*PIX,top)
                        if not geom.intersects(box(*bounds)):continue
                        tr=from_origin(left,top,PIX,PIX);mask=rasterize([(geom,1)],out_shape=(h,w),transform=tr,fill=0,all_touched=False,dtype='uint8').astype(bool);country_pixels+=int(mask.sum())
                        if not mask.any():continue
                        g=pyogrio.read_dataframe(gp,layer=gl,bbox=bounds,columns=['Litho','xx']);g['code']=g.Litho.fillna('').astype(str).str.lower().str.strip();g['broad']=g.xx.fillna('').astype(str).str.lower().str.strip();g=g[g.code.isin(ci)&g.code.str[:2].eq(g.broad)&g.geometry.notna()&~g.geometry.is_empty].copy()
                        if not len(g):continue
                        bad=~g.geometry.is_valid
                        if bad.any():g.loc[bad,'geometry']=g.loc[bad,'geometry'].make_valid()
                        g=g.explode(index_parts=False,ignore_index=True);g=g[g.geom_type.isin(['Polygon','MultiPolygon'])&~g.geometry.is_empty].copy();g['area']=g.geometry.area;g=g.sort_values(['area','code'],ascending=[False,True],kind='stable');a=rasterize(((x,ci[y]) for x,y in zip(g.geometry,g.code)),out_shape=(h,w),transform=tr,fill=0,all_touched=False,dtype='uint16') if len(g) else np.zeros((h,w),np.uint16);a[~mask]=0;arr[r:r+h,q:q+w]=a
                np.savez_compressed(cp,signature=np.asarray(sig),arr=arr,x0=x0,y1=y1,country_pixels=country_pixels)
            yy,xx=np.nonzero(arr);values=arr[yy,xx].astype(int)-1;ny,nx=arr.shape
            if not len(values):raise ValueError('No decodable terrestrial GLiM pixels')
            pp=base[base.country==c].copy();pts=gpd.GeoDataFrame(pp,geometry=gpd.points_from_xy(pp.lon,pp.lat),crs=4326).to_crs(crs);pp['px']=pts.geometry.x;pp['py']=pts.geometry.y
            for s,wins in SUPPORTS.items():
                f=s*1000//PIX;h,w=ny//f,nx//f;flat=(yy//f)*w+xx//f;ids,inv=np.unique(flat,return_inverse=True);H=sparse.coo_matrix((np.ones(len(values),np.float32),(inv,values)),shape=(len(ids),K)).tocsr();area=np.asarray(H.sum(axis=1)).ravel().astype(float)*25;grid=np.full(h*w,-1,dtype=np.int32);grid[ids]=np.arange(len(ids));coords=np.column_stack([x0+(ids%w+.5)*s*1000,y1-(ids//w+.5)*s*1000]);comps=[]
                for win in wins:
                    if win==1:C=H.copy()
                    else:
                        ri,ci0=np.divmod(ids,w);srcrows=[];destrows=[]
                        for dr in range(-win//2+1,win//2+1):
                            for dc in range(-win//2+1,win//2+1):
                                r0=ri+dr;c0=ci0+dc;valid=(r0>=0)&(r0<h)&(c0>=0)&(c0<w);srcidx=np.flatnonzero(valid);neigh=grid[r0[valid]*w+c0[valid]];present=neigh>=0;srcrows.append(srcidx[present]);destrows.append(neigh[present])
                        sr=np.concatenate(srcrows);ds=np.concatenate(destrows);A=sparse.csr_matrix((np.ones(len(sr),np.float32),(sr,ds)),shape=(len(ids),len(ids)));C=A@H
                    denom=np.asarray(C.sum(axis=1)).ravel();C=sparse.diags(1/np.maximum(denom,1e-12)).astype(np.float32)@C;comps.append(C.tocsr())
                r=np.floor((y1-pp.py.to_numpy())/(s*1000)).astype(int);q=np.floor((pp.px.to_numpy()-x0)/(s*1000)).astype(int);inside=(r>=0)&(r<h)&(q>=0)&(q<w);idx=np.full(len(pp),-1,int);idx[inside]=grid[r[inside]*w+q[inside]];p2=pp.copy();p2['cell']=idx;p2['eligible']=p2.boundary_match&(idx>=0);p2['support_km']=s;matches.extend(p2[['row_id','country','group','label','deposit','dep_raw','boundary_match','cell','eligible','support_km','px','py']].to_dict('records'));maps[s,c]=dict(comps=comps,area=area,xy=coords,ids=ids,shape=(h,w),points=p2,origin=(x0,y1));coverage.append(dict(country=c,support_km=s,raster_backend=raster_backend,mapped_area_km2=area.sum(),country_sampled_area_km2=country_pixels*25,area_coverage=area.sum()/max(1,country_pixels*25),cells=len(ids),valid_groups=pp.group.nunique(),matched_groups=p2[p2.eligible].group.nunique()));log(coverage[-1])
            del arr,yy,xx,values
        except Exception as e:cache_fail.append(dict(country=c,error=str(e)));log(f'MAP FAILURE {c}: {e}');traceback.print_exc()
        save(coverage,'06_mapped_area_coverage.csv');save(matches,'07_record_cell_matches.csv');save(cache_fail,'08_map_failures.csv')
    if not maps:raise RuntimeError('No usable maps')
    status('global_mapping','COMPLETE_WITH_FAILURES' if cache_fail else 'COMPLETE',f'{len(maps)//2} fully or partly mapped countries; {len(cache_fail)} map failures')
    # Every group is weighted once; unmatched groups remain in coverage denominator.
    targets={};elig=[]
    for s in SUPPORTS:
        for pol in POLICIES:
            for c in candidate:
                d0=base[(base.country==c)&keep(base,pol)];n0=d0.group.nunique();d=maps.get((s,c));p=d['points'] if d else pd.DataFrame();p=p[p.eligible&keep(p,pol)].drop_duplicates(['group','cell']).copy() if d is not None else p;n=p.group.nunique() if len(p) else 0;ratio=n/max(n0,1);cut=MIN_PLACER_COVER if pol=='strict_placer' else MIN_COVER;mapcov=next((x['area_coverage'] for x in coverage if x['country']==c and x['support_km']==s),0);eligible=n>=MIN_TRAIN and ratio>=cut and mapcov>=.8
                elig.append(dict(support_km=s,policy=pol,country=c,continent=geo_index.loc[c,'continent'],valid_groups=n0,matched_groups=n,group_coverage=ratio,map_area_coverage=mapcov,train_eligible=eligible,primary_test_eligible=eligible and n>=MIN_TEST,reason='eligible' if eligible else 'insufficient groups/coverage or map missing'))
                if d and n:p['weight']=1/p.groupby('group').cell.transform('size');mass=np.bincount(p.cell.to_numpy(int),weights=p.weight.to_numpy(),minlength=len(d['area']));targets[s,pol,c]=(p,mass)
    for s in SUPPORTS:
        for row in pre.itertuples(index=False):
            if row.country not in candidate:
                elig.append(dict(support_km=s,policy=row.policy,country=row.country,continent=geo_index.loc[row.country,'continent'],valid_groups=row.valid_groups,matched_groups=0,group_coverage=np.nan,map_area_coverage=np.nan,train_eligible=False,primary_test_eligible=False,reason='not mapped: below minimum pre-mapping group count for every target'))
    E=pd.DataFrame(elig);save(E,'09_eligibility_all_policies.csv')
    # Code vectors: unsupervised map vocabulary is known at inference, no occurrence labels.
    broad=sorted(set(c[:2] for c in codes));hier=sorted({k for c in codes for k in ['xx='+c[:2],'yy='+c[2:4],'zz='+c[4:6]]});V={'broad':np.array([[c[:2]==x for x in broad] for c in codes],np.float32),'full':np.eye(K,dtype=np.float32),'hierarchy':normalize(np.array([[x in ['xx='+c[:2],'yy='+c[2:4],'zz='+c[4:6]] for x in hier] for c in codes],np.float32)),'tfidf':normalize(TfidfVectorizer(ngram_range=(1,2),sublinear_tf=True).fit_transform(texts).toarray().astype(np.float32))}
    # Preserve full vectors for the linear representation test. Nonlinear features use fixed compact projections.
    rng=np.random.default_rng(SEED);V['random']=normalize(rng.normal(size=(K,768)).astype(np.float32));specs=[('Original',None)]+[(f'{a}_seed{s}',RUN/f'{a}_seed{s}'/'best_state.pt') for a in ['Asia','NorthAmerica_balanced','AllRegions_balanced'] for s in [42,123]]+[('Generic_DistilBERT','generic')];model_fail=[]
    if not args.no_bert:
        from transformers import AutoTokenizer,AutoModelForMaskedLM
        assert torch.cuda.is_available(),'CUDA not available (use --no-bert only for diagnostics)'
        for name,path in specs:
            try:
                generic=path=='generic';src0='distilbert/distilbert-base-uncased' if generic else ORIG;tok=AutoTokenizer.from_pretrained(src0,local_files_only=True);m=AutoModelForMaskedLM.from_pretrained(src0,local_files_only=True,**({} if generic else {'use_safetensors':False}));
                if path is not None and not generic:m.load_state_dict(torch.load(path,map_location='cpu',weights_only=True)['state_dict'],strict=True)
                m=m.cuda().eval();vec=[]
                with torch.inference_mode():
                    for i in range(0,K,32):
                        e=tok(texts[i:i+32],padding=True,truncation=True,max_length=128,return_special_tokens_mask=True,return_tensors='pt');sp=e.pop('special_tokens_mask').cuda();e={k:v.cuda() for k,v in e.items() if k in ['input_ids','attention_mask']};z=m.base_model(**e).last_hidden_state;mask=(e['attention_mask'].bool()&~sp.bool()).unsqueeze(-1);vec.append(((z*mask).sum(1)/mask.sum(1).clamp(min=1)).cpu().numpy())
                V[name]=normalize(np.concatenate(vec).astype(np.float32));del m;torch.cuda.empty_cache();log('Embedded '+name)
            except Exception as e:model_fail.append(dict(model=name,error=str(e)));log('MODEL FAILURE '+name+': '+str(e));torch.cuda.empty_cache()
    save(model_fail,'10_model_failures.csv');np.savez_compressed(OUT/'11_code_vectors.npz',codes=np.asarray(codes),**V)
    status('code_embeddings','COMPLETE' if not model_fail and not args.no_bert else 'PARTIAL_OR_DIAGNOSTIC',f'{len(V)} representations; {len(model_fail)} failed checkpoints')
    # Low-dimensional, unlabelled SVD; identical 32-dimensional cap for random, TF-IDF and neural vectors.
    def compact(v):
        a=v-v.mean(0);u,s,_=np.linalg.svd(a,full_matrices=False);return (u[:,:32]*s[:32]).astype(np.float32)
    compactV={k:compact(v) for k,v in V.items() if k not in ['broad','hierarchy','full']};features={};
    # Each representation uses exactly the same counts. No coordinates, country labels or positive locations in X.
    def makeX(s,c,name,mode):
        d=maps[s,c];comps=d['comps'][:1 if mode=='local' else 3];key=(s,c,name,mode)
        if key in features:return features[key]
        if name in V: x=np.concatenate([p@V[name] for p in comps],axis=1)/np.sqrt(len(comps))
        else:
            # Nonlinear conventional model: rock fractions, hierarchical attributes, diversity, cross-scale changes.
            vals=[p@V['broad'] for p in comps];baseparts=vals+[p@V['hierarchy'] for p in comps]+[np.sum(v*v,axis=1,keepdims=True) for v in vals]
            if len(vals)>1:baseparts += [vals[0]-v for v in vals[1:]]
            if name.startswith('fusion:'):baseparts += [p@compactV[name.split(':',1)[1]] for p in comps]
            x=np.concatenate(baseparts,axis=1)
        x=np.ascontiguousarray(x,dtype=np.float32);features[key]=x;return x
    # Point-process likelihood: equal-country group mass, mapped area exposure. Ridge fixed before new country scores.
    def lin_scores(s,c,name,mode,w):
        comps=maps[s,c]['comps'][:1 if mode=='local' else 3];v=V[name];parts=w.astype(np.float32).reshape(len(comps),v.shape[1]);return sum(p@(v@part) for p,part in zip(comps,parts))/np.sqrt(len(comps))
    def fit_linear(train,s,pol,name,mode,lam=RIDGE):
        v=V[name];nw=1 if mode=='local' else 3;items=[]
        for c in train:
            y=targets[s,pol,c][1];items.append((c,np.log(maps[s,c]['area']),y/y.sum()))
        D=nw*v.shape[1]
        def fun(w):
            wf=w.astype(np.float32).reshape(nw,v.shape[1]);proj=[v@part for part in wf];val=.5*lam*np.dot(w,w);grad=lam*w.copy().reshape(nw,v.shape[1]);scale=np.sqrt(nw)
            for c,la,y in items:
                comps=maps[s,c]['comps'][:nw];z=(sum(p@q for p,q in zip(comps,proj))/scale).astype(float)+la;l=logsumexp(z);val+=(l-y@z)/len(items);res=(np.exp(z-l)-y).astype(np.float32)
                for i,p in enumerate(comps):grad[i]+=(v.T@(p.T@res)).astype(float)/(len(items)*scale)
            return val,grad.ravel()
        res=minimize(fun,np.zeros(D),jac=True,method='L-BFGS-B',options={'maxiter':120,'ftol':1e-8,'gtol':1e-6});return res.x.astype(np.float32),bool(res.success)
    def fit_tree(train,s,pol,name,mode):
        xs=[];ys=[];ws=[]
        for c in train:
            x=makeX(s,c,name,mode);y=targets[s,pol,c][1];a=maps[s,c]['area'];pos=np.flatnonzero(y>0);rr=np.random.default_rng(SEED);bg=rr.choice(len(a),size=3000,replace=True,p=a/a.sum());xs.extend([x[pos],x[bg]]);ys.extend([np.ones(len(pos),int),np.zeros(len(bg),int)]);ws.extend([100*y[pos]/y.sum(),np.full(len(bg),100/len(bg))])
        m=HistGradientBoostingClassifier(max_iter=100,max_leaf_nodes=7,min_samples_leaf=20,l2_regularization=1.,learning_rate=.07,early_stopping=False,random_state=SEED);m.fit(np.vstack(xs),np.concatenate(ys),sample_weight=np.concatenate(ws));return m
    def area_rank(a,score):
        score=np.round(np.asarray(score,dtype=float),8);o=np.argsort(-score,kind='stable');v=score[o];st=np.r_[0,np.flatnonzero(v[1:]!=v[:-1])+1];mass=np.add.reduceat(a[o],st);fr=mass/mass.sum();right=np.cumsum(fr);left=right-fr;g=np.empty(len(a),int);g[o]=np.repeat(np.arange(len(st)),np.diff(np.r_[st,len(o)]));return left[g],right[g]
    def contrib(d,p,score):
        l,r=area_rank(d['area'],score);i=p.cell.to_numpy(int);wt=p.weight.to_numpy();q=pd.DataFrame({'group':p.group.to_numpy(),'auc':wt*(1-(l[i]+r[i])/2),'r10':wt*np.clip((.1-l[i])/np.maximum(r[i]-l[i],1e-15),0,1),'r20':wt*np.clip((.2-l[i])/np.maximum(r[i]-l[i],1e-15),0,1),'x':wt*d['xy'][i,0],'y':wt*d['xy'][i,1]});return q.groupby('group').sum(),(l+r)/2
    def density(train,s,pol,name,mode,test):
        # Smoothed pooled training group density by class, area weighted, no test labels.
        v=V[name];counts=np.zeros(v.shape[1]);ar=counts.copy()
        for c in train:
            d=maps[s,c];x=d['comps'][0]@v;y=targets[s,pol,c][1];counts+=y@x;ar+=d['area']@x
        rate=counts.sum()/ar.sum();score=(counts+.5)/(ar+.5/max(rate,1e-12));comps=maps[s,test]['comps'][:1 if mode=='local' else 3];return sum(p@(v@score) for p in comps)/len(comps)
    # Train-only feature fusion. Fit component trees on inner training countries, choose weight from inner held-out recovery20.
    # The exact same procedure is applied to generic and random controls.
    def rankscore(s,c,score):l,r=area_rank(maps[s,c]['area'],score);return 1-(l+r)/2
    tree_cache={};linear_cache={};alpha_cache={};selection=[]
    def predict(train,s,pol,name,mode,test,kind):
        key=(tuple(train),s,pol,name,mode);cache=tree_cache if kind=='tree' else linear_cache
        if key not in cache:
            if len(cache)>=160:cache.pop(next(iter(cache)))
            cache[key]=fit_tree(train,s,pol,name,mode) if kind=='tree' else fit_linear(train,s,pol,name,mode)
        m=cache[key];return (m.decision_function(makeX(s,test,name,mode)),True) if kind=='tree' else (lin_scores(s,test,name,mode,m[0]),m[1])
    def neural_score(train,s,pol,name,test):
        if name=='fusion:AllRegions_ensemble':
            a,_=predict(train,s,pol,'fusion:AllRegions_balanced_seed42','multiscale',test,'tree');b0,_=predict(train,s,pol,'fusion:AllRegions_balanced_seed123','multiscale',test,'tree');return (rankscore(s,test,a)+rankscore(s,test,b0))/2
        return predict(train,s,pol,name,'multiscale',test,'tree')[0]
    def choose_alpha(train,s,pol,name):
        # At most three deterministic inner held-out countries; selected solely from outer training names.
        key=(tuple(train),s,pol,name)
        if key in alpha_cache:return alpha_cache[key]
        if len(train)<3:return 0.5,'fixed_insufficient_inner_countries'
        order=sorted(train,key=lambda c:hashlib.sha256((str(SEED)+c).encode()).hexdigest())[:3];scores=[]
        for c in order:
            tr=[x for x in train if x!=c];a,_=predict(tr,s,pol,'structured','multiscale',c,'tree');b0=neural_score(tr,s,pol,name,c);a=rankscore(s,c,a);b0=rankscore(s,c,b0);p=targets[s,pol,c][0];d=maps[s,c];scores.append([contrib(d,p,(1-w)*a+w*b0)[0].r20.mean() for w in [0,.25,.5,.75,1]])
        avg=np.mean(scores,axis=0);alpha=[0,.25,.5,.75,1][int(np.argmax(np.round(avg,10)))];selection.append(dict(support_km=s,policy=pol,training_countries=';'.join(train),model=name,inner_countries=';'.join(order),alpha=alpha,validation_recovery20=json.dumps(avg.tolist())));alpha_cache[key]=(alpha,'inner_country_validation');return alpha_cache[key]
    rows=[];skipped=[];fold_manifest=[];maps_for_plot={};
    group_path=OUT/'16_group_contributions.csv';pair_path=OUT/'19_paired_block_intervals.csv';rank_path=OUT/'21_primary_map_cell_ranks.csv.gz'
    # Restart a resumed evaluation cleanly; map caches are reusable, completed model folds are not resumed.
    for path in [group_path,pair_path,rank_path]:
        if path.exists():path.unlink()
    def append_frame(frame,path,compression=None):
        if len(frame):frame.to_csv(path,index=False,mode='a',header=not path.exists(),encoding='utf-8',compression=compression)
    def ci(delta,xy,km):
        key=np.floor(xy/(km*1000)).astype(int);_,b0=np.unique(key,axis=0,return_inverse=True);B=len(set(b0))
        if B<3:return np.nan,np.nan,B
        ss=np.bincount(b0,weights=delta);nn=np.bincount(b0);rr=np.random.default_rng(SEED);idx=rr.integers(B,size=(args.bootstrap,B));v=ss[idx].sum(1)/nn[idx].sum(1);lo,hi=np.quantile(v,[.025,.975]);return lo,hi,B
    def paired_fold(by,key):
        out=[]
        for m,a in by.items():
            refs=['density_broad_local','tree_structured_multiscale','linear_Original_multiscale','tree_fusion_Generic_DistilBERT','tree_fusion_random','tree_fusion_tfidf','validated_blend_tfidf','validated_blend_random','validated_blend_Generic_DistilBERT','validated_blend_Original']
            if m.endswith('_multiscale'):refs.append(m.removesuffix('_multiscale')+'_local')
            for ref in dict.fromkeys(refs):
                if ref==m or ref not in by:continue
                b0=by[ref];assert a.index.equals(b0.index);xy=a[['x','y']].to_numpy();da=(a.auc-b0.auc).to_numpy();dr=(a.r20-b0.r20).to_numpy()
                for km in [100,200,400]:
                    lo,hi,B=ci(da,xy,km);l2,h2,_=ci(dr,xy,km);out.append(dict(support_km=key[0],policy=key[1],scheme=key[2],country=key[3],model=m,reference=ref,block_km=km,blocks=B,groups=len(a),delta_auc=da.mean(),auc_low=lo,auc_high=hi,delta_recovery20=dr.mean(),r20_low=l2,r20_high=h2))
        return pd.DataFrame(out)
    n_group_rows=0;n_paired=0

    # Primary: strict hardrock, 25 km, all eligible countries. Secondary policies, 50 km, and continents fixed in advance.
    with threadpool_limits(limits=args.threads):
        for s in SUPPORTS:
            for pol in (POLICIES if s==25 else ['strict_hardrock','strict_carbonatite_alkaline']):
                e=E[(E.support_km==s)&(E.policy==pol)];pool=sorted(e.loc[e.train_eligible,'country']);testpool=pool;folds=[]
                for c in testpool:folds.append(('global_LOCO',c,[x for x in pool if x!=c]))
                asia=[c for c in pool if geo_index.loc[c,'continent']=='Asia'];folds.extend(('Asia_LOCO',c,[x for x in asia if x!=c]) for c in asia)
                if s==25:
                    for reg in sorted({geo_index.loc[c,'continent'] for c in pool}):
                        members=[c for c in pool if geo_index.loc[c,'continent']==reg];tr=[c for c in pool if c not in members];folds.extend(('leave_continent_out',c,tr) for c in members)
                    tr=[c for c in DEV if c in pool];folds.extend(('fixed_Asian_development',c,tr) for c in pool if c not in OLD)
                    folds.extend(('exploratory_original_five',c,[x for x in pool if x!=c]) for c in OLD if c not in pool and (s,pol,c) in targets)
                primary=(s==25 and pol=='strict_hardrock');tree_cache.clear();linear_cache.clear();alpha_cache.clear()
                for scheme,test,train in folds:
                    if len(train)<2:skipped.append(dict(support_km=s,policy=pol,scheme=scheme,country=test,reason='fewer than two eligible training countries'));continue
                    train=sorted(train);assert test not in train;fold_manifest.append(dict(support_km=s,policy=pol,scheme=scheme,country=test,train=';'.join(train)));d=maps[s,test];p=targets[s,pol,test][0];log(f'FIT {s} {pol} {scheme} {test} train={len(train)} groups={p.group.nunique()}')
                    # Fit one outer fold at a time; prevent unbounded fit/feature caches.
                    features.clear();preds={};flags={};fold_groups={};fold_group_rows=[]
                    def put(name,score,ok=True):preds[name]=np.asarray(score);flags[name]=ok
                    put('uniform',np.zeros(len(d['area'])))
                    for n in ['broad','full']:
                        for mode in ['local','multiscale']:put('density_'+n+'_'+mode,density(train,s,pol,n,mode,test))
                    names=list(V) if primary else [n for n in ['broad','full','hierarchy','tfidf','random','Original','Generic_DistilBERT','Asia_seed42','NorthAmerica_balanced_seed42','AllRegions_balanced_seed42'] if n in V]
                    for n in names:
                        for mode in ['local','multiscale']:
                            score,ok=predict(train,s,pol,n,mode,test,'linear');put('linear_'+n+'_'+mode,score,ok)
                            # Drop dense feature matrices for this model once used; avoid memory accumulation.
                            features.clear()
                    for mode in ['local','multiscale']:
                        a,ok=predict(train,s,pol,'structured',mode,test,'tree');put('tree_structured_'+mode,a,ok)
                    # Fixed fusion models plus train-only mixture with a strong nonlinear geology baseline.
                    fusions=[n for n in ['tfidf','random','Generic_DistilBERT','Original','Asia_seed42','NorthAmerica_balanced_seed42','AllRegions_balanced_seed42'] if n in compactV]
                    if primary:fusions += [n for n in ['Asia_seed123','NorthAmerica_balanced_seed123','AllRegions_balanced_seed123'] if n in compactV]
                    for n in fusions:
                        name='fusion:'+n;score,ok=predict(train,s,pol,name,'multiscale',test,'tree');put('tree_fusion_'+n,score,ok)
                        if primary and n in ['tfidf','random','Generic_DistilBERT','Original','AllRegions_balanced_seed42']:
                            alpha,reason=choose_alpha(train,s,pol,name);selection.append(dict(support_km=s,policy=pol,training_countries=';'.join(train),model=name,scheme=scheme,test_country=test,alpha=alpha,reason=reason));put('validated_blend_'+n,(1-alpha)*rankscore(s,test,preds['tree_structured_multiscale'])+alpha*rankscore(s,test,score))
                        features.clear()
                    if primary and all('tree_fusion_'+n in preds for n in ['AllRegions_balanced_seed42','AllRegions_balanced_seed123']):
                        n='fusion:AllRegions_ensemble';score=neural_score(train,s,pol,n,test);put('tree_fusion_AllRegions_ensemble',score);alpha,reason=choose_alpha(train,s,pol,n);selection.append(dict(support_km=s,policy=pol,training_countries=';'.join(train),model=n,scheme=scheme,test_country=test,alpha=alpha,reason=reason));put('validated_blend_AllRegions_ensemble',(1-alpha)*rankscore(s,test,preds['tree_structured_multiscale'])+alpha*rankscore(s,test,score));features.clear()
                    for name,score in preds.items():
                        g,rank=contrib(d,p,score);meta=dict(support_km=s,policy=pol,scheme=scheme,test_country=test,continent=geo_index.loc[test,'continent'],old_case=test in OLD,training_countries=';'.join(train),model=name,matched_groups=len(g),area_km2=float(d['area'].sum()),primary_eligible=bool(e.loc[e.country.eq(test),'primary_test_eligible'].iloc[0]),fit_success=flags[name]);rows.append(meta|dict(auc=g.auc.mean(),recovery10=g.r10.mean(),recovery20=g.r20.mean()));fold_groups[name]=g.sort_index();fold_group_rows.append(g.reset_index().assign(**meta))
                        if primary and scheme in ['global_LOCO','fixed_Asian_development'] and name in ['density_broad_local','tree_structured_multiscale','linear_Original_multiscale','tree_fusion_AllRegions_balanced_seed42','validated_blend_AllRegions_ensemble']:
                            append_frame(pd.DataFrame(dict(scheme=scheme,country=test,model=name,x=d['xy'][:,0],y=d['xy'][:,1],area_km2=d['area'],area_rank_midpoint=rank)),rank_path,'gzip')
                            if scheme=='global_LOCO':maps_for_plot[test,name]=rank.astype(np.float32)
                    gg=pd.concat(fold_group_rows,ignore_index=True);append_frame(gg,group_path);n_group_rows+=len(gg);pp=paired_fold(fold_groups,(s,pol,scheme,test));append_frame(pp,pair_path);n_paired+=len(pp)
                    save(rows,'12_metrics.csv');save(fold_manifest,'13_folds.csv');save(selection,'14_inner_validation.csv');save(skipped,'15_skips.csv');log(f'Completed fold {test}, {len(preds)} models')
    if not rows:raise RuntimeError('No eligible folds. Inspect 09_eligibility_all_policies.csv')
    M=pd.DataFrame(rows);save(skipped,'15_skips.csv')
    # Primary threshold sensitivity (fixed training pool), reporting all 20/30/50-group subsets, not picking winners.
    summaries=[]
    for (s,pol,scheme),t in M.groupby(['support_km','policy','scheme']):
        for threshold in [20,30,50]:
            for subset,tt in [('all',t),('new_countries',t[~t.old_case])]:
                tt=tt[tt.matched_groups>=threshold];
                for m,x in tt.groupby('model'):summaries.append(dict(support_km=s,policy=pol,scheme=scheme,min_test_groups=threshold,subset=subset,model=m,countries=x.test_country.nunique(),mean_auc=x.auc.mean(),mean_recovery20=x.recovery20.mean(),mean_recovery10=x.recovery10.mean(),fit_success_all=x.fit_success.all()))
    save(summaries,'17_equal_country_means.csv');save(M.groupby(['support_km','policy','scheme','continent','model']).agg(countries=('test_country','nunique'),mean_auc=('auc','mean'),mean_recovery20=('recovery20','mean')).reset_index(),'18_equal_country_continent_means.csv')
    # Paired macro-country uncertainty for new countries only, conditional on eligible countries; descriptive if few.
    Q=pd.read_csv(pair_path) if pair_path.exists() else pd.DataFrame();out=[]
    if len(Q):
        for key,x in Q[(Q.block_km==200)&(~Q.country.isin(OLD))&(Q.support_km==25)&(Q.policy=='strict_hardrock')].groupby(['scheme','model','reference']):
            eligible=set(E[(E.support_km==25)&(E.policy=='strict_hardrock')&E.primary_test_eligible].country);x=x[x.country.isin(eligible)];N=len(x)
            if not N:continue
            rr=np.random.default_rng(SEED);ii=rr.integers(N,size=(args.bootstrap,N));av=x.delta_auc.to_numpy();rv=x.delta_recovery20.to_numpy();lo,hi=np.quantile(av[ii].mean(1),[.025,.975]) if N>=3 else (np.nan,np.nan);l2,h2=np.quantile(rv[ii].mean(1),[.025,.975]) if N>=3 else (np.nan,np.nan);out.append(dict(scheme=key[0],model=key[1],reference=key[2],countries=N,mean_delta_auc=av.mean(),auc_low=lo,auc_high=hi,mean_delta_r20=rv.mean(),r20_low=l2,r20_high=h2))
    save(out,'20_new_country_paired_means.csv')
    # Prespecified practical test: the two-seed regional fusion must beat the matched structured model
    # and non-neural fusion controls on the previously unexamined countries. Do not choose a winner post hoc.
    primary_check=[];eligible_new=set(E[(E.support_km==25)&(E.policy=='strict_hardrock')&E.primary_test_eligible&~E.country.isin(OLD)].country)
    for ref in ['tree_structured_multiscale','validated_blend_tfidf','validated_blend_random','validated_blend_Generic_DistilBERT','validated_blend_Original','density_broad_local']:
        match=[r for r in out if r['scheme']=='fixed_Asian_development' and r['model']=='validated_blend_AllRegions_ensemble' and r['reference']==ref]
        if match:
            r=match[0];complete=r['countries']==len(eligible_new) and len(eligible_new)>=3;verdict='positive conditional evidence' if complete and r['r20_low']>0 else 'not established';primary_check.append(r|dict(eligible_new_countries=len(eligible_new),complete_country_coverage=complete,interpretation=verdict))
        else:primary_check.append(dict(reference=ref,eligible_new_countries=len(eligible_new),interpretation='not evaluated / insufficient data'))
    save(primary_check,'23_prespecified_primary_comparison.csv')
    try:
        import matplotlib;matplotlib.use('Agg');import matplotlib.pyplot as plt
        for c in sorted({k[0] for k in maps_for_plot}):
            names=[m for cc,m in maps_for_plot if cc==c];d=maps[25,c];fig,axs=plt.subplots(1,len(names),figsize=(3.3*len(names),3.5),squeeze=False)
            for ax,n in zip(axs[0],names):
                a=np.full(np.prod(d['shape']),np.nan);a[d['ids']]=maps_for_plot[c,n];im=ax.imshow(a.reshape(d['shape']),cmap='viridis_r',vmin=0,vmax=1);ax.set_title(n.replace('_','\n'),fontsize=8);ax.axis('off')
            fig.colorbar(im,ax=axs.ravel().tolist(),shrink=.65,label='Mapped-area rank midpoint');fig.suptitle(c+' | global held-out strict hard-rock REE');fig.savefig(OUT/('map_'+norm(c)+'.png'),dpi=130,bbox_inches='tight');plt.close(fig)
    except Exception as ex:log('Plotting failed: '+str(ex))
    status('spatial_evaluation','COMPLETE',f'{len(M)} model-fold rows, {n_group_rows} group contributions, {n_paired} paired block comparisons')
    cfg=dict(glim=str(gp),usgs=str(up),borders=str(bp),crs='ESRI:54012',pixels_km=5,supports_km=SUPPORTS,policies=POLICIES,primary='25km strict hardrock, fixed_Asian_development on new countries with >=30 matched groups; compare validated_blend_AllRegions_ensemble against matched structured tree and validated non-neural/generic/original controls on recovery20; AUSC secondary; global LOCO and leave-continent-out complementary',min_train_groups=MIN_TRAIN,min_test_groups=MIN_TEST,coverage=MIN_COVER,placer_coverage=MIN_PLACER_COVER,ridge=RIDGE,bootstrap=args.bootstrap,elapsed_seconds=time.time()-START,models=list(V),no_bert=args.no_bert)
    (OUT/'22_config.json').write_text(json.dumps(cfg,indent=2),encoding='utf-8')
    if summaries:log(pd.DataFrame(summaries).query("support_km == 25 and policy == 'strict_hardrock' and scheme == 'fixed_Asian_development' and min_test_groups == 30 and subset == 'new_countries'").sort_values('mean_recovery20',ascending=False).to_string(index=False))

if __name__=='__main__':
    try:main()
    except Exception as e:status('pipeline','FAILED',repr(e));traceback.print_exc();raise
    finally:
        (OUT/'README.txt').write_text('Global exploratory extension, protocol fixed before new-country spatial results. Original five countries were development cases. Fixed Asian development trains on eligible original China/Kazakhstan/Mongolia only; additional countries never used for training or selection in that scheme. Global LOCO/continent-out are separate transfer tests, not independent replications. No locations, names, occurrence labels or Mindat text used as predictors. Source country labels preserved; spatial assignment for unmatched country labels explicitly marked. 10 km global haversine proximity groups, cross-border groups excluded; single linkage can connect distinct deposits. Strict means exact REE commodity token, not verified assay or certainty of deposit style. Inclusive includes uncertain/other original records; mixed deposit strings excluded from hard-rock rule. Focused types exact labels, placer separately exploratory with lower coverage threshold. All countries inventoried; map candidates have >=20 valid groups for any policy or are original five; 90% matched group coverage (placer 70%), 80% mapped national sample area, >=20 matched training groups; primary test >=30; sensitivity 20/50 uses fixed training pool. 5 km centre samples in original equal-area Eckert IV, approximate land area; nonempty 25/50 km cells, point must intersect source-assigned country (not snapped), may not match exact host polygon. Context windows are projected square widths, clipped to mapped country, not geodesic radii. No independent narrative reports. All covariates derived from GLiM codes; decoded text adds no new observations. Original map ontology Hartmann and Moosdorf (2012), doi:10.1029/2012GC004370. Unlabelled map vocabulary and SVD includes held-out map codes. Linear area-exposure likelihood, no true negatives. Tree background examples are area samples, not confirmed absences; equal country weights, no calibrated probabilities. Structured and fused trees share fixed hyperparameters; fusion uses compact unlabelled SVD code vectors; train-only blend alpha chosen by inner-country recovery20, ties prefer smaller neural weight. Same for random/TF-IDF/generic controls. Main proposed model blends the two-seed all-regions fusion ensemble with the structured tree; primary endpoint recovery20 on eligible new countries under fixed Asian development, AUC secondary. Secondary policies use prespecified smaller model suite. Paired block intervals conditional on fitted models, not adjusted for multiplicity; country resampling descriptive, overlapping training sets not independent. Report all results and failures, never select test winners as primary. The pipeline cannot guarantee improved neural results. Previous specialist literature data gate not met; no specialist training or narrative acquisition repeated.\n',encoding='utf-8');shutil.copy2(__file__,OUT/Path(__file__).name)
        # Archive results, exclude reusable large map caches.
        import zipfile
        with zipfile.ZipFile(str(OUT)+'.zip','w',compression=zipfile.ZIP_DEFLATED,compresslevel=4) as z:
            for f in OUT.iterdir():
                if f.is_file():z.write(f,f.name)
        log('RESULTS ZIP: '+str(OUT)+'.zip')
    log('FINISHED '+str(OUT)+'.zip')
