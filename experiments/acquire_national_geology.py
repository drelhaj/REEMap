"""Acquire the audited geological map services, including original polygon geometries.
Run locally in a fresh Python process. No training and no GPU dependencies.
Caches completed batches; outputs are never used as REE ground truth.
"""
import argparse, gzip, hashlib, json, re, shutil, time
from pathlib import Path
from datetime import datetime, timezone
import pandas as pd
import requests

SOURCES = {
    'Australia_Geology': ('https://services.ga.gov.au/gis/rest/services/GA_Surface_Geology/MapServer/10', True),
    'USA_Geological_Units': ('https://services.arcgis.com/v01gqwM5QqNysAAi/arcgis/rest/services/SB_5888bf4fe4b05ccb964bab9d_USGS_SGMC_feature/FeatureServer/7', False),
    'USA_Geology': ('https://services.arcgis.com/v01gqwM5QqNysAAi/arcgis/rest/services/SB_5888bf4fe4b05ccb964bab9d_USGS_SGMC_feature/FeatureServer/3', True),
}
INDICATORS = r'\b(?:carbonatites?|feniti[sz]\w*|peralkaline|nepheline|syenites?|monazite|bastn[aä]site|xenotime|allanite|rare[- ]earth|pegmatites?)\b'
SESSION = requests.Session()
SESSION.headers.update({'User-Agent': 'Geological-NLP-Research/1.0'})

def log(*args):
    print(*args, flush=True)

def save_json(path, data):
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding='utf-8')
    tmp.replace(path)

def request(url, params):
    error = None
    for attempt in range(4):
        try:
            r = SESSION.get(url, params=params, timeout=(20,180))
            r.raise_for_status()
            result = r.json()
            if 'error' in result:
                raise RuntimeError(str(result['error']))
            return result
        except (requests.RequestException, ValueError, RuntimeError) as e:
            error = e
            if attempt < 3:
                time.sleep(2 ** attempt * 2)
    raise RuntimeError(f'{url}: {error}')

def attrs(feature):
    return feature.get('properties') or feature.get('attributes') or {}

def id_value(feature, oid):
    values = {k.casefold():v for k,v in attrs(feature).items()}
    return int(values[oid.casefold()])

def validate(data, ids, oid):
    fs = data.get('features', [])
    found = [id_value(x, oid) for x in fs]
    return not data.get('exceededTransferLimit', False) and len(found) == len(ids) and set(found) == set(ids)

def fetch(url, ids, oid, geometry):
    try:
        data = request(url+'/query', {'objectIds': ','.join(map(str, ids)), 'outFields':'*',
            'returnGeometry':str(geometry).lower(), 'outSR':4326, 'f':'geojson' if geometry else 'json'})
        if not validate(data, ids, oid):
            raise RuntimeError('Incomplete ID response or transfer limit')
        if geometry and data.get('type') != 'FeatureCollection':
            raise RuntimeError('Expected GeoJSON FeatureCollection')
        time.sleep(0.2)
        return data
    except (RuntimeError, KeyError, TypeError, ValueError) as e:
        if len(ids) == 1:
            raise RuntimeError(f'Could not retrieve ID {ids[0]}: {e}') from e
        middle = len(ids)//2
        left = fetch(url, ids[:middle], oid, geometry)
        right = fetch(url, ids[middle:], oid, geometry)
        left['features'].extend(right['features'])
        return left

def acquire(name, url, polygon, root, geometry, batch_size):
    folder = root/name
    folder.mkdir(exist_ok=True, parents=True)
    meta = request(url, {'f':'json'})
    save_json(folder/'metadata.json', meta)
    oid = meta.get('objectIdField') or next(x['name'] for x in meta['fields'] if x['type']=='esriFieldTypeOID')
    count = int(request(url+'/query', {'where':'1=1','returnCountOnly':'true','f':'json'})['count'])
    ids = sorted(set(request(url+'/query', {'where':'1=1','returnIdsOnly':'true','f':'json'})['objectIds']))
    if count != len(ids):
        raise RuntimeError(f'{name}: count {count} differs from ID list {len(ids)}; refusing partial download')
    use_geometry = polygon and geometry
    digest = hashlib.sha256(json.dumps(ids).encode()).hexdigest()[:16]
    chunk_size = min(batch_size if use_geometry else 1000, int(meta.get('maxRecordCount') or 1000))
    cache = folder/f'{"geometry" if use_geometry else "attributes"}_{digest}_{chunk_size}'
    cache.mkdir(exist_ok=True)
    save_json(cache/'snapshot.json', {'url':url,'ids':ids,'count':count,'oid':oid,'geometry':use_geometry,'retrieved_utc':datetime.now(timezone.utc).isoformat()})
    log(name, 'records:', count, 'geometry:', use_geometry, 'cache:', cache)
    rows = []
    missing_geometry = 0
    for i in range(0,len(ids),chunk_size):
        part = ids[i:i+chunk_size]
        path = cache/f'batch_{i//chunk_size:06d}.json.gz'
        data = None
        if path.exists():
            try:
                with gzip.open(path,'rt',encoding='utf-8') as f:
                    candidate=json.load(f)
                if validate(candidate,part,oid): data=candidate
            except (OSError,ValueError,KeyError,TypeError): pass
        if data is None:
            data=fetch(url,part,oid,use_geometry)
            tmp=path.with_suffix('.tmp')
            with gzip.open(tmp,'wt',encoding='utf-8') as f: json.dump(data,f,ensure_ascii=False)
            tmp.replace(path)
        for f in data['features']:
            row=attrs(f).copy()
            if use_geometry:
                valid=bool(f.get('geometry'))
                row['_geometry_present']=valid
                missing_geometry+=int(not valid)
            rows.append(row)
        if i==0 or (i//chunk_size+1)%20==0 or i+chunk_size>=len(ids):
            log(name, min(i+chunk_size,len(ids)), '/',len(ids))
    frame=pd.DataFrame(rows)
    assert len(frame)==count
    frame.to_csv(folder/'all_attributes.csv',index=False,encoding='utf-8-sig')
    return frame, {'source':name,'records':count,'polygon_layer':polygon,'geometry_acquired':use_geometry,
                   'missing_geometry':missing_geometry if use_geometry else None,'cache_directory':str(cache),
                   'source_url':url,'rights_notice':meta.get('copyrightText','')}

def text_series(df, col):
    return df[col].fillna('').astype(str).str.replace(r'\s+',' ',regex=True).str.strip()

def build_summary(frames, out):
    au=frames['Australia_Geology'].copy(); units=frames['USA_Geological_Units'].copy(); us=frames['USA_Geology'].copy()
    for df,key,desc in [(au,'geolunitid','descr'),(units,'UNIT_LINK','UNITDESC')]:
        df[key]=df[key].fillna('').astype(str).str.strip()
        df[desc]=text_series(df,desc)
    us['UNIT_LINK']=us['UNIT_LINK'].fillna('').astype(str).str.strip()
    # Preserve all text variants rather than selecting one silently.
    au_cols=[c for c in ['geolunitid','stratno','name','descr','lithology','geolhist','repage_uri','source','metadata'] if c in au]
    us_cols=[c for c in ['UNIT_LINK','STATE','UNIT_NAME','UNITDESC','UNIT_AGE','PROVINCE','REF_ID','STRAT_UNIT'] if c in units]
    au_text=au.loc[au['geolunitid'].ne('') & au['descr'].ne(''),au_cols].drop_duplicates()
    us_text=units.loc[units['UNIT_LINK'].ne('') & units['UNITDESC'].ne(''),us_cols].drop_duplicates()
    au_text.to_csv(out/'Australia_unit_descriptions.csv',index=False,encoding='utf-8-sig')
    us_text.to_csv(out/'USA_unit_descriptions.csv',index=False,encoding='utf-8-sig')
    # Do not merge ambiguous text variants into polygon rows. Report ambiguity separately.
    us_link=us_text.groupby('UNIT_LINK')['UNITDESC'].nunique()
    au_link=au_text.groupby('geolunitid')['descr'].nunique()
    coverage=[]; text_stats=[]
    for name,polys,key,desc,lookup,texts in [('Australia',au,'geolunitid','descr',au_link,au_text),('USA',us,'UNIT_LINK','UNITDESC',us_link,us_text)]:
        counts=polys[key].map(lookup).fillna(0).astype(int)
        coverage.append({'country':name,'polygon_records':len(polys),'polygons_with_text':int((counts>0).sum()),
            'polygon_text_coverage_pct':100*(counts>0).mean(),'polygons_with_ambiguous_unit_text':int((counts>1).sum()),
            'unit_keys_with_text':len(lookup),'unit_keys_with_multiple_texts':int((lookup>1).sum())})
        v=texts[desc].drop_duplicates(); w=v.str.split().str.len()
        text_stats.append({'country':name,'unique_descriptions':len(v),'words':int(w.sum()),'mean_words':float(w.mean()),
            'at_least_20_words':int((w>=20).sum()),'at_least_50_words':int((w>=50).sum()),
            'at_least_100_words':int((w>=100).sum()),'indicator_matches':int(v.str.contains(INDICATORS,case=False,regex=True).sum())})
        texts.loc[texts[desc].str.contains(INDICATORS,case=False,regex=True)].to_csv(out/f'{name}_indicator_texts.csv',index=False,encoding='utf-8-sig')
    pd.DataFrame(coverage).to_csv(out/'polygon_text_linkage.csv',index=False)
    pd.DataFrame(text_stats).to_csv(out/'text_coverage.csv',index=False)
    log(pd.DataFrame(coverage).to_string(index=False)); log(pd.DataFrame(text_stats).to_string(index=False))

def main():
    p=argparse.ArgumentParser(); p.add_argument('--base',default=r'C:\minerals-vietnam'); p.add_argument('--geometry',action='store_true'); p.add_argument('--batch',type=int,default=250)
    args=p.parse_args(); assert 1<=args.batch<=1000
    base=Path(args.base); root=base/'GeoCorpus'/'Rich_Geological_Text_Full'; root.mkdir(parents=True,exist_ok=True)
    summary=root/'summary'; summary.mkdir(exist_ok=True)
    frames={}; statuses=[]; started=time.monotonic()
    for name,(url,polygon) in SOURCES.items():
        frame,status=acquire(name,url,polygon,root,args.geometry,args.batch)
        frames[name]=frame; statuses.append(status); save_json(summary/'source_status.json',statuses)
    build_summary(frames,summary)
    save_json(summary/'run_metadata.json',{'elapsed_seconds':time.monotonic()-started,'geometry_requested':args.geometry,
        'source_dois':{'Australia':'https://doi.org/10.26186/74619','USA':'https://doi.org/10.5066/F7WH2N65'},
        'notes':'Text linkage counts are polygon counts, not area-weighted coverage. Indicator matches are lexical mentions only. Source rights and provenance require review before redistribution/training. Original geometries remain in local gzip caches.'})
    # Only summary counts and provenance in shareable ZIP; full text/geometry stays local.
    archive_dir=root/'share'; archive_dir.mkdir(exist_ok=True)
    for filename in ['source_status.json','run_metadata.json','polygon_text_linkage.csv','text_coverage.csv']:
        shutil.copy2(summary/filename,archive_dir/filename)
    for name in SOURCES:
        shutil.copy2(root/name/'metadata.json',archive_dir/f'{name}_metadata.json')
    path=shutil.make_archive(str(base/'Rich_Geological_Text_Full_Summary'),'zip',archive_dir)
    log('FINISHED:',path)

if __name__=='__main__': main()
