"""GeoREE rich-text extension. Local research, no raw text in shareable ZIP.
Requires previous successful global run directory/map_cache and acquisition caches.
Primary: cross-country transfer on common 5km sampled support, 25km cells.
Exploratory: contiguous quadrant holdouts with 175km train buffer.
All model fitting, vocabulary/PCA and contrastive projection use outer train only.
Weak geological proxy labels are not REE presence labels.
"""
import torch  # first on Windows
import argparse, gzip, json, re, time, hashlib, zipfile, traceback, shutil
from pathlib import Path
from datetime import datetime
import numpy as np
import pandas as pd
import geopandas as gpd
import shapely
from shapely.strtree import STRtree
from shapely.geometry import shape
from pyproj import Transformer
from scipy import sparse
from scipy.optimize import minimize
from scipy.special import logsumexp
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD, PCA
from sklearn.preprocessing import normalize
from scipy.spatial import cKDTree

SEED=42; PIX=5000; CELL=25000; CR='ESRI:54012'
COUNTRIES={'Australia':'australia','USA':'unitedstatesofamerica'}
# Fixed before examining these new results. General geological indicators retained.
DIRECT=re.compile(r'\b(?:rare[ -]earths?|REEs?|LREEs?|HREEs?|TREO|monazite\w*|bastn[aä]site\w*|xenotime\w*|allanite\w*|fergusonite\w*|loparite\w*|parisite\w*|synchysite\w*|euxenite\w*|gadolinite\w*|samarskite\w*|cerianite\w*|orebodies|orebody|ore\s+(?:deposit|grade|body|zone|reserve)|mine[sd]?|mining|prospect\b|mineralisation|mineralization)\b',re.I)
PROXIES={ 'carbonatite':r'\bcarbonatite\w*\b', 'alkaline':r'\b(?:peralkaline|alkaline|syenit\w*|nepheline)\b', 'weathered':r'\b(?:regolith|laterit\w*|saprolit\w*|weathered)\b', 'alluvial':r'\b(?:alluv\w*|placer\w*|fluvial)\b'}

def clean(x):return re.sub(r'\s+',' ',str(x or '')).strip()
def screen(x):
    # Remove affected clauses, not merely the target word. No occurrence labels used.
    chunks=re.split(r'(?<=[.!?;])\s+|[\r\n]+',clean(x))
    return clean(' '.join(c for c in chunks if not DIRECT.search(c)))
def signature(x):return hashlib.sha256(clean(x).casefold().encode()).hexdigest()
def proxy(x):
    hits=[k for k,v in PROXIES.items() if re.search(v,x,re.I)]
    return hits[0] if len(hits)==1 else ''
def readcsv(p):return pd.read_csv(p,dtype=str,keep_default_na=False,low_memory=False)
def save(rows,path):pd.DataFrame(rows).to_csv(path,index=False,encoding='utf-8-sig')
def info(*x):print(*x,flush=True)
def features(f):return f.get('properties') or f.get('attributes') or {}
def findrun(base):
    for p in sorted(base.glob('REE_GLOBAL_*'),reverse=True):
        if p.is_dir() and all((p/'map_cache'/f'{k}.npz').exists() for k in COUNTRIES.values()) and (p/'03_global_source_records_and_audit.csv').exists() and (p/'01_code_dictionary.csv').exists():return p
    raise FileNotFoundError('Successful REE_GLOBAL run directory with map_cache, source records and code dictionary required (not ZIP alone).')
def findcache(folder, geometry):
    found=[]
    for p in folder.glob(('geometry_' if geometry else 'attributes_')+'*'):
        if (p/'snapshot.json').exists():
            s=json.loads((p/'snapshot.json').read_text(encoding='utf-8')); n=(len(s['ids'])+int(p.name.split('_')[-1])-1)//int(p.name.split('_')[-1])
            if len(list(p.glob('batch_*.json.gz')))==n:found.append(p)
    if not found:raise FileNotFoundError(f'Complete geometry cache missing: {folder}')
    return max(found,key=lambda x:(x/'snapshot.json').stat().st_mtime)

def prepare(root,run,out):
    local=root/'GeoCorpus/Rich_Geological_Text_Full'; unit=readcsv(local/'USA_Geological_Units/all_attributes.csv')
    unit['UNITDESC']=unit.UNITDESC.map(clean); tab=unit[unit.UNITDESC.ne('')].groupby('UNIT_LINK').UNITDESC.agg(lambda v:sorted(set(v)))
    lookup={k:v[0] for k,v in tab.items() if len(v)==1}
    # Variant IDs retain the actual polygon-level structured attributes, rather than arbitrarily choosing one variant.
    variants=[]; frames={}; audits=[]
    for c in COUNTRIES:
        f=readcsv(local/f'{c}_Geology/all_attributes.csv'); oid='objectid' if c=='Australia' else 'OBJECTID'; key='geolunitid' if c=='Australia' else 'UNIT_LINK'
        if c=='Australia':
            desc=f.descr.map(clean); attrs=['lithology','repage_uri','yngage_uri','oldage_uri','typename']
        else:
            desc=f.UNIT_LINK.map(lookup).fillna('');attrs=['GENERALIZED_LITH','MAJOR1','MAJOR2','MAJOR3','MINOR1','MINOR2','MINOR3','MINOR4','MINOR5','AGE_MIN','AGE_MAX']
        # Do not include names, state, sources, map codes, or location identifiers as predictors.
        def structrow(r):
            return ' ; '.join(dict.fromkeys(clean(str(r[k]).rsplit('/',1)[-1]) for k in attrs if k in r and clean(r[k])))
        st=f.apply(structrow,axis=1); sc=desc.map(screen); stsc=st.map(screen)
        q=pd.DataFrame({'oid':pd.to_numeric(f[oid],errors='raise').astype(int),'unit':f[key].map(clean),'raw':desc,'text':sc,'structured':stsc})
        q['eligible']=q.unit.ne('')&q.text.str.split().str.len().ge(3)&q.structured.ne('')
        valid=q[q.eligible].copy(); tuples=list(zip(valid.unit,valid.text,valid.structured)); ids={v:i+len(variants) for i,v in enumerate(sorted(set(tuples)))}
        for (u,t,s),i in ids.items():variants.append(dict(vid=i,country=c,unit=u,text=t,structured=s,proxy=proxy(s),text_hash=signature(t)))
        mapping=dict(zip(valid.oid,[ids[v] for v in tuples])); frames[c]=mapping
        audits.append(dict(country=c,polygons=len(q),raw_text_nonempty=int(q.raw.ne('').sum()),modified_text=int(q.raw.ne(q.text).sum()),eligible_polygons=len(valid),variants=len(ids),unique_screened_text=valid.text.nunique()))
    v=pd.DataFrame(variants).sort_values('vid').reset_index(drop=True);assert np.array_equal(v.vid,np.arange(len(v)))
    save(audits,out/'01_text_screening.csv');save(v.groupby(['country','proxy']).size().reset_index(name='variants'),out/'02_weak_proxy_counts.csv')
    # Descriptive audit only: source locality-name mentions do not determine features or eligibility.
    raw_ree=readcsv(run/'03_global_source_records_and_audit.csv'); nameaudit=[]
    for c in COUNTRIES:
        country='United States of America' if c=='USA' else c
        names=sorted({clean(x) for x in raw_ree.loc[raw_ree.country.eq(country),'Name'] if len(clean(x).split())>=2 and len(clean(x))>=10},key=len,reverse=True)
        pat=re.compile(r'(?<!\w)(?:'+'|'.join(re.escape(x) for x in names)+r')(?!\w)',re.I) if names else None
        vv=v[v.country.eq(c)]; matches=vv.text.map(lambda t: bool(pat and pat.search(t)))
        nameaudit.append(dict(country=c,candidate_source_names=len(names),screened_variants=len(vv),variants_with_exact_name_match=int(matches.sum()),note='Descriptive exact-name audit, not proof of leakage; names not used as predictors'))
    save(nameaudit,out/'03a_locality_name_audit.csv')
    # Retain a hash-only provenance manifest for sharing; raw text stays local.
    save(v.drop(columns=['text','structured']),out/'03_variant_manifest.csv')
    return v,frames,local

def build_map(c,run,root,mapping,v,out,cache):
    cp=cache/f'{c}_matches.npz'; old=np.load(run/'map_cache'/f'{COUNTRIES[c]}.npz',allow_pickle=False); arr=old['arr']; x0=float(old['x0']);y1=float(old['y1']);h,w=arr.shape
    yy,xx=np.nonzero(arr); xy=shapely.points(x0+(xx+.5)*PIX,y1-(yy+.5)*PIX)
    folder=root/f'{c}_Geology'; src=findcache(folder,True); snap=json.loads((src/'snapshot.json').read_text(encoding='utf-8')); oid=snap['oid']
    fingerprint=hashlib.sha256((str(old['signature'])+str(src)+str(len(v))+str(sorted(mapping.items()))+''.join(v.text_hash)).encode()).hexdigest()
    if cp.exists():
        data=np.load(cp,allow_pickle=False)
        if str(data['fingerprint'])==fingerprint:assigned=data['assigned'];overlap=int(data['overlap']);info('Using cached rich map',c)
        else:raise ValueError('Rich map cache mismatch; use new cache directory')
    else:
        tree=STRtree(xy);assigned=np.full(len(yy),-1,np.int32);winner=np.full(len(yy),np.iinfo(np.int64).max,np.int64);overlap=0;files=sorted(src.glob('batch_*.json.gz')); bad=0
        for i,p in enumerate(files):
            with gzip.open(p,'rt',encoding='utf-8') as f:batch=json.load(f)['features']
            geoms=[]; vids=[]; obj=[]
            for a in batch:
                d=features(a);k=next((val for name,val in d.items() if name.casefold()==oid.casefold()),None)
                if k is None or int(k) not in mapping or not a.get('geometry'):continue
                try:g=shape(a['geometry'])
                except (ValueError,TypeError,KeyError):bad+=1;continue
                if g.is_empty:continue
                geoms.append(g);vids.append(mapping[int(k)]);obj.append(int(k))
            if geoms:
                gs=gpd.GeoSeries(geoms,crs=4326).to_crs(CR); a=np.asarray(gs.array);a=shapely.make_valid(a); ix=tree.query(a,predicate='intersects')
                if ix.shape[1]:
                    pi,pt=ix; order=np.lexsort((np.asarray(obj)[pi],pt)); pi,pt=pi[order],pt[order]; keep=np.r_[True,pt[1:]!=pt[:-1]]; overlap+=int((~keep).sum()+np.sum(winner[pt[keep]]<np.iinfo(np.int64).max));pi,pt=pi[keep],pt[keep];new=np.asarray(obj)[pi]; ok=new<winner[pt];assigned[pt[ok]]=np.asarray(vids)[pi[ok]];winner[pt[ok]]=new[ok]
            if i%100==0:info(c,'geometry batches',i+1,'/',len(files),'matched pixels',int((assigned>=0).sum()))
        np.savez_compressed(cp,assigned=assigned,fingerprint=np.asarray(fingerprint),overlap=overlap);info(c,'unreadable geometries',bad)
    ok=assigned>=0; assert ok.any(),f'No matched rich map pixels for {c}'
    yr,xr=yy[ok],xx[ok]; vids=assigned[ok]; gl=arr[yr,xr].astype(int)-1; f=CELL//PIX; nw=w//f; nh=h//f; assert w%f==h%f==0
    cell,inv=np.unique((yr//f)*nw+xr//f,return_inverse=True); n=len(cell);area=np.bincount(inv).astype(float)*25
    H=sparse.coo_matrix((np.ones(len(inv),np.float32),(inv,vids)),shape=(n,len(v))).tocsr(); G=sparse.coo_matrix((np.ones(len(inv),np.float32),(inv,gl)),shape=(n,int(arr.max()))).tocsr()
    xycell=np.column_stack([x0+(cell%nw+.5)*CELL,y1-(cell//nw+.5)*CELL]);grid=np.full(nh*nw,-1,np.int32);grid[cell]=np.arange(n)
    comps=[]; gc=[]
    for win in [1,3,7]:
        rr,cc=np.divmod(cell,nw); rows=[];cols=[]
        for dr in range(-(win//2),win//2+1):
            for dc in range(-(win//2),win//2+1):
                r,q=rr+dr,cc+dc; good=(r>=0)&(r<nh)&(q>=0)&(q<nw); a=np.flatnonzero(good);b=grid[r[good]*nw+q[good]];ok2=b>=0;rows.extend(a[ok2]);cols.extend(b[ok2])
        A=sparse.csr_matrix((np.ones(len(rows),np.float32),(rows,cols)),shape=(n,n)); den=np.asarray((A@H).sum(1)).ravel(); A=sparse.diags(1/den).astype(np.float32)@A;comps.append((A@H).tocsr());gc.append((A@G).tocsr())
    # Match occurrence to exact sampled pixel, not nearest rich unit, and retain common support.
    pixelmap=np.full(arr.shape,-1,np.int32);pixelmap[yr,xr]=inv
    audit=dict(country=c,GLiM_pixels=len(yy),common_screened_pixels=len(yr),common_area_km2=float(area.sum()),common_fraction=len(yr)/len(yy),cells=n,overlap_assignments=overlap)
    info(audit)
    return dict(area=area,xy=xycell,H=H,comps=comps,G=gc,origin=(x0,y1),pixelmap=pixelmap,audit=audit)

def load_points(run,maps,out):
    raw=pd.read_csv(run/'03_global_source_records_and_audit.csv',low_memory=False); tr=Transformer.from_crs(4326,CR,always_xy=True); result={};audit=[]
    for c,d in maps.items():
        q=raw[(raw.country==('United States of America' if c=='USA' else c))&raw.valid_coords.eq(True)&raw.boundary_match.eq(True)&~raw.cross_border_group.eq(True)&raw.label.eq('explicit')].copy()
        px,py=tr.transform(q.lon.to_numpy(),q.lat.to_numpy()); x0,y1=d['origin']; rr=np.floor((y1-py)/PIX).astype(int);cc=np.floor((px-x0)/PIX).astype(int);h,w=d['pixelmap'].shape; ok=(rr>=0)&(rr<h)&(cc>=0)&(cc<w);cell=np.full(len(q),-1,int);cell[ok]=d['pixelmap'][rr[ok],cc[ok]];q['cell']=cell
        for policy,sub in [('strict_hardrock',q[q.deposit.isin(['carbonatite','alkaline','other_igneous','other_hardrock'])]),('strict_carbonatite_alkaline',q[q.dep_raw.isin(['carbonatite','carbonatite with residual enrichment','alkaline igneous'])])]:
            p=sub[sub.cell>=0][['group','cell']].drop_duplicates().copy();result[c,policy]=p;audit.append(dict(country=c,target=policy,source_groups=sub.group.nunique(),matched_groups=p.group.nunique(),coverage=p.group.nunique()/max(1,sub.group.nunique())))
    save(audit,out/'05_occurrence_coverage.csv');return result

def encode_models(v,base,out,cache,download):
    from transformers import AutoModel,AutoModelForMaskedLM,AutoTokenizer
    orig=base/'GeoCorpus/models/Canadian_DistilBERT'; run=base/'GeoCorpus/nlp_experiments/mega_regional_dapt'; specs=[('Original',str(orig),None,'mean'),('Generic','distilbert/distilbert-base-uncased',None,'mean')]+[(f'{a}_seed{s}',str(orig),run/f'{a}_seed{s}'/'best_state.pt','mean') for a in ['Asia','NorthAmerica_balanced','AllRegions_balanced'] for s in [42,123]]+[('BGE_M3','BAAI/bge-m3',None,'cls'),('Qwen3','Qwen/Qwen3-Embedding-0.6B',None,'last')]
    txt=v.text.tolist(); st=v.structured.tolist(); result={};audit=[]
    for name,modelid,ck,pool in specs:
        query=['Instruct: Given a geological map-unit description, retrieve its corresponding lithological and age attributes.\nQuery: '+x for x in txt] if pool=='last' else txt
        combined=query+st; unique=list(dict.fromkeys(combined)); rev={s:i for i,s in enumerate(unique)}; index=np.array([rev[s] for s in combined])
        sig=hashlib.sha256(('\n'.join(unique)+modelid+str(ck)+str(ck.stat().st_mtime_ns if ck and ck.exists() else '')+'v1-512').encode()).hexdigest(); path=cache/f'{name}_embedding.npz'
        try:
            if path.exists():
                old=np.load(path,allow_pickle=False); assert str(old['sig'])==sig,'Embedding cache mismatch'; X=old['x'];Y=old['y'];rev_id=str(old['revision']);info('Cached embeddings',name)
            else:
                local=not(download and name in ['BGE_M3','Qwen3']); tok=AutoTokenizer.from_pretrained(modelid,local_files_only=local);tok.padding_side='left' if pool=='last' else 'right'
                if pool=='mean':
                    m=AutoModelForMaskedLM.from_pretrained(modelid,local_files_only=local,**({'use_safetensors':False} if modelid==str(orig) else {}));
                    if ck:m.load_state_dict(torch.load(ck,map_location='cpu',weights_only=True)['state_dict'],strict=True)
                    m=m.base_model
                else:m=AutoModel.from_pretrained(modelid,local_files_only=local,torch_dtype=torch.float16)
                rev_id=str(getattr(m.config,'_commit_hash',None)); m=m.cuda().eval(); vectors=[];batch=8 if pool!='mean' else 16
                with torch.inference_mode():
                    for i in range(0,len(unique),batch):
                        e=tok(unique[i:i+batch],padding=True,truncation=True,max_length=512 if pool!='mean' else 128,return_tensors='pt',return_special_tokens_mask=True);sp=e.pop('special_tokens_mask').cuda();e={k:a.cuda() for k,a in e.items() if k in ['input_ids','attention_mask']};z=m(**e).last_hidden_state.float()
                        if pool=='cls':p=z[:,0]
                        elif pool=='last':p=z[:,-1] # left padding
                        else:
                            mask=(e['attention_mask'].bool()&~sp.bool()).unsqueeze(-1);p=(z*mask).sum(1)/mask.sum(1).clamp(min=1)
                        vectors.append(torch.nn.functional.normalize(p,dim=1).cpu().numpy())
                        if i%1024==0:info(name,i,'/',len(unique))
                A=np.concatenate(vectors)[index].astype(np.float32); X,Y=np.split(A,2);np.savez_compressed(path,sig=np.asarray(sig),x=X,y=Y,revision=np.asarray(rev_id));del m;torch.cuda.empty_cache()
            assert X.shape[0]==Y.shape[0]==len(v) and np.isfinite(X).all() and np.isfinite(Y).all(); result[name]=(X,Y);audit.append(dict(model=name,status='COMPLETE',dimension=X.shape[1],revision=rev_id))
        except Exception as ex:
            m=None; audit.append(dict(model=name,status='FAILED',error=str(ex)));info(name,'FAILED',ex);torch.cuda.empty_cache()
        save(audit,out/'06_model_status.csv')
    return result

# Frozen encoder, shared projection; same pair loss in both methods.
def adapt(X,Y,train,keys,weak,seed,aware):
    torch.manual_seed(seed);rng=np.random.default_rng(seed); dev='cuda' if torch.cuda.is_available() else 'cpu'; d=X.shape[1];m=torch.nn.Linear(d,128,bias=False).to(dev); opt=torch.optim.AdamW(m.parameters(),lr=1e-3,weight_decay=.01); xx=torch.from_numpy(X).to(dev); yy=torch.from_numpy(Y).to(dev); histories=[]
    for ep in range(12):
        order=rng.permutation(train); losslist=[]
        for i in range(0,len(order),128):
            ix=order[i:i+128];
            if len(ix)<2:continue
            a=torch.nn.functional.normalize(m(xx[ix]),dim=1);b=torch.nn.functional.normalize(m(yy[ix]),dim=1);s=a@b.T/.07; p=torch.from_numpy(keys[ix,None]==keys[None,ix]).to(dev); lp=torch.logsumexp(s.masked_fill(~p,-torch.inf),1); loss=(torch.logsumexp(s,1)-lp).mean();
            if aware:
                labels=weak[ix]; known=(labels!=''); pos=(labels[:,None]==labels[None,:])&known[:,None]&known[None,:]&~np.eye(len(ix),dtype=bool); eligible=pos.any(1)&(known.sum()>1)
                if eligible.any():
                    mask=torch.from_numpy(pos[eligible]).to(dev); sim=(a@a.T/.07)[eligible]; denom=torch.from_numpy((known[None,:]&~np.eye(len(ix),dtype=bool))[eligible]).to(dev); loss=loss+.5*(torch.logsumexp(sim.masked_fill(~denom,-torch.inf),1)-torch.logsumexp(sim.masked_fill(~mask,-torch.inf),1)).mean()
            opt.zero_grad();loss.backward();opt.step();losslist.append(float(loss.detach()))
        histories.append(float(np.mean(losslist)))
    with torch.no_grad():a=torch.nn.functional.normalize(m(xx),dim=1).cpu().numpy();b=torch.nn.functional.normalize(m(yy),dim=1).cpu().numpy()
    return a,b,histories

def retrieval(X,Y,ix,keys):
    # Same deduplicated candidate attributes for every model; correct pair comes from source map attributes.
    _,j=np.unique(keys[ix],return_index=True); cand=ix[j]; gold={keys[i]:j for j,i in enumerate(cand)};rr=[]
    for start in range(0,len(ix),128):
        a=ix[start:start+128];s=X[a]@Y[cand].T;t=s[np.arange(len(a)),[gold[keys[i]] for i in a]];rank=1+(s>t[:,None]+1e-7).sum(1)+.5*((np.abs(s-t[:,None])<=1e-7).sum(1)-1);rr.extend(rank)
    r=np.asarray(rr);return dict(queries=len(ix),candidates=len(cand),recall1=float(np.mean(r<=1)),recall10=float(np.mean(r<=10)),mrr=float(np.mean(1/r)))

def lexical_retrieval(texts,structured,train,ix,keys):
    from sklearn.feature_extraction.text import CountVectorizer
    vec=CountVectorizer(ngram_range=(1,1),max_features=30000,token_pattern=r"(?u)\b\w\w+\b")
    vec.fit([texts[i] for i in train]+[structured[i] for i in train]);_,j=np.unique(keys[ix],return_index=True);cand=ix[j];gold={keys[i]:j for j,i in enumerate(cand)}
    D=vec.transform([structured[i] for i in cand]).tocsr().astype(np.float64);Q=vec.transform([texts[i] for i in ix]).tocsr();length=np.asarray(D.sum(1)).ravel();avg=max(length.mean(),1.);df=np.asarray((D>0).sum(0)).ravel();idf=np.log1p((len(cand)-df+.5)/(df+.5));co=D.tocoo();bm=sparse.csr_matrix((idf[co.col]*co.data*2.2/(co.data+1.2*(.25+.75*length[co.row]/avg)),(co.row,co.col)),shape=D.shape);tf=normalize(D.multiply(idf).tocsr());qt=normalize(Q.multiply(idf).tocsr());ranks={'BM25':[],'TFIDF_retrieval':[]}
    for start in range(0,len(ix),128):
        ii=ix[start:start+128];idx=[gold[keys[i]] for i in ii]
        for name,score in [('BM25',(Q[start:start+len(ii)].sign()@bm.T).toarray()),('TFIDF_retrieval',(qt[start:start+len(ii)]@tf.T).toarray())]:
            t=score[np.arange(len(ii)),idx];r=1+(score>t[:,None]+1e-7).sum(1)+.5*((np.abs(score-t[:,None])<=1e-7).sum(1)-1);ranks[name].extend(r)
    return [(name,dict(queries=len(ix),candidates=len(cand),recall1=float(np.mean(np.asarray(r)<=1)),recall10=float(np.mean(np.asarray(r)<=10)),mrr=float(np.mean(1/np.asarray(r))))) for name,r in ranks.items()]

def pca(x,train,n=32):
    n=min(n,len(train)-1,x.shape[1]);assert n>=1; p=PCA(n_components=n,svd_solver='randomized',random_state=42);p.fit(x[train]);return p.transform(x).astype(np.float32)
def textfeat(text,train):
    vec=TfidfVectorizer(ngram_range=(1,2),min_df=2,max_features=20000,sublinear_tf=True);vec.fit([text[i] for i in train]); x=vec.transform(text);sv=TruncatedSVD(n_components=max(1,min(32,x.shape[1]-1,len(train)-1)),random_state=42);sv.fit(x[train]);return sv.transform(x).astype(np.float32)
def pool(comps,V):return np.concatenate([a@V for a in comps],1)/np.sqrt(len(comps))
def area_rank(area,score):
    score=np.round(np.asarray(score,dtype=float),8);o=np.argsort(-score,kind='stable');v=score[o];st=np.r_[0,np.flatnonzero(v[1:]!=v[:-1])+1]; mass=np.add.reduceat(area[o],st);fr=mass/mass.sum();r=np.cumsum(fr);l=r-fr;g=np.empty(len(area),int);g[o]=np.repeat(np.arange(len(st)),np.diff(np.r_[st,len(o)]));return l[g],r[g]
def mass(p,cells):
    p=p[p.cell.isin(cells)].copy();p['weight']=1/p.groupby('group').cell.transform('size');idx={x:i for i,x in enumerate(cells)};p['idx']=p.cell.map(idx);return p,np.bincount(p.idx.to_numpy(int),weights=p.weight,minlength=len(cells))
def fit(X,a,y):
    # Same regularised point-process model for every representation. Background is not verified absence.
    mu=np.average(X,axis=0,weights=a); sd=np.sqrt(np.average((X-mu)**2,axis=0,weights=a));sd=np.maximum(sd,.05);Z=((X-mu)/sd).astype(np.float64);y=y/y.sum();la=np.log(a);lam=.1
    def f(w):
        z=Z@w+la; l=logsumexp(z);return l-y@z+.5*lam*(w@w),Z.T@(np.exp(z-l)-y)+lam*w
    m=minimize(f,np.zeros(Z.shape[1]),jac=True,method='L-BFGS-B',options={'maxiter':180});return (m.x,mu,sd,bool(m.success))
def fit_tree(X,a,y,Z):
    from sklearn.ensemble import HistGradientBoostingClassifier
    rng=np.random.default_rng(42);pos=np.flatnonzero(y>0);bg=rng.choice(len(a),size=3000,replace=True,p=a/a.sum());
    m=HistGradientBoostingClassifier(max_iter=100,max_leaf_nodes=7,min_samples_leaf=20,l2_regularization=1.,learning_rate=.07,early_stopping=False,random_state=42)
    m.fit(np.concatenate([X[pos],X[bg]]),np.r_[np.ones(len(pos)),np.zeros(len(bg))],sample_weight=np.r_[100*y[pos]/y.sum(),np.full(len(bg),100/len(bg))]);return m.decision_function(Z)

def eval_rank(a,score,p,xy):
    l,r=area_rank(a,score);i=p.idx.to_numpy(int);w=p.weight.to_numpy(); q=pd.DataFrame(dict(group=p.group,auc=w*(1-(l[i]+r[i])/2),r20=w*np.clip((.2-l[i])/np.maximum(r[i]-l[i],1e-15),0,1),x=w*xy[i,0],y=w*xy[i,1]));return q.groupby('group').sum().reset_index()
def ci(a,b,seed=42):
    d=a.merge(b,on='group',suffixes=('_a','_b'));delta=(d.r20_a-d.r20_b).to_numpy(); rows=[]
    for km in [100,200,400]:
        keys=np.floor(d[['x_a','y_a']].to_numpy()/(1000*km)).astype(int);_,ix=np.unique(keys,axis=0,return_inverse=True);k=ix.max()+1;s=np.bincount(ix,weights=delta);n=np.bincount(ix);rng=np.random.default_rng(seed);sel=rng.integers(0,k,size=(2000,k));boot=s[sel].sum(1)/n[sel].sum(1);lo,hi=np.quantile(boot,[.025,.975]);rows.append(dict(block_km=km,blocks=k,groups=len(delta),difference=delta.mean(),low=lo,high=hi,limited_blocks=k<5))
    return rows

def experiments(v,maps,points,emb,out):
    # Both countries are already inspected in the earlier global study; this is a new-data extension, not a blind discovery test.
    folds=[]
    for a,b in [('Australia','USA'),('USA','Australia')]:folds.append((a+'_to_'+b,a,b,np.arange(len(maps[a]['area'])),np.arange(len(maps[b]['area'])),'country'))
    for c,d in maps.items():
        xy=d['xy'];mid=np.median(xy,axis=0);quad=(xy[:,0]>=mid[0]).astype(int)+2*(xy[:,1]>=mid[1]).astype(int)
        for k in range(4):
            test=np.flatnonzero(quad==k);other=np.flatnonzero(quad!=k)
            if not len(test) or not len(other):continue
            dist=cKDTree(xy[test]).query(xy[other])[0];train=other[dist>=175000];folds.append((f'{c}_quadrant{k}',c,c,train,test,'blocked'))
    metrics=[];groups=[];intervals=[];nrows=[];hist=[];skips=[];retr=[]; keys=v.structured.map(signature).to_numpy();weak=v.proxy.to_numpy(); hashes=v.text_hash.to_numpy();texts=v.text.tolist();struct=v.structured.tolist()
    for name,a,b,train,test,typ in folds:
        if not len(train):skips.append(dict(fold=name,reason='No buffered training cells'));continue
        A=maps[a]; B=maps[b]; trids=np.unique(A["H"][train].indices);teids=np.unique(B["H"][test].indices); trids=trids[~np.isin(hashes[trids],hashes[teids])]; # no exact text overlap for train-only NLP fitting
        # For within-country context, exclude test-context units too from adaptation.
        testctx=np.unique(B["comps"][-1][test].indices);trids=trids[~np.isin(hashes[trids],hashes[testctx])]
        # One example per text/attribute pair for the adaptation and intrinsic evaluation.
        _,j=np.unique(np.array([hashes[i]+keys[i] for i in trids]),return_index=True);trids=trids[j];_,j=np.unique(np.array([hashes[i]+keys[i] for i in teids]),return_index=True);teids=teids[j];nrows.append(dict(fold=name,kind=typ,train_cells=len(train),test_cells=len(test),train_pairs=len(trids),test_pairs=len(teids)))
        if len(trids)<100 or len(teids)<30:skips.append(dict(fold=name,reason='Insufficient disjoint text pairs'));continue
        for nm,rr in lexical_retrieval(texts,struct,trids,teids,keys):retr.append(dict(fold=name,model=nm,**rr))
        st=textfeat(struct,trids); tf=textfeat(texts,trids); maxg=max(A["G"][0].shape[1],B["G"][0].shape[1]);
        def gp(d,rows):
            return np.concatenate([np.pad(x[rows].toarray(),((0,0),(0,maxg-x.shape[1]))) for x in d["G"]],1).astype(np.float32)/np.sqrt(3)
        # Common GLiM + structured attributes baseline, with identical 32-d text appendage for each encoder.
        ga,gb=gp(A,train),gp(B,test); sa,sb=pool([x[train] for x in A["comps"]],st),pool([x[test] for x in B["comps"]],st);basea,baseb=np.column_stack([ga,sa]),np.column_stack([gb,sb]); mats={'GLiM':None,'GLiM_structured':None}
        def add(n,x):
            u=pool([p[train] for p in A["comps"]],x);w=pool([p[test] for p in B["comps"]],x);mats[n]=(u,w)
        add('structured_TFIDF',tf)
        rule=np.asarray([[bool(re.search(pattern,t,re.I)) for pattern in PROXIES.values()] for t in texts],np.float32);add('structured_rules',rule)
        rng=np.random.default_rng(42);add('structured_random',rng.normal(size=(len(v),32)).astype(np.float32))
        for model,(X,Y) in emb.items():
            add('structured_'+model,pca(X,trids));retr.append(dict(fold=name,model=model,**retrieval(X,Y,teids,keys)))
            if model not in ['BGE_M3','Qwen3']:continue
            # Feasibility gate on source-derived weak labels, never on spatial test performance.
            counts=pd.Series(weak[trids]).value_counts();good=[k for k in PROXIES if counts.get(k,0)>=5]; aware_weak=np.where(np.isin(weak,good),weak,'')
            for seed in [42,123]:
                for aware in [False,True]:
                    tag=f'{model}_{"REEproxy" if aware else "pair"}_seed{seed}'
                    if aware and len(good)<2:skips.append(dict(fold=name,model=tag,reason='Fewer than two weak proxy classes with >=5 train pairs'));continue
                    x,y,h=adapt(X,Y,trids,keys,aware_weak,seed,aware);add('structured_'+tag,pca(x,trids));retr.append(dict(fold=name,model=tag,**retrieval(x,y,teids,keys)));hist.extend(dict(fold=name,model=tag,epoch=i+1,loss=l) for i,l in enumerate(h));info(name,tag,'completed')
        # Fixed target policies and all models; groups cannot span train/test in blocked folds.
        for target in ['strict_hardrock','strict_carbonatite_alkaline']:
            pa=points[a,target];pb=points[b,target];
            if a==b:
                gtest=set(pb.loc[pb.cell.isin(test),'group']);pa=pa[~pa.group.isin(gtest)]
            p1,y=mass(pa,train);p2,_=mass(pb,test)
            if p1.group.nunique()<15 or p2.group.nunique()<10:skips.append(dict(fold=name,target=target,reason='Insufficient groups',train=p1.group.nunique(),test=p2.group.nunique()));continue
            predicted={}; rank_rows=[]
            tree_names=['GLiM_structured','structured_TFIDF','structured_Original','structured_BGE_M3','structured_Qwen3','structured_BGE_M3_pair_seed42','structured_BGE_M3_REEproxy_seed42','structured_Qwen3_pair_seed42','structured_Qwen3_REEproxy_seed42']
            for model in ['uniform']+list(mats)+['tree_'+m for m in tree_names if m in mats]:
                if model=='uniform':score=np.zeros(len(test));ok=True
                else:
                    kind=model.startswith('tree_'); key=model[5:] if kind else model
                    if key=='GLiM':x,z=ga,gb
                    elif key=='GLiM_structured':x,z=basea,baseb
                    else:
                        u0,w0=mats[key];x,z=np.column_stack([basea,u0]),np.column_stack([baseb,w0])
                    if kind:score=fit_tree(x,A['area'][train],y,z);ok=True
                    else:w,mu,sd,ok=fit(x,A['area'][train],y);score=((z-mu)/sd)@w
                g=eval_rank(B['area'][test],score,p2,B['xy'][test]);predicted[model]=g;
                if typ=='country' and target=='strict_hardrock' and model in ['GLiM_structured','structured_TFIDF','structured_Original','structured_BGE_M3','structured_Qwen3','structured_BGE_M3_REEproxy_seed42','structured_Qwen3_REEproxy_seed42']:
                    l0,r0=area_rank(B['area'][test],score);rank_rows.append(pd.DataFrame(dict(fold=name,model=model,x=B['xy'][test,0],y=B['xy'][test,1],area_km2=B['area'][test],area_rank=(l0+r0)/2)))
                metrics.append(dict(fold=name,kind=typ,train_country=a,test_country=b,target=target,model=model,fit_success=ok,groups=len(g),train_groups=p1.group.nunique(),area_km2=float(B['area'][test].sum()),auc=g.auc.mean(),recovery20=g.r20.mean()));groups.extend(g.assign(fold=name,target=target,model=model).to_dict('records'))
            if rank_rows:pd.concat(rank_rows,ignore_index=True).to_csv(out/f'cell_ranks_{name}.csv.gz',index=False,compression='gzip')
            for model,g in predicted.items():
                if model in ['uniform','GLiM_structured']:continue
                refs=(['tree_GLiM_structured','tree_structured_TFIDF'] if model.startswith('tree_') else ['GLiM_structured','structured_TFIDF','structured_rules'])
                if '_REEproxy_seed' in model:refs += [model.replace('_REEproxy_seed','_pair_seed'),model.split('_REEproxy_seed')[0]]
                for ref in dict.fromkeys(refs):
                    if model==ref or ref not in predicted:continue
                    intervals.extend(dict(fold=name,target=target,model=model,reference=ref,**r) for r in ci(g,predicted[ref]))
            info(name,target,pd.DataFrame([r for r in metrics if r['fold']==name and r['target']==target]).sort_values('recovery20',ascending=False)[['model','auc','recovery20','fit_success']].head(8).to_string(index=False))
        for rows,file in [(metrics,'07_spatial_metrics.csv'),(groups,'08_group_contributions.csv'),(intervals,'09_paired_block_intervals.csv'),(retr,'10_intrinsic_attribute_retrieval.csv'),(hist,'11_projection_training.csv'),(nrows,'12_folds.csv'),(skips,'13_skips.csv')]:save(rows,out/file)
    for rows,file in [(metrics,'07_spatial_metrics.csv'),(groups,'08_group_contributions.csv'),(intervals,'09_paired_block_intervals.csv'),(retr,'10_intrinsic_attribute_retrieval.csv'),(hist,'11_projection_training.csv'),(nrows,'12_folds.csv'),(skips,'13_skips.csv')]:save(rows,out/file)
    if metrics:
        M=pd.DataFrame(metrics); M=M[M.fit_success];save(M.groupby(['kind','target','model']).agg(folds=('fold','nunique'),mean_auc=('auc','mean'),mean_recovery20=('recovery20','mean')).reset_index(),out/'14_mean_metrics.csv')
    return sum(r['kind']=='country' and r['target']=='strict_hardrock' and r['model']=='GLiM_structured' and r['fit_success'] for r in metrics)

def main():
    p=argparse.ArgumentParser();p.add_argument('--base',default=r'C:\minerals-vietnam');p.add_argument('--global-run');p.add_argument('--download-models',action='store_true');p.add_argument('--no-embeddings',action='store_true',help='CPU smoke test, not final results');a=p.parse_args();base=Path(a.base);out=base/('REE_RICH_'+datetime.now().strftime('%Y%m%d_%H%M%S'));out.mkdir();cache=base/'GeoCorpus/Rich_Geological_Text_Full/experiment_cache_v1';cache.mkdir(parents=True,exist_ok=True);start=time.time();state='FAILED'
    try:
        run=Path(a.global_run) if a.global_run else findrun(base);info('Global source',run);v,frames,root=prepare(base,run,out);maps={c:build_map(c,run,root,frames[c],v,out,cache) for c in COUNTRIES};save([d['audit'] for d in maps.values()],out/'04_common_area.csv');points=load_points(run,maps,out)
        if not a.no_embeddings:assert torch.cuda.is_available(),'CUDA unavailable';info('GPU',torch.cuda.get_device_name(0));emb=encode_models(v,base,out,cache,a.download_models)
        else:emb={}
        from threadpoolctl import threadpool_limits
        with threadpool_limits(limits=4):nprimary=experiments(v,maps,points,emb,out)
        state='COMPLETE' if not a.no_embeddings and len(emb)==10 and nprimary==2 else 'PARTIAL_OR_DIAGNOSTIC'
    except Exception:
        (out/'error.txt').write_text(traceback.format_exc(),encoding='utf-8');raise
    finally:
        (out/'00_run.json').write_text(json.dumps(dict(status=state,elapsed_seconds=time.time()-start,grid_km=25,pixel_km=5,windows_km=[25,75,175],source_dois=['10.26186/74619','10.5066/F7WH2N65','10.5066/F7DR2TN4'],primary='bidirectional cross-country strict hardrock on matched screened-text support; recovery20; compare against GLiM+structured',limitations='Weak source-attribute proxy labels, not human mineral-system judgements. No independent new occurrence inventory. Exact text dedup only; potential named-locality leakage and shared source text remain. Both countries examined previously. Source rights and source-dependent categories require review. Model pooling lengths differ by architecture. No raw text redistributed.'),indent=2),encoding='utf-8');shutil.copy2(__file__,out/'ree_rich_text_experiment.py');archive=shutil.make_archive(str(out),'zip',out);info('RESULTS ZIP',archive)

# ---- GeoREE completion extension, fixed settings, no new model downloads ----
# Original functions above are retained to reproduce map/embedding caches.
CONCEPTS = {
 'carbonatite': (r'\bcarbonatit\w*\b|\bfeniti[sz]\w*\b', 'carbonate-dominated magmatic intrusion with calcite and dolomite, metasomatic alteration of surrounding rocks, mantle-derived magma'),
 'alkaline': (r'\b(?:peralkalin\w*|alkalin\w*|syenit\w*|nepheline)\b', 'alkali-rich intrusive igneous system, feldspathoids, magmatic differentiation and enrichment of incompatible elements'),
 'weathering': (r'\b(?:ion[ -]adsorp\w*|regolith\w*|laterit\w*|saprolit\w*|weather\w*)\b', 'chemical breakdown of parent granite, clay-rich residual soil and mobilisation and retention of dissolved elements'),
 'placer': (r'\b(?:paleo?placer\w*|placer\w*|heavy[ -]mineral sands?|alluv\w*|fluvial)\b', 'mechanical sorting and accumulation of dense resistant mineral grains in river or coastal sediment'),
}
CONCEPT_SOURCE = ['https://doi.org/10.3133/sir20105070J','https://pubs.usgs.gov/publication/pp1802O']
ALLCUES = re.compile('|'.join('(?:'+p+')' for p,_ in CONCEPTS.values()),re.I)

def locality_patterns(run):
    raw=readcsv(run/'03_global_source_records_and_audit.csv'); pats={}
    for c in COUNTRIES:
        country='United States of America' if c=='USA' else c
        names=sorted({clean(x) for x in raw.loc[raw.country.eq(country),'Name'] if len(clean(x).split())>=2 and len(clean(x))>=10},key=len,reverse=True)
        pats[c]=re.compile(r'(?<!\w)(?:'+'|'.join(re.escape(x) for x in names)+r')(?!\w)',re.I) if names else None
    return pats

def article_data(base, pats, out, private, v):
    # Exact earlier acquisition, no retrieval or changed MLM gate.
    folder=base/'REE_FINAL_20261202_141104'; file=folder/'private/articles.json'
    if not file.exists():
        info('Private literature cache unavailable; concept training skipped:',file)
        save([dict(status='SKIPPED',reason=str(file))],out/'20_literature_status.csv');return [],[]
    arts=json.loads(file.read_text(encoding='utf-8')); seen=set(); rows=[]; reject=[]
    # Labels derived from unique concept cues in abstract, not from spatial occurrence labels.
    # Test articles are the original 2026 collection; validation untouched for training.
    for a in arts:
        doi=str(a.get('doi','')).lower().strip(); split=a.get('split'); domain=a.get('domain'); raw=clean(a.get('abstract'));title=clean(a.get('title'))
        if not doi or doi in seen or split not in ['train','test'] or (split=='train' and domain!='ree') or (split=='test' and domain!='test'):continue
        seen.add(doi)
        if split=='train':
            lic=str(a.get('licence','')).lower()
            if lic not in ['cc-by','cc0'] and not re.search(r'creativecommons\.org/(?:licenses/by/|publicdomain/zero/)',lic):continue
            if any(p and p.search(title+' '+raw) for p in pats.values()):
                reject.append(dict(doi=doi,reason='Candidate known locality mention'));continue
        hits=[k for k,(p,_) in CONCEPTS.items() if re.search(p,raw,re.I)]
        # Single-label subset: multi-system and no-cue articles are not forced into a class.
        if len(hits)!=1:continue
        masked=ALLCUES.sub(' ',raw);masked=DIRECT.sub(' ',masked)
        for p in pats.values():
            if p:masked=p.sub(' ',masked)
        masked=clean(masked)
        if len(masked.split())<30:continue
        rows.append(dict(doi=doi,split=split,label=hits[0],text=masked,raw=raw,title=title,licence=a.get('licence',''),year=a.get('year','')))
    # Remove train abstracts sharing any 12-word string with test or map text.
    def shingles(s):
        w=re.findall(r'[^\W\d_]+',s.casefold());return set(zip(*(w[i:] for i in range(12)))) if len(w)>=12 else set()
    test_sh=set()
    for r in rows:
        if r['split']=='test':test_sh.update(shingles(r['raw']))
    map_sh=set()
    for t in set(v.text)|set(v.structured):map_sh.update(shingles(t))
    kept=[]; train_sh=set()
    for r in rows:
        if r['split']=='train':
            sh=shingles(r['raw'])
            if sh & test_sh or sh & train_sh or sh & map_sh:reject.append(dict(doi=r['doi'],reason='12-word overlap'));continue
            train_sh.update(sh)
        kept.append(r)
    counts=pd.DataFrame([{k:r[k] for k in ['doi','split','label']} for r in kept],columns=['doi','split','label'])
    if not counts.empty:save(counts.groupby(['split','label']).size().reset_index(name='articles'),out/'21_concept_counts.csv')
    good=[k for k in CONCEPTS if sum(r['split']=='train' and r['label']==k for r in kept)>=5]
    train=[r for r in kept if r['split']=='train' and r['label'] in good]; test=[r for r in kept if r['split']=='test' and r['label'] in good]
    save([{k:r[k] for k in ['doi','split','label','licence','year']}|{'hash':signature(r['text']),'words':len(r['text'].split())} for r in kept],out/'22_concept_manifest.csv');save(reject,out/'23_concept_exclusions.csv')
    # Human review is local, never use weak labels as independent gold.
    review=[dict(doi=r['doi'],passage=r['text'],expert_label='',evidence_span='',ambiguous='',notes='') for r in test]
    save(review,private/'expert_review_blinded.csv')
    save([dict(status='READY' if len(good)>=2 and len(test)>=10 else 'DATA_GATE_NOT_MET',classes=';'.join(good),train_articles=len(train),test_articles=len(test),note='Weak labels from abstract cues; cue-masked inputs; no expert labels; earlier MLM gate unchanged')],out/'20_literature_status.csv')
    info('Concept data:',len(train),'train',len(test),'test',good)
    return (train,test) if len(good)>=2 and len(test)>=10 else ([],[])

def extra_embeddings(name, texts, anchors):
    from transformers import AutoTokenizer,AutoModel
    ident={'BGE_M3':'BAAI/bge-m3','Qwen3':'Qwen/Qwen3-Embedding-0.6B'}[name]; q=name=='Qwen3'
    tok=AutoTokenizer.from_pretrained(ident,local_files_only=True);tok.padding_side='left' if q else 'right'
    # Use same query instruction as cached map embeddings for comparability.
    queries=['Instruct: Given a geological map-unit description, retrieve its corresponding lithological and age attributes.\nQuery: '+x for x in texts] if q else texts
    model=AutoModel.from_pretrained(ident,local_files_only=True,dtype=torch.float16).cuda().eval(); vec=[]
    with torch.inference_mode():
        for i in range(0,len(queries)+len(anchors),8):
            e=tok((queries+anchors)[i:i+8],padding=True,truncation=True,max_length=512,return_tensors='pt');e={k:v.cuda() for k,v in e.items() if k in ['input_ids','attention_mask']};z=model(**e).last_hidden_state.float();vec.append(torch.nn.functional.normalize(z[:,-1] if q else z[:,0],dim=1).cpu().numpy())
    del model;torch.cuda.empty_cache(); V=np.concatenate(vec).astype(np.float32);return V[:len(texts)],V[len(texts):]

def anchored_adapt(X,Y,train,keys,seed,mode,articles=None,anchor=None,labels=None):
    # Same initialisation and pair batches across modes; extra losses pre-fixed.
    torch.manual_seed(seed);rng=np.random.default_rng(seed);arng=np.random.default_rng(seed+1000);dev='cuda' if torch.cuda.is_available() else 'cpu';F=torch.nn.functional
    m=torch.nn.Linear(X.shape[1],128,bias=False).to(dev);opt=torch.optim.AdamW(m.parameters(),lr=1e-3,weight_decay=.01);xx=torch.from_numpy(X).to(dev);yy=torch.from_numpy(Y).to(dev);hist=[]
    if articles is not None:ax=torch.from_numpy(articles).to(dev);cx=torch.from_numpy(anchor).to(dev);lab=torch.from_numpy(labels).long().to(dev)
    for ep in range(12):
        losslist=[];order=rng.permutation(train)
        for i in range(0,len(order),128):
            ix=order[i:i+128]
            if len(ix)<2:continue
            a=F.normalize(m(xx[ix]),dim=1);b=F.normalize(m(yy[ix]),dim=1);s=a@b.T/.07;pos=torch.from_numpy(keys[ix,None]==keys[None,ix]).to(dev);loss=(torch.logsumexp(s,1)-torch.logsumexp(s.masked_fill(~pos,-torch.inf),1)).mean()
            if mode in ['anchor','concept']:
                # Preserve geometry of frozen embeddings to reduce source-specific distortion.
                loss=loss+1.0*F.mse_loss(a@a.T,xx[ix]@xx[ix].T)+1.0*F.mse_loss(b@b.T,yy[ix]@yy[ix].T)
            if mode=='concept':
                chosen=arng.choice(np.unique(labels),size=32,replace=True);sel=np.asarray([arng.choice(np.flatnonzero(labels==k)) for k in chosen]);p=F.normalize(m(ax[sel]),dim=1);c=F.normalize(m(cx),dim=1);loss=loss+.5*F.cross_entropy(p@c.T/.07,lab[sel])
            opt.zero_grad();loss.backward();opt.step();losslist.append(float(loss.detach()))
        hist.append(float(np.mean(losslist)))
    def project(z):
        with torch.no_grad():return F.normalize(m(torch.from_numpy(z).to(dev)),dim=1).cpu().numpy()
    return project(X),project(Y),hist,project

def concept_eval(scores,labels,classes,rows,fold,model,output):
    pred=np.argmax(scores,axis=1);order=np.argsort(-scores,axis=1);rank=np.argmax(order==labels[:,None],axis=1)+1
    for i,r in enumerate(rows):output.append(dict(fold=fold,model=model,doi=r['doi'],gold=classes[labels[i]],prediction=classes[pred[i]],correct=int(pred[i]==labels[i]),rr=1/float(rank[i])))

# Reuse old map cache with a stricter common footprint, without modifying original files.
def screened_maps(base,run,out,cache,v,frames,root,maps,pats):
    bad=np.zeros(len(v),bool)
    for c,p in pats.items():
        if p:
            ids=v.index[v.country.eq(c)];bad[ids]=[bool(p.search(v.text[i]+' '+v.structured[i])) for i in ids]
    save(v.loc[bad,['vid','country','unit','text_hash']],out/'24_excluded_locality_variants.csv')
    strict=out/'_local_screen_cache';strict.mkdir()
    for c in COUNTRIES:
        with np.load(cache/f'{c}_matches.npz',allow_pickle=False) as old:
            obj={k:old[k] for k in old.files};a=obj['assigned'].copy();ok=a>=0;flag=ok.copy();flag[ok]=bad[a[ok]];a[flag]=-1;obj['assigned']=a
        np.savez_compressed(strict/f'{c}_matches.npz',**obj)
    result={c:build_map(c,run,root,frames[c],v,out,strict) for c in COUNTRIES};shutil.rmtree(strict)
    save([d['audit'] for d in result.values()],out/'25_strict_common_area.csv');return result

# Fixed fold and target evaluation; all trained seeds are carried into nonlinear spatial tests.
def extension(v,maps,points,emb,lit,out,policy):
    folds=[]
    for a,b in [('Australia','USA'),('USA','Australia')]:folds.append((a+'_to_'+b,a,b,np.arange(len(maps[a]['area'])),np.arange(len(maps[b]['area'])),'country'))
    for c,d in maps.items():
        xy=d['xy'];mid=np.median(xy,axis=0);quad=(xy[:,0]>=mid[0]).astype(int)+2*(xy[:,1]>=mid[1]).astype(int)
        for k in range(4):
            te=np.flatnonzero(quad==k);ot=np.flatnonzero(quad!=k)
            if len(te) and len(ot):folds.append((f'{c}_quadrant{k}',c,c,ot[cKDTree(xy[te]).query(xy[ot])[0]>=175000],te,'blocked'))
    metrics=[];groups=[];intervals=[];retr=[];hist=[];cp=[];skips=[]; foldrows=[]; keys=v.structured.map(signature).to_numpy();hashes=v.text_hash.to_numpy();texts=v.text.tolist();struct=v.structured.tolist()
    for name,a,b,tr,te,typ in folds:
        if not len(tr):continue
        A,B=maps[a],maps[b];trids=np.unique(A['H'][tr].indices);teids=np.unique(B['H'][te].indices);testctx=np.unique(B['comps'][-1][te].indices);trids=trids[~np.isin(hashes[trids],hashes[testctx])]
        # Stronger same-unit exclusion in within-country learning. Spatial labels are still separated geographically.
        if a==b:trids=trids[~np.isin(v.unit.to_numpy()[trids],v.unit.to_numpy()[testctx])]
        for istrain in [True,False]:
            ix=trids if istrain else teids;_,j=np.unique(np.array([hashes[i]+keys[i] for i in ix]),return_index=True)
            if istrain:trids=ix[j]
            else:teids=ix[j]
        foldrows.append(dict(fold=name,kind=typ,train_cells=len(tr),test_cells=len(te),train_pairs=len(trids),test_pairs=len(teids)))
        if len(trids)<100 or len(teids)<30:skips.append(dict(fold=name,reason='Insufficient pairs'));continue
        maxg=max(A['G'][0].shape[1],B['G'][0].shape[1]);gp=lambda d,r:np.concatenate([np.pad(x[r].toarray(),((0,0),(0,maxg-x.shape[1]))) for x in d['G']],1).astype(np.float32)/np.sqrt(3)
        ga,gb=gp(A,tr),gp(B,te);st=textfeat(struct,trids);pa=[x[tr] for x in A['comps']];pb=[x[te] for x in B['comps']];basea=np.column_stack([ga,pool(pa,st)]);baseb=np.column_stack([gb,pool(pb,st)]); mats={'GLiM':(ga,gb),'GLiM_structured':(basea,baseb)}
        def add(tag,x):mats[tag]=(np.column_stack([basea,pool(pa,x)]),np.column_stack([baseb,pool(pb,x)]))
        add('TFIDF',textfeat(texts,trids));add('rules',np.asarray([[bool(re.search(p,t,re.I)) for p,_ in CONCEPTS.values()] for t in texts],np.float32));add('random',np.random.default_rng(42).normal(size=(len(v),32)).astype(np.float32))
        for nm,rr in lexical_retrieval(texts,struct,trids,teids,keys):retr.append(dict(fold=name,model=nm,**rr))
        for nm,(X,Y) in emb.items():
            add(nm,pca(X,trids));retr.append(dict(fold=name,model=nm,**retrieval(X,Y,teids,keys)))
            if nm not in ['BGE_M3','Qwen3']:continue
            L=lit.get(nm);modes=['pair','anchor']+(['concept'] if L is not None else [])
            if L:
                lx,anc,labels,tx,tl,classes,trows=L;concept_eval(tx@anc.T,tl,classes,trows,name,nm+'_frozen',cp);add(nm+'_frozen_concepts',X@anc.T)
            for seed in [42,123]:
                for mode in modes:
                    tag=f'{nm}_{mode}_seed{seed}'
                    x,y,h,proj=anchored_adapt(X,Y,trids,keys,seed,mode,*(L[:3] if L is not None else (None,None,None)))
                    add(tag,pca(x,trids));retr.append(dict(fold=name,model=tag,**retrieval(x,y,teids,keys)));hist.extend(dict(fold=name,model=tag,epoch=i+1,loss=l) for i,l in enumerate(h))
                    if L:
                        ancproj=proj(anc);concept_eval(proj(tx)@ancproj.T,tl,classes,trows,name,tag,cp)
                        if mode=='concept':add(tag+'_scores',x@ancproj.T)
                    info(policy,name,tag,'completed')
        for target in ['strict_hardrock','strict_carbonatite_alkaline']:
            p1=points[a,target];p2=points[b,target]
            if a==b:p1=p1[~p1.group.isin(p2.loc[p2.cell.isin(te),'group'])]
            p1,y=mass(p1,tr);p2,_=mass(p2,te)
            if p1.group.nunique()<15 or p2.group.nunique()<10:skips.append(dict(fold=name,target=target,reason='Insufficient groups',train=p1.group.nunique(),test=p2.group.nunique()));continue
            pred={}
            for tag,(x,z) in mats.items():
                # Fixed nonlinear model for all representations; no test-driven model/seed selection.
                score=fit_tree(x,A['area'][tr],y,z);pred[tag]=eval_rank(B['area'][te],score,p2,B['xy'][te])
            pred['uniform']=eval_rank(B['area'][te],np.zeros(len(te)),p2,B['xy'][te])
            for tag,g in pred.items():
                metrics.append(dict(fold=name,kind=typ,target=target,model=tag,groups=len(g),train_groups=p1.group.nunique(),area_km2=B['area'][te].sum(),auc=g.auc.mean(),recovery20=g.r20.mean()))
                groups.extend(g.assign(fold=name,target=target,model=tag).to_dict('records'))
                refs=['GLiM_structured','TFIDF']
                if '_seed' in tag:
                    nm=tag.split('_pair_seed')[0].split('_anchor_seed')[0].split('_concept_seed')[0];refs.append(nm)
                    if '_concept_seed' in tag:refs.extend([tag.replace('_concept_seed','_anchor_seed').replace('_scores',''),tag.replace('_concept_seed','_pair_seed').replace('_scores','')])
                    elif '_anchor_seed' in tag:refs.append(tag.replace('_anchor_seed','_pair_seed'))
                for ref in set(refs):
                    if ref!=tag and ref in pred:intervals.extend(dict(fold=name,target=target,model=tag,reference=ref,**r) for r in ci(g,pred[ref]))
            info(policy,name,target,'completed',len(pred),'models')
        for r,f in [(metrics,'spatial'),(groups,'groups'),(intervals,'intervals'),(retr,'retrieval'),(hist,'training'),(cp,'concept_predictions'),(skips,'skips'),(foldrows,'folds')]:save(r,out/f'{policy}_{f}.csv')
    if metrics:
        d=pd.DataFrame(metrics);d['condition']=d.model.str.replace(r'_seed(?:42|123)','',regex=True);d=d.groupby(['kind','target','fold','condition']).agg(auc=('auc','mean'),recovery20=('recovery20','mean'),seeds=('model','nunique')).reset_index();save(d,out/f'{policy}_fold_means.csv');save(d.groupby(['kind','target','condition']).agg(folds=('fold','nunique'),mean_auc=('auc','mean'),mean_recovery20=('recovery20','mean')).reset_index(),out/f'{policy}_summary.csv')
    if groups:
        g=pd.DataFrame(groups);g['condition']=g.model.str.replace(r'_seed(?:42|123)','',regex=True); pooled=g.groupby(['fold','target','condition','group'],as_index=False).agg(auc=('auc','mean'),r20=('r20','mean'),x=('x','mean'),y=('y','mean'),seeds=('model','nunique'));save(pooled,out/f'{policy}_seedmean_groups.csv')
        diffs=[]
        for (fold,target),d in pooled.groupby(['fold','target']):
            by={k:t for k,t in d.groupby('condition')};
            for k,t in by.items():
                if not any(x in k for x in ['_pair','_anchor','_concept']):continue
                encoder=k.split('_pair')[0].split('_anchor')[0].split('_concept')[0]
                refs=['GLiM_structured','TFIDF',encoder,encoder+'_pair',encoder+'_anchor']
                for ref in refs:
                    if ref!=k and ref in by:
                        assert set(t.group)==set(by[ref].group)
                        diffs.extend(dict(fold=fold,target=target,model=k,reference=ref,**r) for r in ci(t,by[ref]))
        save(diffs,out/f'{policy}_seedmean_block_intervals.csv')
    if cp:
        d=pd.DataFrame(cp);s=d.groupby(['fold','model']).agg(accuracy=('correct','mean'),mrr=('rr','mean'),articles=('doi','nunique')).reset_index();macro=d.groupby(['fold','model','gold']).correct.mean().groupby(['fold','model']).mean().rename('macro_accuracy').reset_index();save(s.merge(macro),out/f'{policy}_concept_summary.csv')
    return len(metrics)

def finish_main():
    p=argparse.ArgumentParser();p.add_argument('--base',default=r'C:\minerals-vietnam');a=p.parse_args();base=Path(a.base);out=base/('GEOREE_COMPLETE_'+datetime.now().strftime('%Y%m%d_%H%M%S'));out.mkdir();private=out/'private';private.mkdir();start=time.time();status='FAILED';counts={};lit={}
    try:
        run=findrun(base);cache=base/'GeoCorpus/Rich_Geological_Text_Full/experiment_cache_v1';v,frames,root=prepare(base,run,out);maps={c:build_map(c,run,root,frames[c],v,out,cache) for c in COUNTRIES};points=load_points(run,maps,out);emb=encode_models(v,base,out,cache,False);assert len(emb)==10,'Expected all ten cached models; inspect 06_model_status.csv';pats=locality_patterns(run)
        tr,te=article_data(base,pats,out,private,v)
        if tr and te:
            classes=[k for k in CONCEPTS if any(r['label']==k for r in tr)];labels=np.array([classes.index(r['label']) for r in tr]);tl=np.array([classes.index(r['label']) for r in te]);anchors=[CONCEPTS[k][1] for k in classes]
            from sklearn.linear_model import LogisticRegression
            vec=TfidfVectorizer(ngram_range=(1,2),max_features=20000,sublinear_tf=True);trmat=vec.fit_transform([r['text'] for r in tr]);temat=vec.transform([r['text'] for r in te]);clf=LogisticRegression(C=1.0,class_weight='balanced',max_iter=1000,random_state=42).fit(trmat,labels);probs=clf.predict_proba(temat);baseline=[];concept_eval(probs,tl,classes,te,'article_only','TFIDF_logistic',baseline);freq=np.bincount(labels,minlength=len(classes));concept_eval(np.tile(freq,(len(te),1)),tl,classes,te,'article_only','training_frequency',baseline);save(baseline,out/'27_concept_baseline_predictions.csv'); bd=pd.DataFrame(baseline); bs=bd.groupby('model').agg(accuracy=('correct','mean'),mrr=('rr','mean'),articles=('doi','nunique')).reset_index();bm=bd.groupby(['model','gold']).correct.mean().groupby('model').mean().rename('macro_accuracy').reset_index();save(bs.merge(bm),out/'28_concept_baseline_summary.csv')
            for nm in ['BGE_M3','Qwen3']:
                try:
                    V,C=extra_embeddings(nm,[r['text'] for r in tr+te],anchors);lit[nm]=(V[:len(tr)],C,labels,V[len(tr):],tl,classes,te)
                except Exception as e:info('Concept encoding failed',nm,e);(out/f'{nm}_concept_error.txt').write_text(traceback.format_exc(),encoding='utf-8')
        (out/'concept_taxonomy.json').write_text(json.dumps(dict(concepts=CONCEPTS,sources=CONCEPT_SOURCE,description='Illustrative author-defined weak concept cues, not validated deposit labels'),indent=2),encoding='utf-8')
        from threadpoolctl import threadpool_limits
        with threadpool_limits(limits=4):
            counts['original']=extension(v,maps,points,emb,lit,out,'original')
            strict=screened_maps(base,run,out,cache,v,frames,root,maps,pats);(out/'05_occurrence_coverage.csv').rename(out/'05_original_occurrence_coverage.csv');strictpoints=load_points(run,strict,out);(out/'05_occurrence_coverage.csv').rename(out/'26_strict_occurrence_coverage.csv');counts['strict']=extension(v,strict,strictpoints,emb,lit,out,'strict')
        (out/'README.txt').write_text('Primary follow-up: equal weighting of the two cross-country strict_hardrock folds, recovery within 20% of common screened area; report both seeds, their mean and paired 100/200/400 km group-block intervals. Compare concept-aware against anchor-preserving and ordinary pair objectives, frozen encoder, TF-IDF, and structured geology. Other targets and buffered folds exploratory. Original support is not a numerical replication: same-unit exclusion is stricter. Strict locality exclusion is a sensitivity analysis, not a new independent test. Concept test labels are weak single-system cue labels from held-out articles with cues masked. The local expert-review CSV is excluded from ZIP; no independently validated relationship benchmark is claimed. All models are frozen encoders with trained projections, not full foundation-model fine-tuning. Training thresholds are pragmatic, not a power calculation. Report skipped classes/runs and all results; no post-test selection.',encoding='utf-8')
        status='COMPLETE' if all(counts.values()) else 'PARTIAL'
    except Exception:
        (out/'error.txt').write_text(traceback.format_exc(),encoding='utf-8');raise
    finally:
        (out/'00_completion.json').write_text(json.dumps(dict(status=status,elapsed_seconds=time.time()-start,spatial_rows=counts,concept_models=list(lit),limitations='Exploratory follow-up on previously examined countries. Weak abstract-cue labels are not independent expert judgements; test articles previously used for a different mineral benchmark; no guarantee of upstream or paraphrase overlap. Original MLM data gate unchanged. Strict footprint excludes known-name matches, not proof of leakage. No new occurrence labels. Frozen encoder projection only. Both seeds reported, not selected.'),indent=2),encoding='utf-8');shutil.copy2(__file__,out/'executed.py')
        archive=base/(out.name+'.zip')
        with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as z:
            for f in sorted(out.iterdir()):
                if f.is_file():z.write(f,f.name)
        info('RESULTS ZIP',archive,'STATUS',status)

if __name__=='__main__':finish_main()
