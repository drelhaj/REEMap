"""Controlled GLiM attribute-embedding transfer; run on local Windows PC.
No Mindat locality text or occurrence attributes used as predictors.
GLiM decoding: Hartmann & Moosdorf (2012), Table A2, doi:10.1029/2012GC004370.
"""
import torch  # must precede NumPy/pandas on this Windows setup
import argparse, json, shutil, time, re
from datetime import datetime
from pathlib import Path
import numpy as np
import pandas as pd
import geopandas as gpd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize
from scipy.optimize import minimize
from scipy.special import logsumexp
from scipy.sparse import csr_matrix
P=argparse.ArgumentParser(); P.add_argument('--root',default=r'C:\minerals-vietnam'); P.add_argument('--no-bert',action='store_true'); args=P.parse_args()
R=Path(args.root); PRO=R/'GeoCorpus/processed'; RUN=R/'GeoCorpus/nlp_experiments/mega_regional_dapt'; ORIG=R/'GeoCorpus/models/Canadian_DistilBERT'
OUT=R/('REE_spatial_integration_'+datetime.now().strftime('%Y%m%d_%H%M%S')); OUT.mkdir(); start=time.time()
CORE=['China','Kazakhstan','Mongolia']; COUNTRIES=CORE+['India','Vietnam']
D1=dict(zip('su ss py sm sc ev va vi vb pa pi pb mt wb ig nd'.split(),['unconsolidated sediments','siliciclastic sedimentary rocks','pyroclastic rocks','mixed sedimentary rocks','carbonate sedimentary rocks','evaporites','acid volcanic rocks','intermediate volcanic rocks','basic volcanic rocks','acid plutonic rocks','intermediate plutonic rocks','basic plutonic rocks','metamorphic rocks','water bodies','ice and glaciers','no data']))
D2=dict(zip('ad ds lo la or mx sh ss am gr pu py'.split(),['alluvial deposits','dune sands','loess','laterites','organic sediment','mixed grain size','fine grained','coarse grained','mafic metamorphic rocks mentioned','greenstone mentioned','pure carbonate','pyroclastic rocks mentioned']))
D3=dict(zip('bs cl ch fe ph pt gl mt ev vr pr sr su we'.split(),['black shale mentioned','fossil plant organic material mentioned','chert mentioned','iron minerals mentioned','phosphorus rich minerals mentioned','pyrite mentioned','glacial influence mentioned','metamorphic influence mentioned','subordinate evaporites mentioned','subordinate volcanic rocks mentioned','subordinate plutonic rocks mentioned','subordinate sedimentary rocks mentioned','subordinate unconsolidated sediments mentioned','intensive weathering mentioned']))
D2['__']='second level not specified';D3['__']='third level not specified'
def save(x,n): pd.DataFrame(x).to_csv(OUT/n,index=False,encoding='utf-8-sig')
def log(x): print(x,flush=True)
def decode(code): return '. '.join([D1[code[:2]],D2[code[2:4]],D3[code[4:6]]])+'.'
def label(s): return 'explicit' if 'REE' in {re.sub(r'\s+','',x).upper() for x in re.split('[,;]',str(s))} else 'other'
hard=pd.read_csv(PRO/'Asia_HardRock_REE.csv',low_memory=False); cc='Country_clean' if 'Country_clean' in hard else 'Country';hard['country']=hard[cc].astype(str).str.strip();hard['group']=hard['proximity_group'].astype(str);hard['policy']=hard.Commods.map(label)
assert hard.proximity_group.notna().all()
allareas=[];matches=[];coverage=[]
for country in COUNTRIES:
    g=gpd.read_file(PRO/f'{country}_GLiM.gpkg',layer='geology'); assert g.crs is not None
    g=g[g.geometry.notna() & ~g.geometry.is_empty].copy();g['code']=g.Litho.fillna('').astype(str).str.lower().str.strip();g['broad']=g.xx.fillna('').astype(str).str.lower().str.strip()
    valid=g.code.map(lambda s: len(s)==6 and s[:2] in D1 and s[2:4] in D2 and s[4:6] in D3)&(g.code.str[:2]==g.broad)&~g.broad.isin(['wb','ig','nd'])
    # Same terrestrial, decodable domain for ALL methods. Explicit coverage audit.
    areas=g.to_crs(6933).geometry.area.to_numpy()/1e6; g['area']=areas
    valid &= np.isfinite(areas)&(areas>0)
    save(g.loc[~valid,['code','broad','area']].groupby(['code','broad'],dropna=False).agg(polygons=('area','size'),area_km2=('area','sum')).reset_index(),f'excluded_codes_{country}.csv')
    gg=g.loc[valid].copy(); a=gg.groupby('code').area.sum().reset_index().assign(country=country);allareas.append(a)
    p=hard[hard.country==country].copy(); lat=pd.to_numeric(p.Latitude,errors='coerce'); lon=pd.to_numeric(p.Longitude,errors='coerce'); good=lat.between(-90,90)&lon.between(-180,180)&~((lat==0)&(lon==0));p=p[good].copy();p=gpd.GeoDataFrame(p,geometry=gpd.points_from_xy(lon[good],lat[good]),crs=4326).to_crs(g.crs)
    j=gpd.sjoin(p[['country','group','policy','geometry']],gg[['code','geometry']],how='left',predicate='intersects');matches.append(pd.DataFrame(j.drop(columns='geometry')))
    coverage.append(dict(country=country,all_area_km2=float(np.nansum(areas)),eligible_area_km2=float(gg.area.sum()),all_polygons=len(g),eligible_polygons=len(gg),groups_valid_coordinates=p.group.nunique(),matched_groups=j.dropna(subset=['code']).group.nunique())); log(coverage[-1])
A=pd.concat(allareas,ignore_index=True);J=pd.concat(matches,ignore_index=True);save(A,'01_area_by_code.csv');save(J,'02_group_matches.csv');save(coverage,'03_coverage.csv'); codes=sorted(A.code.unique()); lookup={c:i for i,c in enumerate(codes)}; texts=[decode(c) for c in codes];save([dict(code=c,description=t) for c,t in zip(codes,texts)],'04_decoded_GLIM.csv')
def onehot(parts):
    cols=sorted(set(v for row in parts for v in row)); ix={v:i for i,v in enumerate(cols)}; x=np.zeros((len(parts),len(cols))); 
    for i,row in enumerate(parts):
        for v in row:x[i,ix[v]]=1
    return normalize(x)
# Controlled feature families. Feature vocabulary uses the published map only, no labels.
feat={'broad_onehot':onehot([['xx='+c[:2]] for c in codes]),'full_code_onehot':np.eye(len(codes)),'hierarchical_onehot':onehot([['xx='+c[:2],'yy='+c[2:4],'zz='+c[4:6]] for c in codes])}
feat['tfidf']=TfidfVectorizer(ngram_range=(1,2),sublinear_tf=True).fit_transform(texts).toarray() # fixed unsupervised map vocabulary across all countries (transductive covariates, no labels)
if not args.no_bert:
    from transformers import AutoTokenizer, AutoModelForMaskedLM
    assert torch.cuda.is_available(), 'CUDA unavailable'
    specs=[('Original',None)]+[(f'{c}_seed{s}',RUN/f'{c}_seed{s}'/'best_state.pt') for c in ['Asia','NorthAmerica_balanced','AllRegions_balanced'] for s in [42,123]]+[('Generic_DistilBERT','generic')]
    for name,path in specs:
        log('Embedding '+name); generic=path=='generic'; src='distilbert/distilbert-base-uncased' if generic else ORIG
        tok=AutoTokenizer.from_pretrained(src,local_files_only=True); kw={} if generic else {'use_safetensors':False};m=AutoModelForMaskedLM.from_pretrained(src,local_files_only=True,**kw)
        if path is not None and not generic: m.load_state_dict(torch.load(path,map_location='cpu',weights_only=True)['state_dict'],strict=True)
        m=m.cuda().eval();vec=[]
        with torch.inference_mode():
            for i in range(0,len(texts),32):
                enc=tok(texts[i:i+32],padding=True,truncation=True,max_length=128,return_special_tokens_mask=True,return_tensors='pt'); special=enc.pop('special_tokens_mask').cuda(); enc={k:v.cuda() for k,v in enc.items() if k in ['input_ids','attention_mask']};h=m.base_model(**enc).last_hidden_state; mask=(enc['attention_mask'].bool()&~special.bool()).unsqueeze(-1);vec.append(((h*mask).sum(1)/mask.sum(1).clamp(min=1)).cpu().numpy())
        x=normalize(np.concatenate(vec));feat[name]=x;feat['hierarchy_plus_'+name]=normalize(np.concatenate([feat['hierarchical_onehot'],x],axis=1));del m;torch.cuda.empty_cache()
# deterministic random feature control, same dimensionality as BERT, not a pretrained model
feat['random_768']=normalize(np.random.default_rng(42).normal(size=(len(codes),768)))
# Country-conditional point-process likelihood: group mass across lithology codes,
# exposure = polygon area. No labelled absences. Equal weight per training country.
# Fixed ridge coefficient; sensitivity alternatives are NOT used to select a winner.
def dist(country,policy):
    a=A[A.country==country].set_index('code').area.reindex(codes,fill_value=0).to_numpy(float);d=J[J.country==country].copy();d=d[d.policy=='explicit'] if policy=='explicit' else d; total=d.group.nunique();d=d.dropna(subset=['code']).drop_duplicates(['group','code']).copy();d['weight']=1/d.groupby('group').code.transform('size');mass=d.groupby('code').weight.sum().reindex(codes,fill_value=0).to_numpy(float);return a,mass,d,total

def fit(X,train,lam):
    def objective(w):
        v=.5*lam*np.dot(w,w);g=lam*w.copy()
        for area,mass,_,_ in train:
            ok=area>0;x=X[ok];s=x@w+np.log(area[ok]);z=logsumexp(s);p=np.exp(s-z);y=mass[ok]/mass.sum();v+=(z-y@s)/len(train);g+=x.T@(p-y)/len(train)
        return v,g
    res=minimize(objective,np.zeros(X.shape[1]),jac=True,method='L-BFGS-B',options={'maxiter':300,'ftol':1e-10});
    if not res.success:log('Optimiser warning: '+res.message)
    return X@res.x

def metrics(area,d,score):
    tab=pd.DataFrame({'code':codes,'area':area,'score':np.round(score,12)}); tab=tab[tab.area>0].copy(); ranked=tab.groupby('score').area.sum().sort_index(ascending=False);share=ranked/ranked.sum();right=share.cumsum();left=right-share; auc_by=1-(right+left)/2; rec={q:((q-left)/share).clip(0,1) for q in [.1,.2]}; mapping=tab.set_index('code').score; h=d.copy(); h['auc']=h.weight*h.code.map(mapping).map(auc_by);h['r10']=h.weight*h.code.map(mapping).map(rec[.1]);h['r20']=h.weight*h.code.map(mapping).map(rec[.2]);p=h.groupby('group')[['auc','r10','r20']].sum(); return p,tab
rows=[];group_rows=[];rank_rows=[];delta=[]
for policy in ['explicit','all']:
    for test in COUNTRIES:
        train_names=[c for c in CORE if c!=test]; train=[dist(c,policy) for c in train_names];area,mass,d,total=dist(test,policy)
        if not len(d) or any(t[1].sum()==0 for t in train):log('Skip empty fold '+test);continue
        # fixed scores for area-density baselines; pooled areas, same target domain
        ta=sum(t[0] for t in train);tm=sum(t[1] for t in train);score_dict={'uniform':np.zeros(len(codes)),'density_full':np.divide(tm,ta,out=np.zeros_like(tm),where=ta>0)}
        for broad in sorted(D1):
            ix=np.array([c.startswith(broad) for c in codes]);score_dict.setdefault('density_broad',np.zeros(len(codes)))[ix]=tm[ix].sum()/ta[ix].sum() if ta[ix].sum()>0 else 0
        for model,X in feat.items():score_dict[model]=fit(X,train,.1)
        # Predeclared sensitivity only for key methods, no test-selected hyperparameters.
        for model in ['hierarchical_onehot','tfidf','Original','AllRegions_balanced_seed42']:
            if model in feat:
                for lam in [.01,1.]:score_dict[f'{model}_ridge{lam}']=fit(feat[model],train,lam)
        results={};rng=np.random.default_rng(20261202);ix=rng.integers(0,d.group.nunique(),size=(2000,d.group.nunique()))
        for model,score in score_dict.items():
            p,t=metrics(area,d,score);results[model]=p;v=p.to_numpy();ci=np.quantile(v[ix].mean(1),[.025,.975],axis=0);row={'policy':policy,'test_country':test,'train_countries':';'.join(train_names),'exploratory':test not in CORE,'model':model,'matched_groups':len(p),'groups_with_valid_coords':total,'area_km2':area.sum(),'auc':v[:,0].mean(),'auc_low':ci[0,0],'auc_high':ci[1,0],'recovery10':v[:,1].mean(),'recovery20':v[:,2].mean()};rows.append(row);group_rows.extend(p.reset_index().assign(policy=policy,country=test,model=model).to_dict('records'));rank_rows.extend(t.assign(policy=policy,country=test,model=model).to_dict('records'))
        for model,p in results.items():
            for ref in ['density_broad','hierarchical_onehot','tfidf','Original','Generic_DistilBERT']:
                if ref not in results or model==ref:continue
                v=(p-results[ref]).to_numpy();ci=np.quantile(v[ix].mean(1),[.025,.975],axis=0);delta.append(dict(policy=policy,country=test,model=model,reference=ref,delta_auc=v[:,0].mean(),low=ci[0,0],high=ci[1,0],delta_recovery20=v[:,2].mean()))
        log(pd.DataFrame([r for r in rows if r['policy']==policy and r['test_country']==test])[['model','auc','recovery20']].to_string(index=False))
save(rows,'05_spatial_metrics.csv');save(group_rows,'06_group_contributions.csv');save(rank_rows,'07_map_code_scores.csv');save(delta,'08_paired_group_differences.csv')
# Maps: predeclared primary models; rank by fraction of eligible area with higher score (tie midpoint).
try:
    import matplotlib;matplotlib.use('Agg');import matplotlib.pyplot as plt
    ranks=pd.DataFrame(rank_rows)
    for country in COUNTRIES:
        g=gpd.read_file(PRO/f'{country}_GLiM.gpkg',layer='geology').to_crs(6933);g['code']=g.Litho.fillna('').astype(str).str.lower().str.strip()
        chosen=['density_broad','hierarchical_onehot','AllRegions_balanced_seed42'];fig,axs=plt.subplots(1,len(chosen),figsize=(13,5));
        for ax,model in zip(axs,chosen):
            t=ranks[(ranks.country==country)&(ranks.policy=='explicit')&(ranks.model==model)];
            if t.empty:ax.set_visible(False);continue
            a=t.groupby('score').area.sum().sort_index(ascending=False); mid=(a.cumsum()-.5*a)/a.sum();g['rank']=g.code.map(t.set_index('code').score.map(mid));g.loc[g.code.str[:2]!=g.xx.fillna('').astype(str).str.lower().str.strip(),'rank']=np.nan;g.plot(column='rank',ax=ax,cmap='viridis_r',vmin=0,vmax=1,missing_kwds={'color':'lightgrey'},legend=True);ax.set_title(model);ax.set_axis_off()
        fig.suptitle(country+' | strict REE labels | relative area rank (lower = higher priority)');fig.tight_layout();fig.savefig(OUT/f'map_{country}.png',dpi=160);plt.close(fig)
except Exception as e:log('Optional maps failed: '+str(e))
(OUT/'README.txt').write_text('GLiM Table A2 code decoding, doi:10.1029/2012GC004370. Template text is NOT narrative geological text. All methods see same mapped domain: terrestrial polygons with valid six-character codes, no water/ice/no data. Area summed assuming original GLiM polygons do not overlap substantially; check source topology. Positive labels are fixed hard-rock proximity groups, equal mass per group split across distinct matched codes. Explicit-only primary; all hard-rock sensitivity. Core country leave-one-out; India/Vietnam exploratory train on all three core countries. Conditional area-exposure likelihood with equal country weighting and fixed ridge 0.1 (sensitivity .01 and 1). TF-IDF vocabulary/IDF uses all map codes without outcomes, transductive covariate access. No Mindat text, coordinates, deposit names, or source IDs as predictors. Pretrained/adapted checkpoints may have encountered regional knowledge upstream, no guarantee of geography-disjoint pretraining. Bootstrap 2000 held-out groups, conditional on trained ranking, not spatially independent or multiple-comparison-adjusted. Ties interpolated. No prediction probabilities, no discovery claims. Scores are identical within a code.\nRuntime seconds: '+str(time.time()-start),encoding='utf-8');shutil.copy2(__file__,OUT/Path(__file__).name);shutil.make_archive(str(OUT),'zip',OUT);log('FINISHED '+str(OUT)+'.zip')
