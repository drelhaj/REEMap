"""Final, bounded REE experiment pipeline. Local Windows Python 3.12.
Run once. Existing checkpoints and results are read-only. No extra downloads of models.
No automatic expansion of study scope after viewing results.
"""
import argparse, csv, hashlib, html, json, os, re, random, time, traceback, zipfile, shutil
from pathlib import Path
from collections import Counter, defaultdict
from datetime import datetime
from urllib.request import Request, urlopen
from urllib.parse import urlencode

P=argparse.ArgumentParser()
P.add_argument('--root',default=r'C:\minerals-vietnam')
P.add_argument('--audit-only',action='store_true')
P.add_argument('--openalex-key',default=os.getenv('OPENALEX_API_KEY',''))
P.add_argument('--mailto',default='')
P.add_argument('--skip-acquisition',action='store_true')
P.add_argument('--train-screened',action='store_true',help='Permit training on abstracts with conservatively screened permissive licence metadata; not a legal determination.')
a=P.parse_args(); R=Path(a.root); O=R/('REE_FINAL_'+datetime.now().strftime('%Y%m%d_%H%M%S'));O.mkdir(parents=True,exist_ok=False)
PRIVATE=O/'private';PRIVATE.mkdir(); START=time.time(); STATUS=[]
# Torch must be imported before numerical libraries on this PC.
if not a.audit_only:
    import torch
import numpy as np
import pandas as pd
CORE=['China','Kazakhstan','Mongolia']; SEEDS=[42,123]
MODELS=['Original']+[f'{c}_seed{s}' for c in ['Asia','NorthAmerica_balanced','AllRegions_balanced'] for s in SEEDS]+['Generic_DistilBERT']
MINERALS='monazite bastnasite xenotime allanite loparite parisite synchysite euxenite fergusonite gadolinite samarskite cerianite britholite chevkinite ancylite rhabdophane florencite churchite steenstrupine aeschynite tengerite huanghoite davidite mosandrite rinkite eudialyte'.split()
ALIASES={x:x for x in MINERALS};ALIASES.update({'bastnäsite':'bastnasite','bastnaesite':'bastnasite','eschynite':'aeschynite'})
MINRE=re.compile(r'(?<!\w)('+'|'.join(map(re.escape,ALIASES))+r')(?!\w)',re.I)
REE=re.compile(r'rare[\s–-]+earth|\bREEs?\b|lanthanid\w*',re.I)
GEO=re.compile(r'\b(carbonatite\w*|igneous|intrus\w*|magmat\w*|mineralis\w*|mineraliz\w*|deposit\w*|ore\w*|mineralog\w*|geochem\w*|regolith|weathering|metamorph\w*|petrolog\w*|placer\w*|sediment\w*|tectonic\w*)\b',re.I)
EXCLUDE=re.compile(r'\b(recycl\w*|bioleach\w*|wastewater|adsorbent\w*|battery|batteries|catalyst\w*|phosphor\w*|solvent extraction|coal ash|electrochemical|photocatal\w*)\b',re.I)

def log(s): print(s,flush=True)
def save(x,n): (x if isinstance(x,pd.DataFrame) else pd.DataFrame(x)).to_csv(O/n,index=False,encoding='utf-8-sig')
def words(s):return re.findall(r'[^\W\d_]+',str(s).casefold())
def norm(s):return ' '.join(words(s))
def sha(s):return hashlib.sha256(s.encode()).hexdigest()
def shingles(s):
    w=words(s);return {' '.join(w[i:i+12]) for i in range(max(0,len(w)-11))}
def clean(s):return ' '.join(html.unescape(re.sub('<[^>]+>',' ',str(s or ''))).split())
def latest_zip(prefix):
    fs=sorted(R.glob(prefix+'*.zip'),key=lambda x:x.name);assert fs,f'Missing {prefix} ZIP';return fs[-1]
def readz(z,n):
    with zipfile.ZipFile(z) as f:return pd.read_csv(f.open(n))
def phase(name,fun):
    t=time.time();log('\n=== '+name+' ===')
    try:
        detail=fun(); status=('NOT_RUN_DATA_GATE' if str(detail).startswith('DATA GATE NOT MET') else 'NOT_RUN_LICENCE' if str(detail).startswith('Licence-screened') else 'SKIPPED' if str(detail).startswith('SKIPPED') else 'COMPLETE')
    except Exception as e:
        detail=str(e);status='FAILED';traceback.print_exc()
    STATUS.append(dict(phase=name,status=status,detail=str(detail),seconds=round(time.time()-t,2)));save(STATUS,'00_status.csv');log(STATUS[-1])

# This audit is executable on the supplied results even without the GPU.
def audit():
    z=latest_zip('REE_spatial_integration_');m=readz(z,'05_spatial_metrics.csv');g=readz(z,'06_group_contributions.csv');ar=readz(z,'01_area_by_code.csv');cov=readz(z,'03_coverage.csv')
    check=g.groupby(['policy','country','model']).auc.mean().reset_index().merge(m,left_on=['policy','country','model'],right_on=['policy','test_country','model'],validate='one_to_one');assert len(check)==len(m) and np.allclose(check.auc_x,check.auc_y,atol=1e-10)
    cov['eligible_area_km2']=cov.country.map(ar.groupby('country').area.sum());cov['retained_pct']=100*cov.eligible_area_km2/cov.all_area_km2;save(cov,'01_corrected_coverage.csv')
    primary=m[~m.model.str.contains('_ridge',regex=False)].copy();primary['condition']=primary.model.str.replace(r'_seed(42|123)$','',regex=True);p=primary.groupby(['policy','test_country','condition'])[['auc','recovery10','recovery20']].mean().reset_index();save(p,'02_spatial_primary_seed_means.csv');save(p[p.test_country.isin(CORE)].groupby(['policy','condition'])[['auc','recovery10','recovery20']].mean().reset_index(),'03_spatial_equal_country_means.csv')
    # Geographic block sensitivity of paired effects, conditional on fitted rankings.
    # Group centroids derived solely from original coordinate fields. Three fixed scales.
    hard=R/'GeoCorpus/processed/Asia_HardRock_REE.csv'
    if hard.is_file():
        from pyproj import Transformer
        h=pd.read_csv(hard,low_memory=False);cc='Country_clean' if 'Country_clean' in h else 'Country';h['country']=h[cc].astype(str).str.strip();h['group']=h.proximity_group.astype(str);h['lat']=pd.to_numeric(h.Latitude,errors='coerce');h['lon']=pd.to_numeric(h.Longitude,errors='coerce');h=h[h.lat.between(-90,90)&h.lon.between(-180,180)&~((h.lat==0)&(h.lon==0))];x,y=Transformer.from_crs(4326,6933,always_xy=True).transform(h.lon.to_numpy(),h.lat.to_numpy());h['x']=x;h['y']=y;c=h.groupby(['country','group'])[['x','y']].mean().reset_index();rows=[]
        for (policy,country),v in g[g.country.isin(CORE)].groupby(['policy','country']):
            q=v.pivot(index='group',columns='model',values='auc').reset_index().merge(c[c.country==country],on='group',validate='one_to_one');assert len(q)==v.group.nunique();
            for model in MODELS:
                for ref in ['density_broad','broad_onehot','hierarchical_onehot','tfidf','Original','Generic_DistilBERT']:
                    if model==ref or model not in q or ref not in q:continue
                    for km in [100,200,400]:
                        q['delta']=q[model]-q[ref];q['block']=np.floor(q.x/(km*1000)).astype(int).astype(str)+'_'+np.floor(q.y/(km*1000)).astype(int).astype(str);b=q.groupby('block').delta.agg(['sum','size']).to_numpy();n=len(b);rng=np.random.default_rng(20261202);lo=hi=np.nan
                        if n>=5:
                            ix=rng.integers(0,n,(2000,n));vboot=b[ix,0].sum(1)/b[ix,1].sum(1);lo,hi=np.quantile(vboot,[.025,.975])
                        rows.append(dict(policy=policy,country=country,model=model,reference=ref,block_km=km,blocks=n,groups=len(q),delta=q.delta.mean(),low=lo,high=hi))
        save(rows,'04_spatial_block_bootstrap.csv')
    # Existing external benchmark, same exact recovery outcome; article cluster resampling.
    e=readz(latest_zip('REE_external_benchmark_'),'08_all_predictions.csv');assert not e.duplicated(['model','probe_id']).any(); common=e.groupby('probe_id').model.nunique();e=e[e.probe_id.isin(common[common==e.model.nunique()].index)];summ=e.groupby(['model','category']).agg(probes=('probe_id','size'),articles=('doi','nunique'),correct=('exact','sum'),micro_exact=('exact','mean')).reset_index();macro=e.groupby(['model','category','term']).exact.mean().groupby(['model','category']).mean().reset_index(name='macro_exact');save(summ.merge(macro),'05_external_exact_micro_macro.csv');boot=[]
    for (name,cat),v in e.groupby(['model','category']):
        if name=='Original':continue
        q=v.merge(e[(e.model=='Original')&(e.category==cat)],on=['probe_id','doi'],suffixes=('_a','_b'),validate='one_to_one');q['delta']=q.exact_a-q.exact_b;b=q.groupby('doi').delta.agg(['sum','size']).to_numpy();n=len(b);rng=np.random.default_rng(42);ix=rng.integers(0,n,(2000,n));ci=np.quantile(b[ix,0].sum(1)/b[ix,1].sum(1),[.025,.975]);boot.append(dict(model=name,category=cat,delta=q.delta.mean(),low=ci[0],high=ci[1],articles=n,probes=len(q)))
    save(boot,'06_external_exact_article_bootstrap.csv');return f'{len(m)} spatial rows reconciled; {len(e)} existing external predictions; block intervals available if local coordinates present.'

phase('Existing results audit',audit)
if a.audit_only:
    z=latest_zip('REE_completion_stage1_');p=readz(z,'16_independent_map_text_probe.csv');save(p,'14_existing_map_text_audit.csv');rows=[]
    with zipfile.ZipFile(z) as f:
        for n in f.namelist():
            if 'usgs_map_metadata/' in n and '_layer_' in n and n.endswith('.json'):
                j=json.loads(f.read(n));r=j.get('drawingInfo',{}).get('renderer',{})
                for v in r.get('uniqueValueInfos',[]):rows.append(dict(source=n,field=r.get('field1'),code=v.get('value'),legend=v.get('label')))
    save(rows,'15_usgs_legend_labels.csv');log(str(O));raise SystemExit(0)

from transformers import AutoTokenizer,AutoModelForMaskedLM
B=R/'GeoCorpus'; ORIG=B/'models/Canadian_DistilBERT'; RUN=B/'nlp_experiments/mega_regional_dapt'; NLP=B/'processed/nlp/regional'
assert torch.cuda.is_available(),'CUDA unavailable'

def load(name,extra=None):
    generic=name=='Generic_DistilBERT';src='distilbert/distilbert-base-uncased' if generic else ORIG
    tok=AutoTokenizer.from_pretrained(src,local_files_only=True,use_fast=True);kw={} if generic else {'use_safetensors':False};m=AutoModelForMaskedLM.from_pretrained(src,local_files_only=True,**kw)
    if name!='Original' and not generic:
        path=extra if extra is not None else RUN/name/'best_state.pt';ck=torch.load(path,map_location='cpu',weights_only=True);m.load_state_dict(ck['state_dict'],strict=True);del ck
    return m.cuda().eval(),tok

def old_benchmark():
    z=latest_zip('REE_external_benchmark_');folder=z.with_suffix('');f=folder/'local_abstracts_not_for_redistribution/candidate_abstracts.json';assert f.is_file(),f'Missing local private abstracts {f}';arts=json.loads(f.read_text(encoding='utf-8'));man=readz(z,'03_probe_manifest.csv');return arts,man

def encode(t,text,p,surface):
    before=text[max(0,int(p['start'])-220):int(p['start'])];after=text[int(p['end']):int(p['end'])+220];s=before+surface+after;off=len(before);e=t(s,add_special_tokens=False,return_offsets_mapping=True,truncation=False,verbose=False);ids=e['input_ids'];pos=[i for i,(x,y) in enumerate(e['offset_mapping']) if y>off and x<off+len(surface) and y>x]
    if not pos or e['offset_mapping'][pos[0]][0]!=off or e['offset_mapping'][pos[-1]][1]!=off+len(surface):return None
    target=[ids[i] for i in pos];
    if t.unk_token_id in target or len(pos)>126:return None
    left=max(0,min(pos[0]-(126-len(pos))//2,max(0,len(ids)-126)));window=ids[left:left+126];ps=[i-left+1 for i in pos]
    if min(ps)<1 or max(ps)>len(window):return None
    seq=[t.cls_token_id]+window+[t.sep_token_id]
    for i in ps:seq[i]=t.mask_token_id
    return seq,ps,target

def fixed_eval(articles,probes,model_specs,prefix):
    # Identical 26 candidate identities for all models, with true surface spelling.
    # Length-normalised simultaneous-mask score is heuristic, not joint probability.
    # Also report context-free calibrated ranking as a sensitivity, not a selected metric.
    lookup={x['doi']:x['abstract'] for x in articles};rows=[];rankrows=[];fail=[]
    # Baseline fixed before model scoring: pooled Mindat training frequencies only.
    freq=Counter()
    for f in NLP.glob('*_train.txt'):
        for match in MINRE.finditer(f.read_text(encoding='utf-8')):freq[ALIASES[match.group().casefold()]]+=1
    top=max(freq[k] for k in MINERALS);n_top=sum(freq[k]==top for k in MINERALS)
    for name,path in model_specs:
        m,t=load(name,path);cases=[];prior_cases=[];seen={};valid=[]
        for p in probes:
            text=lookup[p['doi']];assert text[int(p['start']):int(p['end'])]==p['surface']; candidates=[(p['term'],p['surface'])]+[(k,k) for k in MINERALS if k!=p['term']] if p['category'].startswith('REE_mineral') else [(p['term'],p['surface'])]
            enc=[encode(t,text,p,w) for _,w in candidates]
            if any(v is None for v in enc):fail.append(dict(model=name,probe_id=p['probe_id']));continue
            valid.append(p)
            for (k,w),v in zip(candidates,enc):
                cases.append((p['probe_id'],k,v))
                key=tuple(v[2]);
                if key not in seen:
                    seen[key]=len(seen);prior_cases.append((seen[key],k,([t.cls_token_id]+[t.mask_token_id]*len(key)+[t.sep_token_id],list(range(1,len(key)+1)),list(key))))
        def score(items):
            out=[]
            with torch.inference_mode():
                for i in range(0,len(items),16):
                    bb=items[i:i+16];n=max(len(v[0]) for _,_,v in bb);ids=torch.full((len(bb),n),t.pad_token_id,dtype=torch.long);att=torch.zeros_like(ids)
                    for j,(_,_,(seq,_,_)) in enumerate(bb):ids[j,:len(seq)]=torch.tensor(seq);att[j,:len(seq)]=1
                    logits=m(input_ids=ids.cuda(),attention_mask=att.cuda()).logits
                    for j,(pid,k,(_,pos,y)) in enumerate(bb):
                        v=logits[j,pos].float();yy=torch.tensor(y,device='cuda');lp=v.log_softmax(-1);value=float(lp[torch.arange(len(y),device='cuda'),yy].mean());out.append((pid,k,value,int((v.argmax(-1)==yy).all()),tuple(y)))
            return out
        pri={i:v for i,_,v,_,_ in score(prior_cases)};by=defaultdict(dict)
        for pid,k,v,exact,ys in score(cases):by[pid][k]=(v,v-pri[seen[ys]],exact)
        for p in valid:
            s=by[p['probe_id']];target=s[p['term']];row=dict(model=name,probe_id=p['probe_id'],doi=p['doi'],category=p['category'],term=p['term'],exact=target[2],loss=-target[0],candidates=len(s))
            if len(s)>1:
                for j,metric in [(0,'raw'),(1,'calibrated')]:
                    scores=[v[j] for v in s.values()];r=1+sum(v>target[j]+1e-9 for v in scores);ties=sum(abs(v-target[j])<=1e-9 for v in scores);row[metric+'_top1']=1/ties if r==1 else 0.;row[metric+'_mrr']=float(np.mean([1/x for x in range(r,r+ties)]))
                row['random_top1']=1/len(s);row['frequency_top1']=1/n_top if freq[p['term']]==top else 0.
                rankrows.extend(dict(model=name,probe_id=p['probe_id'],candidate=k,raw=v[0],calibrated=v[1]) for k,v in s.items())
            rows.append(row)
        save(rows,prefix+'_predictions.csv');log(f'{prefix} {name}: {len(valid)} probes');del m;torch.cuda.empty_cache()
    save(fail,prefix+'_alignment_failures.csv');save(rankrows,prefix+'_candidate_scores.csv');d=pd.DataFrame(rows);c=d.groupby('probe_id').model.nunique();d=d[d.probe_id.isin(c[c==len(model_specs)].index)];assert len(d), 'No common aligned probes across all models';metrics=['exact','raw_top1','raw_mrr','calibrated_top1','calibrated_mrr','random_top1','frequency_top1'];metrics=[k for k in metrics if k in d];terms=d.groupby(['model','category','term'])[metrics].mean().reset_index();save(terms,prefix+'_term_metrics.csv');s=terms.groupby(['model','category'])[metrics].mean().reset_index();save(s,prefix+'_macro_summary.csv');save(d.groupby(['model','category'])[metrics].mean().reset_index(),prefix+'_micro_summary.csv');boot=[]
    refs=['Original','Generic_DistilBERT'];
    for (name,cat),v in d.groupby(['model','category']):
        for ref in refs+([name.replace('ree_abstract','general_abstract')] if name.startswith('ree_abstract') else []):
            if name==ref:continue
            q=v.merge(d[(d.model==ref)&(d.category==cat)],on=['probe_id','doi'],suffixes=('_a','_b'))
            for met in ['exact','raw_top1','calibrated_top1']:
                if met+'_a' not in q:continue
                delta=(q[met+'_a']-q[met+'_b']);x=q.assign(delta=delta).dropna(subset=['delta']);b=x.groupby('doi').delta.agg(['sum','size']).to_numpy();n=len(b)
                if n<2:continue
                ix=np.random.default_rng(42).integers(0,n,(2000,n));ci=np.quantile(b[ix,0].sum(1)/b[ix,1].sum(1),[.025,.975]);boot.append(dict(model=name,reference=ref,category=cat,metric=met,delta=x.delta.mean(),low=ci[0],high=ci[1],articles=n,probes=len(x)))
    save(boot,prefix+'_article_bootstrap.csv');return f'{d.probe_id.nunique()} common probes; {len(model_specs)} models.'

def old_fixed():
    arts,man=old_benchmark();p=man[man.category=='REE_mineral_candidate'].to_dict('records');return fixed_eval(arts,p,[(x,None) for x in MODELS],'07_old_fixed_candidates')
phase('Fixed candidate re-evaluation on existing external benchmark',old_fixed)

# Bounded retrieval. No unlicensed or unknown-licence text used in training.
# OpenAlex optional; service limits/errors are recorded and Crossref continues.
def acquire():
    old,_=old_benchmark();old_dois={x['doi'].lower() for x in old};old_titles={norm(x['title']) for x in old};old_sh=set().union(*(shingles(x['abstract']) for x in old));retr=[];found={}
    rr=['rare earth mineral deposits','rare earth carbonatite','rare earth alkaline rocks','monazite geology','bastnasite geology','xenotime mineralization','rare earth ion adsorption deposits','rare earth pegmatite','rare earth mineralogy geochemistry','rare earth placer deposits','allanite mineralization','fergusonite mineralogy']
    gg=['igneous petrology','sedimentary rocks mineralogy','metamorphic petrology','geology granite geochemistry','hydrothermal alteration','regional geology tectonics','skarn mineralization','volcanic rocks petrology']
    tasks=[('test',q,2026,2026) for q in rr]+[('ree',q,2023,2025) for q in rr]+[('general',q,2023,2025) for q in gg]
    def fetch(source,params,domain):
        url=('https://api.crossref.org/works?' if source=='Crossref' else 'https://api.openalex.org/works?')+urlencode(params);t=time.time();error='';items=[]
        try:
            with urlopen(Request(url,headers={'User-Agent':'REE university research/1.0 '+a.mailto,'Accept':'application/json'}),timeout=25) as f:obj=json.load(f)
            items=obj['message']['items'] if source=='Crossref' else obj['results']
        except Exception as e:error=str(e).replace(a.openalex_key,'[redacted]') if a.openalex_key else str(e)
        retr.append(dict(source=source,domain=domain,query=params.get('search',params.get('query.bibliographic')),page=params.get('page',params.get('offset',0)),returned=len(items),error=error,seconds=round(time.time()-t,2)));save(retr,'08_retrieval_log.csv');time.sleep(1.1);return items,error
    def ingest(source,x,domain,lo,hi):
        if source=='Crossref':
            doi=str(x.get('DOI','')).lower();title=clean((x.get('title') or [''])[0]);text=clean(x.get('abstract'));years=[]
            for k in ['published','published-online','published-print','issued']:
                try:years.append(int(x[k]['date-parts'][0][0]))
                except (KeyError,IndexError,TypeError,ValueError):pass
            year=min(years) if years else 0; licences=[str(l.get('URL','')) for l in x.get('license',[]) if l.get('content-version')=='vor'];lic=next((l for l in licences if re.match(r'https?://(?:www\.)?creativecommons\.org/(?:licenses/by/|publicdomain/zero/)',l,re.I)),'');journal=clean((x.get('container-title') or [''])[0]);
        else:
            doi=str(x.get('doi') or '').lower().removeprefix('https://doi.org/');title=clean(x.get('title'));year=x.get('publication_year') or 0;inv=x.get('abstract_inverted_index') or {};pairs=sorted((i,w) for w,positions in inv.items() for i in positions);text=' '.join(w for i,w in pairs);loc=x.get('primary_location') or {};lic=(str(loc.get('license') or '') if loc.get('version')=='publishedVersion' and str(loc.get('license') or '').lower() in ['cc-by','cc0'] else '');journal=str((loc.get('source') or {}).get('display_name',''))
        if not doi or doi in old_dois or norm(title) in old_titles or not lo<=year<=hi or len(words(text))<70 or not GEO.search(text) or EXCLUDE.search(title):return
        isree=bool(REE.search(title+' '+text));hasmin=bool(MINRE.search(text))
        if domain in ['ree','test'] and not (isree and hasmin):return
        if domain=='general' and (isree or hasmin):return
        if domain!='test' and not lic:return
        if doi not in found:found[doi]=dict(doi=doi,title=title,year=year,journal=journal,abstract=text,domain=domain,source=source,licence=lic)
    for j,(domain,q,lo,hi) in enumerate(tasks):
        # Stop acquiring a category once its conservative raw target is reached.
        target={'test':120,'ree':240,'general':240}[domain]
        if sum(x['domain']==domain for x in found.values())>=target:continue
        for offset in [0,100]:
            filt=f'from-pub-date:{lo}-01-01,until-pub-date:{hi}-'+('11-30' if hi==2026 else '12-31')+',has-abstract:true,type:journal-article'+(',has-license:true' if domain!='test' else '')
            params={'query.bibliographic':q,'filter':filt,'rows':100,'offset':offset};
            if a.mailto:params['mailto']=a.mailto
            items,error=fetch('Crossref',params,domain)
            for x in items:ingest('Crossref',x,domain,lo,hi)
            if error or len(items)<100:break
        log(f'Crossref {j+1}/{len(tasks)} '+str(Counter(x['domain'] for x in found.values())))
    oa_fail=0
    for j,(domain,q,lo,hi) in enumerate(tasks):
        if oa_fail>=3:break
        if sum(x['domain']==domain for x in found.values())>={'test':120,'ree':240,'general':240}[domain]:continue
        params={'search':q,'filter':f'from_publication_date:{lo}-01-01,to_publication_date:{hi}-'+('11-30' if hi==2026 else '12-31')+',has_abstract:true,type:article'+(',open_access.is_oa:true' if domain!='test' else ''),'per_page':100,'page':1,'select':'doi,title,publication_year,abstract_inverted_index,primary_location'}
        if a.openalex_key:params['api_key']=a.openalex_key
        items,error=fetch('OpenAlex',params,domain);oa_fail=oa_fail+1 if error else 0
        for x in items:ingest('OpenAlex',x,domain,lo,hi)
        log(f'OpenAlex {j+1}/{len(tasks)} '+str(Counter(x['domain'] for x in found.values())))
    # Screen all candidate texts against local Mindat, all old benchmark abstracts and other accepted texts.
    index=defaultdict(set)
    for x in found.values():
        for s in shingles(x['abstract']):index[s].add(x['doi'])
    overlaps=set()
    for f in NLP.glob('*_*.txt'):
        for line in f.read_text(encoding='utf-8').splitlines():
            for s in shingles(line):overlaps.update(index.get(s,()))
    seen=set(old_sh);titles=set(old_titles);accepted=[];audit=[]
    for x in sorted(found.values(),key=lambda x:(x['domain']!='test',sha(x['doi']))):
        ss=shingles(x['abstract']);title=norm(x['title']);why='accepted'
        if x['doi'] in overlaps:why='Mindat_12word_overlap'
        elif ss&seen or title in titles:why='article_or_old_benchmark_overlap'
        if why=='accepted':
            x['split']='test' if x['domain']=='test' else ('validation' if x['domain']=='ree' and int(sha(x['doi'])[:8],16)%5==0 else 'train');accepted.append(x);seen.update(ss);titles.add(title)
        audit.append({**{k:v for k,v in x.items() if k!='abstract'},'status':why,'words':len(words(x['abstract'])),'hash':sha(norm(x['abstract']))})
    save(audit,'09_acquisition_manifest.csv');(PRIVATE/'articles.json').write_text(json.dumps(accepted,ensure_ascii=False),encoding='utf-8');return accepted

# Training is conditional, not a requirement for declaring the current paper complete.
def specialist():
    if a.skip_acquisition:return 'SKIPPED by request.'
    arts=acquire();coverage=[]
    for d,s in [('ree','train'),('general','train'),('ree','validation'),('test','test')]:
        subset=[x for x in arts if x['domain']==d and x['split']==s];coverage.append(dict(domain=d,split=s,articles=len(subset),words=sum(len(words(x['abstract'])) for x in subset)))
    save(coverage,'10_specialist_corpus_coverage.csv');log(pd.DataFrame(coverage).to_string(index=False));probes=[]
    for x in arts:
        if x['split']!='test':continue
        seen=set()
        for m in MINRE.finditer(x['abstract']):
            term=ALIASES[m.group().casefold()]
            if term in seen:continue
            seen.add(term);probes.append(dict(probe_id=len(probes),doi=x['doi'],term=term,surface=m.group(),start=m.start(),end=m.end(),category='REE_mineral_candidate'))
    save(probes,'11_new_probe_manifest.csv');log(f'New test mineral probes {len(probes)}')
    gate=all(x['articles']>=(100 if x['split']=='train' else 25) and x['words']>=(20000 if x['split']=='train' else 3500) for x in coverage) and len(probes)>=60 and len({p['term'] for p in probes})>=8
    specs=[(n,None) for n in MODELS]
    if not gate or not a.train_screened:
        # Evaluate available existing checkpoints only if new independent test passes its own minimum.
        if coverage[-1]['articles']>=25 and len(probes)>=60 and len({p['term'] for p in probes})>=8:fixed_eval(arts,probes,specs,'12_new_test_existing')
        return 'DATA GATE NOT MET; no specialist training.' if not gate else 'Licence-screened data available; training not authorised by --train-screened.'
    # Identical matched token chunks, fixed 12 epochs; best checkpoint on REE validation only.
    t=AutoTokenizer.from_pretrained(ORIG,local_files_only=True,use_fast=True)
    def chunks(text):
        ids=t(text,add_special_tokens=False,verbose=False)['input_ids'];return [[t.cls_token_id]+ids[i:i+126]+[t.sep_token_id] for i in range(0,len(ids)-125,126)]
    tr={d:[c for x in arts if x['domain']==d and x['split']=='train' for c in chunks(x['abstract'])] for d in ['ree','general']};val=[c for x in arts if x['split']=='validation' for c in chunks(x['abstract'])];n=min(4000,*map(len,tr.values()));assert n>=100 and val,'Insufficient full chunks'
    def batch(ss,gen,training):
        ids=torch.tensor(ss,dtype=torch.long);valid=torch.ones_like(ids,dtype=torch.bool);valid[:,0]=False;valid[:,-1]=False;mask=(torch.rand(ids.shape,generator=gen)<.15)&valid
        for i in range(len(ids)):
            if not mask[i].any():mask[i,1]=True
        labels=ids.clone();labels[~mask]=-100
        if training:
            r=torch.rand(ids.shape,generator=gen);ids[mask&(r<.8)]=t.mask_token_id;rm=mask&(r>=.8)&(r<.9);ids[rm]=torch.randint(0,t.vocab_size,ids.shape,generator=gen)[rm]
        else:ids[mask]=t.mask_token_id
        return ids.cuda(),labels.cuda(),int(mask.sum())
    def vl(m):
        m.eval();total=0;count=0;gen=torch.Generator().manual_seed(777)
        with torch.inference_mode():
            for i in range(0,len(val),8):
                ids,y,k=batch(val[i:i+8],gen,False);l=m(input_ids=ids,labels=y).loss;total+=float(l)*k;count+=k
        return total/count
    histories=[];new=[];selected_epochs=[]
    for domain in ['ree','general']:
        for seed in SEEDS:
            rng=random.Random(seed);torch.manual_seed(seed);torch.cuda.manual_seed_all(seed);gen=torch.Generator().manual_seed(seed);seq=rng.sample(tr[domain],n);m,_=load('Original');opt=torch.optim.AdamW(m.parameters(),lr=2e-5,weight_decay=.01);scaler=torch.amp.GradScaler('cuda');name=f'{domain}_abstract_seed{seed}';path=PRIVATE/(name+'.pt');best=vl(m);best_ep=0;torch.save({'state_dict':m.state_dict()},path);histories.append(dict(model=name,epoch=0,val_loss=best,train_loss=np.nan,chunks=n,updates=0));updates=0
            for ep in range(1,13):
                m.train();rng.shuffle(seq);total=0;count=0
                for i in range(0,n,8):
                    ids,y,k=batch(seq[i:i+8],gen,True);opt.zero_grad(set_to_none=True)
                    with torch.autocast(device_type='cuda',dtype=torch.float16):loss=m(input_ids=ids,labels=y).loss
                    if not torch.isfinite(loss):raise RuntimeError('Nonfinite loss')
                    scaler.scale(loss).backward();scaler.unscale_(opt);torch.nn.utils.clip_grad_norm_(m.parameters(),1);scaler.step(opt);scaler.update();total+=float(loss)*k;count+=k;updates+=1
                v=vl(m);histories.append(dict(model=name,epoch=ep,val_loss=v,train_loss=total/count,chunks=n,updates=updates));save(histories,'12_training_history.csv');log(f'{name} epoch {ep}: {v:.4f}')
                if v<best:best=v;best_ep=ep;torch.save({'state_dict':m.state_dict()},path)
            new.append((name,path));selected_epochs.append(dict(model=name,selected_epoch=best_ep,best_val_loss=best,training_chunks=n,validation_chunks=len(val)));save(selected_epochs,'12_selected_checkpoints.csv');log(f'{name}: selected epoch {best_ep}');del m,opt,scaler;torch.cuda.empty_cache()
    return fixed_eval(arts,probes,specs+new,'13_specialist_new_test')
phase('Final bounded REE acquisition and conditional training',specialist)

# Preserve source audit rather than manufacturing narrative geological text.
def map_limits():
    z=latest_zip('REE_completion_stage1_');p=readz(z,'16_independent_map_text_probe.csv');save(p,'14_existing_map_text_audit.csv');rows=[]
    with zipfile.ZipFile(z) as f:
        for n in f.namelist():
            if 'usgs_map_metadata/' in n and '_layer_' in n and n.endswith('.json'):
                j=json.loads(f.read(n));r=j.get('drawingInfo',{}).get('renderer',{});
                for v in r.get('uniqueValueInfos',[]):rows.append(dict(source=n,field=r.get('field1'),code=v.get('value'),legend=v.get('label')))
    save(rows,'15_usgs_legend_labels.csv');return 'Original map metadata archived. Legend labels are structured attributes, not independent narrative reports. No further spatial modelling without verified polygon-linked narrative coverage.'
phase('Narrative map data availability audit',map_limits)
(O/'README.txt').write_text('Final bounded follow-up. Existing spatial test results are not used for hyperparameter selection. Geographic block bootstrap is conditional on fixed rankings, not refitting uncertainty, and not multiplicity-adjusted. Fixed candidate evaluation uses identical candidate identities; raw length-normalised simultaneous-mask scores and context-free calibrated scores are heuristics, not joint word probabilities. Candidate mineral taxonomy requires geological review. External test is exploratory, old benchmark re-analysis is not a new independent test. New literature is screened by publication year, DOI/title, 12-word overlap and reported permissive licence metadata; no guarantee of disjoint localities, paraphrases, rights clearance or upstream pretraining overlap. Data gates are pragmatic minima, not power calculations. If gates fail, specialist model is not trained; publish the existing study with this limitation. Raw abstracts and checkpoints stay local. Narrative map data unavailable from sampled sources; no fabricated text.\nTotal seconds: '+str(time.time()-START)+'\n'+pd.DataFrame(STATUS).to_string(index=False),encoding='utf-8')
shutil.copy2(__file__,O/Path(__file__).name)
with zipfile.ZipFile(str(O)+'.zip','w',zipfile.ZIP_DEFLATED) as z:
    for f in O.rglob('*'):
        if f.is_file() and PRIVATE not in f.parents:z.write(f,f.relative_to(O))
log('FINISHED '+str(O)+'.zip')
