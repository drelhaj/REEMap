"""External REE terminology benchmark, no retraining.
Uses Crossref abstracts (2023-2026), records provenance, keeps raw abstracts local.
Run via fresh Python subprocess. No new packages; optionally allow generic model download.
Not a mineral prospectivity experiment. Candidate lexicon requires geological review.
"""
import torch  # Windows DLL order matters
import argparse, json, re, html, hashlib, random, time, math, shutil, traceback
from pathlib import Path
from collections import Counter, defaultdict
from datetime import datetime
from urllib.request import Request, urlopen
from urllib.parse import urlencode
import numpy as np
import pandas as pd
from transformers import AutoTokenizer, AutoModelForMaskedLM

P=argparse.ArgumentParser();P.add_argument('--root',default=r'C:\minerals-vietnam');P.add_argument('--download-generic',action='store_true');P.add_argument('--generic-model',default='distilbert/distilbert-base-uncased');P.add_argument('--mailto',default='');args=P.parse_args()
ROOT=Path(args.root); BASE=ROOT/'GeoCorpus'; NLP=BASE/'processed/nlp/regional'; ORIG=BASE/'models/Canadian_DistilBERT'; RUN=BASE/'nlp_experiments/mega_regional_dapt'
OUT=ROOT/('REE_external_benchmark_'+datetime.now().strftime('%Y%m%d_%H%M%S'));OUT.mkdir(); PRIVATE=OUT/'local_abstracts_not_for_redistribution';PRIVATE.mkdir()
SEED=20261202; rng=random.Random(SEED); MAX_PER_TERM=80; MAX_LEN=128; logs=[]
def log(s): print(s,flush=True); logs.append(str(s))
def save(rows,name): pd.DataFrame(rows).to_csv(OUT/name,index=False,encoding='utf-8-sig')
def clean(text): return ' '.join(html.unescape(re.sub(r'<[^>]+>',' ',str(text or ''))).split())
def word_tokens(text): return re.findall(r'[^\W\d_]+',text.casefold())
def shingles(text,n=12):
    ws=word_tokens(text);return {' '.join(ws[i:i+n]) for i in range(len(ws)-n+1)}

# Original mineral list plus explicitly identified expanded candidates.
# Aliases are merged for counts; final taxonomy to be reviewed by geologist.
MINERALS={
 'monazite':['monazite'],'bastnasite':['bastnäsite','bastnasite','bastnaesite'],
 'xenotime':['xenotime'],'allanite':['allanite'],'loparite':['loparite'],
 'parisite':['parisite'],'synchysite':['synchysite'],'euxenite':['euxenite'],
 'fergusonite':['fergusonite'],'gadolinite':['gadolinite'],'samarskite':['samarskite'],
 'cerianite':['cerianite'],'britholite':['britholite'],'chevkinite':['chevkinite'],
 'ancylite':['ancylite'],'rhabdophane':['rhabdophane'],'florencite':['florencite'],
 'churchite':['churchite'],'steenstrupine':['steenstrupine'],'aeschynite':['aeschynite','eschynite'],
 'tengerite':['tengerite'],'huanghoite':['huanghoite'],'davidite':['davidite'],
 'mosandrite':['mosandrite'],'rinkite':['rinkite'],'eudialyte':['eudialyte']}
GEO='carbonatite syenite nepheline pegmatite granite basalt gabbro diorite sandstone limestone shale quartz feldspar pyrite magnetite calcite dolomite schist gneiss skarn intrusion hydrothermal breccia'.split()
ORDINARY='the and with from which were have this that their also near some found between within'.split()
lex={alias.casefold():('REE_mineral_candidate',canonical) for canonical,aliases in MINERALS.items() for alias in aliases}
lex.update({w:('geology',w) for w in GEO});lex.update({w:('ordinary',w) for w in ORDINARY})
term_re=re.compile(r'(?<!\w)('+'|'.join(re.escape(x) for x in sorted(lex,key=len,reverse=True))+r')(?!\w)',re.I)
min_re=re.compile(r'(?<!\w)('+'|'.join(re.escape(x) for x in lex if lex[x][0]=='REE_mineral_candidate')+r')(?!\w)',re.I)
geology_re=re.compile(r'\b(carbonatite[s]?|igneous|intrusion[s]?|magmatic|mineralization|mineralisation|deposit[s]?|ore[s]?|mineralog\w*|geochem\w*|regolith|weathering|metamorphic|petrolog\w*|placer[s]?)\b',re.I)
ree_re=re.compile(r'rare[-– ]earth|\bREEs?\b',re.I)
queries=[
 'rare earth element deposit geology mineralogy carbonatite monazite bastnasite',
 'rare earth element deposit mineralogy xenotime monazite placer',
 'rare earth element alkaline peralkaline igneous syenite eudialyte loparite',
 'rare earth element allanite fergusonite mineralization geology',
 'rare earth element minerals gadolinite samarskite euxenite pegmatite',
 'rare earth element parisite synchysite ancylite carbonatite mineralogy',
 'rare earth mineralogy britholite chevkinite aeschynite',
 'rare earth regolith ion adsorption clay weathering mineralogy',
 'rare earth mineralization China Kazakhstan Mongolia India Vietnam geology',
 'rare earth deposits mineralogy rhabdophane florencite churchite',
 'rare earth carbonatite mineralogy geology rare earth minerals',
 'rare earth elements mineralization hydrothermal deposits mineralogy',
]
# Crossref metadata, not full articles. The release date of the NRCan model
# is 2022; 2023+ publication limits direct overlap with that original corpus.
# Does not guarantee absence of earlier versions or copied Mindat passages.
works={}; retrieval=[]; failures=0
for i,q in enumerate(queries):
    params={'query.bibliographic':q,'filter':'from-pub-date:2023-01-01,until-pub-date:2026-11-30,has-abstract:true,type:journal-article','rows':100}
    if args.mailto: params['mailto']=args.mailto
    url='https://api.crossref.org/works?'+urlencode(params)
    try:
        req=Request(url,headers={'User-Agent':f'REE-research/1.0 ({args.mailto or "academic evaluation"})','Accept':'application/json'})
        with urlopen(req,timeout=35) as f: payload=json.load(f)
        items=payload['message']['items'];retrieval.append({'query_id':i,'query':q,'url':url,'returned':len(items),'status':'ok'})
        (PRIVATE/f'query_{i:02}.json').write_text(json.dumps(payload,ensure_ascii=False),encoding='utf-8')
        for item in items:
            doi=str(item.get('DOI','')).lower(); abstract=clean(item.get('abstract'));title=clean((item.get('title') or [''])[0])
            if not doi or len(word_tokens(abstract))<40 or not min_re.search(abstract) or not geology_re.search(abstract) or not ree_re.search(title+' '+abstract):continue
            dates=[]
            for key in ['published','published-online','published-print','issued']:
                try: dates.append(item[key]['date-parts'][0][0])
                except (KeyError,IndexError,TypeError):pass
            if not dates or min(dates)<2023:continue
            if doi not in works:works[doi]={'doi':doi,'title':title,'year':min(dates),'journal':clean((item.get('container-title') or [''])[0]),'licence_urls':';'.join(str(x.get('URL','')) for x in item.get('license',[])),'abstract':abstract,'queries':str(i)}
            else:works[doi]['queries']+=';'+str(i)
        failures=0;log(f'Crossref query {i+1}/{len(queries)}: {len(works)} candidate articles so far')
    except Exception as e:
        failures+=1; retrieval.append({'query_id':i,'query':q,'url':url,'status':str(e)});log(f'Query failed: {e}')
        if failures>=3:break
    time.sleep(1.2)
save(retrieval,'01_retrieval_log.csv')
if not works: raise RuntimeError(f'No eligible articles retrieved; see {OUT}/01_retrieval_log.csv. No model evaluation performed.')

# Dedup abstracts (exact normalised) and reject any 12 consecutive words
# appearing in the full Mindat corpus (all splits); conservative audit only.
# Compute matching shingle sets for candidates, then scan existing corpus once.
all_shingles=defaultdict(set); seen=set(); article_rows=[]
for doi,a in sorted(works.items()):
    norm=' '.join(word_tokens(a['abstract'])); h=hashlib.sha256(norm.encode()).hexdigest();a['abstract_hash']=h
    a['status']='candidate' if h not in seen else 'duplicate_abstract';seen.add(h)
    if a['status']=='candidate':
        for g in shingles(a['abstract']):all_shingles[g].add(doi)
matched=set(); counts=Counter(); term_count=Counter()
for region in ['Asia','Canada','USA']:
    for split in ['train','validation','test']:
        p=NLP/f'{region}_{split}.txt'
        for t in p.read_text(encoding='utf-8').splitlines():
            for sh in shingles(t):
                if sh in all_shingles:matched.update(all_shingles[sh])
            if split=='train':
                for m in term_re.finditer(t):
                    category,canonical=lex[m.group().casefold()];term_count[(category,canonical)]+=1
for doi,a in works.items():
    if doi in matched and a['status']=='candidate':a['status']='excluded_Mindat_12word_overlap'
    article_rows.append({k:v for k,v in a.items() if k!='abstract'})
(PRIVATE/'candidate_abstracts.json').write_text(json.dumps(list(works.values()),ensure_ascii=False,indent=2),encoding='utf-8')
save(article_rows,'02_article_manifest.csv'); retained=[a for a in works.values() if a['status']=='candidate'];log(f'Retained {len(retained)} abstracts after deduplication and Mindat overlap screening')
if not retained:raise RuntimeError('No articles remain after overlap screening')

# Sample naturally occurring targets without inspecting any model predictions.
# Centre the token window around each target (rather than truncate first 128).
# Probe definition is independent of tokeniser; different tokenisations are
# evaluated on the same character spans and explicit common-probe subsets.
probes=defaultdict(list)
for a in sorted(retained,key=lambda a:a['doi']):
    seen=set(); text=a['abstract']
    for m in term_re.finditer(text):
        category,canonical=lex[m.group().casefold()];key=(category,canonical)
        if key in seen:continue
        seen.add(key);probes[key].append({'doi':a['doi'],'category':category,'term':canonical,'surface':m.group(),'start':m.start(),'end':m.end()})
manifest=[]
for key,rs in sorted(probes.items()):
    for r in rng.sample(rs,min(MAX_PER_TERM,len(rs))):manifest.append({'probe_id':len(manifest),**r})
save(manifest,'03_probe_manifest.csv');save([{'category':c,'term':t,'available_articles':len(v),'selected':min(MAX_PER_TERM,len(v)),'Mindat_training_mentions':term_count[(c,t)]} for (c,t),v in sorted(probes.items())],'04_probe_coverage.csv')
log('Selected natural-context probes: '+str(Counter(p['category'] for p in manifest)))
if not any(p['category']=='REE_mineral_candidate' for p in manifest):raise RuntimeError('No REE mineral probes')

# Candidate ranking in a fixed set of same-subword-length mineral names.
# This is a closed-vocabulary discrimination task, distinct from free recovery.
# Random and train-frequency baselines are calculated for each candidate set.
# No candidate restriction for free recovery or token loss.
def prepare(tok):
    cache={}; out=[]; fail=[]
    candidate_forms=defaultdict(list)
    for name,aliases in MINERALS.items():
        for alias in aliases:
            ids=tok(alias,add_special_tokens=False)['input_ids']
            if ids and tok.unk_token_id not in ids: candidate_forms[len(ids)].append((name,tuple(ids)))
    for p in manifest:
        text=works[p['doi']]['abstract']
        if p['doi'] not in cache:cache[p['doi']]=tok(text,add_special_tokens=False,return_offsets_mapping=True,truncation=False,verbose=False)
        enc=cache[p['doi']];ids=enc['input_ids'];offsets=enc['offset_mapping'];pos=[i for i,(x,y) in enumerate(offsets) if y>p['start'] and x<p['end'] and y>x]
        if not pos or offsets[pos[0]][0]!=p['start'] or offsets[pos[-1]][1]!=p['end'] or tok.unk_token_id in [ids[i] for i in pos] or len(pos)>MAX_LEN-2:
            fail.append({'probe_id':p['probe_id'],'reason':'token span alignment/unknown/too long'});continue
        # Window of at most 126 content tokens. DistilBERT special tokens are CLS, SEP.
        start=max(0,min(pos[0]-(MAX_LEN-2-len(pos))//2,max(0,len(ids)-(MAX_LEN-2))));window=ids[start:start+MAX_LEN-2];positions=[i-start+1 for i in pos]
        if min(positions)<1 or max(positions)>len(window):fail.append({'probe_id':p['probe_id'],'reason':'target cropped'});continue
        target=tuple(ids[i] for i in pos);seq=[tok.cls_token_id]+list(window)+[tok.sep_token_id]
        for i in positions:seq[i]=tok.mask_token_id
        # Same-length, unique token-sequence distractors; exclude all aliases
        # of the correct canonical term and ambiguous tokens shared across names.
        candidates=[];freq=[]
        if p['category']=='REE_mineral_candidate':
            forms=defaultdict(set)
            for name,tids in candidate_forms[len(target)]:forms[tids].add(name)
            candidates=[target];freq=[term_count[(p['category'],p['term'])]];used_names={p['term']}
            for tids,names in sorted(forms.items()):
                if len(names)!=1 or tids==target:continue
                name=next(iter(names))
                if name in used_names:continue
                used_names.add(name);candidates.append(tids);freq.append(term_count[(p['category'],name)])
            if len(candidates)<3:candidates=[];freq=[]
        out.append({**p,'ids':seq,'pos':positions,'target':target,'candidate_ids':candidates,'candidate_freq':freq})
    return out,fail

if not torch.cuda.is_available():raise RuntimeError('CUDA unavailable; use the successful fresh-process Jupyter launcher')
log('GPU: '+torch.cuda.get_device_name(0));start=time.time(); tok=AutoTokenizer.from_pretrained(ORIG,local_files_only=True,use_fast=True);assert tok.is_fast
items,fail=prepare(tok);save(fail,'05_geological_token_alignment_failures.csv');log(f'Geological tokeniser: {len(items)} aligned probes')
model_specs=[('Original',None)]+[(f'{c}_seed{s}',RUN/f'{c}_seed{s}'/'best_state.pt') for c in ['Asia','NorthAmerica_balanced','AllRegions_balanced'] for s in [42,123]]
for _,path in model_specs:
    if path is not None:assert path.is_file(),path
allrows=[]
def evaluate(name,model,tok,items,tokeniser_group):
    model=model.cuda().eval();rows=[]
    with torch.inference_mode():
        for start in range(0,len(items),16):
            batch=items[start:start+16];n=max(len(x['ids']) for x in batch);ids=torch.full((len(batch),n),tok.pad_token_id,dtype=torch.long);att=torch.zeros_like(ids)
            for i,x in enumerate(batch): ids[i,:len(x['ids'])]=torch.tensor(x['ids']);att[i,:len(x['ids'])]=1
            logits=model(input_ids=ids.cuda(),attention_mask=att.cuda()).logits
            for i,x in enumerate(batch):
                scores=logits[i,x['pos']].float();target=torch.tensor(x['target'],device='cuda');lp=scores.log_softmax(dim=-1);pred=scores.argmax(dim=-1);loss=float(-lp[torch.arange(len(target),device='cuda'),target].mean());cand=x['candidate_ids'];row={'model':name,'tokeniser_group':tokeniser_group,'probe_id':x['probe_id'],'doi':x['doi'],'category':x['category'],'term':x['term'],'pieces':len(target),'loss':loss,'exact':int((pred==target).all()),'correct_pieces':int((pred==target).sum()),'candidate_count':len(cand)}
                if cand:
                    values=torch.tensor(cand,device='cuda'); ranked=lp[torch.arange(len(target),device='cuda')[None,:],values].mean(dim=1);rank=1+int((ranked[1:]>ranked[0]).sum());fs=x['candidate_freq'];fm=max(fs);tied=fs.count(fm)
                    row.update({'candidate_rank':rank,'candidate_top1':int(rank==1),'candidate_mrr':1/rank,'random_top1':1/len(cand),'frequency_top1_expected':(1/tied if fs[0]==fm else 0.)})
                rows.append(row)
    save(rows,f'06_{name}_predictions.csv');allrows.extend(rows);log(f'{name}: {len(rows)} evaluated probes');return model
for name,path in model_specs:
    model=AutoModelForMaskedLM.from_pretrained(ORIG,local_files_only=True,use_safetensors=False)
    if path is not None:
        ck=torch.load(path,map_location='cpu',weights_only=True);model.load_state_dict(ck['state_dict'],strict=True);del ck
    model=evaluate(name,model,tok,items,'geological');del model;torch.cuda.empty_cache()
# Generic baseline: optional download, exact word comparison only if tokenizer differs.
try:
    gt=AutoTokenizer.from_pretrained(args.generic_model,local_files_only=not args.download_generic,use_fast=True);same=gt.get_vocab()==tok.get_vocab() and all(getattr(gt,k)==getattr(tok,k) for k in ['mask_token_id','cls_token_id','sep_token_id','pad_token_id']);gi,gf=(items,[]) if same else prepare(gt);save(gf,'07_generic_token_alignment_failures.csv')
    gm=AutoModelForMaskedLM.from_pretrained(args.generic_model,local_files_only=not args.download_generic);gm=evaluate('Generic_DistilBERT',gm,gt,gi,'geological' if same else 'generic');del gm;torch.cuda.empty_cache()
except Exception as e:log(f'Generic model unavailable or failed: {e}. No generic comparison fabricated.')

df=pd.DataFrame(allrows);save(df,'08_all_predictions.csv')
# Primary term-macro scores, then equal weighting across the two adaptation seeds.
metrics=['loss','exact'];
if 'candidate_top1' in df:metrics+=['candidate_top1','candidate_mrr','random_top1','frequency_top1_expected']
byterm=df.groupby(['model','tokeniser_group','category','term'])[metrics].mean().reset_index();save(byterm,'09_term_metrics.csv')
summary=byterm.groupby(['model','tokeniser_group','category'])[metrics].mean().reset_index();coverage=df.groupby(['model','tokeniser_group','category']).agg(probes=('probe_id','nunique'),articles=('doi','nunique'),terms=('term','nunique')).reset_index();summary=summary.merge(coverage,on=['model','tokeniser_group','category']);save(summary,'10_term_macro_summary.csv')
# Strict common-probe generic comparison, exact accuracy only when different vocab.
if 'Generic_DistilBERT' in set(df.model):
    common=set.intersection(*(set(v.probe_id) for _,v in df.groupby('model'))); common_df=df[df.probe_id.isin(common)]; exact=common_df.groupby(['model','category','term']).exact.mean().groupby(['model','category']).mean().reset_index(name='common_probe_term_macro_exact');save(exact,'11_generic_common_probe_exact.csv')
# Paired article-cluster bootstrap: conditional on the retrieved corpus and
# checkpoint, not training-seed variability. Micro probe-weighted differences.
orig=df[df.model=='Original']; effects=[]; brng=np.random.default_rng(SEED)
for name in [n for n,_ in model_specs if n!='Original']:
    p=df[df.model==name].merge(orig,on=['probe_id','doi','category','term'],suffixes=('_adapt','_orig'),validate='one_to_one');p['loss_delta']=p.loss_adapt-p.loss_orig;p['exact_delta']=p.exact_adapt-p.exact_orig
    for cat,v in p.groupby('category'):
        for metric in ['loss_delta','exact_delta']:
            a=v.groupby('doi')[metric].agg(['sum','count']);n=len(a);s=a['sum'].to_numpy();c=a['count'].to_numpy()
            if n<2:lo=hi=np.nan
            else:
                ix=brng.integers(0,n,size=(1000,n));boot=s[ix].sum(1)/c[ix].sum(1);lo,hi=np.quantile(boot,[.025,.975])
            effects.append({'model':name,'category':cat,'metric':metric,'mean_difference':s.sum()/c.sum(),'bootstrap_low':lo,'bootstrap_high':hi,'articles':n,'probes':int(c.sum())})
save(effects,'12_paired_article_bootstrap.csv')
log(summary.to_string(index=False)); log(f'Evaluation runtime: {(time.time()-start)/60:.2f} min (excludes literature acquisition)')
(OUT/'README.txt').write_text('Exploratory external benchmark from Crossref abstracts published 2023–2026 (after 2022 original NRCan release). Search-ranked, REE-focused source sample; not representative of all geological writing. Deduplicated normalised abstracts, excluded 12-word contiguous overlaps with Mindat all splits. Does not exclude all paraphrases, preprints or unknown upstream overlap. Mineral lexicon candidates require geological review. All natural probes defined before model predictions. Whole target masked, centre-cropped 128-token context. Closed-set candidate ranking uses distinct same-piece-length mineral candidates with aliases merged; random and pooled Mindat training-frequency baselines conditional on candidate set. Exact recovery and candidate ranking different tasks. If general-purpose tokeniser differs, compare only common-probe whole-word exact recovery, not token loss or candidate rankings. Bootstrap clusters by source DOI and is probe-weighted; separate from term-macro summaries and between-seed uncertainty. No claim of new mineral discovery. Abstracts and raw Crossref responses are kept locally, not included in ZIP; licensing may restrict redistribution. Source manifest includes DOIs, publication years and reported licences.\n\n'+'\n'.join(logs),encoding='utf-8')
shutil.copy2(Path(__file__),OUT/'ree_external_benchmark.py')
# Export numerical outputs only, not raw abstracts, which may be copyrighted.
import zipfile
archive=OUT.with_suffix('.zip')
with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as z:
    for p in OUT.iterdir():
        if p.is_file(): z.write(p,p.name)
log('FINISHED: '+str(archive))
