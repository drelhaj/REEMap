"""Acquire REE and genre-matched geology abstracts; controlled adaptation and new test.
Runs locally. Never uploads raw abstracts. Old benchmark DOIs and text excluded.
Licence metadata is a screening aid, not a legal determination; review source rights.
"""
import torch
import argparse, json, re, html, hashlib, time, random, math, shutil
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from urllib.request import Request,urlopen
from urllib.parse import urlencode
import numpy as np
import pandas as pd
from transformers import AutoTokenizer,AutoModelForMaskedLM
P=argparse.ArgumentParser();P.add_argument('--root',default=r'C:\minerals-vietnam');P.add_argument('--mailto',default='');P.add_argument('--acquire-only',action='store_true');P.add_argument('--reviewed-corpus',default='',help='Path to existing acquisition directory, after rights review');args=P.parse_args()
R=Path(args.root);BASE=R/'GeoCorpus';ORIG=BASE/'models/Canadian_DistilBERT';RUN=BASE/'nlp_experiments/mega_regional_dapt';OUT=R/('REE_specialist_'+datetime.now().strftime('%Y%m%d_%H%M%S'));OUT.mkdir();private=OUT/'private_text';private.mkdir();start=time.time()
SEEDS=[42,123];MAXLEN=128;BATCH=8;EPOCHS=12;LR=2e-5
MINERALS={'monazite':['monazite'],'bastnasite':['bastnasite','bastnäsite','bastnaesite'],'xenotime':['xenotime'],'allanite':['allanite'],'loparite':['loparite'],'parisite':['parisite'],'synchysite':['synchysite'],'euxenite':['euxenite'],'fergusonite':['fergusonite'],'gadolinite':['gadolinite'],'samarskite':['samarskite'],'cerianite':['cerianite'],'britholite':['britholite'],'chevkinite':['chevkinite'],'ancylite':['ancylite'],'rhabdophane':['rhabdophane'],'florencite':['florencite'],'churchite':['churchite'],'steenstrupine':['steenstrupine'],'aeschynite':['aeschynite','eschynite'],'tengerite':['tengerite'],'huanghoite':['huanghoite'],'davidite':['davidite'],'mosandrite':['mosandrite'],'rinkite':['rinkite'],'eudialyte':['eudialyte']}
LOOK={v:k for k,vs in MINERALS.items() for v in vs};MINRE=re.compile(r'(?<!\w)('+'|'.join(re.escape(x) for x in LOOK)+r')(?!\w)',re.I);REE=re.compile(r'rare[\s–-]+earth|\bREEs?\b|lanthanid\w*',re.I); GEO=re.compile(r'\b(carbonatite\w*|igneous|intrus\w*|magmat\w*|mineralis\w*|mineraliz\w*|deposit\w*|ore\w*|mineralog\w*|geochem\w*|regolith|weathering|metamorph\w*|petrolog\w*|placer\w*|sediment\w*|tectonic\w*)\b',re.I)
GEO_WORDS='granite basalt gabbro diorite sandstone limestone shale quartz feldspar pyrite magnetite calcite dolomite schist gneiss skarn intrusion hydrothermal breccia'.split();ORD='the and with from which were have this that their also near some found between within'.split();GLOOK={**{w:('geology',w) for w in GEO_WORDS},**{w:('ordinary',w) for w in ORD},**{v:('REE_mineral',k) for v,k in LOOK.items()}};PROBERE=re.compile(r'(?<!\w)('+'|'.join(re.escape(x) for x in sorted(GLOOK,key=len,reverse=True))+r')(?!\w)',re.I)
logs=[]
def log(s):print(s,flush=True);logs.append(str(s))
def save(x,n):pd.DataFrame(x).to_csv(OUT/n,index=False,encoding='utf-8-sig')
def clean(x):return ' '.join(html.unescape(re.sub('<[^>]+>',' ',str(x or ''))).split())
def words(t):return re.findall(r'[^\W\d_]+',t.casefold())
def norm(t):return ' '.join(words(t))
def shingles(t):
    w=words(t);return {' '.join(w[i:i+12]) for i in range(len(w)-11)}
def sha(t):return hashlib.sha256(t.encode()).hexdigest()
def package(status):
    (OUT/'README.txt').write_text('Status: '+status+'\nCrossref abstracts, not full papers. 2023–2025 train/validation, 2026 fresh test, all previous benchmark DOIs and 12-word overlaps excluded. CC BY/CC0 metadata screened for training; inspect licences before training. Article-level split, not guaranteed locality-level separation or no preprint overlap. No raw abstracts or model weights in archive. Fixed candidates use the same surface strings across models; each candidate masked in its own length and scored by mean piece log probability (length/tokeniser confounds remain). Exact whole-word comparisons on common aligned probes; raw losses only comparable for shared tokeniser. Candidate lexicon requires geological review. Matched number of training chunks/updates for REE vs general geological abstracts; non-padding token counts reported.\n'+ '\n'.join(logs)+'\nElapsed seconds: '+str(time.time()-start),encoding='utf-8');shutil.copy2(__file__,OUT/Path(__file__).name)
    import zipfile
    with zipfile.ZipFile(str(OUT)+'.zip','w',compression=zipfile.ZIP_DEFLATED) as z:
        for p in OUT.rglob('*'):
            if p.is_file() and private not in p.parents and p.suffix not in ['.pt','.bin','.safetensors']:z.write(p,p.relative_to(OUT))
    log('FINISHED '+str(OUT)+'.zip')
# All old benchmark directories must retain manifests and private texts for conservative screening.
old_dirs=[p for p in R.glob('REE_external_benchmark_*') if p.is_dir()]; assert old_dirs, 'Missing previous external benchmark directory'
old_dois=set();old_sh=set();old_titles=set()
for p in old_dirs:
    f=p/'02_article_manifest.csv'; a=p/'local_abstracts_not_for_redistribution/candidate_abstracts.json'
    if not f.is_file():continue
    if not a.is_file():raise FileNotFoundError(f'Missing old benchmark private abstracts: {a}')
    m=pd.read_csv(f);old_dois.update(m.doi.astype(str).str.lower());old_titles.update(norm(t) for t in m.title.fillna(''));old_sh.update(s for x in json.loads(a.read_text(encoding='utf-8')) for s in shingles(x['abstract']))
assert old_dois and old_sh, 'Cannot audit overlap with previous benchmark'
log(f'Excluded old benchmark: {len(old_dois)} DOI records')
if args.reviewed_corpus:
    src=Path(args.reviewed_corpus);articles=json.loads((src/'private_text/accepted_articles.json').read_text(encoding='utf-8'));shutil.copy2(src/'01_retrieval_log.csv',OUT/'01_retrieval_log.csv');log('Reusing reviewed acquisition: '+str(src))
else:
    reqs_ree=['rare earth elements mineralization '+q for q in ['carbonatite mineralogy','alkaline intrusion syenite','monazite xenotime placer','bastnasite fluorocarbonate','ion adsorption weathering regolith','allanite fergusonite','gadolinite samarskite','eudialyte loparite','parisite synchysite','rhabdophane florencite','geochemistry hydrothermal','China Mongolia Kazakhstan','Vietnam India','pegmatite granite','rare earth ore deposit petrography']]
    reqs_gen=['geology petrology mineralogy '+q for q in ['granite intrusive rocks','basalt volcanic rocks','sedimentary sandstone shale','carbonate limestone dolomite','metamorphic gneiss schist','hydrothermal alteration ore deposit','skarn mineralisation','geochemistry tectonic evolution','gabbro diorite plutonic','weathering regolith','placer sedimentology','crustal evolution mineral assemblage','igneous petrology','regional geology map','mineral deposit geochronology']]
    tasks=[('test','2026-01-01','2026-11-30',q) for q in reqs_ree]+[(domain,'2023-01-01','2025-12-31',q) for domain,qs in [('ree',reqs_ree),('general',reqs_gen)] for q in qs]
    found={};retr=[]
    for qi,(domain,lo,hi,q) in enumerate(tasks):
        params={'query.bibliographic':q,'filter':f'from-pub-date:{lo},until-pub-date:{hi},has-abstract:true,type:journal-article','rows':100}
        if args.mailto:params['mailto']=args.mailto
        url='https://api.crossref.org/works?'+urlencode(params);error='';items=[]
        for attempt in range(2):
            try:
                with urlopen(Request(url,headers={'User-Agent':'REE academic research/1.0 '+args.mailto,'Accept':'application/json'}),timeout=40) as f:items=json.load(f)['message']['items']
                error='';break
            except Exception as e:error=str(e);time.sleep(3)
        retr.append(dict(query=qi,domain=domain,url=url,returned=len(items),error=error));save(retr,'01_retrieval_log.csv')
        for x in items:
            doi=str(x.get('DOI','')).lower();a=clean(x.get('abstract'));title=clean((x.get('title') or [''])[0]);dates=[]
            for k in ['published','published-online','published-print','issued']:
                try:dates.append(int(x[k]['date-parts'][0][0]))
                except (KeyError,IndexError,TypeError,ValueError):pass
            if not doi or doi in old_dois or doi in found or norm(title) in old_titles or len(words(a))<70 or not dates or not GEO.search(a):continue
            year=min(dates)
            if (domain=='test' and year!=2026) or (domain!='test' and year not in [2023,2024,2025]):continue
            is_ree=bool(REE.search(title+' '+a));has_mineral=bool(MINRE.search(a))
            if domain in ['ree','test'] and not (is_ree and has_mineral):continue
            if domain=='general' and (is_ree or has_mineral):continue
            licenses=[str(l.get('URL','')) for l in x.get('license',[])];cc=[l for l in licenses if re.match(r'https?://(?:www\.)?creativecommons\.org/(?:licenses/by/|publicdomain/zero/)',l,re.I)]
            # Training and validation only permissive metadata, never assume missing licence.
            if domain!='test' and not cc:continue
            found[doi]=dict(doi=doi,title=title,year=year,journal=clean((x.get('container-title') or [''])[0]),domain=domain,abstract=a,licence_urls=';'.join(licenses),permissive_metadata=';'.join(cc),query=qi)
        log(f'Query {qi+1}/{len(tasks)}: {dict(Counter(x["domain"] for x in found.values()))}'+(' ERROR '+error if error else ''));time.sleep(1.1)
    # Test first, then validation, then training; exclude exact titles and any 12-word overlap across all accepted articles.
    # Also screen against Mindat and previous benchmark, independent of model outputs.
    candidates=[]
    for x in found.values():
        x['split']='test' if x['domain']=='test' else ('validation' if x['domain']=='ree' and int(sha(x['doi'])[:8],16)%5==0 else 'train');candidates.append(x)
    candidates.sort(key=lambda x:({'test':0,'validation':1,'train':2}[x['split']],sha(x['doi'])))
    sh_index=defaultdict(set)
    for x in candidates:
        for s in shingles(x['abstract']):sh_index[s].add(x['doi'])
    mindat_overlap=set()
    for region in ['Asia','Canada','USA']:
        for split in ['train','validation','test']:
            for line in (BASE/f'processed/nlp/regional/{region}_{split}.txt').read_text(encoding='utf-8').splitlines():
                for sh in shingles(line):
                    if sh in sh_index:mindat_overlap.update(sh_index[sh])
    articles=[];seen=set(old_sh);titles=set(old_titles);audit=[]
    for x in candidates:
        s=shingles(x['abstract']);title=norm(x['title']);status='accepted'
        if x['doi'] in mindat_overlap:status='Mindat_overlap'
        elif title in titles or s&seen:status='title_or_12word_overlap'
        if status=='accepted':articles.append(x);seen.update(s);titles.add(title)
        audit.append({**{k:v for k,v in x.items() if k!='abstract'},'status':status,'word_count':len(words(x['abstract'])),'abstract_hash':sha(norm(x['abstract']))})
    save(audit,'02_acquisition_audit.csv')
# Validate reused acquisition against old benchmark again.
assert all(x['doi'] not in old_dois and not (shingles(x['abstract'])&old_sh) for x in articles)
(private/'accepted_articles.json').write_text(json.dumps(articles,ensure_ascii=False),encoding='utf-8');save([{**{k:v for k,v in x.items() if k!='abstract'},'words':len(words(x['abstract'])),'hash':sha(norm(x['abstract']))} for x in articles],'03_article_manifest.csv')
coverage=pd.DataFrame([{'domain':d,'split':s,'articles':len(a),'words':sum(len(words(x['abstract'])) for x in a)} for d,s in [('ree','train'),('general','train'),('ree','validation'),('test','test')] for a in [[x for x in articles if x['domain']==d and x['split']==s]]]);save(coverage,'04_corpus_coverage.csv');log(coverage.to_string(index=False))
# Define all test probes before training, with article/term caps; new benchmark only.
probes=[];by=defaultdict(list)
for x in articles:
    if x['split']!='test':continue
    seen=set()
    for m in PROBERE.finditer(x['abstract']):
        cat,term=GLOOK[m.group().casefold()];key=(cat,term)
        if key in seen:continue
        seen.add(key);by[key].append(dict(doi=x['doi'],category=cat,term=term,surface=m.group(),start=m.start(),end=m.end()))
rng=random.Random(20261202)
for key,ps in sorted(by.items()):
    for p in rng.sample(ps,min(60,len(ps))):
        p['probe_id']=len(probes)
        if p['category']=='REE_mineral':
            others=[m for m in sorted(MINERALS) if m!=p['term']];p['candidates']=[p['surface']]+rng.sample(others,7)
        probes.append(p)
save([{**p,'candidates':'|'.join(p.get('candidates',[]))} for p in probes],'05_new_test_probes.csv')
counts=Counter(p['category'] for p in probes);log('New test probes: '+str(counts))
# Predeclared minimum data gates (pragmatic feasibility, not proof of power).
if any(row.articles < (100 if row.split=='train' else 25) or row.words < (20000 if row.split=='train' else 3500) for row in coverage.itertuples()) or counts['REE_mineral']<60 or len({p['term'] for p in probes if p['category']=='REE_mineral'})<8:
    package('DATA GATE NOT MET; no training. Need more suitable texts.');raise SystemExit(0)
if args.acquire_only or not args.reviewed_corpus:
    package('ACQUISITION COMPLETE; inspect corpus and licence metadata before training. Rerun with --reviewed-corpus PATH after review.');raise SystemExit(0)
assert torch.cuda.is_available();tok=AutoTokenizer.from_pretrained(ORIG,local_files_only=True,use_fast=True);assert tok.is_fast

def chunks(text):
    ids=tok(text,add_special_tokens=False,verbose=False)['input_ids'];return [[tok.cls_token_id]+ids[i:i+126]+[tok.sep_token_id] for i in range(0,len(ids),126) if len(ids[i:i+126])>=20]
train={d:[c for x in articles if x['domain']==d and x['split']=='train' for c in chunks(x['abstract'])] for d in ['ree','general']};n=min(map(len,train.values()));val=[c for x in articles if x['split']=='validation' for c in chunks(x['abstract'])];assert n>0 and val
log(f'Matched training chunks per condition: {n}; validation chunks {len(val)}')

def batchify(seq,gen,trainmode):
    length=max(map(len,seq));ids=torch.full((len(seq),length),tok.pad_token_id,dtype=torch.long);att=torch.zeros_like(ids);valid=torch.zeros_like(ids,dtype=torch.bool)
    for i,s in enumerate(seq):ids[i,:len(s)]=torch.tensor(s);att[i,:len(s)]=1;valid[i,1:len(s)-1]=True
    mask=(torch.rand(ids.shape,generator=gen)<.15)&valid
    for i in range(len(seq)):
        if not mask[i].any():mask[i,torch.where(valid[i])[0][0]]=True
    labels=ids.clone();labels[~mask]=-100
    if trainmode:
        r=torch.rand(ids.shape,generator=gen);ids[mask&(r<.8)]=tok.mask_token_id;randommask=mask&(r>=.8)&(r<.9);ids[randommask]=torch.randint(0,tok.vocab_size,ids.shape,generator=gen)[randommask]
    else:ids[mask]=tok.mask_token_id
    return ids.cuda(),att.cuda(),labels.cuda(),int(mask.sum())

def validate(m):
    m.eval();gen=torch.Generator().manual_seed(777);loss=0;count=0
    with torch.inference_mode():
        for i in range(0,len(val),BATCH):
            ids,att,y,nm=batchify(val[i:i+BATCH],gen,False);pred=m(input_ids=ids,attention_mask=att).logits;loss+=float(torch.nn.functional.cross_entropy(pred.reshape(-1,pred.shape[-1]),y.reshape(-1),ignore_index=-100,reduction='sum'));count+=nm
    return loss/count

def load_original():return AutoModelForMaskedLM.from_pretrained(ORIG,local_files_only=True,use_safetensors=False)
checkpoints=[];history=[]
for domain in ['ree','general']:
    for seed in SEEDS:
        random.seed(seed);torch.manual_seed(seed);torch.cuda.manual_seed_all(seed);gen=torch.Generator().manual_seed(seed);rng=random.Random(seed);selected=rng.sample(train[domain],n);m=load_original().cuda();optimizer=torch.optim.AdamW(m.parameters(),lr=LR,weight_decay=.01);scaler=torch.amp.GradScaler('cuda');name=f'{domain}_abstract_seed{seed}';folder=OUT/name;folder.mkdir();best=validate(m);bestepoch=0;path=folder/'best_state.pt';torch.save({'state_dict':m.state_dict()},path);updates=0;tokens=0
        history.append(dict(model=name,epoch=0,val_loss=best,updates=0,content_tokens=0));save(history,'06_training_history.csv')
        for ep in range(1,EPOCHS+1):
            m.train();rng.shuffle(selected);running=0;masked=0
            for i in range(0,n,BATCH):
                ss=selected[i:i+BATCH];ids,att,y,nm=batchify(ss,gen,True);optimizer.zero_grad(set_to_none=True)
                with torch.autocast(device_type='cuda',dtype=torch.float16):out=m(input_ids=ids,attention_mask=att,labels=y);loss=out.loss
                if not torch.isfinite(loss):raise RuntimeError('Nonfinite loss')
                scaler.scale(loss).backward();scaler.unscale_(optimizer);torch.nn.utils.clip_grad_norm_(m.parameters(),1.);scaler.step(optimizer);scaler.update();running+=float(loss)*nm;masked+=nm;updates+=1;tokens+=sum(len(s)-2 for s in ss)
            vl=validate(m);history.append(dict(model=name,epoch=ep,val_loss=vl,train_loss=running/masked,updates=updates,content_tokens=tokens));save(history,'06_training_history.csv');log(f'{name} epoch {ep}: validation {vl:.4f}')
            if vl<best:best=vl;bestepoch=ep;torch.save({'state_dict':m.state_dict()},path)
        checkpoints.append((name,path));log(f'{name}: selected epoch {bestepoch}, validation {best}');del m,optimizer,scaler;torch.cuda.empty_cache()
# Evaluate new test. Use same candidate identities, not equal-length candidate sets.
# Span alignment using common character-context window; candidate length can change token length.
lookup={x['doi']:x['abstract'] for x in articles};specs=[('Original',None)]+[(f'{d}_seed{s}',RUN/f'{d}_seed{s}'/'best_state.pt') for d in ['Asia','NorthAmerica_balanced','AllRegions_balanced'] for s in SEEDS]+checkpoints+[('Generic_DistilBERT','generic')]
rows=[];rank_rows=[];fail=[]
frequency=Counter()
for a in articles:
    if a['domain']=='ree' and a['split']=='train':
        frequency.update(LOOK[m.group().casefold()] for m in MINRE.finditer(a['abstract']))
for p in probes:
    if 'candidates' in p:
        labels=[p['term']]+p['candidates'][1:]; freq=[frequency[w] for w in labels]; top=max(freq); p['frequency_top1']=1/freq.count(top) if freq[0]==top else 0.
def encode_candidate(tokenizer,p,candidate):
    text=lookup[p['doi']];a=max(0,p['start']-220);b=min(len(text),p['end']+220);before=text[a:p['start']];after=text[p['end']:b];s=before+candidate+after;offset=len(before);e=tokenizer(s,add_special_tokens=False,return_offsets_mapping=True,truncation=False,verbose=False);ids=e['input_ids'];pos=[i for i,(x,y) in enumerate(e['offset_mapping']) if y>offset and x<offset+len(candidate) and y>x];
    if not pos or e['offset_mapping'][pos[0]][0]!=offset or e['offset_mapping'][pos[-1]][1]!=offset+len(candidate) or tokenizer.unk_token_id in [ids[i] for i in pos]:return None
    left=max(0,min(pos[0]-(126-len(pos))//2,max(0,len(ids)-126)));window=ids[left:left+126];positions=[i-left+1 for i in pos];target=[ids[i] for i in pos];seq=[tokenizer.cls_token_id]+window+[tokenizer.sep_token_id];
    if min(positions)<1 or max(positions)>len(window):return None
    for i in positions:seq[i]=tokenizer.mask_token_id
    return seq,positions,target

def evaluate_model(name,m,t):
    m=m.cuda().eval();cases=[]
    for p in probes:
        options=p.get('candidates',[p['surface']]);enc=[encode_candidate(t,p,w) for w in options]
        if any(x is None for x in enc):fail.append(dict(model=name,probe_id=p['probe_id']));continue
        cases.extend((p,k,item) for k,item in enumerate(enc))
    scores=defaultdict(dict);correct={}
    with torch.inference_mode():
        for i in range(0,len(cases),16):
            batch=cases[i:i+16];length=max(len(x[2][0]) for x in batch);ids=torch.full((len(batch),length),t.pad_token_id,dtype=torch.long);att=torch.zeros_like(ids)
            for j,(_,_,(s,_,_)) in enumerate(batch):ids[j,:len(s)]=torch.tensor(s);att[j,:len(s)]=1
            logits=m(input_ids=ids.cuda(),attention_mask=att.cuda()).logits
            for j,(p,k,(_,pos,y)) in enumerate(batch):
                target=torch.tensor(y,device='cuda');l=logits[j,pos].float();ll=float(l.log_softmax(-1)[torch.arange(len(y),device='cuda'),target].mean());scores[p['probe_id']][k]=ll
                if k==0:correct[p['probe_id']]=(int((l.argmax(-1)==target).all()),len(y))
    for p in probes:
        ix=p['probe_id'];sc=scores.get(ix)
        if not sc:continue
        ex,pieces=correct[ix];r=dict(model=name,probe_id=ix,doi=p['doi'],category=p['category'],term=p['term'],exact=ex,pieces=pieces,loss=-sc[0]);
        if 'candidates' in p:
            rank=1+sum(v>sc[0]+1e-10 for k,v in sc.items() if k!=0);ties=sum(abs(v-sc[0])<=1e-10 for k,v in sc.items() if k!=0);r.update(candidate_top1=(1/(1+ties) if rank==1 else 0.),candidate_mrr=float(np.mean([1/j for j in range(rank,rank+ties+1)])),candidate_count=len(sc),random_top1=1/len(sc),frequency_top1=p['frequency_top1']);rank_rows.extend(dict(model=name,probe_id=ix,candidate=p['candidates'][k],score=v) for k,v in sc.items())
        rows.append(r)
    log(f'{name}: {len(scores)} new test probes');save(rows,'07_predictions.csv');return m
for name,path in specs:
    generic=path=='generic';t=AutoTokenizer.from_pretrained('distilbert/distilbert-base-uncased',local_files_only=True,use_fast=True) if generic else tok;m=AutoModelForMaskedLM.from_pretrained('distilbert/distilbert-base-uncased',local_files_only=True) if generic else load_original()
    if path is not None and not generic:m.load_state_dict(torch.load(path,map_location='cpu',weights_only=True)['state_dict'],strict=True)
    m=evaluate_model(name,m,t);del m;torch.cuda.empty_cache()
save(rank_rows,'08_candidate_scores.csv');save(fail,'09_alignment_failures.csv');df=pd.DataFrame(rows);common=df.groupby('probe_id').model.nunique();common=common[common==len(specs)].index;df=df[df.probe_id.isin(common)].copy();term=df.groupby(['model','category','term']).agg(exact=('exact','mean'),candidate_top1=('candidate_top1','mean'),candidate_mrr=('candidate_mrr','mean'),probes=('probe_id','size')).reset_index();save(term,'10_term_metrics.csv');save(df[df.model=='Original'].groupby(['category','term'])[['random_top1','frequency_top1']].mean().reset_index(),'10b_fixed_candidate_baselines_by_term.csv');summary=term.groupby(['model','category']).agg(exact=('exact','mean'),candidate_top1=('candidate_top1','mean'),candidate_mrr=('candidate_mrr','mean'),probes=('probes','sum'),terms=('term','size')).reset_index();save(summary,'11_common_probe_macro_summary.csv');log(summary.to_string(index=False))
# Article-cluster paired bootstrap, micro-probe differences, common probes only.
boot=[];ref=df[df.model=='Original'];rng=np.random.default_rng(42)
for name in df.model.unique():
    if name=='Original':continue
    for cat in df.category.unique():
        a=df[(df.model==name)&(df.category==cat)].merge(ref[ref.category==cat],on=['probe_id','doi'],suffixes=('_a','_b'))
        for metric in ['exact','candidate_top1']:
            v=a[['doi',metric+'_a',metric+'_b']].dropna().copy();v['delta']=v[metric+'_a']-v[metric+'_b'];g=v.groupby('doi').delta.agg(['sum','size']);
            if len(g)<2:continue
            ix=rng.integers(0,len(g),size=(2000,len(g)));arr=g.to_numpy();vals=arr[ix,0].sum(1)/arr[ix,1].sum(1);ci=np.quantile(vals,[.025,.975]);boot.append(dict(model=name,reference='Original',category=cat,metric=metric,delta=v.delta.mean(),low=ci[0],high=ci[1],articles=len(g),probes=len(v)))
# Direct matched-seed REE vs genre control, rather than just versus original.
for seed in SEEDS:
    for cat in df.category.unique():
        aa=df[(df.model==f'ree_abstract_seed{seed}')&(df.category==cat)].merge(df[(df.model==f'general_abstract_seed{seed}')&(df.category==cat)],on=['probe_id','doi'],suffixes=('_a','_b'))
        for metric in ['exact','candidate_top1']:
            v=aa[['doi',metric+'_a',metric+'_b']].dropna().copy();v['delta']=v[metric+'_a']-v[metric+'_b'];g=v.groupby('doi').delta.agg(['sum','size'])
            if len(g)<2:continue
            ix=rng.integers(0,len(g),size=(2000,len(g)));arr=g.to_numpy();vals=arr[ix,0].sum(1)/arr[ix,1].sum(1);ci=np.quantile(vals,[.025,.975]);boot.append(dict(model=f'ree_abstract_seed{seed}',reference=f'general_abstract_seed{seed}',category=cat,metric=metric,delta=v.delta.mean(),low=ci[0],high=ci[1],articles=len(g),probes=len(v)))
save(boot,'12_paired_article_bootstrap.csv');package('TRAINING AND NEW TEST COMPLETE')
