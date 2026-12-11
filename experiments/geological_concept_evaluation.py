import torch
import re, csv, random, math, time
from pathlib import Path
from collections import defaultdict
import numpy as np
from transformers import AutoTokenizer, AutoModelForMaskedLM

BASE=Path(r'C:\minerals-vietnam')/ 'GeoCorpus'
DATA=BASE/'processed/nlp/regional'
RUN=BASE/'nlp_experiments/mega_regional_dapt'
OUT=BASE/'nlp_experiments/concept_evaluation'; OUT.mkdir(parents=True,exist_ok=True)
ORIG=BASE/'models/Canadian_DistilBERT'
assert torch.cuda.is_available()
tok=AutoTokenizer.from_pretrained(ORIG,local_files_only=True,use_fast=True)
assert tok.is_fast
# Predeclared lexical probes; associated terms are not diagnostic of REE deposits.
terms={'REE_minerals':'monazite bastnasite bastnäsite xenotime allanite loparite parisite synchysite euxenite fergusonite'.split(), 'REE_associated':'carbonatite carbonatites syenite syenites nepheline apatite fluorite pegmatite pegmatites'.split(), 'geology':'granite basalt gabbro diorite sandstone limestone shale quartz feldspar pyrite chalcopyrite galena sphalerite magnetite hematite calcite dolomite schist gneiss skarn intrusion intrusive sedimentary metamorphic hydrothermal breccia sulphide sulfide'.split(), 'ordinary':'the and with from which were have this that their also near some found between within'.split()}
lookup={w.casefold():c for c,ws in terms.items() for w in ws}
models=[('Original',None)]+[(f'{c}_seed{s}',RUN/f'{c}_seed{s}'/'best_state.pt') for c in ['Asia','NorthAmerica_balanced','AllRegions_balanced'] for s in [42,123]]
for _,p in models:
    if p is not None: assert p.is_file(),p

def write(path,rows):
    if rows:
        with path.open('w',encoding='utf-8',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)

# Select at most one occurrence per term per document, cap each term/region.
items=[]; rng=random.Random(2026)
for region in ['Asia','Canada','USA']:
    groups=defaultdict(list)
    texts=[x.strip() for x in (DATA/f'{region}_test.txt').read_text(encoding='utf-8').splitlines() if x.strip()]
    for i,text in enumerate(texts):
        seen=set()
        for m in re.finditer(r'\b[^\W\d_]+\b',text):
            word=m.group().casefold()
            if word not in lookup or word in seen: continue
            seen.add(word); groups[word].append((i,text,m.start(),m.end()))
    for word,group in sorted(groups.items()):
        for i,text,a,b in rng.sample(group,min(250,len(group))):
            enc=tok(text,return_offsets_mapping=True,truncation=True,max_length=128)
            ids=enc['input_ids']; offsets=enc['offset_mapping']
            pos=[j for j,(x,y) in enumerate(offsets) if y>a and x<b and y>x]
            if not pos or offsets[pos[0]][0]!=a or offsets[pos[-1]][1]!=b: continue
            target=[ids[j] for j in pos]; masked=ids.copy()
            for j in pos: masked[j]=tok.mask_token_id
            # Shuffle non-special context tokens, preserving target span and length.
            other=[j for j in range(1,len(ids)-1) if j not in pos]
            shuffled=masked.copy(); vals=[masked[j] for j in other]; rng.shuffle(vals)
            for j,v in zip(other,vals): shuffled[j]=v
            items.append(dict(region=region,doc=i,term=word,category=lookup[word],pos=pos,target=target,normal=masked,shuffled=shuffled))
print('Probe counts:',dict(__import__('collections').Counter((x['region'],x['category']) for x in items)),flush=True)
assert items
write(OUT/'probe_manifest.csv',[{k:x[k] for k in ['region','doc','term','category']}|{'pieces':len(x['target'])} for x in items])
allrows=[]
for name,path in models:
    print('Loading',name,flush=True)
    model=AutoModelForMaskedLM.from_pretrained(ORIG,local_files_only=True,use_safetensors=False)
    if path is not None:
        ck=torch.load(path,map_location='cpu',weights_only=True); model.load_state_dict(ck['state_dict'],strict=True); del ck
    model=model.cuda().eval(); rows=[]
    with torch.inference_mode():
        for start in range(0,len(items),16):
            batch=items[start:start+16]
            for context in ['normal','shuffled']:
                n=max(len(x[context]) for x in batch)
                ids=torch.full((len(batch),n),tok.pad_token_id,dtype=torch.long); att=torch.zeros_like(ids)
                for i,x in enumerate(batch):
                    seq=x[context]; ids[i,:len(seq)]=torch.tensor(seq); att[i,:len(seq)]=1
                logits=model(input_ids=ids.cuda(),attention_mask=att.cuda()).logits
                for i,x in enumerate(batch):
                    scores=logits[i,x['pos']].float(); target=torch.tensor(x['target'],device='cuda'); losses=torch.nn.functional.cross_entropy(scores,target,reduction='none'); pred=scores.argmax(-1)
                    rows.append(dict(model=name,region=x['region'],doc=x['doc'],term=x['term'],category=x['category'],context=context,pieces=len(x['target']),loss=float(losses.mean()),exact=int((pred==target).all()),piece_correct=int((pred==target).sum())))
    write(OUT/f'{name}_probes.csv',rows); allrows.extend(rows); del model; torch.cuda.empty_cache(); print('Completed',name,flush=True)
write(OUT/'all_probes.csv',allrows)
# Term-macro averages reduce dominance of frequent words. Document bootstrap is paired within region/category.
groups=defaultdict(list)
for r in allrows: groups[(r['model'],r['region'],r['category'],r['context'])].append(r)
summary=[]
for (model,region,cat,context),rs in sorted(groups.items()):
    byterm=defaultdict(list)
    for r in rs: byterm[r['term']].append(r)
    summary.append(dict(model=model,region=region,category=cat,context=context,examples=len(rs),terms=len(byterm),documents=len(set(r['doc'] for r in rs)),macro_term_loss=float(np.mean([np.mean([r['loss'] for r in v]) for v in byterm.values()])),macro_term_exact=float(np.mean([np.mean([r['exact'] for r in v]) for v in byterm.values()]))))
write(OUT/'summary.csv',summary)
print('FINISHED',time.strftime('%Y-%m-%d %H:%M:%S'),OUT,flush=True)
