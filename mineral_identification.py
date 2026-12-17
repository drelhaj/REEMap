"""REEMap mineral identification, one-machine offline experiment (Python 3.10+).
Run: py -3 -u mineral_identification.py
Same command resumes. See --help. All data and model inputs are read-only.
The local working directory contains private excerpts and local model checkpoints.
"""
from __future__ import annotations
import argparse
import contextlib
import csv
import gzip
import hashlib
import io
import json
import math
import os
from pathlib import Path
import random
import re
import shutil
import socket
import sys
import time
import unicodedata
import zipfile
from collections import Counter, defaultdict

SEEDS = (42, 123, 271, 811, 2027)
NAMES = """monazite bastnasite xenotime allanite loparite parisite synchysite euxenite
fergusonite gadolinite samarskite cerianite britholite chevkinite ancylite rhabdophane
florencite churchite steenstrupine aeschynite tengerite huanghoite davidite mosandrite
rinkite eudialyte""".split()
REGIONS = ('Asia', 'Canada', 'USA')
ALIASES = {k:k for k in NAMES}
ALIASES.update({'bastnäsite':'bastnasite','bastnaesite':'bastnasite','eschynite':'aeschynite'})
# Include common plurals and species suffixes such as monazite-(Ce).
MINERAL = re.compile(r'(?<!\w)('+'|'.join(sorted(ALIASES,key=len,reverse=True))+
                     r')(?:s\b)?(?:[-‐‑–]\([A-Za-z]{1,3}\))?(?!\w)',re.I)
LEX = re.compile(r'[^\W\d_]+',re.UNICODE)
SPLIT_SALT = 'REEMAP-mineral-document-holdout-v1'
TRAIN_ARMS = ('matched_mlm','mineral_multitask')
REFS = ('canadian_frozen','regional_frozen')
HERE = Path(__file__).resolve()
def sha(x):
    return hashlib.sha256(x.encode('utf8')).hexdigest()
def file_sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''): h.update(block)
    return h.hexdigest()
def say(*args):
    print(time.strftime('%Y-%m-%d %H:%M:%S'),*args,flush=True)
def atomic(path, writer, binary=False):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_name(path.name+'.writing')
    with tmp.open('wb' if binary else 'w', **({} if binary else {'encoding':'utf8','newline':''})) as f:
        writer(f); f.flush(); os.fsync(f.fileno())
    os.replace(tmp,path)
def save(path,obj):
    atomic(path,lambda f:json.dump(obj,f,ensure_ascii=False,indent=2,allow_nan=False))
def load(path):
    return json.loads(path.read_text(encoding='utf8'))
def table(path,rows,fields):
    def write(f):
        w=csv.DictWriter(f,fieldnames=fields,extrasaction='ignore'); w.writeheader();w.writerows(rows)
    atomic(path,write)
@contextlib.contextmanager
def locked(out):
    f=(out/'writer.lock').open('a+b')
    if not f.tell(): f.write(b'0'); f.flush()
    f.seek(0)
    try:
        if os.name=='nt':
            import msvcrt
            msvcrt.locking(f.fileno(),msvcrt.LK_NBLCK,1)
        else:
            import fcntl
            fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
    except OSError:
        f.close()
        raise RuntimeError('Another process owns this experiment directory.')
    try: yield
    finally: f.close()

def doi(x):
    v=re.sub(r'^(?:https?://(?:dx\.)?doi\.org/|doi:\s*)','',str(x or '').strip(),flags=re.I).lower()
    return v if re.fullmatch(r'10\.\d{4,9}/\S+',v) else ''
def licensed(s):
    return bool(re.fullmatch(r'(?:https?://(?:www\.)?creativecommons\.org/(?:licenses/by|publicdomain/zero)/[\d.]+/?|cc[- ]?by(?:[ -][\d.]+)?|cc[- ]?0(?:[ -][\d.]+)?)',str(s).strip(),re.I))
def normal(s):
    return ' '.join(LEX.findall(unicodedata.normalize('NFKC',s).casefold()))
def shingles(s):
    words=normal(s).split()
    return {hashlib.blake2b(' '.join(words[i:i+12]).encode(),digest_size=12).digest()
            for i in range(len(words)-11)}
def probes(text):
    # One deterministic passage per mineral per document, centred on its first usable mention.
    text=' '.join(unicodedata.normalize('NFKC',text).split())
    seen=set(); rows=[]
    for m in MINERAL.finditer(text):
        label=ALIASES[m[1].casefold()]
        if label in seen: continue
        left=' '.join(text[max(0,m.start()-1200):m.start()].split()[-52:])
        right=' '.join(text[m.end():m.end()+1200].split()[:52])
        if len(LEX.findall(left+' '+right))<10: continue
        seen.add(label)
        rows.append(dict(label=label,left=left,surface=m[0],right=right))
    return rows
def safe_context(text,label):
    return MINERAL.sub(lambda m:' [MASK] ' if ALIASES[m[1].casefold()]==label else m[0],text)
def excerpt(r):
    return ' '.join((r['left'],r['surface'],r['right']))
def old_paths(project, roots, pattern):
    files=set()
    for root in (project,*roots):
        if root.is_dir():
            files.update(p.resolve() for p in root.glob(pattern) if p.is_file())
    return sorted(files,key=str)
def pick(candidates,description):
    for p in candidates:
        if p and p.exists():return p.resolve()
    raise FileNotFoundError(f'Cannot locate {description}. Tried: '+', '.join(str(p) for p in candidates if p))

def rr_sql(path, start, wanted):
    import sqlite3, os, contextlib
    def stable():
        for suffix in ('-wal','-journal'):
            try:
                if os.stat(str(path)+suffix).st_size:
                    raise RuntimeError('SQLite sidecar present. Deferred for consistency: '+suffix)
            except FileNotFoundError:
                pass
        st=path.stat()
        return st.st_size, st.st_mtime_ns
    before=stable()
    uri=path.absolute().as_uri()
    if uri.startswith('file://') and not uri.startswith('file:///'):
        uri='file:////'+uri[7:]  # SQLite UNC path with an empty URI authority
    with contextlib.closing(sqlite3.connect(uri+'?mode=ro&immutable=1',uri=True)) as db:
        db.execute('PRAGMA query_only=ON')
        db.execute('PRAGMA trusted_schema=OFF')
        db.execute('PRAGMA cache_size=-8192')
        tabs={r[0] for r in db.execute("SELECT name FROM sqlite_master WHERE type='table' AND upper(sql) NOT LIKE 'CREATE VIRTUAL%'")}
        tables=[t for t in ('records','docs','documents','articles','localities','occurrences','payload') if t in tabs]
        if not tables:
            raise ValueError('No recognised research record table')
        db.row_factory=sqlite3.Row
        for j,t in enumerate(tables):
            # Decouple checkpoint keys when a SQLite file contains several tables.
            offset=j*(1<<53)
            if start>=offset+(1<<53):
                continue
            cols={r[1] for r in db.execute('PRAGMA table_info("'+t+'")')}
            if {'rowid','_rowid_','oid'} & {c.lower() for c in cols}:
                raise ValueError('Ambiguous rowid in '+t)
            filt=" AND (text_type IS NULL OR text_type!='structured_only')" if 'text_type' in cols else ''
            ids=sorted(int(loc.split(':')[-1]) for loc in wanted if loc.startswith(t+':'))
            for start_at in range(0,len(ids),300):
                group=ids[start_at:start_at+300]
                sql=('SELECT rowid AS rr_checkpoint, * FROM "'+t+'" WHERE rowid IN ('+
                     ','.join('?' for _ in group)+')'+filt+' ORDER BY rowid')
                for r in db.execute(sql,group):
                    yield offset+r[0],t+':'+str(r[0]),dict(r),t
        if before!=stable():
            raise RuntimeError('SQLite source changed while reading')

def rr_json(path):
    import json
    names=('localities','features','articles','records','results','documents','occurrences','data','items','message.items')
    with path.open('rb') as f:
        if path.stat().st_size<=16*1024**2:
            obj=json.load(f)
            if isinstance(obj,dict):
                for key in names:
                    seq=obj.get(key)
                    if key=='message.items' and isinstance(obj.get('message'),dict):
                        seq=obj['message'].get('items')
                    if isinstance(seq,list):
                        for row in seq:
                            yield row,key
                        return
                yield obj,''
            elif isinstance(obj,list):
                for row in obj:
                    yield row,''
            return
        import ijson
        pos=3 if f.read(3)==b'\xef\xbb\xbf' else 0
        f.seek(pos)
        for key,event,_ in ijson.parse(f):
            if event=='start_array' and (key=='' or key in names):
                f.seek(pos)
                for row in ijson.items(f,key+'.item' if key else 'item'):
                    yield row,key
                return
        raise ValueError('Large JSON has no supported record array')

def rr_xml(path):
    import xml.etree.ElementTree as ET
    # JATS title, abstract and body only. Exclude affiliations, references and tables.
    tag=lambda e:e.tag.rsplit('}',1)[-1]
    content=lambda e:' '.join(''.join(e.itertext()).split())
    skip={'ref-list','table-wrap','supplementary-material','ack','permissions','graphic','fig','fn-group'}
    def body(e):
        if tag(e) in skip: return
        if tag(e) in ('p','title'):
            yield content(e)
        else:
            for child in e: yield from body(child)
    with path.open('rb') as f:
        for _,e in ET.iterparse(f,events=('end',)):
            if tag(e) in ('member','featureMember'):
                for feat in e:
                    yield {tag(c):content(c) for c in feat if not len(c)},'features'
                e.clear()
            elif tag(e)=='article':
                front=next((x for x in e.iter() if tag(x)=='article-meta'),None)
                if front is None: front=e
                title=next((content(x) for x in front.iter() if tag(x)=='article-title'),'')
                abstract=next((content(x) for x in front.iter() if tag(x)=='abstract'),'')
                doi=next((content(x) for x in front.iter() if tag(x)=='article-id' and x.get('pub-id-type')=='doi'),'')
                lic=next((v for x in front.iter() if tag(x)=='license' for k,v in x.attrib.items() if k.endswith('href')),'')
                sections=[title,abstract]
                for b in e:
                    if tag(b)=='body': sections.extend(body(b))
                yield {'doi':doi,'title':title,'licence':lic,'text':'\n\n'.join(s for s in sections if s)},'articles'
                e.clear()

def rr_rows(path,kind,start,wanted):
    import csv, json
    if kind=='sqlite':
        yield from rr_sql(path,start,wanted)
    elif kind in ('csv','tsv','jsonl'):
        csv.field_size_limit(max(csv.field_size_limit(),32*1024**2))
        with path.open('r',encoding='utf-8-sig',newline='') as f:
            if kind=='jsonl':
                for i,line in enumerate(f,1):
                    if i>start and line.strip():
                        yield i,'line:'+str(i),json.loads(line),''
            else:
                sep='\t' if kind=='tsv' else ','
                first=f.readline()
                if sep==',' and first.count(';')>first.count(','): sep=';'
                f.seek(0)
                for i,row in enumerate(csv.DictReader(f,delimiter=sep),1):
                    if i>start: yield i,'record:'+str(i),row,''
    elif kind in ('xml','json'):
        for i,(row,key) in enumerate(rr_xml(path) if kind=='xml' else rr_json(path),1):
            if i>start: yield i,(key or 'record')+':'+str(i),row,key
    elif kind=='parquet':
        import pyarrow.parquet as pq
        i=0
        with pq.ParquetFile(path) as pf:
            # Exclude known large media/embedding columns before decoding pages.
            cols=[k for k in pf.schema_arrow.names if k.lower() not in ('image','images','geometry','embedding','vector','audio','pixels','bytes','blob')]
            for j in range(pf.num_row_groups):
                count=pf.metadata.row_group(j).num_rows
                if i+count<=start:
                    i+=count
                    continue
                for b in pf.iter_batches(batch_size=128,row_groups=[j],columns=cols,use_threads=False):
                    for row in b.to_pylist():
                        i+=1
                        if i>start: yield i,'record:'+str(i),row,''
    elif kind=='xlsx':
        from openpyxl import load_workbook
        wb=load_workbook(path,read_only=True,data_only=True,keep_links=False)
        try:
            i=0
            for j,ws in enumerate(wb.worksheets,1):
                rows=ws.iter_rows(values_only=True)
                fields=next(rows,())
                for k,vals in enumerate(rows,2):
                    i+=1
                    if i>start: yield i,'sheet%d:row%d'%(j,k),dict(zip(fields,vals)),''
        finally:
            wb.close()
    else:
        raise ValueError('Unsupported reader '+str(kind))

def iter_records(path, kind, wanted):
    """Yield checkpoint, locator, narrative, location field, role, public identifier, licence."""
    import json,re
    from pathlib import Path
    path=Path(path)
    name=path.name.casefold()
    directories={d.casefold() for d in path.parts}
    normalise=re.compile(r'[\W_]+').sub
    def keys(d): return {normalise('',str(k).lower()):v for k,v in d.items() if k}
    def pick(d,*fields):
        for k in fields:
            v=d.get(k)
            if isinstance(v,str) and v.strip(): return v.strip()
        return ''
    def unpack(x):
        if isinstance(x,str) and x.lstrip().startswith('{'): x=json.loads(x)
        return x if isinstance(x,dict) else {}
    nar=('text','fulltext','bodytext','articletext','abstract','description','descrip','descript',
         'unitdesc','unitdescription','lithdesc','lithdescription','fulldesc','descriptionlong',
         'descriptionshort','geologicaldescription','geologydescription','descriptionen','descriptionfr',
         'descripen','descripfr','unitdescriptiontext','descriptiontext','beschreibung','descripcion',
         'descricao','legenddescription','legendtext','unitdetails','mapunitdescription','rockdesc',
         'lithodemicdescription','lithostratigraphicdescription','lithologydescription','geology','comments','remarks')
    countries=('observationcountry','samplecountry','sitecountry','locationcountry','depositcountry','countryname','country','countrycode','iso3','iso2')
    for i,loc,obj,table in rr_rows(path,kind,0,wanted):
        if not isinstance(obj,dict): continue
        outer=pick(obj,'kind').lower()
        if outer in ('translation','summary','qa','knowledge','parallel','summarisation','generated'): continue
        for k in ('payload','record','data','properties','attributes'):
            if k in obj:
                nested=unpack(obj[k])
                if nested: obj={**obj,**nested}
        if obj.get('text_type')=='structured_only': continue
        d=keys(obj)
        if any(k in d for k in ('question','answer','prediction','generatedtext','translation','targettext','expertlabel','prompt','captioncandidate','captioncandidates')): continue
        text=pick(d,*nar)
        if not text or text==pick(d,'structured') or pick(d,'texttype')=='structured_only': continue
        source=pick(d,'source').lower()
        cat=pick(d,'category').lower()
        if name=='variants.csv' or source.startswith('existing_matched_corpus:') or pick(d,'sourcetable')=='variants':
            role='masked_map'
        elif outer=='multilingual' or source=='wikipedia' or 'pageid' in d or name=='wiki.sqlite':
            role='reference'
        elif cat=='mineral_occurrence' or table in ('occurrences','localities') or 'occurrences' in directories or 'localities' in name or 'mineral_occurrence' in name or any(x in d for x in ('commods','reemins','deposittypes','deptype','localityid','occurrenceid','sampleid','samplecountry','depositcountry','observationcountry','sitecountry')):
            role='occurrence'
        elif outer=='article' or table in ('articles','docs','message.items') or any(x in d for x in ('abstract','journal','pmcid','doi')) or name=='articles.json':
            role='article'
        elif cat=='geological_map_candidate' or (pick(d,'texttype') in ('description_candidate','short_description') and cat!='mixed_text_corpus') or any(k in d for k in ('mapunit','unitid','unitdesc','mapunitid','lithdesc','unitdescription','mapunitdescription','rocktype','lithology')) or ('featureid' in d and 'layer' in d):
            role='survey'
        else: role='unknown'
        country=''
        if role in ('survey','occurrence','masked_map'):
            country=pick(d,*countries)
            # Earlier discovery could copy a search query or file path into country.
            if 'attributesjson' in d and role!='masked_map':
                attrs=keys(unpack(d['attributesjson']))
                country=pick(attrs,*countries) or pick(keys(unpack(attrs.get('decoded'))),*countries) or pick(keys(unpack(attrs.get('original'))),*countries)
                if not country and ('nzl_gns_250k' in source or 'gns_250k_geological_units' in source): country='New Zealand'
                if not country and ('nbgs_bedrock_geology' in source): country='Canada'
            if len(country)>90 or country.casefold() in {'n/a','unknown','unresolved','none','global','multiple','null','world','international','various'} or re.search(r'[\d/;|@:=\n\r\t]',country): country=''
        doi=re.sub(r'^(?:https?://(?:dx\.)?doi\.org/|doi:\s*)','',pick(d,'doi'),flags=re.I)
        ref=doi.lower() if re.fullmatch(r'10\.\d{4,9}/[-\w.;()/:+]{1,200}',doi) else ''
        if not ref:
            ref=pick(d,'pmcid','pmid','sourceid')
            if not re.fullmatch(r'(?:PMC\d+|\d{1,12}|pmc:PMC\d+)',ref,re.I): ref=''
        licence=pick(d,'licence','license','licencestatus','licensestatus','licencecandidate','licensecandidate')
        if len(licence)>150 or re.search(r'[?@\n\r\t]|^[=+\-]',licence): licence='review required'
        yield i,loc,text,country,role,ref,licence


def records_from_archive(a,out):
    """Use the frozen full-corpus screen as an index, never as a relevance label."""
    cache=out/'source_cache';cache.mkdir(exist_ok=True)
    with zipfile.ZipFile(a.archive) as z:
        roots={k:Path(v) for k,v in json.loads(z.read('corpus/roots.json'))['locations'].items()}
        roots.update({'root1':a.g,'root2':a.r,'root3':a.project})
        index=defaultdict(dict);counts=Counter()
        with z.open('corpus/screened_records.csv.gz') as buf, gzip.GzipFile(fileobj=buf) as raw:
            for row in csv.DictReader(io.TextIOWrapper(raw,encoding='utf-8-sig')):
                counts['rows_indexed']+=1
                if not int(row['n_broad']):continue
                counts['broad_cue_rows']+=1
                if row['source_role']!='article' or not doi(row['public_id']) or not licensed(row['licence']):continue
                counts['eligible_article_rows']+=1
                index[row['source']][row['locator']]=(row['text_sha256'],doi(row['public_id']),row['licence'])
        # Narrow I/O using the prior sparse term index. Keep all broad rows if the older
        # archive lacks this optional index. Candidate status is verified from raw text.
        if 'corpus/passages_sparse.csv.gz' in z.namelist():
            candidates={h for group in index.values() for h,_,_ in group.values()}
            target_hashes=set()
            with z.open('corpus/passages_sparse.csv.gz') as buf,gzip.GzipFile(fileobj=buf) as raw:
                for row in csv.DictReader(io.TextIOWrapper(raw,encoding='utf-8-sig')):
                    if row['text_sha256'] in candidates and MINERAL.search(row['terms']):
                        target_hashes.add(row['text_sha256'])
            index={src:{k:v for k,v in group.items() if v[0] in target_hashes} for src,group in index.items()}
            index={src:group for src,group in index.items() if group}
        counts['candidate_sources']=len(index)
        say('Indexed candidate sources:',len(index))
    recovered=set();docs=[];issues=[]
    # Prefer flat exports over a second read of duplicate rows in large network databases.
    for src,req in sorted(index.items(),key=lambda x:(Path(x[0]).suffix.lower() in ('.sqlite','.db'),x[0])):
        root,rel=src.split('/',1)
        if '..' in Path(rel).parts or Path(rel).is_absolute() or Path(rel).drive:raise ValueError(src)
        path=roots[root]/rel;key=sha(src);cp=cache/(key+'-'+sha(str(sorted(req.items())))[:16]+'.json')
        if cp.is_file():
            result=load(cp)
        else:
            needed={k:v for k,v in req.items() if (v[0],v[1]) not in recovered}
            if not needed:continue
            found=[];new_docs=[]
            try:
                ext=path.suffix.lower()[1:];kind={'db':'sqlite','sqlite3':'sqlite','geojson':'json','nxml':'xml'}.get(ext,ext)
                say('Reading',src,'for',len(needed),'candidate records')
                with contextlib.closing(iter_records(path,kind,set(needed))) as reader:
                    for _,loc,text,*_ in reader:
                        if loc not in needed:continue
                        h,docid,lic=needed[loc]
                        if sha(' '.join(unicodedata.normalize('NFKC',text).split()))!=h:continue
                        del needed[loc];found.append([h,docid])
                        rows=probes(text)
                        if rows:new_docs.append(dict(id=docid,title='',source=src,licence=lic,probes=rows,role='new'))
                        if not needed:break
            except (OSError,ValueError,RuntimeError,ImportError,UnicodeError, __import__('sqlite3').Error) as e:
                issues.append({'source':src,'error':str(e)})
            result={'found':found,'docs':new_docs}
            if not needed:save(cp,result)
        docs.extend(result['docs']);recovered.update(tuple(x) for x in result['found'])
    all_expected={(h,d) for group in index.values() for h,d,_ in group.values()}
    missing=all_expected-recovered
    save(out/'recovery.json',dict(counts=dict(counts),expected_unique=len(all_expected),
        recovered_unique=len(recovered),missing=sorted(missing),issues=issues))
    if missing:
        say('Recovery shortfall:',len(missing),'of',len(all_expected),'eligible unique records. See recovery.json.')
        if a.require_complete or not recovered:
            raise RuntimeError('Some eligible archived records could not be verified. Check recovery.json and the mapped drives before rerunning.')
    return docs

def additional_articles(a,out):
    """Pick up additional local JATS/NXML papers without fetching PDFs or duplicating article files."""
    import sqlite3
    from xml.etree.ElementTree import ParseError
    docs=[];stats=Counter();errors=[]
    def problem(exc):
        stats['access_errors']+=1
        if len(errors)<50:errors.append(str(exc))
    with contextlib.closing(sqlite3.connect(out/'jats_index.sqlite')) as db:
        db.execute('CREATE TABLE IF NOT EXISTS cache(path TEXT PRIMARY KEY, size INTEGER, mtime INTEGER, result TEXT)')
        for root in (a.g,a.r):
            say('Checking for local article XML under',root)
            for folder,dirs,files in os.walk(root,onerror=problem,followlinks=False):
                sub=Path(folder)
                dirs[:]=[n for n in dirs if not n.startswith(('.','$')) and n.lower() not in
                         ('node_modules','venv','__pycache__','system volume information') and not
                         (hasattr(os.path,'isjunction') and os.path.isjunction(sub/n)) and not (sub/n).is_symlink()]
                for name in files:
                    suffix=Path(name).suffix.lower()
                    if suffix!='.nxml' and not (suffix=='.xml' and any(w in folder.lower() for w in
                         ('article','reecorpus','pmc','fulltext','full_text','jats','geocorpus','xml'))):continue
                    path=sub/name
                    try:
                        st=path.stat()
                        rec=db.execute('SELECT result FROM cache WHERE path=? AND size=? AND mtime=?',
                            (str(path),st.st_size,st.st_mtime_ns)).fetchone()
                        if rec:
                            docs.extend(json.loads(rec[0]));stats['reused']+=1;continue
                        new=[]
                        for d,kind in rr_xml(path):
                            if kind!='articles' or not doi(d['doi']) or not licensed(d['licence']):continue
                            hits=probes(d['text'])
                            if hits:new.append(dict(id=doi(d['doi']),title=normal(d.get('title','')),source=str(path),
                                                    licence=d['licence'],role='new',probes=hits))
                        db.execute('INSERT OR REPLACE INTO cache VALUES(?,?,?,?)',(str(path),st.st_size,st.st_mtime_ns,json.dumps(new)))
                        docs.extend(new);stats['parsed']+=1
                        if stats['parsed']%100==0:db.commit()
                    except (OSError,ParseError,ValueError) as e:problem(e)
            db.commit()
    save(out/'jats_audit.json',dict(counts=dict(stats),candidate_articles=len(docs),example_errors=errors))
    return docs

def make_corpus(a,out,regional_dir):
    old1=old_paths(a.project,[a.g,a.r],'REE_external_benchmark_*/local_abstracts_not_for_redistribution/candidate_abstracts.json')
    old2=old_paths(a.project,[a.g,a.r],'REE_FINAL_*/private/articles.json')
    old2+=old_paths(a.project,[a.g,a.r],'REE_specialist_*/private_text/accepted_articles.json')
    if a.old1:old1=[a.old1]
    if a.old2:old2=[a.old2]
    if not old1 or not old2:raise RuntimeError('Need both previous benchmark collections to protect the new test. Supply --old1 candidate_abstracts.json and/or --old2 articles.json if they were moved.')
    docs=[];reserved={};old_titles=set();old_grams=defaultdict(set)
    # Reserve all previous benchmark/acquisition articles before sampling new documents.
    def prior(rec,role,src):
        k=doi(rec.get('doi'));txt=rec.get('abstract','');title=normal(rec.get('title',''))
        if not k or not txt:return
        if title:old_titles.add(title)
        for g in shingles(txt):old_grams[g].add(k)
        priorities={'omit':0,'prior_train':1,'prior_val':2,'benchmark2':3,'benchmark1':4}
        prev=reserved.get(k)
        if prev and priorities[prev['role']]>=priorities[role]:return
        lic=rec.get('licence') or rec.get('permissive_metadata') or ''
        if role=='prior_train' and not licensed(lic):role='omit'
        reserved[k]=dict(id=k,title=title,source=str(src),licence=lic,role=role,probes=probes(txt))
    for p in old1:
        for r in load(p):
            prior(r,'benchmark1' if r.get('status','candidate')=='candidate' else 'omit',p)
    for p in old2:
        for r in load(p):
            role={'test':'benchmark2','validation':'prior_val','train':'prior_train'}.get(r.get('split'),'omit')
            prior(r,role,p)
    if not all(any(d['role']==s and d['probes'] for d in reserved.values()) for s in ('benchmark1','benchmark2')):
        raise RuntimeError('The supplied prior collections do not contain both labelled diagnostic sets.')
    docs.extend(records_from_archive(a,out))
    docs.extend(additional_articles(a,out))
    for extra in a.extra:
        with extra.open(encoding='utf-8-sig') as f:
            for row in map(json.loads,filter(str.strip,f)):
                k=doi(row.get('doi'));lic=row.get('licence') or row.get('license','')
                if k and licensed(lic):
                    rows=probes(row.get('abstract') or row.get('text',''))
                    if rows:docs.append(dict(id=k,role='new',licence=lic,source=str(extra),title=normal(row.get('title','')),probes=rows))
    audit=Counter();usable={}; seen_grams=set();seen_titles=set()
    def gramset(d):
        return set().union(*(shingles(excerpt(r)) for r in d['probes']))
    def take(d,split):
        usable[d['id']]=dict(d,split=split)
        seen_grams.update(gramset(d))
        if d['title']:seen_titles.add(d['title'])
    # Diagnostics use our fixed one-mention-per-mineral extraction; counts may differ from the published probes.
    for role in ('benchmark1','benchmark2','prior_val','prior_train'):
        for k,d in sorted(reserved.items()):
            if d['role']!=role or not d['probes']:continue
            grams=gramset(d)
            if any(old_grams[g]-{k} for g in grams) or grams & seen_grams or (d['title'] and d['title'] in seen_titles):
                audit['prior_overlap']+=1;continue
            take(d,{'prior_train':'train','prior_val':'validation'}.get(role,role))
    # For repeated versions of one DOI prefer the one containing the most target minerals.
    for d in sorted(docs,key=lambda x:(-len(x['probes']),x['id'],x['source'])):
        k=d['id']
        if k in reserved or k in usable or d['title'] and (d['title'] in old_titles or d['title'] in seen_titles):
            audit['duplicate_or_previous_document']+=1;continue
        grams=gramset(d)
        if grams & seen_grams or any(g in old_grams for g in grams):
            audit['excerpt_overlap']+=1;continue
        value=int(sha(SPLIT_SALT+k)[:12],16)%100
        take(d,'fresh_test' if value<20 else 'validation' if value<35 else 'train')
    # Check every used passage against the Mindat texts seen by earlier regional modelling.
    gram_docs=defaultdict(set)
    for k,d in usable.items():
        for g in gramset(d):gram_docs[g].add(k)
    overlaps=set()
    for p in sorted(regional_dir.glob('*.txt')):
        if p.name not in {f'{r}_{s}.txt' for r in REGIONS for s in ('train','validation','test')}:continue
        with p.open(encoding='utf-8-sig') as f:
            for line in f:
                for g in shingles(line):
                    if g in gram_docs:overlaps.update(gram_docs[g])
    audit['mindat_overlap_documents']=len(overlaps)
    rows=[];manifest=[];coverage=Counter()
    for k,d in sorted(usable.items()):
        if k in overlaps:continue
        manifest.append({v:d[v] for v in ('id','source','role','licence','split')})
        for row in d['probes']:
            rows.append(dict(row,doc=k,split=d['split']))
            coverage[d['split'],row['label']]+=1
    table(out/'documents.csv',manifest,('id','source','role','licence','split'))
    table(out/'coverage.csv',({'mineral':n,**{s:coverage[s,n] for s in SPLITS}} for n in NAMES),('mineral',*SPLITS))
    save(out/'data_audit.json',dict(exclusions=dict(audit),documents=dict(Counter(d['split'] for d in manifest)),
        examples=dict(Counter(d['split'] for d in rows)),historical_files=[str(p) for p in old1+old2]))
    if len({r['label'] for r in rows if r['split']=='train'})<2 or not coverage or not any(r['split']=='fresh_test' for r in rows):
        raise RuntimeError('Insufficient distinct training labels or no fresh test documents. See coverage.csv. Add local DOI-identified CC BY/CC0 article records with --extra before freezing.')
    return rows
SPLITS=('train','validation','fresh_test','benchmark1','benchmark2')

def init_ml():
    global torch,F,AutoConfig,AutoTokenizer,AutoModelForMaskedLM,np
    import torch
    import numpy as np
    import torch.nn.functional as F
    from transformers import AutoConfig, AutoTokenizer, AutoModelForMaskedLM

def weights(path):
    return torch.load(path,map_location='cpu',weights_only=True)

def pt_save(path,obj):
    atomic(path,lambda f:torch.save(obj,f),binary=True)

def local_inputs(a,out):
    assets=out/'assets'
    if (assets/'ready.json').exists():return assets
    base=pick([a.base] if a.base else [r/'GeoCorpus/models/Canadian_DistilBERT' for r in (a.project,a.g,a.r)],'Canadian DistilBERT directory (--base)')
    paths=[r/'GeoCorpus/nlp_experiments/mega_regional_dapt/AllRegions_balanced_seed42/best_state.pt' for r in (a.project,a.g,a.r)]
    reg=pick([a.regional] if a.regional else paths,'three-region seed-42 starting weights (--regional)')
    rd=pick([a.regional_data] if a.regional_data else [r/'GeoCorpus/processed/nlp/regional' for r in (a.project,a.g,a.r)],'Mindat splits (--regional-data)')
    for region in REGIONS:
        for split in ('train','validation','test'):
            if not (rd/f'{region}_{split}.txt').is_file():raise FileNotFoundError(rd/f'{region}_{split}.txt')
    cfg=AutoConfig.from_pretrained(base,local_files_only=True)
    if cfg.model_type!='distilbert':raise ValueError('Base model must be the geological DistilBERT.')
    tok=AutoTokenizer.from_pretrained(base,local_files_only=True)
    if tok.mask_token_id is None:raise ValueError('Missing mask token')
    assets.mkdir(exist_ok=True);model=AutoModelForMaskedLM.from_pretrained(base,local_files_only=True)
    model.save_pretrained(assets/'canadian');tok.save_pretrained(assets/'canadian')
    s=weights(reg)
    if s.get('condition','AllRegions_balanced')!='AllRegions_balanced' or s.get('seed',42)!=42:
        raise ValueError('Expected AllRegions_balanced seed 42, same starting point for every paired run.')
    model.load_state_dict(s.get('state_dict',s),strict=True)
    model.save_pretrained(assets/'regional');tok.save_pretrained(assets/'regional')
    save(assets/'ready.json',dict(regional_dir=str(rd),base=str(base),regional_checkpoint=str(reg),
        regional_sha256=file_sha(reg),weights={p.name+'/'+f.name:file_sha(f) for p in (assets/'regional',assets/'canadian')
        for f in sorted(p.iterdir()) if f.is_file()}))
    return assets

def prepare_tokens(rows,tok,region_dir):
    def ids(text):
        return tok.encode(text,add_special_tokens=False,verbose=False)
    def around(l,centre,r):
        # Reserve the centre, then use spare space on either side of it.
        cap=126-len(centre)
        if cap<0:raise ValueError('Target exceeds model window')
        nl=min(len(l),cap//2);nr=min(len(r),cap-nl);nl=min(len(l),cap-nr)
        return [tok.cls_token_id]+(l[-nl:] if nl else [])+centre+r[:nr]+[tok.sep_token_id],1+nl
    by=defaultdict(list)
    for row in rows:
        label=row['label'];l=row['left'];r=row['right']
        masked,pos=around(ids(safe_context(l,label)),[tok.mask_token_id],ids(safe_context(r,label)))
        raw,_=around(ids(l),ids(row['surface']),ids(r))
        by[row['split']].append(dict(y=NAMES.index(label),doc=row['doc'],masked=masked,pos=pos,raw=raw))
    # A fixed sample from each old held-out region checks ordinary token prediction after adaptation.
    for i,region in enumerate(REGIONS):
        p=region_dir/f'{region}_test.txt'
        texts=[x.strip() for x in p.read_text(encoding='utf-8-sig').splitlines() if x.strip()]
        for line in random.Random(404+i).sample(texts,min(300,len(texts))):
            seq=tok.encode(line,truncation=True,max_length=128)
            if len(seq)>2:by['retention_'+region].append(dict(raw=seq))
    return dict(by)

def tensor_batch(rows,field,pad,device):
    width=max(len(r[field]) for r in rows)
    x=torch.tensor([r[field]+[pad]*(width-len(r[field])) for r in rows],device=device)
    att=torch.tensor([[1]*len(r[field])+[0]*(width-len(r[field])) for r in rows],device=device)
    return x,att

def mlm_batch(rows,tok,dev,seed):
    x,att=tensor_batch(rows,'raw',tok.pad_token_id,'cpu')
    g=torch.Generator().manual_seed(seed)
    valid=att.bool()
    for v in tok.all_special_ids:valid &= x.ne(v)
    select=(torch.rand(x.shape,generator=g)<0.15)&valid
    for i in range(len(x)):
        if not select[i].any():
            candidates=valid[i].nonzero().flatten()
            if len(candidates):select[i,candidates[torch.randint(len(candidates),(1,),generator=g)]]=True
    y=x.clone();y[~select]=-100
    return x,att,y,select,g

def mlm_step(model,rows,tok,dev,seed,training):
    x,att,y,select,g=mlm_batch(rows,tok,dev,seed)
    if not select.any():raise ValueError('No scoreable tokens in batch')
    if training:
        z=torch.rand(x.shape,generator=g)
        x[select&(z<0.8)]=tok.mask_token_id
        rr=select&(z>=0.8)&(z<0.9)
        x[rr]=torch.randint(len(tok),x.shape,generator=g)[rr]
    else:x[select]=tok.mask_token_id
    logits=model(input_ids=x.to(dev),attention_mask=att.to(dev)).logits
    targets=y.to(dev)
    loss=F.cross_entropy(logits.reshape(-1,logits.size(-1)),targets.flatten(),ignore_index=-100)
    return loss,int(select.sum()),(logits.argmax(-1)==targets).sum().item() if not training else 0

def classify(model,head,rows,tok,dev,detach):
    x,att=tensor_batch(rows,'masked',tok.pad_token_id,dev)
    with torch.set_grad_enabled(torch.is_grad_enabled() and not detach):
        h=model.distilbert(input_ids=x,attention_mask=att).last_hidden_state
        pos=torch.tensor([r['pos'] for r in rows],device=dev)
        v=h[torch.arange(len(rows),device=dev),pos]
    return head(v)

def seeded(seed):
    random.seed(seed);torch.manual_seed(seed)
    if torch.cuda.is_available():torch.cuda.manual_seed_all(seed)
def batches(rows,batch):
    for start in range(0,len(rows),batch):yield rows[start:start+batch]
def make_opt(model,head,frozen):
    groups=[dict(params=head.parameters(),lr=0.001)]
    if not frozen:groups.append(dict(params=model.parameters(),lr=2e-5))
    return torch.optim.AdamW(groups,weight_decay=.01)
def evaluate(model,head,sets,tok,dev,a):
    model.eval();head.eval();preds=[];ret=[]
    with torch.inference_mode():
        for split in ('validation','fresh_test','benchmark1','benchmark2'):
            for batch in batches(sets.get(split,[]),a.batch):
                logits=classify(model,head,batch,tok,dev,True)
                if not torch.isfinite(logits).all():raise ArithmeticError('Nonfinite predictions')
                ranks=logits.argsort(dim=-1,descending=True,stable=True).tolist()
                for row,rank in zip(batch,ranks):
                    preds.append(dict(split=split,doi=row['doc'],gold=NAMES[row['y']],prediction=NAMES[rank[0]],
                                      rank=rank.index(row['y'])+1))
        for i,region in enumerate(REGIONS):
            total=hits=0;loss_sum=0.
            for j,b in enumerate(batches(sets['retention_'+region],a.batch)):
                loss,n,k=mlm_step(model,b,tok,dev,19842+i*1000+j,False)
                total+=n;hits+=k;loss_sum+=loss.item()*n
            ret.append(dict(region=region,masked_tokens=total,accuracy=hits/total,loss=loss_sum/total))
    return preds,ret

def run_one(arm,seed,sets,assets,tok,dev,a,out):
    fold=out/'models'/f'{arm}_{seed}';fold.mkdir(parents=True,exist_ok=True)
    if (fold/'complete.json').exists():
        say('Reusing',fold.name);return
    frozen=arm in REFS; source=assets/('canadian' if arm=='canadian_frozen' else 'regional')
    seeded(seed);model=AutoModelForMaskedLM.from_pretrained(source,local_files_only=True).to(dev)
    # Identical head initialisation independent of model loader internals.
    seeded(seed);head=torch.nn.Linear(model.config.dim,len(NAMES)).to(dev)
    if frozen:model.requires_grad_(False)
    opt=make_opt(model,head,frozen)
    checkpoint=fold/'resume.pt';step=0
    if checkpoint.exists():
        ck=weights(checkpoint)
        if not frozen:model.load_state_dict(ck['model'])
        head.load_state_dict(ck['head']);opt.load_state_dict(ck['opt']);step=ck['step'];del ck
    train=sets['train'];per_epoch=math.ceil(len(train)/a.batch)
    total=a.epochs*per_epoch
    def persist(done):
        pt_save(checkpoint,dict(step=done,model=None if frozen else model.state_dict(),
                                head=head.state_dict(),opt=opt.state_dict()))
    say(f'{arm}, seed {seed}: starting at {step}/{total}')
    # Order, per-step corruption and dropout seeds are deterministic functions of the cursor.
    # Both trainable arms execute both forwards. Only the gradient at the probe differs.
    for epoch in range(step//per_epoch,a.epochs):
        model.train(not frozen);head.train()
        order=list(range(len(train)));random.Random(seed*10000+epoch).shuffle(order)
        for j in range(step%per_epoch,per_epoch):
            batch=[train[k] for k in order[j*a.batch:(j+1)*a.batch]]
            key=seed*10000019+step;seeded(key)
            opt.zero_grad(set_to_none=True)
            token_loss=0 if frozen else mlm_step(model,batch,tok,dev,key,True)[0]
            logits=classify(model,head,batch,tok,dev,arm!='mineral_multitask')
            labels=torch.tensor([r['y'] for r in batch],device=dev)
            loss=token_loss+F.cross_entropy(logits,labels)
            if not torch.isfinite(loss):raise ArithmeticError(f'Nonfinite loss at step {step}')
            loss.backward()
            # Clip parameter groups separately so detached head gradients cannot scale the MLM update.
            if not frozen:torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
            torch.nn.utils.clip_grad_norm_(head.parameters(),1.,error_if_nonfinite=True)
            opt.step();step+=1
            if step%a.checkpoint_every==0 or j+1==per_epoch:persist(step)
        say(f'{arm} seed {seed}, epoch {epoch+1}/{a.epochs}, {step} updates')
    preds,ret=evaluate(model,head,sets,tok,dev,a)
    table(fold/'predictions.csv',preds,('split','doi','gold','prediction','rank'))
    save(fold/'retention.json',ret)
    if not frozen:
        model.save_pretrained(fold/'encoder');tok.save_pretrained(fold/'encoder')
    pt_save(fold/'mineral_head.pt',head.state_dict())
    save(fold/'complete.json',dict(arm=arm,seed=seed,steps=step,evaluation_rows=len(preds),
        representation=str(source) if frozen else 'encoder',labels=NAMES))
    checkpoint.unlink(missing_ok=True)

def summarise(out,sets):
    summary=[];terms=[];retention=[];paired={}; details=[]
    def scores(rows):
        hits=Counter();counts=Counter()
        for r in rows:
            counts[r['gold']]+=1;hits[r['gold']]+=int(r['gold']==r['prediction'])
        return dict(probes=len(rows),documents=len({r['doi'] for r in rows}),observed_minerals=len(counts),
                macro_accuracy=sum(hits[k]/n for k,n in counts.items())/len(counts),
                micro_accuracy=sum(hits.values())/len(rows)),hits,counts
    def record(arm,seed,split,rows):
        if not rows:return
        base=dict(arm=arm,seed=seed,split=split)
        s,h,c=scores(rows);summary.append({**base,**s})
        terms.extend({**base,'mineral':k,'mentions':c[k],'correct':h[k],
                      'train_documents':train_counts[k]} for k in NAMES)
        if arm in TRAIN_ARMS and split=='fresh_test':
            paired[arm,seed]={(r['doi'],r['gold']):int(r['gold']==r['prediction']) for r in rows}
    train_counts=Counter(NAMES[r['y']] for r in sets['train'])
    frequent=max(NAMES,key=lambda k:train_counts[k])
    for split in SPLITS[1:]:
        for arm,k in [('always_monazite','monazite'),('training_majority',frequent)]:
            record(arm,'',split,[dict(doi=r['doc'],gold=NAMES[r['y']],prediction=k) for r in sets.get(split,[])])
    folds=[(arm,s) for s in SEEDS for arm in TRAIN_ARMS]+[(arm,SEEDS[0]) for arm in REFS]
    for arm,seed in folds:
        f=out/'models'/f'{arm}_{seed}'
        with (f/'predictions.csv').open(encoding='utf8',newline='') as fh:rows=list(csv.DictReader(fh))
        for split in SPLITS[1:]:record(arm,seed,split,[r for r in rows if r['split']==split])
        retention.extend(dict(arm=arm,seed=seed,**r) for r in load(f/'retention.json'))
    table(out/'scores.csv',summary,summary[0])
    table(out/'by_mineral.csv',terms,terms[0]);table(out/'ordinary_mlm.csv',retention,retention[0])
    # Paired differences: same examples per method and seed. Cluster bootstrap by source DOI.
    keys=sorted(paired[TRAIN_ARMS[0],SEEDS[0]])
    docs=sorted({k[0] for k in keys});di={k:i for i,k in enumerate(docs)}
    labels=sorted({k[1] for k in keys});li={k:i for i,k in enumerate(labels)}
    denominator=np.zeros((len(docs),len(labels)));delta=np.zeros_like(denominator)
    for k in keys:denominator[di[k[0]],li[k[1]]]+=1
    for seed in SEEDS:
        a,b=(paired[arm,seed] for arm in TRAIN_ARMS)
        if set(a)!=set(keys) or set(b)!=set(keys):raise ValueError('Unpaired test rows')
        difference=np.zeros_like(delta)
        for k in keys:difference[di[k[0]],li[k[1]]]+=b[k]-a[k]
        delta+=difference/len(SEEDS)
        details.append(dict(seed=seed,macro_delta=float((difference.sum(0)/denominator.sum(0)).mean()),
                            micro_delta=float(difference.sum()/denominator.sum())))
    rng=np.random.default_rng(20261211);draws=[]
    for _ in range(2000):
        ix=rng.integers(len(docs),size=len(docs));n=denominator[ix].sum(0)
        # Fixed primary label set. Discard bootstrap draws missing any evaluated mineral.
        if np.all(n>0):draws.append(float((delta[ix].sum(0)/n).mean()))
    result=dict(primary='fresh DOI holdout, macro accuracy over mineral identities observed in that holdout',
                paired_seed_differences=details,mean_macro_delta=float((delta.sum(0)/denominator.sum(0)).mean()),
                mean_micro_delta=float(delta.sum()/denominator.sum()),fresh_documents=len(docs),
                scored_minerals=labels,train_unseen_test_minerals=[k for k in labels if not train_counts[k]],
                bootstrap_usable=len(draws),bootstrap_attempts=2000,
                document_bootstrap_macro_95=np.quantile(draws,[.025,.975]).tolist() if len(draws)>=1000 and len(docs)>=2 else None,
                interval_scope='Conditional on the fitted five seed pairs and on all scored minerals appearing in a resample. Missing intervals indicate sparse support.',
                reference_probes='Frozen Canadian and regional encoders each have one seed-42 supervised head. Historical sets use the new head and extraction protocol.',
                limitation='Newly reserved articles are held out from this experiment. Exposure in the upstream Canadian model or sources without shared IDs/text cannot be ruled out. Mineral identification is a text task.')
    save(out/'primary_result.json',result)
    lines=['REEMap mineral identification',f'Fresh holdout: {len(docs)} source articles, {len(keys)} probes, {len(labels)} observed minerals.',
           'Macro accuracy (%) gives each observed mineral equal weight. Micro accuracy (%) gives each extracted mention equal weight.',
           'Fresh test results (means across the available seeds for each method):']
    for method in (*TRAIN_ARMS,*REFS,'training_majority','always_monazite'):
        part=[v for v in summary if v['arm']==method and v['split']=='fresh_test']
        lines.append(f"{method:22s} macro {100*np.mean([r['macro_accuracy'] for r in part]):6.2f}   micro {100*np.mean([r['micro_accuracy'] for r in part]):6.2f}   runs {len(part)}")
    lines.extend(['Paired macro difference in percentage points (mineral-aware minus matched MLM):',
                  ', '.join(f"{v['seed']}: {100*v['macro_delta']:+.2f}" for v in details),
                  'See coverage.csv for mineral support, ordinary_mlm.csv for retention, recovery.json and jats_audit.json for exclusions.',
                  'The two historical sets are diagnostics under this extraction protocol. This test does not measure prospectivity.',
                  'Checkpoint loading: AutoModelForMaskedLM.from_pretrained(encoder_dir); then torch.nn.Linear(config.dim,26) with mineral_head.pt.',
                  'Use encoder.distilbert last_hidden_state at the designated [MASK] position. The 26 output labels are ordered in complete.json.'])
    atomic(out/'run_summary.txt',lambda f:f.write('\n'.join(lines)+'\n'))
    public=['protocol.json','data_audit.json','documents.csv','coverage.csv','recovery.json','scores.csv',
            'by_mineral.csv','ordinary_mlm.csv','primary_result.json','software.json','jats_audit.json','asset_manifest.json','run_summary.txt']
    archive=out/'mineral_results.zip'
    def pack(f):
        with zipfile.ZipFile(f,'w',zipfile.ZIP_DEFLATED) as z:
            for name in public:z.write(out/name,name)
            z.write(HERE,HERE.name)
            for arm,seed in folds:
                folder=out/'models'/f'{arm}_{seed}'
                for name in ('complete.json','predictions.csv','retention.json'):
                    z.write(folder/name,f'{folder.name}/{name}')
    atomic(archive,pack,binary=True)
    with zipfile.ZipFile(archive) as z:
        if z.testzip():raise IOError('Failed ZIP verification')
    return result

def check_backend():
    """A tiny offline real-model check: training, detached gradients and a mid-epoch restart."""
    import tempfile
    from transformers import DistilBertConfig,DistilBertForMaskedLM
    from types import SimpleNamespace
    class TinyTokenizer:
        pad_token_id=0;mask_token_id=4;all_special_ids=[0,1,2,3,4]
        def __len__(self):return 32
        def save_pretrained(self,path):return ()
    class SimulatedRestart(Exception):pass
    args=SimpleNamespace(epochs=2,batch=2,checkpoint_every=1)
    tok=TinyTokenizer()
    samples=[dict(y=i%2,doc=str(i),masked=[2,8+i,4,9,3],pos=2,raw=[2,8+i,16+i,9,3]) for i in range(6)]
    sets={s:samples for s in (*SPLITS,*['retention_'+r for r in REGIONS])}
    with tempfile.TemporaryDirectory() as tmp:
        p=Path(tmp);seeded(5)
        m=DistilBertForMaskedLM(DistilBertConfig(vocab_size=32,dim=16,hidden_dim=32,n_layers=1,n_heads=2,
                                                  max_position_embeddings=128))
        m.save_pretrained(p/'regional')
        h=torch.nn.Linear(16,len(NAMES))
        for detach in (True,False):
            m.zero_grad(set_to_none=True);h.zero_grad(set_to_none=True)
            classify(m,h,samples[:2],tok,'cpu',detach).sum().backward()
            if (m.distilbert.embeddings.word_embeddings.weight.grad is None)!=detach:
                raise RuntimeError('Probe gradient test failed')
        original_save=globals()['pt_save']
        def cut(path,obj):
            original_save(path,obj)
            if path.name=='resume.pt' and obj['step']==2:raise SimulatedRestart()
        arm='mineral_multitask'
        try:
            globals()['pt_save']=cut
            run_one(arm,42,sets,p,tok,'cpu',args,p/'resumed')
        except SimulatedRestart:pass
        finally:globals()['pt_save']=original_save
        run_one(arm,42,sets,p,tok,'cpu',args,p/'resumed')
        run_one(arm,42,sets,p,tok,'cpu',args,p/'clean')
        run_one('matched_mlm',42,sets,p,tok,'cpu',args,p/'control')
        folders=[p/k/'models'/f'{arm}_42' for k in ('resumed','clean')]
        trained=[AutoModelForMaskedLM.from_pretrained(d/'encoder',local_files_only=True).state_dict() for d in folders]
        if any(not torch.equal(v,trained[1][k]) for k,v in trained[0].items()):raise RuntimeError('Restart changed encoder weights')
        heads=[weights(d/'mineral_head.pt') for d in folders]
        if any(not torch.equal(v,heads[1][k]) for k,v in heads[0].items()):raise RuntimeError('Restart changed head weights')
        if (folders[0]/'predictions.csv').read_bytes()!=(folders[1]/'predictions.csv').read_bytes():raise RuntimeError('Restart changed predictions')
    say('Tiny-model CPU training and restart checks passed.')

def choose_python():
    # Keep the Windows environment local. Never install packages or execute a network interpreter.
    code='import torch; from transformers import DistilBertForMaskedLM, AutoTokenizer; import safetensors, numpy; assert torch.cuda.is_available()'
    import subprocess
    if os.name!='nt' or os.environ.get('REEMAP_ML_PYTHON')=='1':return
    if '--device' in sys.argv and 'cpu' in sys.argv or '--self-test' in sys.argv:code=code.split('; assert')[0]
    paths=[Path(sys.executable)]
    project=Path(r'C:\minerals-vietnam')
    if '--project' in sys.argv:project=Path(sys.argv[sys.argv.index('--project')+1])
    local=Path(os.environ['LOCALAPPDATA'])
    for r in (project,project/'GeoCorpus',Path(r'C:\Research\GeologyAI'),local/'REE_Yin'):
        paths.extend(r.glob('*/Scripts/python.exe'))
    for path in dict.fromkeys(paths):
        if path.drive.upper()!='C:' and path!=Path(sys.executable):continue
        if not path.is_file():continue
        t=subprocess.run([str(path),'-c',code],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
        if t.returncode:continue
        if path.resolve()==Path(sys.executable).resolve():return
        env=os.environ.copy();env['REEMAP_ML_PYTHON']='1'
        say('Using local environment',path)
        raise SystemExit(subprocess.call([str(path),'-u',str(HERE),*sys.argv[1:]],env=env))
    raise RuntimeError('No compatible local Python environment found. Launch this script with the Python that ran regional_mlm.py (PyTorch, Transformers, safetensors, NumPy and CUDA).')

def args():
    p=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--project',type=Path,default=Path(r'C:\minerals-vietnam'))
    p.add_argument('--g',type=Path,default=Path('G:/'));p.add_argument('--r',type=Path,default=Path('R:/'))
    p.add_argument('--out',type=Path,default=Path(os.getenv('LOCALAPPDATA',str(Path.home())))/'REEMap'/'mineral_id_v1')
    for k in ('archive','base','regional','regional-data','old1','old2'):p.add_argument('--'+k,type=Path)
    p.add_argument('--extra',type=Path,action='append',default=[],help='Additional existing local article JSONL (doi, title, abstract/text, licence). Repeatable.')
    p.add_argument('--require-complete',action='store_true',help='Stop before training if any eligible indexed document is inaccessible. By default individual omissions are recorded and the verified subset is used.')
    p.add_argument('--device',choices=('cuda','cpu'),default='cuda');p.add_argument('--epochs',type=int,default=6)
    p.add_argument('--batch',type=int,default=4);p.add_argument('--checkpoint-every',type=int,default=50)
    p.add_argument('--self-test',action='store_true',help='Only run the tiny offline training/restart test.')
    return p.parse_args()

def main():
    a=args()
    os.environ.setdefault('HF_HUB_OFFLINE','1');os.environ.setdefault('TRANSFORMERS_OFFLINE','1')
    os.environ.setdefault('TOKENIZERS_PARALLELISM','false');os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
    choose_python();init_ml();torch.set_num_threads(1)
    if a.self_test:check_backend();return
    if min(a.batch,a.epochs,a.checkpoint_every)<1:raise ValueError('Batch, epochs and checkpoint interval must be positive.')
    if a.device=='cuda' and not torch.cuda.is_available():raise RuntimeError('CUDA unavailable. Use the Machine 2 GPU environment or explicitly choose --device cpu.')
    out=a.out.resolve()
    if os.name=='nt':
        import ctypes
        if ctypes.windll.kernel32.GetDriveTypeW(str(out.anchor))==4:raise ValueError('--out must be a local directory on Machine 2.')
    out.mkdir(parents=True,exist_ok=True)
    with locked(out):
        run(a,out)

def run(a,out):
    import platform,transformers
    software=dict(python=sys.version.split()[0],torch=str(torch.__version__),transformers=transformers.__version__,
        numpy=np.__version__,device=a.device,gpu=torch.cuda.get_device_name(0) if a.device=='cuda' else None,
        platform=platform.system(),cuda=torch.version.cuda)
    protocol=dict(script_sha256=file_sha(HERE),seeds=SEEDS,epochs=a.epochs,batch=a.batch,weights='regional AllRegions_balanced seed42',
       mask_rate=.15,mlm_lr=2e-5,head_lr=.001,mineral_loss_weight=1,weight_decay=.01,class_weighting='one example per article and mineral per epoch',
       fixed_epoch_selection=True,split_salt=SPLIT_SALT,split_percent={'fresh_test':20,'validation':15,'train':65},
       main_comparison='matched_mlm (detach probe features) versus mineral_multitask (backpropagate both losses)',
       rights='CC BY or CC0 article with DOI plus prior benchmark abstracts used only for diagnostic evaluation',
       corpus_scope='December record and term indices, other local JATS articles on the two shares, historical articles and optional local article files',
       input_flags={k:str(getattr(a,k)) for k in ('project','g','r','base','regional','regional_data','old1','old2','archive')},
       require_complete=a.require_complete,extra=[str(x) for x in a.extra])
    # Use JSON value semantics (tuple and list represent the same seed array).
    protocol=json.loads(json.dumps(protocol))
    frozen=(out/'dataset.json').exists()
    for name,current in [('software.json',software),('protocol.json',protocol)]:
        path=out/name
        if path.exists() and load(path)!=current:
            if name=='protocol.json' and not frozen:
                # No split or trained weights exist yet. Content-keyed source caches remain reusable.
                save(path,current)
            else:raise RuntimeError(f'{name} differs from the saved experiment. Use the original settings or a new --out.')
        if not path.exists():save(path,current)
    if (out/'complete.json').exists() and (out/'mineral_results.zip').exists():
        if file_sha(out/'mineral_results.zip')==load(out/'complete.json')['zip_sha256']:
            say('Already complete:',out/'mineral_results.zip');return
    if not (out/'backend_ok.json').exists():
        check_backend();save(out/'backend_ok.json',software)
    assets=local_inputs(a,out);rd=Path(load(assets/'ready.json')['regional_dir'])
    tok=AutoTokenizer.from_pretrained(assets/'regional',local_files_only=True)
    save(out/'asset_manifest.json',load(assets/'ready.json'))
    if not frozen:
        for r in (a.g,a.r):
            if not r.is_dir():raise FileNotFoundError(f'Mapped research drive unavailable: {r}. Reconnect and rerun.')
        local=Path(os.environ.get('LOCALAPPDATA',str(Path.home())))
        a.archive=pick([a.archive] if a.archive else [local/'REE_Yin/runs/20261210-174921-241179/REE_Yin_Final_Results.zip',
            a.project/'REE_Yin_Final_Results.zip',*sorted((local/'REE_Yin/runs').glob('*/REE_Yin_Final_Results.zip'),reverse=True)],'December screening results ZIP (--archive)')
        say('Recovering licensed DOI articles from existing source index',a.archive)
        rows=make_corpus(a,out,rd)
        # Bundle tokenised inputs and lineage atomically. No network reads needed after this point.
        sets=prepare_tokens(rows,tok,rd)
        save(out/'dataset.json',dict(archive_sha256=file_sha(a.archive),partial_allowed=not a.require_complete,
                                     input_archive=str(a.archive),sets=sets))
    else:sets=load(out/'dataset.json')['sets']
    say('Frozen examples:',{k:len(v) for k,v in sets.items()})
    if a.device=='cuda':
        torch.backends.cuda.matmul.allow_tf32=False
        torch.backends.cudnn.benchmark=False
    torch.use_deterministic_algorithms(True)
    for arm in REFS:run_one(arm,SEEDS[0],sets,assets,tok,a.device,a,out)
    for s in SEEDS:
        for arm in TRAIN_ARMS:run_one(arm,s,sets,assets,tok,a.device,a,out)
    result=summarise(out,sets)
    save(out/'complete.json',dict(host=socket.gethostname(),zip_sha256=file_sha(out/'mineral_results.zip')))
    say('Finished. Fresh-test mean macro accuracy difference (points):',round(100*result['mean_macro_delta'],2))
    say('Results:',out/'mineral_results.zip')
if __name__=='__main__':
    main()
