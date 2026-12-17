"""REEMap broad-corpus and REE-enriched continued masked-language pretraining.
Machine 2: py -3 -u reemap_full_corpus.py
The indexed December corpus is the sampling frame. All artefacts stay local.
"""
import argparse, contextlib, csv, gzip, hashlib, io, json, math, os, random
import re, shutil, sqlite3, subprocess, sys, time, unicodedata, zipfile
from pathlib import Path
from collections import Counter, defaultdict
from xml.etree import ElementTree as ET
HERE=SCRIPT=Path(__file__).resolve()
MIB=1024**2
REGIONS=('Asia','Canada','USA')
ROOT=Path(os.environ.get('LOCALAPPDATA',str(Path.home())))/'REEMap'
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
os.environ['HF_HUB_OFFLINE']='1'
os.environ['TOKENIZERS_PARALLELISM']='false'
SEEDS = (42, 123, 271, 811, 2027)
NAMES = """monazite bastnasite xenotime allanite loparite parisite synchysite euxenite
fergusonite gadolinite samarskite cerianite britholite chevkinite ancylite rhabdophane
florencite churchite steenstrupine aeschynite tengerite huanghoite davidite mosandrite
rinkite eudialyte""".split()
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
readj=load
def rr_sql(path, start):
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
            sql='SELECT rowid AS rr_checkpoint, * FROM "'+t+'" WHERE rowid>?'+filt+' ORDER BY rowid'
            cursor=db.execute(sql,(max(start-offset,0),))
            for r in cursor:
                i=r[0]
                if i>=1<<53:
                    raise ValueError('Source rowid exceeds supported range')
                yield offset+i,t+':'+str(i),dict(r),t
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
                yield {'doi':doi,'licence':lic,'text':'\n\n'.join(s for s in sections if s)},'articles'
                e.clear()

def rr_rows(path,kind,start):
    import csv, json
    if kind=='sqlite':
        yield from rr_sql(path,start)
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

def iter_records(path, kind, start=0):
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
    for i,loc,obj,table in rr_rows(path,kind,start):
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

from functools import lru_cache

@lru_cache(maxsize=1)
def pdf_interpreter():
    candidates=[Path(sys.executable)]
    if os.name=='nt':
        for root in (ROOT.parent/'REE_Yin',Path(r'C:\minerals-vietnam'),Path(r'C:\minerals-vietnam\GeoCorpus')):
            candidates.extend(sorted(root.glob('*/Scripts/python.exe')))
    for exe in dict.fromkeys(candidates):
        if exe.is_file() and subprocess.run([str(exe),'-I','-c','import pymupdf'],capture_output=True).returncode==0:
            return str(exe)
    return None

def file_rows(p,kind,start):
    if kind=='pdf' and os.environ.get('REE_PDF_CHILD')!='1':
        # Isolate native PDF parser failures and wall-clock overruns.
        if start:return
        env=os.environ.copy()
        env.pop('OPENROUTER_API_KEY',None)
        env['REE_PDF_CHILD']='1'
        exe=pdf_interpreter()
        if not exe:raise ImportError('PyMuPDF unavailable in local reader environments')
        child=subprocess.run([exe,'-I',str(SCRIPT),'--pdf-child',str(p)],env=env,stdout=subprocess.PIPE,stderr=subprocess.PIPE,timeout=150)
        if child.returncode:raise ValueError('PDF unreadable or needs OCR, parser exit '+str(child.returncode)+': '+child.stderr.decode(errors='replace')[-240:])
        yield json.loads(child.stdout.rsplit(b'REE_RESULT=',1)[1])
        return
    if kind not in ('text','pages','pdf'):
        yield from iter_records(p,kind,start)
        return
    if start:return
    if kind=='text':
        if p.stat().st_size>32*MIB:raise ValueError('Over 32 MiB in a single text file. Requires document boundaries.')
        with p.open('r',encoding='utf-8-sig',errors='replace') as f:s=f.read()
        if s.count('\ufffd')>len(s)*.01 or '\x00' in s:raise ValueError('Text encoding')
    elif kind=='pages':
        m=readj(p); pages=m['counts']['pages']
        if m['counts'].get('page_errors',0): raise ValueError('Incomplete pages')
        s='\n'.join(readj(p.parent/('p%06d.json'%i))['text'] for i in range(1,pages+1))
    else:
        import pymupdf
        with pymupdf.open(p) as pdf:
            if pdf.needs_pass:raise ValueError('Encrypted')
            if pdf.page_count>2500:raise ValueError('Over 2500 pages')
            pieces=[];chars=0
            for page in pdf:
                page_text=page.get_text('text')
                chars+=len(page_text)
                if chars>20*MIB:raise ValueError('PDF text exceeds character limit')
                pieces.append(page_text)
            s='\n'.join(pieces)
    if len(s.strip())<(80 if kind in ('pdf','pages') else 10):raise ValueError('Insufficient text, possible OCR need')
    yield 1,'full',s,'','report' if kind!='text' or 'usgs_reports' in str(p).lower() else 'text','',''

TESTS=('fresh_test','benchmark1','benchmark2')
WIDTH=254
ARMS=('broad','enriched')
def identity(path, spec):
    if path.exists() and load(path)!=spec:
        raise RuntimeError(f'Input or protocol changed since the last run: {path}. Restore the original inputs.')
    if not path.exists():save(path,spec)

def build_index(db,archive,tests):
    if db.execute("select 1 from sqlite_master where name='locations'").fetchone():
        return
    say('Indexing every archived record, including those with zero REE cues.')
    with db, zipfile.ZipFile(archive) as z:
        db.execute('begin')
        db.execute('create table locations(src,loc,h,primary key(src,loc,h)) without rowid')
        db.execute('create table docs(h text primary key,words integer,cue integer,status text,nt integer default 0) without rowid')
        db.execute('create table sources(src primary key,kind)')
        db.execute('create table progress(src primary key,problem)')
        status=csv.DictReader(io.TextIOWrapper(z.open('corpus/source_status.csv'),encoding='utf-8-sig'))
        db.executemany('insert or replace into sources values(?,?)',((r['source'],r['reader']) for r in status))
        with gzip.GzipFile(fileobj=z.open('corpus/screened_records.csv.gz')) as f:
            rows=csv.DictReader(io.TextIOWrapper(f,encoding='utf-8-sig'))
            for r in rows:
                h=r['text_sha256']
                held=doi(r['public_id']) in tests
                db.execute('insert or ignore into locations values(?,?,?)',(r['source'],r['locator'],h))
                db.execute('insert or ignore into docs values(?,?,?,?,0)',(h,int(r['words']),int(int(r['n_context'])>0),'held_doi' if held else 'pending'))
                if held:db.execute("update docs set status='held_doi' where h=?",(h,))
        if not db.execute('select 1 from docs limit 1').fetchone():raise ValueError('Empty corpus index.')

class Overlap:
    """Exact contiguous token matches; two-token anchors accelerate the scan."""
    def __init__(self,sets):
        self.lookup=defaultdict(set)
        for rows in sets.values():
            for r in rows:
                seq=r['raw'][1:-1]
                n=min(12,len(seq))
                if n<2:raise ValueError('Test passage too short for overlap checks')
                for i in range(len(seq)-n+1):
                    fragment=tuple(seq[i:i+n])
                    self.lookup[(fragment[0]<<16)|fragment[1]].add(fragment)
        self.keys=np.array(sorted(self.lookup),dtype=np.uint32)
    def matches(self,ids):
        if len(ids)<2:return False
        pairs=(ids[:-1].astype(np.uint32)<<16)|ids[1:]
        ix=np.searchsorted(self.keys,pairs).clip(max=len(self.keys)-1)
        for i in np.flatnonzero(self.keys[ix]==pairs):
            for fragment in self.lookup[int(pairs[i])]:
                if tuple(ids[i:i+len(fragment)])==fragment:return True
        return False

def tokenise(text,tok):
    # Split on whitespace boundaries for the Canadian WordPiece tokeniser.
    chunks=[]
    start=0
    while start<len(text):
        end=min(start+64000,len(text))
        if end<len(text):
            boundary=text.find(' ',end)
            end=len(text) if boundary<0 else boundary
        chunks.extend(tok.encode(text[start:end],add_special_tokens=False,verbose=False))
        start=end+1
    return np.asarray(chunks,dtype='<u2')

def prepare(db,archive,roots,sets,tok,out,max_unrecovered=0):
    test_ids={doi(r['doc']) for rows in sets.values() for r in rows}
    if '' in test_ids:raise ValueError('Held-out article lacks DOI.')
    build_index(db,archive,test_ids)
    files=[out/f'packed_{i}.u16' for i in range(2)]
    sizes=[db.execute("select coalesce(sum(nt),0) from docs where status='ready' and cue=?",(i,)).fetchone()[0] for i in range(2)]
    for p,n in zip(files,sizes):
        if not p.exists():p.touch()
        if p.stat().st_size<2*n:raise RuntimeError(f'Truncated token cache: {p}')
        with p.open('r+b') as f:f.truncate(2*n)
    snapshot=out/'training_corpus.json'
    if snapshot.exists():
        stamp=load(snapshot)
        if stamp['unrecovered']>max_unrecovered:raise RuntimeError('Frozen corpus exceeds requested missing-text allowance.')
        if stamp['token_counts']!=sizes or stamp['sha256']!=[file_sha(p) for p in files]:
            raise RuntimeError('Frozen token streams differ from their recorded fingerprint.')
        return files
    if (out/'coverage.json').exists() and load(out/'coverage.json').get('complete'):
        save(snapshot,dict(unrecovered=0,token_counts=sizes,sha256=[file_sha(p) for p in files]))
        return files
    guard=Overlap(sets)
    def commit():
        for f in streams:f.flush();os.fsync(f.fileno())
        db.commit()
    sources=db.execute("select src,kind from sources where exists(select 1 from locations where locations.src=sources.src) order by case when kind in ('sqlite','csv','jsonl') then 0 when kind='pdf' then 2 else 1 end,src").fetchall()
    with contextlib.ExitStack() as stack:
        streams=[stack.enter_context(p.open('ab')) for p in files]
        for i,(src,kind) in enumerate(sources):
            # One verified copy per hash. On restart or read errors alternate locations remain usable.
            wanted={loc:(h,cue) for loc,h,cue in db.execute("select loc,h,cue from locations join docs using(h) where src=? and status='pending'",(src,))}
            if not wanted:continue
            root,rel=src.split('/',1)
            if Path(rel).drive or Path(rel).is_absolute() or '..' in Path(rel).parts:raise ValueError(src)
            path=roots[root]/rel
            if i%100==0 or len(wanted)>500:say(f'Source {i+1}/{len(sources)}',src,len(wanted),'locations')
            issue=''
            try:
                for _,loc,text,*other in file_rows(path,kind,0):
                    item=wanted.get(loc)
                    if item is None:continue
                    h,cue=item
                    text=' '.join(unicodedata.normalize('NFKC',text).split())
                    if hashlib.sha256(text.encode('utf8','replace')).hexdigest()!=h:continue
                    if db.execute('select status from docs where h=?',(h,)).fetchone()[0]!='pending':continue
                    ids=tokenise(text,tok)
                    if not ids.size:state='empty_tokens';nt=0
                    elif guard.matches(ids) or any(raw in test_ids or raw.rstrip('.,;)') in test_ids for raw in re.findall(r'10\.\d{4,9}/[^\s<>"\]]+',text.casefold())):
                        state='held_overlap';nt=0
                    else:
                        data=np.append(ids,np.uint16(tok.sep_token_id)).astype('<u2',copy=False)
                        streams[cue].write(data.tobytes());state='ready';nt=len(data)
                    db.execute('update docs set status=?,nt=? where h=?',(state,nt,h))
                    if db.total_changes%256==0:commit()
            except (FileNotFoundError,PermissionError,ValueError,ImportError,ET.ParseError,subprocess.SubprocessError,UnicodeError) as exc:
                issue=str(exc)
            except OSError as exc:
                # Never commit a partially written local token stream after a disk failure.
                if exc.errno in (28,5):raise
                issue=str(exc)
            db.execute('insert or replace into progress values(?,?)',(src,issue))
            commit()
    stats=[dict(status=s,texts=n,words=w,packed_tokens=t,cue=c) for s,c,n,w,t in db.execute('select status,cue,count(*),sum(words),sum(nt) from docs group by status,cue')]
    missing=sum(r['texts'] for r in stats if r['status']=='pending')
    save(out/'coverage.json',dict(complete=missing==0,groups=stats,unrecovered=missing))
    if missing:
        table(out/'missing_sources.csv',({'source':s,'missing_hashes':n,'error':err} for s,n,err in db.execute("select src,count(distinct h),coalesce(problem,'') from locations join docs using(h) left join progress using(src) where status='pending' group by src")),('source','missing_hashes','error'))
        table(out/'unrecovered_texts.csv',(dict(sha256=h,words=w,contextual_cue=c) for h,w,c in db.execute("select h,words,cue from docs where status='pending' order by h")),('sha256','words','contextual_cue'))
    if missing>max_unrecovered:
        raise RuntimeError(f'{missing} distinct texts still need recovery. See missing_sources.csv. Restore the sources and rerun; verified texts are cached.')
    if missing:
        say('Freezing verified corpus with',missing,'unrecovered texts. Counts by cue and word totals are in coverage.json.')
    save(snapshot,dict(unrecovered=missing,token_counts=[p.stat().st_size//2 for p in files],sha256=[file_sha(p) for p in files]))
    return files

def schedule(sizes,seed,arm):
    counts=[(n+WIDTH-1)//WIDTH for n in sizes]
    if min(counts)<2:raise RuntimeError('Insufficient corpus blocks in one sampling stratum.')
    indices=np.random.default_rng(seed).permutation(sum(counts))
    if arm=='enriched':
        rng=np.random.default_rng(seed+97001)
        full_general=np.flatnonzero(indices < sizes[0]//WIDTH)
        replace=rng.choice(full_general,size=round(len(full_general)*.25),replace=False)
        indices[replace]=counts[0]+rng.integers(sizes[1]//WIDTH,size=len(replace))
    return indices,counts[0]

def batch_input(indices,split,streams,tok,device):
    x=np.full((len(indices),WIDTH+2),tok.pad_token_id,dtype=np.int64)
    for j,k in enumerate(indices):
        flag=int(k>=split)
        start=(int(k)-flag*split)*WIDTH
        values=streams[flag][start:start+WIDTH]
        x[j,0]=tok.cls_token_id;x[j,1:1+len(values)]=values;x[j,1+len(values)]=tok.sep_token_id
    return torch.from_numpy(x).to(device)

def evaluate(model,sets,tok,dev,out):
    # Rank canonical names by mean log probability of their subwords at a masked span
    # of the candidate's length. Every candidate of the same length sees identical input.
    model.eval()
    groups=defaultdict(list)
    for name in NAMES:
        ids=tok.encode(name,add_special_tokens=False)
        if not ids or tok.unk_token_id in ids:raise ValueError('Unscorable mineral '+name)
        groups[len(ids)].append((name,ids))
    result=[]
    with torch.inference_mode():
        for split,rows in sets.items():
            for i,row in enumerate(rows):
                context=row['masked'];pos=row['pos']
                if context[pos]!=tok.mask_token_id:raise ValueError('Corrupt test probe')
                sequences=[context[:pos]+[tok.mask_token_id]*n+context[pos+1:] for n in groups]
                longest=max(map(len,sequences))
                x=torch.tensor([s+[tok.pad_token_id]*(longest-len(s)) for s in sequences],device=dev)
                lp=model(x,attention_mask=x.ne(tok.pad_token_id)).logits[:,pos:pos+max(groups)].float().log_softmax(-1)
                scores={}
                for j,(n,items) in enumerate(groups.items()):
                    values=lp[j,torch.arange(n,device=dev),torch.tensor([ids for _,ids in items],device=dev)].mean(1).cpu().tolist()
                    scores.update((name,v) for (name,_),v in zip(items,values))
                pred=max(NAMES,key=scores.get)
                result.append(dict(split=split,item=i,doi=row['doc'],gold=NAMES[row['y']],prediction=pred))
    table(out,result,result[0].keys())

def train(arm,seed,streams,tok,base,sets,dev,a,out):
    folder=out/f'{arm}_{seed}';folder.mkdir(exist_ok=True)
    if (folder/'complete.json').exists():return
    torch.manual_seed(seed)
    model=AutoModelForMaskedLM.from_pretrained(base,local_files_only=True).to(dev)
    optimiser=torch.optim.AdamW(model.parameters(),lr=2e-5,weight_decay=.01)
    indices,split=schedule([len(s) for s in streams],seed,arm)
    sizes=[len(s) for s in streams]
    exposures=[]
    for flag,start,end in ((0,0,split),(1,split,len(indices))):
        hits=indices[(indices>=start)&(indices<end)]
        lengths=np.minimum(WIDTH,sizes[flag]-(hits-start)*WIDTH)
        exposures.append(int(lengths.sum()))
    if sum(exposures)!=sum(sizes):raise RuntimeError('Sampling changed the token budget.')
    save(folder/'exposure.json',dict(packed_tokens=sum(exposures),cue_positive_tokens=exposures[1],
                                    distinct_blocks=len(np.unique(indices)),total_blocks=len(indices)))
    steps=math.ceil(len(indices)/a.batch);cp=folder/'resume.pt';step=0
    if cp.exists():
        ck=torch.load(cp,map_location='cpu',weights_only=True)
        model.load_state_dict(ck['model']);optimiser.load_state_dict(ck['optimiser'])
        torch.set_rng_state(ck['cpu_rng'])
        if dev=='cuda':torch.cuda.set_rng_state(ck['gpu_rng'])
        step=ck['step'];del ck
    say(arm,seed,'starting at update',step,'of',steps)
    started=time.monotonic()
    model.train();special=tok.all_special_ids
    for j in range(step,steps):
        x=batch_input(indices[j*a.batch:(j+1)*a.batch],split,streams,tok,dev)
        attention=x.ne(tok.pad_token_id)
        eligible=attention.clone()
        for k in special:eligible &= x.ne(k)
        generator=torch.Generator(device=dev).manual_seed(seed+1000003*j)
        def rand():return torch.rand(x.shape,device=dev,generator=generator)
        chosen=(rand()<.15)&eligible
        if not chosen.any() and eligible.any():
            chosen.flatten()[eligible.flatten().nonzero()[0].item()]=True
        if chosen.any():
            gold=x[chosen].clone()
            policy=rand()
            x[chosen&(policy<.8)]=tok.mask_token_id
            randomised=chosen&(policy>=.8)&(policy<.9)
            x[randomised]=torch.randint(len(tok),(int(randomised.sum()),),device=dev,generator=generator)
            # Project only selected positions to the 30k-word vocabulary.
            with torch.autocast(device_type=dev,dtype=torch.bfloat16,enabled=dev=='cuda' and torch.cuda.is_bf16_supported()):
                hidden=model.distilbert(x,attention_mask=attention).last_hidden_state[chosen]
                logits=model.vocab_projector(model.vocab_layer_norm(model.activation(model.vocab_transform(hidden))))
                loss=torch.nn.functional.cross_entropy(logits.float(),gold)
            if not loss.isfinite():raise RuntimeError('Non-finite MLM loss.')
            optimiser.zero_grad(set_to_none=True);loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.0);optimiser.step()
        if (j+1)%a.checkpoint_every==0 or j+1==steps:
            state=dict(step=j+1,model=model.state_dict(),optimiser=optimiser.state_dict(),cpu_rng=torch.get_rng_state(),
                       gpu_rng=torch.cuda.get_rng_state() if dev=='cuda' else None)
            atomic(cp,lambda f:torch.save(state,f),binary=True)
            remaining=(time.monotonic()-started)*(steps-j-1)/(j+1-step)/3600
            say(arm,seed,'saved update',j+1,'/',steps,f'current run estimate: {remaining:.1f} hours remaining')
    model.save_pretrained(folder/'model');tok.save_pretrained(folder/'model')
    evaluate(model,sets,tok,dev,folder/'predictions.csv')
    save(folder/'complete.json',dict(updates=steps,packed_tokens=sum(map(len,streams))))
    cp.unlink(missing_ok=True)

def summarise(out):
    jobs=[('canadian',0,out/'canadian.csv')]
    jobs += [(arm,seed,out/f'{arm}_{seed}'/'predictions.csv') for arm in ARMS for seed in SEEDS]
    all_scores=[];details=[];paired=defaultdict(dict)
    for arm,seed,path in jobs:
        with path.open(encoding='utf8',newline='') as f:
            groups=defaultdict(list)
            for row in csv.DictReader(f):groups[row['split']].append(row)
        for split,rows in groups.items():
            labels=[r['gold'] for r in rows]
            correct=np.array([r['gold']==r['prediction'] for r in rows])
            by_class=[]
            for label in sorted(set(labels)):
                mask=np.array([v==label for v in labels])
                acc=float(correct[mask].mean());by_class.append(acc)
                details.append(dict(model=arm,seed=seed,split=split,mineral=label,mentions=int(mask.sum()),accuracy=acc))
            all_scores.append(dict(model=arm,seed=seed,split=split,articles=len({r['doi'] for r in rows}),
                                   mentions=len(rows),minerals=len(by_class),micro=float(correct.mean()),macro=float(np.mean(by_class))))
            keys=[(r['doi'],r['item'],r['gold']) for r in rows]
            if 'keys' in paired[split] and paired[split]['keys']!=keys:raise RuntimeError('Test alignment differs.')
            paired[split]['keys']=keys
            paired[split].setdefault(arm,[]).append(correct)
    table(out/'seed_scores.csv',all_scores,all_scores[0])
    table(out/'per_mineral.csv',details,details[0])
    comparisons=[]
    for split,scores in paired.items():
        keys=scores['keys'];minerals=sorted({r[2] for r in keys})
        _,docs=np.unique([r[0] for r in keys],return_inverse=True)
        masks=[np.array([r[2]==m for r in keys]) for m in minerals]
        for first,second in [('broad','canadian'),('enriched','broad'),('enriched','canadian')]:
            delta=np.mean(scores[first],axis=0)-np.mean(scores[second],axis=0)
            rng=np.random.default_rng(20261211)
            draws=[]
            for _ in range(2000):
                w=rng.exponential(size=int(docs.max())+1)[docs]
                draws.append(np.mean([np.average(delta[m],weights=w[m]) for m in masks]))
            comparisons.append(dict(split=split,first=first,second=second,
                        macro_difference_pp=100*float(np.mean([delta[m].mean() for m in masks])),
                        document_bootstrap_low_pp=100*float(np.quantile(draws,.025)),
                        document_bootstrap_high_pp=100*float(np.quantile(draws,.975))))
    table(out/'comparisons.csv',comparisons,comparisons[0])
    with zipfile.ZipFile(out/'results.writing','w',zipfile.ZIP_DEFLATED) as z:
        for name in ('protocol.json','coverage.json','seed_scores.csv','comparisons.csv','per_mineral.csv','canadian.csv'):
            z.write(out/name,name)
        for name in ('training_corpus.json','unrecovered_texts.csv','protocol_before_recovery.json'):
            if (out/name).exists():z.write(out/name,name)
        for _,_,path in jobs[1:]:
            z.write(path,path.relative_to(out))
            exposure=path.with_name('exposure.json')
            z.write(exposure,exposure.relative_to(out))
        z.write(HERE,HERE.name)
    os.replace(out/'results.writing',out/'REEMap_Full_Corpus_Results.zip')

def ml_check(tok,base,sets,dev):
    model=AutoModelForMaskedLM.from_pretrained(base,local_files_only=True).eval().to(dev)
    if model.config.model_type!='distilbert' or model.config.vocab_size!=len(tok) or len(tok)>=65536:
        raise RuntimeError('Expected the original Canadian DistilBERT vocabulary and architecture.')
    row=sets['fresh_test'][0]
    x=torch.tensor([row['masked']],device=dev);att=x.ne(tok.pad_token_id)
    with torch.inference_mode():
        pos=row['pos'];h=model.distilbert(x,attention_mask=att).last_hidden_state[:,pos]
        direct=model.vocab_projector(model.vocab_layer_norm(model.activation(model.vocab_transform(h))))
        reference=model(x,attention_mask=att).logits[:,pos]
        torch.testing.assert_close(direct,reference,rtol=1e-4,atol=1e-4)
    return model

def main():
    global torch,np,AutoModelForMaskedLM
    if len(sys.argv)==3 and sys.argv[1]=='--pdf-child':
        os.environ['REE_PDF_CHILD']='1'
        row=next(file_rows(Path(sys.argv[2]),'pdf',0))
        sys.stdout.buffer.write(b'REE_RESULT='+json.dumps(row).encode());return
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--prior',type=Path,default=ROOT/'mineral_id_v1')
    p.add_argument('--out',type=Path,default=ROOT/'full_corpus_mlm_v1')
    p.add_argument('--archive',type=Path)
    p.add_argument('--g',type=Path,default=Path(r'G:/'))
    p.add_argument('--r',type=Path,default=Path(r'R:/'))
    p.add_argument('--project',type=Path,default=Path(r'C:\minerals-vietnam'))
    p.add_argument('--device',choices=('cpu','cuda'),default='cuda')
    p.add_argument('--batch',type=int,default=8)
    p.add_argument('--max-unrecovered',type=int,default=0,help='After retrying all unresolved indexed texts, freeze the verified corpus if at most this many remain missing.')
    p.add_argument('--checkpoint-every',type=int,default=1000)
    a=p.parse_args();choose_python()
    import torch,numpy as np,transformers
    from transformers import AutoModelForMaskedLM,AutoTokenizer
    if min(a.batch,a.checkpoint_every)<1:raise ValueError('Batch and checkpoint interval must be positive.')
    if a.device=='cuda' and not torch.cuda.is_available():raise RuntimeError('CUDA unavailable in this interpreter.')
    torch.use_deterministic_algorithms(True)
    prior=a.prior;base=prior/'assets/canadian'
    out=a.out.resolve();out.mkdir(parents=True,exist_ok=True)
    if os.name=='nt' and (str(out).startswith('\\\\') or os.path.splitdrive(str(out))[0].upper() in ('G:','R:')):
        raise ValueError('Use local storage for training checkpoints.')
    with locked(out),contextlib.closing(sqlite3.connect(out/'corpus.sqlite')) as db:
        dataset_path=prior/'dataset.json'
        frozen=load(dataset_path)
        archive=a.archive or Path(frozen['input_archive'])
        if not archive.is_file():
            alt=ROOT.parent/'REE_Yin/runs/20261210-174921-241179/REE_Yin_Final_Results.zip'
            if alt.is_file() and a.archive is None:archive=alt
        if file_sha(archive)!=frozen['archive_sha256']:raise ValueError('Corpus archive fingerprint mismatch.')
        sets={k:frozen['sets'][k] for k in TESTS}
        if not all(sets.values()):raise ValueError('Missing frozen mineral test cases.')
        base_hashes={p.name:file_sha(p) for p in sorted(base.iterdir()) if p.is_file()}
        ready=load(prior/'assets/ready.json')
        expected={k.split('/',1)[1]:v for k,v in ready['weights'].items() if k.startswith('canadian/')}
        if not expected or any(base_hashes.get(k)!=v for k,v in expected.items()):
            raise ValueError('Canadian baseline files differ from the prior asset manifest.')
        for filename,value in ready['weights'].items():
            if filename.startswith('regional/') and ('tokenizer' in filename or filename.endswith('vocab.txt')):
                if base_hashes.get(filename.split('/')[1])!=value:raise ValueError('Test tokeniser differs from Canadian tokeniser.')
        protocol=dict(script_sha256=file_sha(HERE),archive_sha256=frozen['archive_sha256'],dataset_sha256=file_sha(dataset_path),
             weights=base_hashes,seeds=list(SEEDS),batch=a.batch,device=a.device,torch=str(torch.__version__),
             transformers=transformers.__version__,numpy=np.__version__,bf16=(a.device=='cuda' and torch.cuda.is_bf16_supported()),width=WIDTH,epochs=1,lr=2e-5,
             enriched='Replace 25% of full non-cue blocks with full blocks from contextual-cue texts, sampled with replacement. Both tails retained.',
             broad='One pass over every packed token of every recoverable distinct indexed text after test exclusions. Require zero unresolved hashes.',
             exclusion='DOI, DOI in text, and exact contiguous shared spans of 12 WordPiece IDs against unmasked held-out probes (whole probe if shorter).',
             scoring='Closed-set mean canonical subword log probability over simultaneously masked candidate spans; identical test probes in every condition.',
             primary='fresh_test: equal-mineral top-one accuracy; equally weighted seeds. Intervals condition on the fitted models and cluster by DOI.',
             evaluation={k:dict(articles=len({r['doc'] for r in rows}),probes=len(rows)) for k,rows in sets.items()})
        if a.max_unrecovered<0:raise ValueError('Negative missing-text allowance.')
        original_broad=protocol['broad']
        protocol['max_unrecovered']=a.max_unrecovered
        protocol['broad']='One pass over every verified eligible text; retry unresolved sources before freezing and report omissions.'
        path=out/'protocol.json'
        if path.exists() and load(path)!=protocol:
            old=load(path)
            hashes={'1e4bcffb09ad382279557298cc16b170fb8633bb310833562e52e4edf5249c8d','b4c620a0a49240e6ef6f6c88ea769e5fd4b5efc8c7ceaf6c9b79feeec473097d'}
            reference=dict(protocol,script_sha256=old.get('script_sha256'),broad=original_broad)
            del reference['max_unrecovered']
            if old==reference and old['script_sha256'] in hashes and not any((out/f'{arm}_{seed}').exists() for arm in ARMS for seed in SEEDS):
                save(out/'protocol_before_recovery.json',old)
                save(path,protocol)
        identity(path,protocol)
        tok=AutoTokenizer.from_pretrained(base,local_files_only=True,use_fast=True)
        if not (out/'canadian.csv').exists():
            model=ml_check(tok,base,sets,a.device)
            evaluate(model,sets,tok,a.device,out/'canadian.csv')
            del model
        files=prepare(db,archive,{'root1':a.g,'root2':a.r,'root3':a.project},sets,tok,out,a.max_unrecovered)
        streams=[np.memmap(p,mode='r',dtype='<u2') for p in files]
        say('Packed training tokens including boundaries:',sum(map(len,streams)),
            'in cue-positive texts:',len(streams[1]),'per-seed broad pass.')
        for seed in SEEDS:
            for arm in ARMS:train(arm,seed,streams,tok,base,sets,a.device,a,out)
        summarise(out);say('Finished:',out/'REEMap_Full_Corpus_Results.zip')

if __name__=='__main__':main()
