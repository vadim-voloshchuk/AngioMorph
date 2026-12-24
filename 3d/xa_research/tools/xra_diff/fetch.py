"""Download the public XRA-Diff both-side baseline diffusion checkpoint safely.
Python 3.11+ standard library only. Repeat the same command after interruption.
Does not import Torch, deserialize pickle or run third-party code.
"""
from pathlib import Path
import concurrent.futures as cf, hashlib, json, time, threading, urllib.request, urllib.error, sys, shutil, datetime, zipfile, argparse
ROOT=Path(__file__).resolve().parent
BASE='https://zenodo.org/api/records/17413997'
NAME='diffusion-both.ckpt'
CHUNK=1024**2
DIGESTS="""d6d382654087d9b76ad0f87e94fe5fd0
85a6a5f291370a68ae44bdc1bec1e81a
08f86aad22a73a7e6818316561f7a75e
d993bf543e3ba0edefc65c432ff05d2f
85491e9945d857ab57e8993a7e43e41a
4a4e898956f8e5627195977f40f59639
d514bcd65137a1541faa0eb857eb2158
3e7748539559c1534ae3782c51d85c16
bf5cbef29cbde844af2bb353227ee471
ac14a56298a0c66508ad029ad0585d97""".split()
FILES=[dict(key=f'{NAME}.part-{i:02d}',size=2**30 if i!=9 else 74250475,md5=h) for i,h in enumerate(DIGESTS)]
TOTAL=sum(f['size'] for f in FILES)
LOG=ROOT/'fetch.log'
lock=threading.Lock()
def ts():
    return datetime.datetime.now(datetime.timezone.utc).isoformat(timespec='seconds')
def log(*msg):
    with lock, LOG.open('a', encoding='utf8') as w:
        s=ts()+' '+' '.join(str(x) for x in msg)
        print(s,file=w,flush=True)
        print(s,flush=True)
def write(name,obj):
    tmp=ROOT/(name+'.tmp')
    tmp.write_text(json.dumps(obj,indent=2,ensure_ascii=False),encoding='utf8')
    tmp.replace(ROOT/name)
class Locked(urllib.request.HTTPRedirectHandler):
    def redirect_request(self,*a,**kw):
        raise ValueError('Unexpected HTTP redirect')
def request(url,headers={}):
    if not url.startswith(BASE):raise ValueError('Non-zenodo target')
    req=urllib.request.Request(url,headers={'Accept-Encoding':'identity','User-Agent':'XRAresearch-local-checkpoint-verifier/1.0',**headers})
    return urllib.request.build_opener(Locked()).open(req,timeout=75)
def metadata():
    with request(BASE) as stream:
        m=json.loads(stream.read(2*CHUNK))
    found={a['key']:a for a in m['files']}
    for f in FILES:
        ref=found[f['key']]
        if ref['size']!=f['size'] or ref['checksum']!='md5:'+f['md5'] or ref['links']['self']!=BASE+'/files/'+f['key']+'/content':
            raise ValueError('Metadata mismatch: '+f['key'])
    write('zenodo.json',dict(record=BASE,checked_utc=ts(),license=m['metadata'].get('license'),doi=m['metadata'].get('doi'),size=TOTAL,files=FILES))
    log('Zenodo reference list verified',TOTAL,'bytes')
def validate(path,f):
    if path.stat().st_size!=f['size']:return False
    with path.open('rb') as r:
        return hashlib.file_digest(r,'md5').hexdigest()==f['md5']
def pull(f):
    path=ROOT/f['key']
    pending=ROOT/(path.name+'.partial')
    if path.exists():
        if validate(path,f):log('existing MD5 OK',path.name);return
        raise ValueError('Unexpected existing corrupt file: '+path.name)
    attempt=0
    restarts=0
    remaining=f['size']
    while attempt<14:
        start=pending.stat().st_size if pending.exists() else 0
        if start>f['size']:raise ValueError('Oversized partial: '+path.name)
        if start==f['size']:
            if validate(pending,f):
                pending.rename(path);log('MD5 OK',path.name,f['md5']);return
            restarts+=1
            pending.rename(ROOT/(path.name+'.bad-'+str(time.time_ns())))
            if restarts>=2:raise ValueError('Repeated MD5 mismatch: '+path.name)
            log('MD5 mismatch, quarantined',path.name);continue
        attempt+=1
        log('Range request',path.name,start,f['size']-1)
        try:
            url=BASE+'/files/'+path.name+'/content'
            with request(url,{'Range':f"bytes={start}-{f['size']-1}"}) as r:
                if r.status!=206 or r.headers.get('Content-Range')!=f"bytes {start}-{f['size']-1}/{f['size']}":
                    raise ValueError('Range not honored: '+path.name)
                left=f['size']-start
                last=time.monotonic()
                with pending.open('ab') as out:
                    while left:
                        b=r.read(min(CHUNK,left))
                        if not b:raise OSError('Incomplete payload')
                        out.write(b);left-=len(b)
                        if time.monotonic()-last>30:
                            log('bytes',path.name,f['size']-left);last=time.monotonic()
            if left==0:attempt=0
        except (OSError,urllib.error.URLError,TimeoutError, __import__('http.client').client.IncompleteRead) as e:
            delay=min(60,3*attempt)
            if isinstance(e, urllib.error.HTTPError):
                if e.code not in [408,429,500,502,503,504]:raise
                try:delay=max(delay,int(e.headers.get('Retry-After','0')))
                except ValueError:delay=max(60,delay)
            log('Retry',path.name,type(e).__name__,str(e)[:120],delay,'s')
            time.sleep(delay)
    raise RuntimeError('Retry limit: '+path.name)
def combine():
    target=ROOT/NAME
    writing=not target.exists()
    partial=ROOT/(NAME+'.assembling')
    s=hashlib.sha256()
    parts=[]
    previous=ROOT/'verified.json'
    with (partial.open('wb') if writing else target.open('rb')) as dst:
        for f in FILES:
            md=hashlib.md5()
            sh=hashlib.sha256()
            src=(ROOT/f['key']).open('rb') if writing else dst
            n=f['size']
            try:
                while n:
                    b=src.read(min(CHUNK,n))
                    if not b:raise ValueError('Unexpected EOF')
                    s.update(b);md.update(b);sh.update(b)
                    if writing:dst.write(b)
                    n-=len(b)
            finally:
                if writing:src.close()
            if md.hexdigest()!=f['md5']:raise ValueError('Assembly MD5 mismatch: '+f['key'])
            parts.append({**f,'sha256':sh.hexdigest()})
        if dst.tell()!=TOTAL:raise ValueError('Incorrect assembly length')
    if previous.is_file() and json.loads(previous.read_text(encoding='utf8'))['sha256']!=s.hexdigest():
        raise ValueError('Prior assembly SHA256 mismatch')
    blob=partial if writing else target
    if blob.stat().st_size!=TOTAL:raise ValueError('Unexpected size')
    if writing:
        with partial.open('rb') as inp:
            if hashlib.file_digest(inp,'sha256').hexdigest()!=s.hexdigest(): raise ValueError('Read-back SHA256 mismatch')
    with zipfile.ZipFile(blob) as z:
        if sum(1 for n in z.namelist() if n.endswith('/data.pkl'))!=1: raise ValueError('Unexpected checkpoint layout')
        count=len(z.infolist())
    if writing:partial.rename(target)
    write('verified.json',dict(record=BASE,checked_utc=ts(),file=NAME,size=TOTAL,sha256=s.hexdigest(),zip_members=count,parts=parts,sha_source='local read-back, MD5 values pinned from Zenodo'))
    log('VERIFIED',target.name,TOTAL,s.hexdigest(),count,'entries')
if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--verify-only',action='store_true')
    cli.add_argument('--workers',type=int,choices=(1,2,3),default=3)
    args=cli.parse_args()
    if not args.verify_only and not (ROOT/NAME).exists():
        metadata()
        with cf.ThreadPoolExecutor(max_workers=args.workers) as pool:
            list(pool.map(pull,[FILES[0],FILES[-1],*FILES[1:-1]]))
    combine()
