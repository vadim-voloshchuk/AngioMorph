"""Streaming projection of already frozen meshes. Does not read images or labels."""
import os
for k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='1'
from pathlib import Path
import numpy as np,ctypes,time,json,hashlib
ROOT=Path(__file__).resolve().parents[2]
OUT=Path(__file__).resolve().parents[1]/'out'/'five'/'gcn'
ROT=Path(os.environ.get('GCN5_ROT',ROOT/'out/rot'))

ARCH=Path(os.environ.get('GCN5_ARCHIVES', ROOT/'work/batch/archives'))
def paired_folds():
    # The published code never needs a private branch protocol. Derive the
    # rotations from the supplied two-view cache and check the locked metadata.
    frozen=read(ROT/'freeze.json')
    result=[]
    for key in sorted(frozen):
        if Path(key).name!=key or not key or key in ('.','..'):
            raise ValueError('Unsafe fold name')
        f=ROT/'pred'/key/'fit.json'
        if sha(f)!=frozen[key]:raise ValueError('Frozen pair changed')
        rec=read(f)
        if not rec.get('held'):continue
        row={k:rec[k] for k in ('case','pair','held')}
        if key!=row['case']+'_'+row['pair'] or sorted(row['pair']+row['held'])!=list('ABC'):
            raise ValueError('Unexpected rotation')
        result.append(row)
    if len(result)!=15:raise ValueError('Expected 15 precomputed rotations')
    return result

def area_test(z,cid,k):
    import rot
    import cv2 as cv
    areas={}
    for j in rot.frames(z,cid,k):
        raw=z.read(f'{cid}/{k}/masks/frame_{j:04d}.png')
        a=cv.imdecode(np.frombuffer(raw,np.uint8),cv.IMREAD_GRAYSCALE)
        areas[j]=int(np.count_nonzero(a))
    if not areas or not max(areas.values()):raise ValueError('No labelled frames')
    limit=3*max(areas.values())
    return {j:a for j,a in areas.items() if 4*a>=limit}

def project(P,x):
    P=np.asarray(P,dtype=float)
    q=np.asarray(x)@P[:,:3].T+P[:,3]
    if np.any(q[...,2]<=0):raise ValueError('Nonpositive depth')
    return q[...,:2]/q[...,2:]

def raster(polys,edges,out):
    # Independent reference rasterizer. Integer pixel centres. Final column
    # is the sentinel for a horizontal cumulative sum.
    h,w=out.shape
    w-=1
    for start in range(0,len(polys),8192):
        vs=polys[start:start+8192]
        lo=np.clip(np.ceil(vs[:,:,1].min(1)).astype(int),0,h)
        hi=np.clip(np.floor(vs[:,:,1].max(1)).astype(int)+1,0,h)
        n=hi-lo
        if n.sum()==0:continue
        row=np.repeat(np.arange(len(n)),n)
        y=np.arange(n.sum())+np.repeat(lo+n-n.cumsum(),n)
        mn=np.full(len(y),np.inf)
        mx=-mn
        for a,b in edges:
            xa,ya=vs[row,a].T
            xb,yb=vs[row,b].T
            ok=((ya<=y)&(yb>=y))|((ya>=y)&(yb<=y))
            t=(y-ya)/np.where(ya==yb,1,yb-ya)
            x=xa+t*(xb-xa)
            mn=np.minimum(mn,np.where(ok,x,np.inf))
            mx=np.maximum(mx,np.where(ok,x,-np.inf))
        xl=np.clip(np.ceil(mn),0,w).astype(int)
        xr=np.clip(np.floor(mx)+1,0,w).astype(int)
        np.add.at(out,(y,xl),1)
        np.add.at(out,(y,xr),-1)

def sha(p):
    d=hashlib.sha256()
    with Path(p).open('rb') as f:
        for x in iter(lambda:f.read(262144),b''):d.update(x)
    return d.hexdigest()
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def save(p,r):p.write_text(json.dumps(r,indent=2,allow_nan=False),encoding='utf-8')
def peak():
    if os.name=='nt':
        x=(ctypes.c_size_t*10)();x[0]=ctypes.sizeof(x)
        ctypes.windll.psapi.GetProcessMemoryInfo(ctypes.c_void_p(-1),ctypes.byref(x),ctypes.sizeof(x))
        return round(x[1]/2**20,2)
def paint(v,faces,P,buf):
    p=v@P[:,:3].T+P[:,3]
    assert p[:,2].min()>0
    p=p[:,:2]/p[:,2:]
    poly=p[faces]
    n=len(buf)
    low=np.clip(np.ceil(poly[:,:,1].min(1)).astype(int),0,n)
    high=np.clip(np.floor(poly[:,:,1].max(1)).astype(int)+1,0,n)
    span=high-low
    if not span.any():return
    ids=np.repeat(np.arange(len(poly)),span)
    y=np.arange(span.sum())+np.repeat(high-span.cumsum(),span)
    lo=np.full(len(y),np.inf);hi=-lo
    for i,j in [(0,1),(1,2),(2,0)]:
        xa,ya=poly[ids,i].T;xb,yb=poly[ids,j].T
        u=(y-ya)/np.where(ya==yb,1,yb-ya)
        inside=((ya<=y)&(yb>=y))|((ya>=y)&(yb<=y))
        x=xa+u*(xb-xa)
        lo=np.minimum(lo,np.where(inside,x,np.inf))
        hi=np.maximum(hi,np.where(inside,x,-np.inf))
    np.add.at(buf,(y,np.clip(np.ceil(lo),0,n).astype(int)),1)
    np.add.at(buf,(y,np.clip(np.floor(hi)+1,0,n).astype(int)),-1)
def normals(v,f):
    p=v[f]
    return np.cross(p[:,1]-p[:,0],p[:,2]-p[:,0])
def audit(base,a):
    dot=(base*a).sum(axis=-1)
    ratio=(a*a).sum(-1)/np.maximum((base*base).sum(-1),1e-27)
    return int(np.sum(dot<=0)),int(np.sum(ratio<.04))
def run(name,faces):
    d=OUT/'pred'/name
    src=ROT/'pred'/name
    fc=read(src/'fit.json')
    r=read(d/'frozen.json')
    assert r['source']==sha(src/'epigate.npz') and r['protocol']==sha(OUT/'protocol.json')
    P=np.asarray(fc['cameras'][fc['held']])
    with np.load(src/'epigate.npz',allow_pickle=False) as g:n=g['pred'].shape[0]
    modes=read(OUT/'protocol.json')['modes']
    models={}
    for k in modes:
        assert sha(d/(k+'.npy'))==r[k]
        models[k]=np.load(d/(k+'.npy'),allow_pickle=False,mmap_mode='r')
    modes=modes+['safe']
    accum={k:np.zeros((n,n+1),np.int32) for k in modes}
    repair=np.lib.format.open_memmap(d/'safe.npy',mode='w+',dtype='f',shape=models['mesh'].shape)
    info={k:dict(flip=0,collapse=0,fragments_affected=0,vertices=0,total_faces=0,motion=0.) for k in modes}
    factors=[]
    for i,v in enumerate(models['mesh']):
        base=normals(v,faces)
        for k in modes:
            if k=='safe':
                for f in (1.,.5,.25,.125,.0625,0.):
                    p=v+f*(models['gcn'][i]-v)
                    a,b=audit(base,normals(p,faces))
                    if a==0 and b==0:break
                factors.append(f);repair[i]=p
            else:
                p=models[k][i]
                a,b=audit(base,normals(p,faces))
            q=info[k]
            q['flip']+=a;q['collapse']+=b;q['fragments_affected']+=int(a+b>0)
            q['vertices']+=len(p);q['total_faces']+=len(faces)
            q['motion']+=float(np.linalg.norm(p-v,axis=1).sum())
            paint(p,faces,P,accum[k])
    repair.flush();del repair
    proj={k:a[:,:-1].cumsum(axis=1)>0 for k,a in accum.items()}
    np.savez_compressed(d/'projections.npz',**proj)
    save(d/'render.json',dict(sha=sha(d/'projections.npz'),safe_sha=sha(d/'safe.npy'),audit=info,factors=factors,source=sha(d/'frozen.json')))
    return sha(d/'render.json')
def main():
    start=time.monotonic()
    spec=dict(code=sha(Path(__file__)),protocol=sha(OUT/'protocol.json'),faces=sha(OUT/'faces.npy'),
        safety='Largest common factor per segment from 1,1/2,1/4,1/8,1/16,0 that preserves orientation relative to template and at least 20 percent of each face area')
    save(OUT/'render_protocol.json',spec)
    faces=np.load(OUT/'faces.npy',allow_pickle=False)
    results={}
    for i,q in enumerate(paired_folds()):
        name=q['case']+'_'+q['pair']
        while not (OUT/'pred'/name/'frozen.json').exists():
            if time.monotonic()-start>600:raise TimeoutError('inference incomplete')
            time.sleep(1.)
        results[name]=run(name,faces)
        print(i+1,round(time.monotonic()-start,1),peak(),flush=True)
    save(OUT/'render_freeze.json',results)
if __name__=='__main__':main()

