"""Pairwise differential motion. Held masks enter the score only."""
import os
for v in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[v]='1'
import ctypes,hashlib,itertools,json,zipfile,csv,time,struct,gc
from collections import defaultdict
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
import cv2 as cv
import pydicom
cv.setNumThreads(1)
cv.ocl.setUseOpenCL(False)
ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'research/out/relative4'
BASE=OUT.parent/'assist4'
FOUR=OUT.parent/'four'
ARCH=Path('../work/batch/archives')
FIELDS=('global','local','periodic','cardiac')
S=352


def peak():
    if os.name=='nt':
        class Memory(ctypes.Structure):
            _fields_=[('cb',ctypes.c_ulong),('faults',ctypes.c_ulong),('peak',ctypes.c_size_t),
                      ('rest',ctypes.c_size_t*7)]
        q=Memory();q.cb=ctypes.sizeof(q)
        if ctypes.windll.psapi.GetProcessMemoryInfo(ctypes.c_void_p(-1),ctypes.byref(q),q.cb):
            return round(q.peak/2**20,2)
    return 0.
def read(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def digest(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def write(p,items):
    with p.open('w',encoding='utf-8-sig',newline='') as f:
        wr=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in items for k in r)))
        wr.writeheader();wr.writerows(items)


def moments(m):
    r=cv.moments(m,binaryImage=True)
    area=r['m00']
    centroid=np.array([r['m10'],r['m01']])/area
    cov=np.array([[r['mu20'],r['mu11']],[r['mu11'],r['mu02']]])/area
    vals,V=np.linalg.eigh(cov)
    sq=(V*np.sqrt(vals.clip(0)))@V.T
    return np.r_[centroid,sq.ravel()]*(512./len(m))


def proj(P,x):
    y=x@P[:,:3].T+P[:,3]
    return y[:,:2]/y[:,2,None]


def shape(uv,n):
    p=np.floor(uv+.5).astype('i')
    p=p[((p>=0)&(p<n)).all(1)]
    out=np.zeros((n,n),'u1')
    out[p[:,1],p[:,0]]=1
    return moments(cv.dilate(out,cv.getStructuringElement(cv.MORPH_ELLIPSE,(5,5))))


def features(z,c,h,frames):
    reg={};signal={};starts={}
    v=np.zeros((S,S),'u1')
    cv.circle(v,(S//2,S//2),int(.447*S),1,-1)
    with z.open(f'{c}/{h}/cine.dcm') as stream:
        d=pydicom.dcmread(stream,stop_before_pixels=True)
        assert d.file_meta.TransferSyntaxUID==pydicom.uid.ExplicitVRLittleEndian
        n=int(d.Rows)
        assert d.Columns==n and d.BitsAllocated==8
        group,elem,vr,_,size=struct.unpack('<HH2sHI',stream.read(12))
        assert (group,elem)==(0x7fe0,0x10) and size==int(d.NumberOfFrames)*n*n
        origin=stream.tell()
        for i in frames:
            stream.seek(origin+i*n*n)
            a=np.frombuffer(stream.read(n*n),'u1').reshape(n,n)
            x=cv.resize(a,(S,S),interpolation=cv.INTER_AREA).astype('f')
            bg=cv.GaussianBlur(x,(0,0),4.3)
            dark=(bg-cv.GaussianBlur(x,(0,0),.8))*153/(40+bg)*v
            reg[i]=np.uint8(np.clip(126+6.5*dark,0,255))
            cue=cv.dilate(dark,np.ones((9,9),'u1'))
            signal[i]=np.uint8(np.clip(cue*10,0,255))
            starts[i]=cv.goodFeaturesToTrack(reg[i],350,.002,7,mask=np.uint8(cue>8),blockSize=5)
    return n,reg,signal,starts


def matches(i,j,reg,signal,starts,tree,shift):
    opt=dict(winSize=(17,17),maxLevel=2,criteria=(3,16,.025))
    p=starts[i]
    if p is None:return
    q,st,e=cv.calcOpticalFlowPyrLK(reg[i],reg[j],p,None,**opt)
    back,st2,_=cv.calcOpticalFlowPyrLK(reg[j],reg[i],q,None,**opt)
    p,q=p[:,0],q[:,0]
    fb=np.linalg.norm(back[:,0]-p,axis=1)
    xx,yy=np.rint(q).astype(int).clip(0,S-1).T
    valid=(st[:,0]>0)&(st2[:,0]>0)&(fb<1.4)&(e[:,0]<38)&(signal[j][yy,xx]>72)
    # One common support for every model, using only static projection
    # and frozen image-only translation at the origin of the transition.
    dist,ids=tree.query((p+.5)*(512/S)-.5-shift,workers=1)
    valid &= dist<=10
    if valid.sum()<12:return
    return ids[valid],(q-p)[valid]*(512/S)


def flow_error(obs,pred):
    rms=lambda a:float(np.sqrt(np.mean(np.sum(a*a,axis=1))))
    a=obs-obs.mean(0);b=pred-pred.mean(0)
    alignment=float(np.sum(a*b)/np.sqrt(max(1.e-12,np.sum(a*a)*np.sum(b*b))))
    return rms(obs-pred),rms(a-b),alignment,rms(b)


def synthetic():
    m=np.zeros((160,160),'u1');m[20:70,30:97]=1
    a=moments(m);b=moments(np.roll(m,(5,-7),axis=(0,1)))
    assert np.allclose((b-a)[:2],np.array([-7,5])*512/160)
    assert np.allclose((b-a)[2:],0)
    rng=np.random.default_rng(415)
    x=rng.normal(size=(80,2))
    y=x+[2,-7]
    assert np.allclose(flow_error(x,y)[1:3],[0,1])
    assert np.allclose(flow_error(x,-x)[2],-1)
    return True


def run(k,jobs):
    meta=read(ROOT/'sync/out/check3d/pred'/k/'fit.json')
    c,h=meta['case'],meta['held']
    assert h not in meta['pair']
    P=np.asarray(meta['cameras'][h])
    frames=sorted(map(int,jobs))
    with zipfile.ZipFile(ARCH/(c+'.zip')) as z:
        n,reg,cue,starts=features(z,c,h,frames)
        unit=512./n
        shifts={i:np.array(jobs[str(i)]['local_nominal'])*unit for i in frames}
        phases={i:int(jobs[str(i)]['phase']) for i in frames}
        uv={};stat={}
        with np.load(FOUR/k/'motion.npz') as data:
            x=data['xyz']
            tree=cKDTree((proj(P,x)+.5)*unit-.5)
            for m in FIELDS:
                projections=[proj(P,x+delta) for delta in data[m]]
                uv[m]=np.asarray(projections)*unit
                stat[m]=np.asarray([shape(q,n) for q in projections])
        # All shifts, fields and correspondences are determined without
        # reading the held masks, which only provide evaluation moments.
        targets={i:moments(cv.imdecode(np.frombuffer(z.read(f'{c}/{h}/masks/frame_{i:04d}.png'),'u1'),0))
                 for i in frames}
    out=[]
    for i,j in itertools.combinations(frames,2):
        target=targets[j]-targets[i]
        shift=shifts[j]-shifts[i]
        tr=matches(i,j,reg,cue,starts,tree,shifts[i])
        desc=dict(fold=k,lag=j-i,tracks=0 if tr is None else len(tr[0]))
        for m,wrong,gain in [('static',0,1.)]+[(q,h,g) for q in FIELDS for h,g in [(0,1.),(6,1.),(0,.5),(6,.5)]]:
            a=(phases[i]+wrong)%12;b=(phases[j]+wrong)%12
            d=gain*(stat[m][b]-stat[m][a]) if m!='static' else np.zeros(6)
            row=dict(**desc,method=m,offset=wrong,gain=gain,
                center=float(np.linalg.norm(d[:2]-target[:2])),
                center_xa=float(np.linalg.norm(d[:2]+shift-target[:2])),
                shape=float(np.linalg.norm(d[2:]-target[2:])))
            if tr is not None:
                idx,obs=tr
                pred=gain*(uv[m][b,idx]-uv[m][a,idx]) if m!='static' else np.zeros_like(obs)
                raw,res,cos,amp=flow_error(obs,pred)
                row.update(flow=raw,flow_xa=flow_error(obs,pred+shift)[0],
                           flow_centered_xa=flow_error(obs,pred-pred.mean(0)+shift)[0],
                           residual=res,cosine=cos,amplitude=amp)
            out.append(row)
    return out


def summarize(data):
    metrics=('center','center_xa','shape','flow','flow_xa','residual','cosine','amplitude','flow_centered_xa')
    results=[];percase=[]
    for interval,cond in [('all',lambda n:True),('close',lambda n:n<=2),('far',lambda n:n>=6)]:
        pred=defaultdict(list)
        for r in data:
            if cond(r['lag']):pred[r['method'],r['offset'],r['gain']].append(r)
        for (m,offset,gain),rows in pred.items():
            description=dict(interval=interval,method=m,offset=offset,gain=gain)
            summary=dict(**description,pairs=len(rows),with_flow=sum(x['tracks']>0 for x in rows))
            table={}
            for metric in metrics:
                fold=defaultdict(list);cases=defaultdict(list)
                for r in rows:
                    if metric in r:fold[r['fold']].append(r[metric])
                for f,values in fold.items():cases[f.split('_')[0]].append(float(np.median(values)))
                for c,z in cases.items():table.setdefault(c,dict(case=c,**description))[metric]=np.mean(z)
                summary[metric]=float(np.mean([np.mean(z) for z in cases.values()])) if cases else ''
                if metric in ('flow','shape'):summary[metric+'_folds']=len(fold)
            results.append(summary);percase.extend(table.values())
    write(OUT/'summary.csv',results)
    write(OUT/'cases.csv',percase)
    for r in results:
        if not r['offset'] and r['gain']==1:
            print(r['interval'],r['method'],r['pairs'],r['with_flow'],r['flow_folds'],
                  np.round([r[m] for m in metrics],3),flush=True)


def main():
    start=time.monotonic()
    OUT.mkdir(exist_ok=True,parents=True)
    assert synthetic()
    check=read(BASE/'verified.json')
    assert check['plan']==digest(BASE/'plan.json')
    plan=read(BASE/'plan.json')
    assert plan['frozen_fields']==digest(FOUR/'freeze.json')
    locked=read(FOUR/'freeze.json')
    data=[]
    for i,(k,jobs) in enumerate(plan['plans'].items(),1):
        assert digest(FOUR/k/'fit.json')==locked[k]
        assert digest(FOUR/k/'motion.npz')==read(FOUR/k/'fit.json')['sha']
        data+=run(k,jobs)
        gc.collect()
        print(i,'of 15, peak',peak(),'seconds',round(time.monotonic()-start,1),flush=True)
    summarize(data)
    summary=dict(pairs=len(data)//17,passed_synthetic=True,peak_mib=peak(),
                 plan_sha=check['plan'],seconds=round(time.monotonic()-start,2))
    (OUT/'run.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')


if __name__=='__main__':main()
