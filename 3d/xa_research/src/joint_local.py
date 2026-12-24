"""Adapter for local masked-pair experiments. No network or raw cine needed."""
import os
for env in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[env]='1'
import ctypes, time, gc, json, hashlib, csv
from pathlib import Path
from zipfile import ZipFile
from joint import np,refine,project,cKDTree
from joint_test import run as synthetic
from cohort import axes
from skimage.morphology import skeletonize
import cv2 as cv
cv.setNumThreads(1)
cv.ocl.setUseOpenCL(False)
ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'research/out/joint'
FITS=ROOT/'sync/out/check3d/pred'
DATA=Path('../work/batch/archives')
METHODS=['initial','camera','points','joint','profile','profile_joint']


def load(f):
    return json.loads(f.read_text(encoding='utf-8-sig'))


def save(f,x):
    f.write_text(json.dumps(x,indent=2,allow_nan=False),encoding='utf8')


def digest(f):
    return hashlib.sha256(f.read_bytes()).hexdigest()


def peak():
    if os.name=='nt':
        class Counters(ctypes.Structure):
            _fields_=[('size',ctypes.c_ulong),('faults',ctypes.c_ulong),
                      ('peak',ctypes.c_size_t),('other',ctypes.c_size_t*7)]
        status=Counters()
        status.size=ctypes.sizeof(status)
        if ctypes.windll.psapi.GetProcessMemoryInfo(ctypes.c_void_p(-1),ctypes.byref(status),status.size):
            return round(status.peak/2**20,2)


def mask(z,c,k,i):
    data=z.read(f'{c}/{k}/masks/frame_{i:04d}.png')
    return cv.imdecode(np.frombuffer(data,'u1'),0)>0


def points(m):
    return np.argwhere(skeletonize(m))[:,::-1].astype(float)


def groups(a,cap):
    # Split the local alignment table at chain boundaries to limit memory.
    i=0
    while i<len(a):
        j=min(len(a),i+cap)
        while j<len(a) and j>i and a[j-1,3]==a[j,3]:
            j-=1
        if i==j:
            j=min(len(a),i+cap)
        yield i,a[i:j]
        i=j


def triangulate(chains,cams,scale):
    (A,da),(B,db)=chains
    P,Q=cams
    hyp=[]
    for i,a in groups(A,310):
        for j,b in groups(B,650):
            for priority,u,v in axes._hypotheses(a,b,P,Q,scale):
                hyp.append((priority,u+i,v+j))
    taken=np.zeros(len(A),bool)
    used=np.zeros(len(B),bool)
    paths=[]
    for _,x,y in sorted(hyp,key=lambda z:-z[0]):
        for start,end in axes._runs(~(taken[x]|used[y])):
            if end-start<7:
                continue
            u,v=x[start:end],y[start:end]
            for i,j,path in axes._reconstruct(P,Q,A[u],B[v],scale,da,db):
                taken[u[i:j].min():u[i:j].max()+1]=True
                used[v[i:j].min():v[i:j].max()+1]=True
                paths.append(path['xyz'])
    return paths


def train(key):
    c,pair=key.split('_')
    record=load(FITS/key/'fit.json')
    frames=record['frames']['guarded']
    assert set(frames)==set(pair)
    with ZipFile(DATA/(c+'.zip')) as z:
        masks=[mask(z,c,k,frames[k]) for k in pair]
    scale=len(masks[0])/512.
    targets=[points(m) for m in masks]
    chains=[axes._chains(m,scale) for m in masks]
    other=load(ROOT/'calibration/out/align'/(key+'.json'))['modes']['shift']
    assert set(other)==set(pair)
    payload={}
    report={}
    for seed,methods in [(record['cameras'],METHODS[:4]),(other,METHODS[4:])]:
        cameras=[np.asarray(seed[k],float) for k in pair]
        paths=triangulate(chains,cameras,scale)
        for name in methods:
            move=name in ('points','joint','profile_joint')
            rig=name in ('camera','joint','profile_joint')
            if not paths:
                report[name]=dict(points=0,paths=0,before=None,after=None,rms=None,tau=None)
                payload[name]=np.empty((0,3))
                payload[name+'_offsets']=np.array([0])
                payload[name+'_shift']=np.zeros((2,2))
                continue
            q=refine(paths,cameras,targets,scale=scale,move=move,rig=rig)
            report[name]=dict(points=len(q['xyz']),paths=len(paths),
                              **{k:q[k] for k in ('before','after','rms','tau','max')})
            payload[name]=q['xyz']
            payload[name+'_offsets']=q['offsets']
            payload[name+'_shift']=q['shift']
    path=OUT/(key+'.npz')
    np.savez_compressed(path,**payload)
    return dict(training=report,sha=digest(path))


def evaluate(key,record):
    c,pair=key.split('_')
    path=OUT/(key+'.npz')
    assert digest(path)==record['sha']
    control=load(FITS/key/'fit.json')
    h=control['held']
    assert h and h not in pair
    M=np.array(control['cameras'][h])
    n=int(round(1+2*M[0,:3]@M[2,:3]))
    pred={}
    with np.load(path,allow_pickle=False) as data:
        for name in METHODS:
            m=np.zeros((n,n),'u1')
            xy=project(M,data[name])
            offsets=data[name+'_offsets']
            for i,j in zip(offsets,offsets[1:]):
                curve=np.rint(xy[i:j]*16).astype(np.int32)
                cv.polylines(m,[curve],False,1,1,cv.LINE_8,4)
            p=points(m>0)
            pred[name]=(p,cKDTree(p) if len(p) else None)
    rows=[]
    with ZipFile(DATA/(c+'.zip')) as z:
        prefix=f'{c}/{h}/masks/frame_'
        idx=sorted(int(f[len(prefix):-4]) for f in z.namelist() if f.startswith(prefix) and f.endswith('.png'))
        area=np.array([mask(z,c,h,i).sum() for i in idx])
        for i in np.asarray(idx)[area>=.75*area.max()]:
            p=points(mask(z,c,h,i))
            tree=cKDTree(p)
            for k,(q,other) in pred.items():
                if other is None:
                    rows.append(dict(pair=key,frame=int(i),method=k,f1=0.,precision=0.,recall=0.,f1_5=0.))
                    continue
                a=tree.query(q)[0]
                b=other.query(p)[0]
                pr=float((a<=2).mean())
                rc=float((b<=2).mean())
                r=float((a<=5).mean())
                s=float((b<=5).mean())
                rows.append(dict(pair=key,frame=int(i),method=k,precision=pr,recall=rc,
                                 f1=2*pr*rc/max(pr+rc,1.e-12),f1_5=2*r*s/max(r+s,1.e-12)))
    return rows


def main():
    start=time.monotonic()
    OUT.mkdir(exist_ok=True,parents=True)
    ph=synthetic()
    keys=[file.parent.name for file in sorted(FITS.glob('C??_??/fit.json'))]
    assert len(keys)==16
    records={}
    for i,key in enumerate(keys):
        records[key]=train(key)
        gc.collect()
        print('fit',i+1,peak(),flush=True)
    lock={p.name:digest(p) for p in Path(__file__).parent.glob('joint*.py')}
    save(OUT/'freeze.json',dict(records=records,code=lock,methods=METHODS))
    print('All fits frozen',flush=True)
    rows=[]
    records=load(OUT/'freeze.json')['records']
    folds=[k for k in keys if k[:3]!=('C%02d'%3)]
    for key in folds:
        rows.extend(evaluate(key,records[key]))
    assert len(rows)==len(METHODS)*173
    with (OUT/'frames.csv').open('w',encoding='utf-8',newline='') as fp:
        writer=csv.DictWriter(fp,fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    summary={}
    details={}
    for name in METHODS:
        g=[q['training'][name] for q in records.values()]
        group=dict(nonempty=sum(r['points']>0 for r in g))
        for m in ('before','after','rms','points','paths'):
            group[m]=float(np.mean([r[m] for r in g if r[m] is not None]))
        for m in ('f1','precision','recall','f1_5'):
            v=np.array([np.median([r[m] for r in rows if r['method']==name and r['pair']==key]) for key in folds])
            group[m]=float(v.mean())
            if m=='f1':
                details[name]=dict(zip(folds,v.tolist()))
                delta=v-np.array(list(details['initial'].values()))
                group['better_folds']=int((delta>0).sum())
                group['better_cases']=int((delta.reshape(5,3).mean(axis=1)>0).sum())
        summary[name]=group
        print(name,group['nonempty'],*[round(group[m],5) for m in ('before','after','f1','f1_5','precision','recall')],group['better_folds'],group['better_cases'])
    save(OUT/'summary.json',dict(methods=summary,folds=details,synthetic=ph,frames=173,peak_mib=peak(),seconds=time.monotonic()-start))
    print('Complete',peak(),round(time.monotonic()-start,1),flush=True)


if __name__=='__main__':
    main()
