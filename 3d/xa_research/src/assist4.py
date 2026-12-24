"""Re-score frozen 4D fields with identical image-only registration for all arms."""
import os
for v in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[v]='1'
from pathlib import Path
import csv,ctypes,gc,json,hashlib,time,zipfile
from functools import lru_cache
from collections import defaultdict
import cv2 as cv
import numpy as np
from skimage.morphology import skeletonize
from scipy.spatial import cKDTree
cv.setNumThreads(1)
cv.ocl.setUseOpenCL(False)
ROOT=Path(__file__).resolve().parents[2]
SRC=ROOT/'research/out/four'
OUT=SRC.parent/'assist4'
CAL=ROOT/'calibration/out'
BASE=ROOT/'sync/out/check3d'
ARCH=Path('../work/batch/archives')
REG=('zero','far_nominal','local_nominal','global_nominal')
METHODS=('static','integrated','global','local','periodic','cardiac',
         'local_centered','periodic_centered','cardiac_centered')
METRICS=('dice','axis_f1','thin','precision','p95')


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
def rows(p):
    with p.open(encoding='utf-8-sig',newline='') as f:yield from csv.DictReader(f)
def digest(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def write(p,items):
    with p.open('w',encoding='utf-8-sig',newline='') as f:
        wr=csv.DictWriter(f,fieldnames=items[0]);wr.writeheader();wr.writerows(items)
def key(r):return r['case']+'_'+r['pair']


def freeze():
    plans=defaultdict(dict)
    locked=read(SRC/'freeze.json')
    cams=read(BASE/'freeze.json')
    for r in rows(SRC/'frames.csv'):
        j=int(r['frame']);h=int(r['phase']);k=key(r)
        assert 0<=h<12
        if j in plans[k]:assert plans[k][j]['phase']==h
        else:plans[k][j]=dict(phase=h,zero=[0,0])
    assert len(plans)==15 and sum(map(len,plans.values()))==173
    for p,m in [(CAL/'far','far_nominal'),(CAL/'eval','local_nominal'),(CAL/'eval','global_nominal')]:
        for r in rows(p/'frames.csv'):
            if r['method']!=m:continue
            k=key(r);entry=plans[k][int(r['frame'])]
            assert m not in entry
            entry[m]=[int(r['dx']),int(r['dy'])]
    for k,jobs in plans.items():
        assert digest(SRC/k/'fit.json')==locked[k]
        assert digest(SRC/k/'motion.npz')==read(SRC/k/'fit.json')['sha']
        assert digest(BASE/'pred'/k/'fit.json')==cams[k]
        for reg,folder,slice_id in [('far_nominal','far',None),('local_nominal','assist',1),
                                    ('global_nominal','assist',0)]:
            p=CAL/folder/k
            assert digest(p/'fit.json')==read(p.parent/'freeze.json')[k]
            record=read(p/'fit.json')
            assert digest(p/'motion.npz')==record['sha']
            with np.load(p/'motion.npz',allow_pickle=False) as z:
                xy=z['nominal']
                if slice_id is not None:xy=xy[slice_id]
            for j,item in jobs.items():
                assert np.array_equal(item[reg],np.rint(xy[j]))
                if folder=='far':
                    block=next(x for x in record['blocks'] if x['first']<=j<=x['last'])
                    dt=np.array(record['times'])
                    assert j not in block['train']
                    assert np.all(np.abs(dt[block['train']]-dt[j])>max(record['periods']))
        assert all(set(j)==set(REG)|{'phase'} for j in jobs.values())
    return dict(plans=plans,registrations=REG,methods=METHODS,negative_phase_offset=6,
                frozen_fields=digest(SRC/'freeze.json'),baseline_sha=digest(SRC/'frames.csv'),
                script=digest(Path(__file__)),retrospective=True)


def project(P,x):
    q=x@P[:,:3].T+P[:,3]
    assert np.min(q[:,2])>0
    return q[:,:2]/q[:,2,None]


def raster(uv,n):
    p=np.floor(uv+.5).astype('i')
    p=p[((p>=0)&(p<n)).all(1)]
    out=np.zeros((n,n),'u1')
    out[p[:,1],p[:,0]]=1
    return cv.dilate(out,cv.getStructuringElement(cv.MORPH_ELLIPSE,(5,5)))>0


def axis(m):
    return np.argwhere(skeletonize(m)).astype('i')


def reference(m):
    pts=axis(m)
    width=cv.distanceTransform(m.astype('u1'),cv.DIST_L2,cv.DIST_MASK_PRECISE)[tuple(pts.T)]
    thin=(width-.5)*512./len(m)<=2.
    return m,pts,cKDTree(pts),thin


def pack(m):
    xy=np.argwhere(m).astype('i')
    pts=axis(m)
    return xy,pts,cKDTree(pts),xy.min(0),xy.max(0)


def score(target,obj,shift):
    m,a,tree,thin=target
    xy,b,kd,low,high=obj
    n=len(m)
    offset=np.array(shift[::-1],dtype='i')
    probe=xy+offset
    if np.any(low+offset<0) or np.any(high+offset>=n):
        probe=probe[((probe>=0)&(probe<n)).all(1)]
        clip=np.zeros((n,n),bool)
        clip[tuple(probe.T)]=1
        b=axis(clip);kd=cKDTree(b);offset=np.zeros(2,dtype='i')
    inter=int(m[tuple(probe.T)].sum())
    count=len(probe)
    da=kd.query(a-offset,workers=1)[0]
    db=tree.query(b+offset,workers=1)[0]
    recall=np.mean(da<=2)
    precision=np.mean(db<=2)
    return (2*inter/(int(m.sum())+count),2*recall*precision/max(1e-9,recall+precision),
            np.mean(da[thin]<=2) if thin.any() else np.nan,inter/max(1,count),
            np.percentile(np.r_[da,db],95))


def synthetic():
    n=160
    t=np.arange(80)
    base=np.stack([35+t,65.+12*np.sin(.10*t)],1)
    deform=np.column_stack([np.zeros(len(t)),6*np.sin(.21*t)])
    shift=[8,-6]
    true=base+deform
    ref=reference(raster(true+shift,n))
    out={}
    for name,p in [('static',base),('direct',true),('wrong',base-deform)]:
        image=raster(p,n)
        obj=pack(image)
        out[name]=float(score(ref,obj,shift)[0])
        for delta in [shift,[-58,7],[0,0]]:
            arr=cv.warpAffine(image.astype('u1'),np.array([[1.,0.,delta[0]],[0.,1.,delta[1]]]),
                              (n,n),flags=cv.INTER_NEAREST)>0
            assert np.allclose(score(ref,obj,delta),score(ref,pack(arr),[0,0]),equal_nan=True)
    out['no_shift']=float(score(ref,pack(raster(true,n)),[0,0])[0])
    assert out['direct']==1 and out['wrong']<out['static']<out['direct']
    delta=np.array([4.,7.]);u=base+delta
    assert np.allclose(u-np.median(u-base,axis=0),base)
    return out


def evaluate(k,plans):
    data=read(BASE/'pred'/k/'fit.json')
    c,h=data['case'],data['held']
    assert h not in data['pair'] and data['fit_views']==list(data['pair'])
    P=np.asarray(data['cameras'][h])
    with np.load(SRC/k/'motion.npz',allow_pickle=False) as z:
        x=z['xyz']
        fields={m:z[m] for m in METHODS if not m.endswith('_centered')}
    assert np.max(np.abs(fields['static']))==0
    uv=project(P,x)
    result=[]
    @lru_cache(maxsize=16)
    def prediction(method,phase,n):
        raw=method.split('_')[0]
        projected=project(P,x+fields[raw][phase])
        if method.endswith('_centered'):
            projected-=np.median(projected-uv,axis=0)
        return pack(raster(projected,n))
    with zipfile.ZipFile(ARCH/(c+'.zip')) as z:
        for frame,item in sorted(plans.items()):
            b=z.read(f'{c}/{h}/masks/frame_{frame:04d}.png')
            mask=cv.imdecode(np.frombuffer(b,'u1'),0)>0
            target=reference(mask)
            for m in METHODS:
                for off in ([0] if m=='static' else [0,6]):
                    phase=(item['phase']+off)%12
                    obj=prediction(m,phase if m!='static' else 0,len(mask))
                    for reg in REG:
                        values=score(target,obj,item[reg])
                        result.append(dict(fold=k,frame=frame,phase=phase,offset=off,
                                           method=m,registration=reg,**dict(zip(METRICS,values))))
    prediction.cache_clear()
    return result


def main():
    start=time.monotonic()
    OUT.mkdir(exist_ok=True,parents=True)
    spec=freeze()
    spec['synthetic']=synthetic()
    (OUT/'plan.json').write_text(json.dumps(spec,indent=2,allow_nan=False),encoding='utf-8')
    prior={(key(r),int(r['frame']),r['method']):[float(r[m] or 'nan') for m in METRICS]
           for r in rows(SRC/'frames.csv')}
    done=0
    for index,(k,jobs) in enumerate(spec['plans'].items(),1):
        values=evaluate(k,jobs)
        for r in values:
            if r['registration']=='zero' and not r['offset'] and not r['method'].endswith('_centered'):
                actual=[r[m] for m in METRICS]
                expected=prior[k,r['frame'],r['method']]
                if not np.allclose(actual,expected,rtol=0,atol=1e-9,equal_nan=True):
                    raise ValueError('Reference mismatch',np.array(actual)-expected)
                done+=1
        write(OUT/(k+'.csv'),values)
        del values
        gc.collect()
        print('folds',index,'base checks',done,'seconds',round(time.monotonic()-start,1),'peak MiB',peak(),flush=True)
    assert done==1038
    (OUT/'verified.json').write_text(json.dumps(dict(baselines=done,peak_mib=peak(),
                          seconds=time.monotonic()-start,plan=digest(OUT/'plan.json'))),encoding='utf-8')


if __name__=='__main__':main()
