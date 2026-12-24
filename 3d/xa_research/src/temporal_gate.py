"""Freeze two-input-only support gates before any third-view measurements."""
import os
for v in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[v]='1'
from pathlib import Path
import gc,ctypes,hashlib,time,json
import cv2 as cv
import numpy as np
cv.setNumThreads(1)
cv.ocl.setUseOpenCL(False)
ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'research/out/temporal_gate'
SRC=OUT.parent/'dualclock'
KEEP=4900
VARIANTS=('fixed','moving','radius','dark','profile')
SEEDS=(1871,7643,9973)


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


def project(P,x):
    y=x@P[:,:3].T+P[:,3]
    return y[:,:2]/y[:,2,None]


def scale(P,x):
    z=x@P[2,:3]+P[2,3]
    J=(P[None,:2,:3]-project(P,x)[:,:,None]*P[None,2:,:3])/z[:,None,None]
    return np.sqrt(np.linalg.norm(np.cross(J[:,0],J[:,1]),axis=1))


def trajectory(x,U,u):
    a=(u%1)*len(U);k=int(np.floor(a))
    return x+(1.-(a-k))*U[k%len(U)]+(a-k)*U[(k+1)%len(U)]


def sample(image,uv):
    return cv.remap(image,np.ascontiguousarray(uv[:,None],np.float32),None,cv.INTER_LINEAR).ravel()


def ranks(a):
    # Average ties, including absent bins. A flat trace has zero direction.
    r=np.zeros_like(a,dtype='f')
    for i,x in enumerate(a):
        r[i]=(a<x).sum(0)+.5*(a==x).sum(0)
    r-=r.mean(0)
    return r/np.maximum(np.linalg.norm(r,axis=0),1e-7)


def measure(data,x,U,j):
    use=lambda k:data[k+str(j)]
    P=use('P');u=use('u');mask=use('mask');dark=use('dark')
    shift=use('drift');sel=use('sel')
    assert len(sel)==12 and mask.shape==dark.shape==(len(u),176,176)
    fixed=project(P,x)
    vis=np.empty((len(u),len(x)),dtype='f')
    old=np.empty_like(vis);radius=np.empty_like(vis);contrast=np.empty_like(vis)
    for i,phase in enumerate(u):
        m=mask[i].astype('f')
        point=trajectory(x,U,phase)
        uv=project(P,point)+shift[i]
        cover=cv.GaussianBlur(m,(0,0),.9)
        old[i]=sample(cover,fixed+shift[i])
        vis[i]=sample(cover,uv)
        widths=cv.distanceTransform(np.uint8(m>.35),cv.DIST_L2,cv.DIST_MASK_PRECISE)
        radial=cv.dilate(widths,np.ones((3,3),'u1'))
        radius[i]=sample(radial,uv)/np.maximum(scale(P,point),.05)
        signal=cv.GaussianBlur(dark[i].astype('f'),(0,0),.9)
        norm=max(.04,np.percentile(signal[m>.35],85))
        contrast[i]=np.clip(sample(signal,uv)/norm,0.,1.)
    # Average within each view separately, tolerating irregular phase sampling.
    w=np.maximum(.05,np.sqrt(mask.mean((1,2))))
    avg=lambda a:np.average(a,axis=0,weights=w)
    a=(np.arange(12)/12)
    delta=((u[:,None]-a[None,:]+.5)%1)-.5
    phase_weight=np.exp(-.5*(delta/.075)**2)*w[:,None]
    # Use selected anchor rows sparsely, without multiplying duplicate rows.
    phase_weight[sel,np.arange(12)]+=.15*w[sel]
    profile=phase_weight.T@(.45*vis+.55*contrast)/phase_weight.sum(0)[:,None]
    return dict(fixed=avg(old),moving=avg(vis),radius=avg(radius*vis)/np.maximum(avg(vis),1e-5),
                dark=avg(contrast),profile=ranks(profile))


def gate(path):
    with np.load(path,allow_pickle=False) as data:
        x=data['xyz'];U=data['cardiac']
        assert x.shape==(7000,3) and U.shape==(12,7000,3)
        a,b=[measure(data,x,U,j) for j in (0,1)]
    joint=lambda k:np.sqrt(a[k]*b[k])
    fixed=joint('fixed');moving=joint('moving')
    ratio=(a['radius']+.2)/(b['radius']+.2)
    concordance=np.exp(-np.abs(np.log(ratio)))
    radius=moving*(.65+.35*concordance)
    dark=.76*radius+.24*joint('dark')
    phase=(a['profile']*b['profile']).sum(0)
    profile=dark*(.8+.2*np.clip((1+phase)*.5,0,1))
    masks={'full':np.arange(len(x),dtype='u2')}
    for seed in SEEDS:
        masks['random_'+str(seed)]=np.sort(np.random.default_rng(seed).choice(len(x),KEEP,replace=False)).astype('u2')
    tie=np.random.default_rng(3127).random(len(x))
    for name,value in zip(VARIANTS,(fixed,moving,radius,dark,profile)):
        assert np.isfinite(value).all()
        masks[name]=np.sort(np.lexsort((tie,-value))[:KEEP]).astype('u2')
    return masks


def synthetic():
    t=np.arange(12,dtype=float)
    r=ranks(np.stack([t,t**2,-t,t*0],axis=1))
    assert np.allclose(r.T@r,[[1,1,-1,0],[1,1,-1,0],[-1,-1,1,0],[0,0,0,0]])
    P=np.array([[4.,0,0,0],[0,4.,0,0],[0,0,0,2.]])
    x=np.arange(60).reshape(-1,3)
    assert np.allclose(scale(P,x),2.)
    U=np.stack([x*i for i in range(12)])
    assert np.allclose(trajectory(x,U,11.5/12),x*6.5)
    return True


def main():
    start=time.monotonic();OUT.mkdir(exist_ok=True,parents=True)
    assert synthetic()
    files=read(SRC/'inputs.json')
    assert len(files)==16
    protocol=dict(points=7000,keep=KEEP,seeds=SEEDS,methods=VARIANTS,source=digest(Path(__file__)),
        inputs=files,evaluation='zero registration, static and cardiac, 173 predefined frames',
        metrics=['dice','axis_f1','thin'],outputs={})
    for k,h in sorted(files.items()):
        src=SRC/(k+'-train.npz');assert digest(src)==h
        out=OUT/(k+'.npz')
        decisions=gate(src)
        np.savez_compressed(out,**decisions)
        protocol['outputs'][k]=digest(out)
        gc.collect()
    frozen=OUT/'freeze.json'
    if frozen.exists():assert read(frozen)==json.loads(json.dumps(protocol))
    else:frozen.write_text(json.dumps(protocol,indent=2),encoding='utf-8')
    print('frozen',len(files),'peak',peak(),'seconds',round(time.monotonic()-start,1))


if __name__=='__main__':main()
