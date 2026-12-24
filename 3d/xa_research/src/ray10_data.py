"""Nonclinical random trees for learning a two-view voxel occupancy score.

Only generated images, camera matrices, and explicit known volumes are used
for training or validation. Inputs never include held angles or clinical data.
"""
import os
for v in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[v]='1'
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
import cv2 as cv
import sys,time,json,hashlib
import spread8_phantom as ph
from compact9 import matrix
from dc6_select import read,write,sha
cv.setNumThreads(1)
cv.ocl.setUseOpenCL(False)
R=Path(__file__).resolve().parents[1]
OUT=R/'out/ten/occupancy'
SYN=OUT/'synthetic'
COUNT=72
VALID=16
STEP=.36
def random_tree(rng,held):
    # Randomly curved nonplanar trunk, bifurcation positions and taper.
    pieces=[]
    def add(a,b,r,s,bend,level):
        a,b=np.array(a),np.array(b)
        samples=np.linspace(0,1,512)[:,None]
        arc=(1-samples)*a+samples*b+np.sin(np.pi*samples)*rng.uniform(-bend,bend,3)+np.sin(2*np.pi*samples)*rng.uniform(-bend*.32,bend*.32,3)
        lengths=np.r_[0,np.cumsum(np.linalg.norm(np.diff(arc,axis=0),axis=-1))]
        d=np.linspace(0,lengths[-1],1+int(np.ceil(lengths[-1]/.18)))
        p=np.stack([np.interp(d,lengths,x) for x in arc.T],axis=1)
        radius=r+(s-r)*d/d[-1]
        pieces.append((p,radius,level))
        return lambda t:p[int(round(t*(len(p)-1)))]
    root=rng.uniform(-6.,6.,3)+[0,-27,0]
    stem=add(root,rng.uniform(-7.,7.,3)+[0,26,0],rng.uniform(1.95,2.85),rng.uniform(.86,1.58),6.5,0)
    count=int(rng.integers(3,6))
    primary=[]
    for j in range(count):
        sign=1 if j%2==0 else -1
        p=stem(rng.uniform(.15,.83))
        end=[sign*rng.uniform(14,32),rng.uniform(0,32),rng.uniform(-19,19)]
        primary.append(add(p,end,rng.uniform(1.1,1.95),rng.uniform(.58,1.07),4,1))
    # Extra curved distal branches in the held family.
    for j in range(rng.integers(7,13)+(3 if held else 0)):
        parent=primary[rng.integers(len(primary))] if rng.uniform()<.73 else stem
        p=parent(rng.uniform(.12,.83))
        d=rng.normal(size=3)
        d/=np.linalg.norm(d)
        end=np.clip(p+rng.uniform(12.,28.)*d,-31.,31.)
        if np.linalg.norm(end-p)>5:
            add(p,end,rng.uniform(.72,1.16),rng.uniform(.4,.72),3.3 if held else 2.4,2)
    x,r,w=[np.concatenate(v) for v in zip(*[(p,r,np.full(len(r),l)) for p,r,l in pieces])]
    Q=Rotation.random(random_state=rng).as_matrix()
    x=x@Q
    x*=min(1.,38./np.linalg.norm(x,axis=1).max())
    r*=rng.uniform(.9,1.14)
    return x,r,w
def draw(i):
    start=time.monotonic()
    path=SYN/f'tree_{i:03d}.npz'
    held=i>=COUNT
    for attempt in range(24):
        rng=np.random.default_rng([810102,i,int(held),attempt])
        x,r,w=random_tree(rng,held)
        yaw=rng.uniform(-50,20)
        theta=rng.uniform(24,78)
        pair=((yaw,rng.uniform(-23,23)),(yaw+theta,rng.uniform(-23,23)))
        mode=i%4
        mats=np.array([matrix(q) for q in pair])
        sides=[]
        for j,q in enumerate(pair):
            source=x.copy()
            if mode and j:
                # A change in one camera, never in the reference volume.
                source+=rng.normal(0,.62 if mode==1 else 1.3,3)
                if mode>=2:
                    source+=np.sin(source[:,[1,2,0]]/12.)*rng.normal(0,.74,3)
            keep=np.ones(len(x),bool)
            if mode>=2 and j:
                keep=(w<2)|(r>rng.uniform(.57,.84))
            a=ph.silhouette(source[keep],r[keep],ph.sensor(q))
            if mode==3:
                b=cv.GaussianBlur(a.astype('f'),(0,0),.78)
                a=b>rng.uniform(.36,.65)
            sides.append(a)
        ids=ph.carve(pair,sides)
        if len(ids)<14000:continue
        truth=ph.truth(x,r)
        y=truth.ravel()[ids]
        if y.mean()<.012 or y.mean()>.95:continue
        xyz=ph.GRID[ph.lattice(ids)].astype('f')
        assert len(y)==len(xyz) and np.all(np.isfinite(xyz))
        np.savez_compressed(path,P=mats,masks=np.stack(sides),xyz=xyz,y=y,
            true_count=truth.sum(),centerline=x.astype('f'),radius=r.astype('f'),fine=(w==2)&(r<=.9),
            level=mode,attempt=attempt)
        return path.name,sha(path),round(time.monotonic()-start,1),attempt
    raise RuntimeError('No valid sample after 24 input draws')
def main():
    from concurrent.futures import ProcessPoolExecutor
    SYN.mkdir(parents=True,exist_ok=True)
    spec=dict(code=sha(__file__),trees=COUNT,holdout=VALID,seed=810102,minimum=14000,
              source=sha(ph.__file__),angle_bounds=[24,78],steps=4,
              conditions=['exact','shift','motion_and_missing','plus_blur'])
    p=SYN/'protocol.json'
    if p.exists():assert read(p)==spec
    else:write(p,spec)
    files={}
    done=SYN/'completed.json'
    if done.exists():
        files=read(done)
        for k,h in files.items():assert sha(SYN/k)==h
    todo=[i for i in range(COUNT+VALID) if f'tree_{i:03d}.npz' not in files]
    from contextlib import nullcontext
    with (nullcontext() if '--serial' in sys.argv else ProcessPoolExecutor(max_workers=2)) as pool:
        for name,h,elapsed,attempt in (map(draw,todo) if pool is None else pool.map(draw,todo)):
            files[name]=h
            write(done,files)
            print('synthetic',len(files),'seconds',elapsed,'retry',attempt,flush=True)
    assert len(files)==COUNT+VALID
    write(SYN/'freeze.json',files)
if __name__=='__main__':main()
