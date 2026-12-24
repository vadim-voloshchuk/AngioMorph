"""Portable local experiment entry points. Input files are opened on demand."""
import os
for _k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[_k]='1'

import csv
import gc
import json
from pathlib import Path
import time
from zipfile import ZipFile

import cv2 as cv
import numpy as np

import rot
from angio import carve
from rot import dump

cv.setNumThreads(1)
cv.ocl.setUseOpenCL(False)

R = Path(__file__).resolve().parents[2]/'calibration'
OUT = R/'out'
OLD = R.parent/'sync/out/check3d'
ARCH = Path('../work/batch/archives')

# Keep the two-view-only input last for evaluation adapters using FOLDS[:-1].
FOLDS = [dict(case='C%02d'%i,pair=p,held=h)
         for i in range(1,7) if i!=3 for p,h in [('AB','C'),('AC','B'),('BC','A')]]
FOLDS.append(dict(case='C%02d'%3,pair='AB',held=None))


def read(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def key(fold):
    return fold['case']+'_'+fold['pair']


K=key


def rows(p):
    with open(p,encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))


def arraydict(z):return {k:np.asarray(p,float) for k,p in z.items()}


def load(p):
    with np.load(p,allow_pickle=False) as d:return dict(d)


def fold(q):
    base=OLD/'pred'/K(q)
    assert rot.sha(base/'fit.json')==read(OLD/'freeze.json')[K(q)]
    rec=read(base/'fit.json')
    for k in ('case','pair','held'):assert rec[k]==q[k]
    return rec


def carve2(cams,masks,center,side=400,pitch=.36):
    T=np.eye(4);T[:3,3]=center;T[:3,:3]*=side*pitch/120.
    P=np.ascontiguousarray([cams[k]@T for k in masks],dtype='f8')
    m=[np.ascontiguousarray(x,dtype='u1') for x in masks.values()]
    assert len(m)==2 and m[0].shape==m[1].shape and np.isfinite(P).all()
    stats={}
    n=side
    packed=np.empty((n**3+7)//8,dtype='u1')
    if os.environ.get('XA_USE_CUDA')=='1':
        hits=carve._run_cuda(P,m,n,packed,stats)
    else:
        hits=carve._run_cpu(P,m,n,packed)
        stats.update(backend='cpu',cpu_checked_voxels=n**3)
    block=2**20
    parts=[]
    for i in range(0,n**3,block):
        bits=np.unpackbits(packed[i//8:(i+block)//8],count=min(block,n**3-i))
        parts.append(np.flatnonzero(bits).astype(np.int32)+i)
    ids=np.concatenate(parts)
    assert len(ids)==hits
    return ids,stats
