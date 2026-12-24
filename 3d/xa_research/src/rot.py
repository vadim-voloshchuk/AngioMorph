"""Mask I/O, evaluation and output locking for local experiments."""
import csv
import hashlib
import json
import os

import cv2 as cv
import numpy as np
from scipy import ndimage as ndi
from scipy.spatial import cKDTree
from skimage.morphology import skeletonize

METRICS = ('dice','axis_f1','precision','thin','coverage','axis_precision','p95')


def dump(path,item):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(item,ensure_ascii=False,allow_nan=False,
                              separators=(',',':'),default=lambda x:x.tolist()),encoding='utf-8')


def sha(file):
    return hashlib.sha256(Path(file).read_bytes()).hexdigest()


def writecsv(file,rows):
    with open(file,'w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def lock(file,record):
    if file.exists():
        if json.loads(file.read_text(encoding='utf-8-sig'))!=record:
            raise RuntimeError(f'{file.name} differs from lock')
    else:
        dump(file,record)


def peak_mb():
    if os.name=='nt':
        import ctypes
        class Memory(ctypes.Structure):
            _fields_=[('cb',ctypes.c_ulong),('faults',ctypes.c_ulong),
                      ('peak',ctypes.c_size_t),('resident',ctypes.c_size_t),
                      ('rest',ctypes.c_size_t*6)]
        q=Memory();q.cb=ctypes.sizeof(q)
        if ctypes.windll.psapi.GetProcessMemoryInfo(ctypes.c_void_p(-1),ctypes.byref(q),q.cb):
            return round(q.peak/2**20,2)


def frames(z,cid,k):
    prefix=f'{cid}/{k}/masks/frame_'
    return sorted(int(name[len(prefix):-4]) for name in z.namelist()
                  if name.startswith(prefix) and name.endswith('.png'))


def mask(z,cid,k,frame):
    raw=z.read(f'{cid}/{k}/masks/frame_{frame:04d}.png')
    out=cv.imdecode(np.frombuffer(raw,np.uint8),cv.IMREAD_GRAYSCALE)>0
    assert out.any() and out.ndim==2
    return out


def axis(p):
    pts=np.argwhere(skeletonize(np.ascontiguousarray(p)))
    return pts,cKDTree(pts) if len(pts) else None


def reference(m):
    pts,tree=axis(m)
    widths=ndi.distance_transform_edt(m)[tuple(pts.T)]
    thin=(widths-.5)*512./len(m)<=2.
    return m,pts,tree,thin


def compare(target,p,ref):
    m,a,tree,thin=target
    b,kd=ref
    inter=int((m&p).sum())
    count=int(p.sum())
    if kd is None:
        coverage=pr=f1=0.
        p95=None
        thin_rec=0. if thin.any() else None
    else:
        da=kd.query(a)[0]
        db=tree.query(b)[0]
        coverage=float((da<=2).mean());pr=float((db<=2).mean())
        f1=2*coverage*pr/max(1.e-9,coverage+pr)
        p95=float(np.percentile(np.r_[da,db],95))
        thin_rec=float((da[thin]<=2).mean()) if thin.any() else None
    return dict(dice=2*inter/(int(m.sum())+count),precision=inter/max(count,1),axis_f1=f1,
                coverage=coverage,thin=thin_rec,axis_precision=pr,p95=p95,
                thin_pixels=int(thin.sum()),pred_pixels=count)


def avg(x,fn=np.mean):
    y=[e for e in x if e is not None]
    return float(fn(y)) if y else None


def aggregate(rows,fn=np.mean):
    return {k:avg([r[k] for r in rows],fn) for k in METRICS}
