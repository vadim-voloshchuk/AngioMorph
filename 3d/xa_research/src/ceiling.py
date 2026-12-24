"""Diagnostic-only third-view registration using labelled control masks."""
import os
for _k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[_k]='1'
import ctypes,time,json,csv,gc,hashlib
from pathlib import Path
from zipfile import ZipFile
import numpy as np
import cv2 as cv
from skimage.morphology import skeletonize

cv.setNumThreads(1)
cv.ocl.setUseOpenCL(False)
ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'research/out/ceiling'
SRC=ROOT/'research/out/four'
SYNC=ROOT/'sync/out'
ARCH=Path('../work/batch/archives')
SCALES=np.arange(80,121,5)/100.
YY,XX=np.ogrid[-2:3,-2:3]
DISK=(XX**2+YY**2<=4).astype('u1')
MODES=('static','local','cardiac')


def read(p):
    return json.loads(p.read_text(encoding='utf-8-sig'))


def save(p,obj):
    p.write_text(json.dumps(obj,indent=2,allow_nan=False),encoding='utf8')


def csvout(p,rows):
    with p.open('w',encoding='utf8',newline='') as fp:
        wr=csv.DictWriter(fp,fieldnames=rows[0].keys());wr.writeheader();wr.writerows(rows)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def peak():
    if not hasattr(ctypes,'windll'):return None
    class Memory(ctypes.Structure):
        _fields_=[('size',ctypes.c_ulong),('faults',ctypes.c_ulong),
                  ('peak',ctypes.c_size_t),('other',ctypes.c_size_t*7)]
    m=Memory();m.size=ctypes.sizeof(m)
    if ctypes.windll.psapi.GetProcessMemoryInfo(ctypes.c_void_p(-1),ctypes.byref(m),m.size):
        return round(m.peak/2**20,2)


def render(P,x,n):
    p=x@P[:,:3].T+P[:,3]
    px=np.floor(p[:,:2]/p[:,2:]+.5).astype(np.int32)
    px=px[((px>=0)&(px<n)).all(1)]
    m=np.zeros((n,n),'u1')
    m[px[:,1],px[:,0]]=1
    return cv.dilate(m,cv.getStructuringElement(cv.MORPH_ELLIPSE,(5,5)))


def transform(m,scale,dx=0,dy=0,pad=0):
    n=len(m)
    tr=(n-1)*.5*(1-scale)+pad
    mat=np.array([[scale,0,tr+dx],[0,scale,tr+dy]],float)
    return cv.warpAffine(m,mat,(n+2*pad,n+2*pad),flags=cv.INTER_NEAREST)


def fit(base,refs,indices):
    """One integer offset and optional zoom for a whole set of labels.

    The fitting denominator uses the complete transformed foreground to
    discourage off-screen clipping. Evaluation uses the actual detector.
    """
    n=len(base)
    bound=n//3
    padding=n//6
    margin=bound+padding
    best=(-1.,1.,0,0)
    for scale in SCALES:
        image=transform(base,scale,pad=padding)
        area=cv.countNonZero(image)
        left,top,w,h=cv.boundingRect(image)
        template=image[top:top+h,left:left+w].astype('f')
        target=np.zeros((n,n),'f')
        for i in indices:
            target+=refs[i]*np.float32(2./(area+cv.countNonZero(refs[i])))
        padded=cv.copyMakeBorder(target,margin,margin,margin,margin,cv.BORDER_CONSTANT,value=0)
        # template coordinates include padding. margin - bound = padding.
        search=padded[top:top+h+2*bound,left:left+w+2*bound]
        score=cv.matchTemplate(search,template,cv.TM_CCORR)
        _,value,_,(x,y)=cv.minMaxLoc(score)
        item=(value/len(indices),float(scale),x-bound,y-bound)
        if scale==1.:
            translation=item
        if item[0]>best[0]:
            best=item
    return translation[1:],best[1:]


def describe(m):
    ax=skeletonize(m>0).astype('u1')
    moments=cv.moments(m,binaryImage=True)
    center=np.array([moments['m10'],moments['m01']])/max(1.,moments['m00'])
    return m,ax,cv.dilate(ax,DISK),center


def compare(truth,pred):
    x,a,xt,u=truth
    y,b,yt,v=pred
    d=2*cv.countNonZero(cv.bitwise_and(x,y))/(cv.countNonZero(x)+cv.countNonZero(y))
    rec=cv.countNonZero(cv.bitwise_and(a,yt))/max(1,cv.countNonZero(a))
    pr=cv.countNonZero(cv.bitwise_and(b,xt))/max(1,cv.countNonZero(b))
    return dict(dice=d,axis_f1=2*pr*rec/max(pr+rec,1.e-12),
                axis_precision=pr,coverage=rec,centroid_gap=float(np.linalg.norm(u-v)))


def run(key,selection):
    c,pair=key.split('_')
    src=SRC/key
    fitinfo=read(src/'fit.json')
    assert fitinfo['sha']==sha(src/'motion.npz')
    h=fitinfo['held']
    assert h and h not in pair
    P=np.array(read(SYNC/'check3d/pred'/key/'fit.json')['cameras'][h])
    with np.load(src/'motion.npz',allow_pickle=False) as data:
        x=data['xyz']
        fields={k:data[k] for k in ('local','cardiac')}
    frames=sorted((j,b) for k,j,b in selection if k==key)
    assert len(set(j for j,b in frames))==len(frames)>=2
    with ZipFile(ARCH/(c+'.zip')) as z:
        masks=[]
        for j,_ in frames:
            raw=z.read(f'{c}/{h}/masks/frame_{j:04d}.png')
            masks.append((cv.imdecode(np.frombuffer(raw,'u1'),0)>0).astype('u1'))
    n=len(masks[0])
    base=render(P,x,n)
    idx=np.arange(len(frames))
    a,b=np.array_split(idx,2)
    assert not np.intersect1d(a,b).size
    allfit=fit(base,masks,idx)
    first=fit(base,masks,a)
    second=fit(base,masks,b)
    rows=[]
    for i,(j,phase) in enumerate(frames):
        truth=describe(masks[i])
        cross=second if i in a else first
        settings=dict(raw=(1.,0,0),oracle_translation=allfit[0],oracle_similarity=allfit[1],
                      split_translation=cross[0],split_similarity=cross[1])
        for method in MODES:
            pred=base if method=='static' else render(P,x+fields[method][phase],n)
            for setting,params in settings.items():
                score=compare(truth,describe(transform(pred,*params)))
                rows.append(dict(key=key,frame=j,phase=phase,method=method,setting=setting,
                                 scale=params[0],dx=params[1],dy=params[2],
                                 trained_on=('none' if setting=='raw' else 'all' if setting.startswith('oracle')
                                             else 'late' if i in a else 'early'),**score))
    return rows


def synthetic():
    m=np.zeros((160,160),'u1')
    cv.line(m,(30,60),(110,95),1,5)
    cv.line(m,(67,76),(63,112),1,3)
    observed=transform(m,1.15,15,-11)
    t,s=fit(m,[observed]*3,[0,1,2])
    assert s==(1.15,15,-11)
    assert compare(describe(observed),describe(transform(m,*s)))['dice']==1.
    changed=[observed,observed,m]
    assert fit(m,changed,[0,1])[1]==s
    assert fit(m,[transform(m,1.,-5,6)],[0])[0]==(1.,-5,6)
    return dict(recovered=s,translation_alone=t,perfect_dice=1.)


def main():
    start=time.monotonic()
    OUT.mkdir(exist_ok=True,parents=True)
    test=synthetic()
    with (SYNC/'cycle/frames.csv').open(encoding='utf-8-sig') as fp:
        selection=[(r['key'],int(r['frame']),int(r['bin'])) for r in csv.DictReader(fp)
                   if r['cut']=='largest' and r['offset']=='0']
    assert len(selection)==173
    rows=[]
    for i,k in enumerate(sorted(set(q[0] for q in selection))):
        rows.extend(run(k,selection))
        gc.collect()
        print('fold',i+1,peak(),flush=True)
    assert len(rows)==173*15
    csvout(OUT/'frames.csv',rows)
    save(OUT/'run.json',dict(peak=peak(),seconds=time.monotonic()-start,synthetic=test,code=sha(Path(__file__))))


if __name__=='__main__':
    main()
