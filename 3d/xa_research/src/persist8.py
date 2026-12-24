"""Static sampling of the locked largest component, using 12 input mask bins.

Run --freeze before --evaluate. No target camera, clock or label is needed
for the sampling step. Native mask images are read only for the two sources.
"""
import os
for k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[k]='1'
from pathlib import Path
from zipfile import ZipFile
from itertools import product
import time,sys,gc
import numpy as np
from scipy.spatial import cKDTree
from scipy.sparse import csr_matrix
import cv2 as cv
from dc6_select import D,sha,read,sample_weights,displacement
from source8_motion import lock,reference,scores
cv.setNumThreads(1)
cv.ocl.setUseOpenCL(False)
OUT=D.parent/'eight/persist'
SRC=D.parent/'four'
PAIR=D/'pairs'
ARCH=Path(os.environ.get('ANGIOMORPH_ARCHIVES','../work/batch/archives'))
SEEDS=(31,129,701,817)
MODES=('resample','unwarped','local','opposite','thin_local')
METRICS=('dice','axis_f1','thin','axis_precision','coverage')
GROUPS=('all457','selected173','other284')


def plan():
    return dict(code=sha(Path(__file__)),reference=sha(Path(__file__).with_name('source8_motion.py')),
        sampler=sha(Path(__file__).with_name('dc6_select.py')),
        pair=sha(PAIR/'freeze.json'),deformation=sha(SRC/'freeze.json'),
        variance=sha(D/'variance.json'),seeds=list(SEEDS),modes=list(MODES),budget=7000,
        support='12 paired source mask bins in native pixels. Bilinear support, minimum of both views, quality times inverse geometric mean duplicate multiplicity.',
        extension='Smooth local field of four/motion. Inverse squared distance plus 0.5 over 4 nearest samples.',
        thin='Local support multiplied by 0.5 plus average 1/(1+(radius/2.5)^2); radius is local maximum EDT minus 0.5, in 512-scaled pixels.',
        weight='0.88 + 0.12 * (score / mean score); fallback uniform only for empty support. No edits to individual 3D coordinates.',
        success='Primary local vs resample on all 457: positive Dice and thin, nonnegative axis precision, at least 4/5 study wins for Dice. Also compare against opposite and unwarped. Thin-local secondary.',
        assessment='No target clock. Median per view, mean per study, equal weight for studies and seeds.')


def read_sources(key,ids,sizes):
    c,pair=key.split('_')
    masks=[]
    h=__import__('hashlib').sha256()
    with ZipFile(ARCH/(c+'.zip')) as archive:
        for i,k in enumerate(pair):
            frames={}
            for j in np.unique(ids[:,i]):
                raw=archive.read(f'{c}/{k}/masks/frame_{int(j):04d}.png')
                h.update(raw)
                im=(cv.imdecode(np.frombuffer(raw,'u1'),0)>0).astype('u1')
                n=len(im)
                assert im.shape==(n,n) and sizes[i]==n
                dist=cv.distanceTransform(im,cv.DIST_L2,cv.DIST_MASK_PRECISE)
                half=round(2*n/512)
                maximum=cv.dilate(dist,np.ones((2*half+1,)*2,'u1'))
                radius=np.maximum(.5,maximum-.5)*(512/n)
                small=im/(1+(radius/2.5)**2)
                frames[int(j)]=np.stack((im,small),axis=-1).astype('f')
            masks.append([frames[int(j)] for j in ids[:,i]])
    return masks,h.hexdigest()


def exposure(ids,quality):
    counts=[]
    for j in range(2):
        _,idx,n=np.unique(ids[:,j],return_inverse=True,return_counts=True)
        counts.append(n[idx])
    w=quality/np.sqrt(counts[0]*counts[1])
    return w/w.sum()


def coords(x,P):
    h=x@P[:,:3].T+P[:,3]
    assert h[:,2].min()>0
    return (h[:,:2]/h[:,2:]).astype('f')[:,None,:]


def sample(im,xy):
    # Chunk size respects the OpenCV short-index bound.
    return cv.remap(im,xy,None,cv.INTER_LINEAR,borderMode=cv.BORDER_CONSTANT)[:,0]


def persistence(xyz,x,P,masks,local,weight):
    n=len(xyz)
    values=np.zeros((n,4),dtype='f')
    tree=cKDTree(x)
    flat=np.ascontiguousarray(local.transpose(1,0,2).reshape(len(x),36),dtype='f')
    # The same operator is used for every phase and its negative control.
    for left in range(0,n,24576):
        y=xyz[left:left+24576]
        d,j=tree.query(y,k=4,workers=1)
        w=1/(d*d+.5)
        w/=w.sum(1,keepdims=True)
        A=csr_matrix((w.ravel().astype('f'),j.ravel().astype('i'),
                      np.arange(0,4*(len(y)+1),4,dtype='i')),shape=(len(y),len(x)))
        moving=(A@flat).reshape(len(y),12,3)
        stationary=[coords(y,p) for p in P]
        out=values[left:left+len(y)]
        for t in range(12):
            other=(t+6)%12
            moved=[coords(y+moving[:,t],p) for p in P]
            # One projection reused at its own and the opposite frame.
            for k,frame,xy in ((0,t,stationary),(1,t,moved),(2,other,moved)):
                a,b=(sample(masks[i][frame],xy[i]) for i in range(2))
                support=np.minimum(a[:,0],b[:,0])
                out[:,k]+=weight[frame]*support
                if k==1:
                    narrow=.5*(a[:,1]/np.maximum(a[:,0],1.e-6)+b[:,1]/np.maximum(b[:,0],1.e-6))
                    out[:,3]+=weight[frame]*support*(.5+narrow)
    assert np.isfinite(values).all() and values.min()>=0 and values.max()<=1.50001
    return values


def test():
    # A two-view marker travels with a known cyclic shift. Reversing the
    # displacement loses support while the stationary field is intermediate.
    ids=np.column_stack([np.arange(12),np.arange(12)])
    q=exposure(ids,np.ones(12))
    assert np.allclose(q,1/12)
    ids[1]=ids[0]
    q2=exposure(ids,np.ones(12))
    assert np.isclose(q2[:2].sum(),q2[3])
    x=np.array([[15.,15.,1.],[16.,15.,1.],[15.,16.,1.],[16.,16.,1.]])
    P=np.column_stack([np.eye(3),np.zeros(3)])
    dx=np.zeros((12,4,3))
    frames=[]
    for k in range(12):
        d=int(round(6*np.sin(k*np.pi/6)))
        dx[k,:,0]=d
        m=np.zeros((32,32,2),'f')
        m[15:17,15+d:17+d]=[1.,.75]
        frames.append(m)
    v=persistence(x,x,[P,P],[frames,frames],dx,q)
    assert np.allclose(v[:,1],1.) and np.allclose(v[:,3],1.25)
    assert np.all(v[:,1]>v[:,0]) and np.all(v[:,1]>v[:,2])
    z=persistence(x,x,[P,P],[frames,frames],dx*0,q)
    assert np.allclose(z[:,0],z[:,1]) and np.allclose(z[:,1],z[:,2])


def create(key,digest):
    path=PAIR/(key+'.npz')
    assert sha(path)==digest
    with np.load(path,allow_pickle=False) as z:
        xyz=z['xyz'][z['ismain']].astype(float)
        P=z['P']
        sizes=[len(m) for m in z['masks']]
        x=z['x'].astype(float)
    ref=SRC/key/'fit.json'
    assert sha(ref)==read(SRC/'freeze.json')[key]
    info=read(ref)
    path=SRC/key/'motion.npz'
    assert sha(path)==info['sha']
    with np.load(path,allow_pickle=False) as z:
        assert np.array_equal(z['xyz'],x)
        ids=z['ids'];local=z['local'];quality=z['quality']
    assert local.shape==(12,7000,3) and ids.shape==(12,2)
    raw,mhash=read_sources(key,ids,sizes)
    scores=persistence(xyz,x,P,raw,local,exposure(ids,quality))
    del raw,local
    draw=np.empty((len(SEEDS),len(MODES),7000),'i')
    base=np.arange(len(xyz))
    for k in range(len(MODES)):
        weight=np.ones(len(xyz)) if not k else scores[:,k-1].astype(float)
        if weight.mean()<=1.e-9:weight[:]=1.
        weight=.88+.12*weight/weight.mean()
        for i,seed in enumerate(SEEDS):
            draw[i,k]=sample_weights(base,weight,seed)
    delta=displacement(dict(P=P,x=x),read(D/'variance.json')[key])
    dst=OUT/(key+'.npz')
    np.savez_compressed(dst,indices=draw,translation=delta)
    return dict(sha=sha(dst),input=digest,local=info['sha'],masks=mhash,
                support=scores.mean(axis=0,dtype=float).tolist())


def freeze():
    test()
    from ceiling import peak
    OUT.mkdir(exist_ok=True,parents=True)
    lock(OUT/'protocol.json',plan())
    if (OUT/'freeze.json').exists():
        assert len(read(OUT/'freeze.json'))==16
        return
    rec={}
    t=time.monotonic()
    for key,h in read(PAIR/'freeze.json').items():
        rec[key]=create(key,h)
        gc.collect()
        print('predictions',len(rec),'elapsed',round(time.monotonic()-t,1),'peak MiB',peak(),flush=True)
    assert len(rec)==16
    lock(OUT/'freeze.json',rec)
    print('mean repeated support',np.mean([r['support'] for r in rec.values()],axis=0),flush=True)

def evaluate(key,rec,selected):
    from cal6_visibility import BASE,manifest,verified,describe,render
    meta=BASE/key/'fit.json'
    assert sha(meta)==read(BASE.parent/'freeze.json')[key]
    r=read(meta)
    c,h=r['case'],r['held']
    assert h and h not in r['pair']
    P=np.asarray(r['cameras'][h])
    p=OUT/(key+'.npz')
    assert sha(p)==rec['sha']
    with np.load(p,allow_pickle=False) as data:
        ids=data['indices'];offset=data['translation']
    path=PAIR/p.name
    assert sha(path)==rec['input']
    with np.load(path,allow_pickle=False) as data:
        xyz=data['xyz'][data['ismain']].astype(float)
        x=data['x']
    pos=x+(xyz[ids]+offset-x.astype(float)).astype('f')
    del xyz
    for i,seed in enumerate(SEEDS[:2]):
        path=D.parent/'seven'/('radius'+str(seed))/p.name
        assert sha(path)==read(path.parent/'freeze.json')[key]['sha']
        with np.load(path,allow_pickle=False) as data:
            assert np.array_equal(pos[i,0],x+data['resample'][0])
    refs=[];keep=[]
    with ZipFile(ARCH/(c+'.zip')) as archive:
        frames=manifest(archive,c,h);top=max(v[2] for v in frames.values())
        assert {j for j,v in frames.items() if 4*v[2]>=3*top}==selected
        for j,v in sorted(frames.items()):
            m=verified(archive,c,v)
            refs.append(reference(m,describe))
            keep.append(j in selected)
    keep=np.asarray(keep)
    values=np.empty((len(refs),len(SEEDS),len(MODES),len(METRICS)))
    for i,j in np.ndindex(len(SEEDS),len(MODES)):
        pred=describe(render(P,pos[i,j],len(m)))
        values[:,i,j]=scores(pred,refs)
    masks=[np.ones_like(keep),keep,~keep]
    return c,np.stack([np.nanmedian(values[g],axis=0) for g in masks]),np.array([g.sum() for g in masks])


def report():
    from cal6_visibility import CYCLE,table,csvout,peak
    t=time.monotonic()
    assert read(OUT/'protocol.json')==plan()
    rec=read(OUT/'freeze.json')
    assert len(rec)==16 and set(rec)==set(read(PAIR/'freeze.json'))
    rows=[(r['key'],int(r['frame'])) for r in table(CYCLE/'frames.csv')
          if r['cut']=='largest' and r['offset']=='0']
    assert len(rows)==len(set(rows))==173
    groups={}
    count=np.zeros(3,'i')
    for i,k in enumerate(sorted(set(a for a,j in rows))):
        c,data,n=evaluate(k,rec[k],{j for a,j in rows if a==k})
        groups.setdefault(c,[]).append(data)
        count+=n
        print('evaluated views',i+1,round(time.monotonic()-t,1),peak(),flush=True)
        gc.collect()
    assert len(groups)==5 and all(len(v)==3 for v in groups.values())
    assert np.array_equal(count,[457,173,284])
    cases=np.stack([np.mean(groups[c],axis=0) for c in sorted(groups)])
    assert np.isfinite(cases).all()
    prior=table(D.parent/'seven/pose/coverage.csv')
    signs=np.array(list(product([-1,1],repeat=5)))
    summary=[]
    replay=0.
    for j,g in enumerate(GROUPS):
        for s,seed in enumerate((*SEEDS,'mean')):
            obs=cases[:,j,s] if s<len(SEEDS) else cases[:,j].mean(1)
            for i,method in enumerate(MODES):
                v=obs[:,i]
                row=dict(subset=g,seed=seed,method=method,frames=int(count[j]),
                         **dict(zip(METRICS,v.mean(0))))
                if not i and s<2:
                    label=('all_manual','selected_173','excluded')[j]
                    old=next(r for r in prior if r['subset']==label and r['method']=='resample' and int(r['seed'] if r['seed']!='mean' else -1)==seed)
                    replay=max(replay,max(abs(row[k]-float(old[k])) for k in METRICS))
                for base in ('resample','unwarped','opposite'):
                    delta=v-obs[:,MODES.index(base)]
                    for z,metric in enumerate(METRICS):
                        a=delta[:,z]
                        label=metric+'_vs_'+base
                        row['delta_'+label]=float(a.mean())
                        row['wins_'+label]=int(sum(a>1.e-10))
                        row['drop_min_'+label]=(a.sum()-a.max())/4
                        row['drop_max_'+label]=(a.sum()-a.min())/4
                        row['sign_tail_'+label]=np.mean(abs(signs@a)>=abs(a.sum())-1.e-10)
                if seed=='mean':
                    print(g,method,*[round(row[t],6) for t in ('dice','axis_f1','thin',
                          'delta_dice_vs_resample','delta_thin_vs_resample',
                          'delta_axis_precision_vs_resample','wins_dice_vs_resample')],flush=True)
                summary.append(row)
    assert replay<1.e-9
    csvout(OUT/'summary.csv',summary)
    print('baseline error',replay,'peak',peak(),flush=True)


if __name__=='__main__':
    args=sys.argv[1:]
    if args==['--test']:test()
    elif args==['--freeze']:freeze()
    elif args==['--evaluate']:report()
    elif not args:
        freeze()
        report()
    else:raise ValueError('Use --test, --freeze, --evaluate or no arguments')

