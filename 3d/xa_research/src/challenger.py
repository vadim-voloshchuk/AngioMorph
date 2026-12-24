"""Follow-up, same frozen folds. Input fits are committed to disk before evaluation."""
from four_run import *
import sys,hashlib
import numpy as np
from pathlib import Path
from scipy.spatial import cKDTree
def inp(q):
    p=D/K(q)
    assert rot.sha(p/'fit.json')==read(D/'freeze.json')[K(q)]
    assert rot.sha(p/'motion.npz')==read(p/'fit.json')['sha']
    return load(p/'motion.npz')
def origin(q):
    f=fold(q);c=q['case'];pair=q['pair']
    ids=inp(q)['ids']
    with ZipFile(ARCH/(c+'.zip')) as z:
        masks=[[rot.mask(z,c,k,int(i)) for k,i in zip(pair,row)] for row in ids]
    return np.stack([f['cameras'][k] for k in pair]),masks
def save(root,q,states,extra):
    path=root/(K(q)+'.npz')
    for s in states.values():assert np.isfinite(s).all() and s.shape==(12,7000,3)
    np.savez_compressed(path,**{k:v.astype('f') for k,v in states.items()})
    return dict(sha=rot.sha(path),methods=list(states),extra=extra)
def seal(root,recs):
    assert set(recs)==set(map(K,FOLDS))
    rot.lock(root/'freeze.json',recs)
def objectives():
    sel=[x for x in rows(SOURCE/'frames.csv') if x['offset']=='0' and x['cut']=='largest']
    assert len(sel)==173
    return sel
def quick_dice(masks,P,x):
    # All phase permutations reuse the same 12 predictions and reference pixels.
    n=masks[0].shape[0]
    flat=np.stack(masks).reshape(len(masks),-1)
    sizes=flat.sum(1)
    a=np.empty((len(masks),len(x)))
    for i,xx in enumerate(x):
        idx=np.flatnonzero(render(P,xx,n))
        a[:,i]=2.*flat[:,idx].sum(1)/(sizes+len(idx))
    return a
def assess(root):
    frozen=read(root/'freeze.json')
    sel=objectives()
    per_fold=[];frames=[];permutation=[]
    for q in FOLDS[:-1]:
        name=K(q);p=root/(name+'.npz')
        assert rot.sha(p)==frozen[name]['sha']
        m=inp(q);x=m['xyz'];c=q['case'];h=q['held']
        P=np.array(fold(q)['cameras'][h])
        sel1=[z for z in sel if z['key']==name]
        t=np.array([int(a['bin']) for a in sel1])
        with ZipFile(ARCH/(c+'.zip')) as z:
            masks=[rot.mask(z,c,h,int(r['frame'])) for r in sel1]
        ref=[rot.reference(a) for a in masks]
        prev=load(p)
        variants=dict(static=m['static'],cardiac=m['cardiac'],**prev)
        for label,dx in variants.items():
            pos=x[None]+dx
            ds=quick_dice(masks,P,pos)
            scores=ds[np.arange(len(sel1))[:,None],(t[:,None]+np.arange(12))%12]
            shifts=np.median(scores,axis=0)
            for k,ds_ in enumerate(shifts):permutation.append(dict(**q,method=label,shift=k,dice=ds_))
            cache={};local=[]
            for j,(g,idx) in enumerate(zip(ref,t)):
                if idx not in cache:
                    pred=render(P,pos[idx],len(masks[j]))
                    cache[idx]=(pred,rot.axis(pred))
                metrics=rot.compare(g,*cache[idx])
                assert abs(metrics['dice']-scores[j,0])<1e-10
                v={k:metrics[k] for k in ['dice','axis_f1','coverage','axis_precision','thin']}
                frames.append(dict(**q,method=label,frame=sel1[j]['frame'],**v))
                local.append(v)
            per_fold.append(dict(**q,method=label,**{k:np.nanmedian([r[k] for r in local]) for k in local[0]},
                phase_vs_mean=float(shifts[0]-shifts[1:].mean()),opposite=float(shifts[6]),
                wrong_mean=float(shifts[1:].mean()),best_phase=int(shifts.argmax())))
        print('evaluated',len(per_fold)//len(variants),rot.peak_mb(),flush=True)
        del prev,variants,ref,masks,cache
        gc.collect()
    methods=list(dict.fromkeys(r['method'] for r in per_fold))
    def arr(m,k):return np.array([r[k] for r in per_fold if r['method']==m])
    base=arr('static','dice');summary=[];cases=[]
    for method in methods:
        v=arr(method,'dice')
        d=(v-base).reshape(5,3).mean(1)
        s=arr(method,'phase_vs_mean').reshape(5,3).mean(1)
        for j,c in enumerate(sorted(set(g['case'] for g in per_fold))):
            cases.append(dict(case=c,method=method,delta=d[j],phase_vs_mean=s[j]))
        loo=(d.sum()-d)/4
        r=dict(method=method,**{k:float(arr(method,k).mean()) for k in ('dice','axis_f1','thin','coverage','axis_precision','phase_vs_mean','opposite','wrong_mean')},
          delta=float(d.mean()),better_folds=int((v>base+1e-10).sum()),better_cases=int(sum(d>1e-10)),
          phase_cases=int(sum(s>1e-10)),loo_min=float(loo.min()),loo_max=float(loo.max()))
        print(method,*[round(r[k],6) for k in ('dice','axis_f1','phase_vs_mean','delta','better_cases')],flush=True)
        summary.append(r)
    old={r['method']:r for r in rows(D/'summary.csv')}
    for r in summary[:2]:
        for k in ('dice','axis_f1','thin'):assert abs(r[k]-float(old[r['method']][k]))<1e-8
    for name,data in [('frames',frames),('folds',per_fold),('cases',cases),('permutation',permutation),('summary',summary)]:rot.writecsv(root/(name+'.csv'),data)
if __name__=='__main__':assess(ROOT/'out'/sys.argv[1])
