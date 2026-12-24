"""Leave a phase and both associated input frames out of temporal regression.

All model weights are frozen before the evaluation clock and held masks are read.
Inputs are precomputed local fields, not independent samples of cardiac motion.
"""
import os
for _k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','OMP_NUM_THREADS'):
    os.environ[_k]='1'
import numpy as np
from pathlib import Path
import gc, csv, json, time, hashlib

ROOT=Path(__file__).resolve().parents[1]
SOURCE=ROOT/'out/four'
OUT=ROOT/'out/four_refine'
MODELS={'h1':(1,.015),'h2':(2,.015),'h3':(3,.015),'h2_reg':(2,.15),'h3_reg':(3,.15)}


def weights(ids,quality):
    """Linear map from local displacements at distinct training bins to targets."""
    n=len(ids)
    phases=np.arange(n)/n
    valid=~(ids[:,None,:]==ids[None,:,:]).any(2)
    assert valid.sum(1).min()>=3 and not valid.diagonal().any()
    ops={k:np.zeros((n,n)) for k in ['static','nearest','linear',*MODELS]}
    for j in range(n):
        indices=np.flatnonzero(valid[j])
        # A repeated pair carries one observation. Keep its best supported bin.
        chosen={}
        for i in indices:
            row=tuple(ids[i])
            if row not in chosen or quality[i]>quality[chosen[row]]:
                chosen[row]=i
        indices=np.array(list(chosen.values()))
        assert len(indices)>=3
        lag=(phases[indices]-phases[j]+.5)%1.-.5
        k=np.lexsort((indices,-quality[indices],abs(lag).round(10)))[0]
        ops['nearest'][j,indices[k]]=1.
        left=(phases[j]-phases[indices])%1.
        right=(phases[indices]-phases[j])%1.
        lo,hi=int(left.argmin()),int(right.argmin())
        total=left[lo]+right[hi]
        ops['linear'][j,indices[lo]]=right[hi]/total
        ops['linear'][j,indices[hi]]=left[lo]/total
        for name,(order,penalty) in MODELS.items():
            hz=np.arange(1,order+1)
            a=2*np.pi*phases[:,None]*hz
            basis=np.column_stack([np.ones(n),np.cos(a),np.sin(a)])
            D=basis[indices]
            W=D.T*quality[indices]
            R=np.diag(np.r_[0.,np.tile(hz**4,2)*penalty])
            ops[name][j,indices]=basis[j]@np.linalg.solve(W@D+R,W)
    for k,H in ops.items():
        assert np.all(H[~valid]==0.)
        if k!='static':assert np.allclose(H.sum(1),1.)
    return ops,valid


def synthetic():
    rng=np.random.default_rng(39)
    ids=np.column_stack((np.arange(12),np.arange(12)))
    ids[3,0]=ids[4,0]
    ids[7,1]=ids[8,1]
    ids[-1]=ids[0]
    t=np.arange(12)*np.pi/6
    signal=np.column_stack([np.sin(t),np.cos(t),.4*np.sin(2*t+.27)])
    truth=signal@rng.normal(size=(3,120))
    noisy=truth+rng.normal(0,.08,truth.shape)
    w=rng.uniform(.55,1.,12)
    ops,ok=weights(ids,w)
    stats={}
    for k,H in ops.items():
        pred=H@noisy
        stats[k]=float(np.sqrt(np.mean((pred-truth)**2)))
        for j in range(12):
            change=~ok[j]
            assert change[j] and np.all(H[j,change]==0.)
            x=noisy.copy()
            x[change]+=1000.
            bad=w.copy()
            bad[change]*=100.
            A,_=weights(ids,bad)
            assert np.allclose(A[k][j]@x,pred[j],atol=1.e-10)
    assert stats['h2']<stats['nearest']<stats['static']
    return stats


def read(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def save(path,data):
    path.write_text(json.dumps(data,allow_nan=False,indent=2),encoding='utf8')


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def freeze():
    lock=read(SOURCE/'freeze.json')
    assert len(lock)==16
    records={}
    for key,hash_value in sorted(lock.items()):
        root=SOURCE/key
        assert sha(root/'fit.json')==hash_value
        fit=read(root/'fit.json')
        assert sha(root/'motion.npz')==fit['sha']
        with np.load(root/'motion.npz',allow_pickle=False) as data:
            ids=data['ids']
            q=data['quality']
        ops,valid=weights(ids,q)
        assert len(ids)==12
        anchor=np.array([fit['frames'][v] for v in fit['pair']])
        path=OUT/(key+'.npz')
        np.savez_compressed(path,**ops)
        records[key]=dict(anchor_count=np.sum(ids==anchor,axis=1).tolist(),
                          excluded=(~valid).sum(1).tolist(),n_train=(ops['h2']!=0).sum(1).tolist(),
                          src=fit['sha'],sha=sha(path))
    save(OUT/'freeze.json',dict(records=records,methods=MODELS,code=sha(Path(__file__))))


def evaluate():
    from four_run import SOURCE as CYCLE, render, rot, fold, K, ARCH, ZipFile, FOLDS
    saved=read(OUT/'freeze.json')
    assert saved['code']==sha(Path(__file__))
    # Read only frozen phase assignments and indices, not prior scores.
    with (CYCLE/'frames.csv').open(encoding='utf-8-sig') as fp:
        sel=[(x['key'],int(x['frame']),int(x['bin'])) for x in csv.DictReader(fp)
             if x['offset']=='0' and x['cut']=='largest']
    assert len(sel)==173
    rows=[]
    for i,fold_data in enumerate([q for q in FOLDS if q['held']]):
        key=K(fold_data)
        c,h=fold_data['case'],fold_data['held']
        lock=saved['records'][key]
        assert sha(SOURCE/key/'motion.npz')==lock['src'] and sha(OUT/(key+'.npz'))==lock['sha']
        P=np.array(fold(fold_data)['cameras'][h])
        with np.load(SOURCE/key/'motion.npz',allow_pickle=False) as fields:
            xyz=fields['xyz']
            local=fields['local'].astype(float).reshape(12,-1)
        with np.load(OUT/(key+'.npz'),allow_pickle=False) as wf:
            ops=dict(wf)
        with ZipFile(ARCH/(c+'.zip')) as z:
            for phase in range(12):
                samples=[j for k,j,b in sel if k==key and b==phase]
                if not samples:continue
                pred={}
                for j in samples:
                    m=rot.mask(z,c,h,j)
                    ref=rot.reference(m)
                    for method,H in ops.items():
                        if method not in pred:
                            pos=xyz+(H[phase]@local).reshape(-1,3)
                            img=render(P,pos,len(m))
                            pred[method]=img,rot.axis(img)
                        scores=rot.compare(ref,*pred[method])
                        rows.append(dict(key=key,frame=j,phase=phase,method=method,
                                  overlap=lock['anchor_count'][phase],excluded=lock['excluded'][phase],
                                  ntrain=lock['n_train'][phase],
                                  **{k:scores[k] for k in ('dice','axis_f1','coverage','axis_precision','thin')}))
        gc.collect()
        print('score',i+1,rot.peak_mb(),flush=True)
    assert len(rows)==len(ops)*173
    rot.writecsv(OUT/'frames.csv',rows)
    return rows,rot.peak_mb()


def summarize(rows):
    from four_run import rot
    refs={}
    with (SOURCE/'frames.csv').open(encoding='utf-8-sig') as fp:
        for r in csv.DictReader(fp):
            if r['method']=='static':
                refs[(r['case']+'_'+r['pair'],int(r['frame']))]=r
    static=[r for r in rows if r['method']=='static']
    assert len(refs)==len(static)==173
    for r in static:
        q=refs[r['key'],r['frame']]
        for k in ('dice','axis_f1'):
            assert abs(float(q[k])-r[k])<1e-10
    out=[]
    for group in ('all','no_base_reuse','base_reuse'):
        selected=[r for r in rows if group=='all' or (r['overlap']==0)==(group=='no_base_reuse')]
        keys=sorted(set(r['key'] for r in selected))
        if not keys:continue
        for method in dict.fromkeys(r['method'] for r in selected):
            data=[r for r in selected if r['method']==method]
            metrics=('dice','axis_f1','coverage','axis_precision','thin')
            folds=np.array([[np.median([r[k] for r in data if r['key']==f and r[k] is not None])
                             for k in metrics] for f in keys])
            if method=='static':ref=folds.copy()
            d=folds-ref
            summary=dict(subset=group,method=method,n_frames=len(data),n_folds=len(keys),
                         **dict(zip(metrics,folds.mean(0))),delta_dice=d[:,0].mean(),delta_axis=d[:,1].mean(),
                         improved_dice=int((d[:,0]>0).sum()),improved_axis=int((d[:,1]>0).sum()))
            out.append(summary)
    rot.writecsv(OUT/'summary.csv',out)
    return out,dict(single=sum(int(r['overlap']==1) for r in static),
                    double=sum(int(r['overlap']==2) for r in static),
                    shared_other=sum(int(r['excluded']>1) for r in static),
                    min_train=min(r['ntrain'] for r in static),max_train=max(r['ntrain'] for r in static))


def main():
    start=time.monotonic()
    OUT.mkdir(exist_ok=True,parents=True)
    test=synthetic()
    print('synthetic',test,flush=True)
    freeze()
    rows,peak=evaluate()
    results,audit=summarize(rows)
    save(OUT/'audit.json',dict(**audit,synthetic=test,seconds=time.monotonic()-start,peak_mib=peak))
    print('checks',audit)
    for r in results:
        if r['subset']!='base_reuse':
            print(r['subset'],r['method'],r['n_frames'],r['n_folds'],
                  round(r['dice'],5),round(r['axis_f1'],5),r['improved_dice'],r['improved_axis'])


if __name__=='__main__':
    main()
