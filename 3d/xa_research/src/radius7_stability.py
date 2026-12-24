"""Sensitivity of two fixed-budget sampling designs to small weight changes.

No check-view information or mask files are needed. Compare each method to
itself using identical random variates before and after the perturbation.
This is a numerical stability check, not an accuracy or bias comparison.
"""
from pathlib import Path
import csv,time
import numpy as np
from scipy import ndimage as ndi
from scipy.spatial import cKDTree
from dc6_select import D,read,sha,sample_weights

ROOT=D.parent/'seven'
DEST=ROOT/'repeat'/'stability.csv'
BUDGET=7000
SEEDS=(31,129)
EPS=(1.e-5,1.e-4,1.e-3)
MODES=('iid_sign','spatial_ramp','global_gain')
METHODS=('systematic','exponential')


def exponential(weights, keys, k=BUDGET):
    """Fixed independent Exp(1) keys divided by normalised positive weights."""
    w=np.clip(weights/weights.mean(),.05,6)
    costs=keys/w
    return np.sort(np.argpartition(costs,k-1)[:k])


def compare_ids(old,new,xyz,tree):
    assert len(new)==BUDGET and (np.diff(new)>0).all()
    same=len(np.intersect1d(old,new,assume_unique=True))
    delta=BUDGET-same
    if delta:
        d=tree.query(xyz[new],workers=1)[0]
        mean_d=float(d.mean())
        worst=float(np.max(d))
        assert np.count_nonzero(d==0.)==same
    else:
        mean_d=worst=0.
    return dict(overlap=same/BUDGET,jaccard=same/(BUDGET+delta),replaced=delta,
                same_sorted_rank=float((old==new).mean()),nn_mean_u=mean_d,nn_max_u=worst)


def process(key,h,records):
    p=D/'pairs'/(key+'.npz')
    assert sha(p)==h
    with np.load(p,allow_pickle=False) as z:
        xyz=z['xyz'][z['ismain']].astype(float)
        o=z['center']
        size=float(z['size'])
        x=z['x'].astype(float)
    raw=ROOT/'unet'/(key+'.npz')
    digest=sha(raw)
    with np.load(raw,allow_pickle=False) as z:
        score=z['31']
        assert np.array_equal(score,z['129']) and score.shape==(60,60,60)
    # Match xra6_fit.coords and xra7_fit.fieldweights at their native precision.
    grid=(60*((xyz-o)*np.array([1.,-1.,1.])/size+.5)-.5).T
    val=ndi.map_coordinates(score,grid,order=1,mode='grid-constant')
    del grid,score
    w=.14+.86*np.minimum(4,val/max(1e-8,val.mean()))
    assert np.isfinite(w).all() and w.dtype==np.float32
    del val
    ids=np.arange(len(w))
    # One common sign field per input geometry, shared by both seeds and designs.
    signs=np.random.default_rng(21657+len(w)).choice(np.array([-1.,1.],'f'),len(w))
    # z is the slowest-changing coordinate in the packed voxel traversal.
    ramp=(2*((xyz[:,2]-xyz[:,2].min())/np.ptp(xyz[:,2]))-1).astype('f')
    noise=(signs,ramp,np.float32(1.))
    normed=w.astype(float)/w.sum(dtype=float)
    outcomes={}
    for s in SEEDS:
        keys=np.random.default_rng(s).standard_exponential(size=len(w))
        original=sample_weights(ids,w,s)
        r=records[s][key]
        path=ROOT/('unet'+str(s))/(key+'.npz')
        assert sha(path)==r['sha']
        with np.load(path,allow_pickle=False) as z:
            assert np.array_equal((xyz[original]+np.array(r['d'])-x).astype('f'),z['weighted'][0])
        base=(original,exponential(w,keys))
        trees=[cKDTree(xyz[b]) for b in base]
        for kind,g in zip(MODES,noise):
            for eps in EPS:
                perturbed=w*(np.float32(1.)+np.float32(eps)*g)
                delta=perturbed.astype(float)/perturbed.sum(dtype=float)-normed
                tv=float(.5*np.abs(delta).sum())
                drift=float(np.max(np.abs(np.cumsum(delta)))*BUDGET)
                draws=(sample_weights(ids,perturbed,s),exponential(perturbed,keys))
                for i,method in enumerate(METHODS):
                    row=compare_ids(base[i],draws[i],xyz,trees[i])
                    outcomes[kind,eps,method,s]=dict(tv=tv,max_cdf_shift_samples=drift,**row)
    assert sha(raw)==digest
    return outcomes


def aggregate(results):
    rows=[]
    for mode in MODES:
        for eps in EPS:
            for method in METHODS:
                obs=[r[mode,eps,method,s] for r in results for s in SEEDS]
                assert len(obs)==32
                row=dict(perturbation=mode,relative_bound=eps,sampler=method,
                         pairs=len(results),seeds=len(SEEDS),budget=BUDGET,
                         unchanged_draws=sum(z['replaced']==0 for z in obs))
                for name in obs[0]:
                    a=np.array([z[name] for z in obs])
                    row[name+'_mean']=float(a.mean())
                    if name in ('overlap','replaced','nn_max_u'):
                        row[name+'_min']=float(a.min())
                        row[name+'_max']=float(a.max())
                        row[name+'_median']=float(np.median(a))
                rows.append(row)
                print(mode,eps,method,round(row['replaced_mean'],3),
                      int(row['replaced_max']),round(row['overlap_mean'],7),
                      round(row['max_cdf_shift_samples_mean'],6),flush=True)
    with DEST.open('x',encoding='utf-8',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def main():
    hashes=read(D/'pairs/freeze.json')
    assert len(hashes)==16
    records={s:read(ROOT/('unet'+str(s))/'freeze.json') for s in SEEDS}
    assert all(set(r)==set(hashes) for r in records.values())
    assert all((ROOT/'unet'/(k+'.npz')).is_file() for k in hashes)
    assert not DEST.exists()
    # Analytic ranking and invariance to common scaling in exact power-of-two arithmetic.
    w=np.array([2.,3.,1.,1.])
    e=np.array([1.,2.,.25,4.])
    assert np.array_equal(exponential(w,e,2),[0,2])
    assert np.array_equal(exponential(2*w,e,2),[0,2])
    tic=time.perf_counter()
    res=[]
    for key,h in hashes.items():
        res.append(process(key,h,records))
        print('finished',len(res),round(time.perf_counter()-tic,2),flush=True)
    aggregate(res)


if __name__=='__main__':
    main()
