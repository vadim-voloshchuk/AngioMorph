"""Two-source chord priors, frozen for both sampling offsets before scoring."""
from dc6_select import D, read, write, sha, sample_weights, displacement
from skimage.morphology import skeletonize
from scipy import ndimage as ndi
import numpy as np
from pathlib import Path
import sys
import time

SEEDS = (31,129)
METHODS = ('resample','chord','balanced','balanced_all')


def chord(mask):
    """Native detector path length for an approximate circular cross section."""
    mask = np.array(mask, dtype=bool, order='C')
    y,x = np.nonzero(mask)
    d = ndi.distance_transform_edt(mask) - .5
    ridge = skeletonize(mask)
    assert np.any(ridge)
    nearest = ndi.distance_transform_edt(~ridge, return_distances=False, return_indices=True)
    along = d[tuple(nearest[:,y,x])]
    floor = d[y,x]
    radius = np.maximum(floor,along)
    out = np.zeros(mask.shape,float)
    out[y,x] = 2*np.sqrt(floor*(2*radius-floor))
    return out


def rays(xyz,P,mask):
    """Detector mass, coarsened 2x2 to reduce lattice aliasing."""
    n,m = mask.shape
    assert n%2==0 and m%2==0
    target = chord(mask).reshape(n//2,2,m//2,2).sum((1,3)).ravel()
    depth = xyz@P[2,:3] + P[2,3]
    assert depth.min()>0.
    ij = np.floor(((xyz@P[:2,:3].T+P[:2,3])/depth[:,None]+.5)/2).astype('i')
    ids = ij[:,1]*(m//2)+ij[:,0]
    assert np.all(ij>=0) and np.all(ij < [m//2,n//2])
    # Isotropic detector. A voxel projects to area proportional to k^2/cos,
    # and one detector pixel of projected thickness corresponds to 1/k u.
    k = np.sqrt(abs(np.linalg.det(P[:,:3]))/np.linalg.norm(P[2,:3]))/depth
    centre = -np.linalg.solve(P[:,:3],P[:,3])
    cosine = depth/(np.linalg.norm(P[2,:3])*np.linalg.norm(xyz-centre,axis=1))
    mass = k**3/cosine
    return ids, mass/np.mean(mass), target


def fit(ray_pair,prior,steps=8):
    """Simultaneous geometric mean marginal corrections with bounded influence."""
    w = prior.astype(float)
    one = None
    prepared = []
    for ids,m,t in ray_pair:
        active = np.bincount(ids,minlength=len(t))>0
        target = t[active]
        assert target.sum()>0
        index = (active.cumsum()-1)[ids]
        prepared.append((index,m,target/target.sum()))
    losses = []
    for s in range(steps+1):
        corrections = []
        tv = 0.
        for ids,mass,t in prepared:
            observed = np.bincount(ids,weights=w*mass,minlength=len(t))
            observed /= observed.sum()
            tv += .25*np.abs(t-observed).sum()
            corrections.append(np.clip(t/observed,.125,8)[ids])
        losses.append(float(tv))
        if s==steps:
            break
        w *= np.sqrt(corrections[0]*corrections[1])
        w = np.clip(w/w.mean(), .04, 6)
        if s==0:
            one = w.copy()
    return one,w,[losses[i] for i in (0,1,-1)]


def methods(v):
    xyz = v['xyz'].astype(float)
    keep = v['ismain']
    assert len(v['P'])==len(v['masks'])==2 and keep.dtype==bool
    r = [rays(xyz,p,m) for p,m in zip(v['P'],v['masks'])]
    part = [(i[keep],a[keep],b) for i,a,b in r]
    one,many,loss = fit(part,np.ones(keep.sum()))
    _,full,full_loss = fit(r, np.where(keep,1.,.2))
    valid = full>=.10*full.mean()
    main = xyz[keep]
    assert valid.sum()>50000
    return [(main,np.ones(len(main))), (main,one), (main,many), (xyz[valid],full[valid])], dict(
        tv_main=loss,tv_all_before_cut=full_loss,kept=float(valid.mean()),
        outside=float(full[valid&~keep].sum()/full[valid].sum()))


def test():
    # A strip with width 5 pixels has centre chord 5 and outer chord 3.
    m = np.zeros((49,49),bool)
    m[7:42,22:27] = True
    c = chord(m)
    np.testing.assert_allclose(c[24,22:27],[3,np.sqrt(21),5,np.sqrt(21),3])
    # Fully crossed rays with analytically known unequal marginals.
    rays2 = [(np.array(ids),np.ones(4),np.array(t,float)) for ids,t in (
        ([0,0,1,1],[1,2]),([0,1,0,1],[3,2]))]
    _,w,loss = fit(rays2,np.ones(4))
    assert loss[2]<.002 and loss[2]<loss[1]<loss[0]
    np.testing.assert_allclose(w/w.sum(),np.array([3,2,6,4])/15,atol=.002)


def main():
    test()
    if '--test' in sys.argv:
        print('synthetic strip and crossed rays passed')
        return
    src = D/'pairs'
    hashes = read(src/'freeze.json')
    var = read(D/'variance.json')
    assert set(var)==set(hashes) and len(hashes)==16
    roots = {s:D/('balance'+str(s)) for s in SEEDS}
    records = {s:{} for s in SEEDS}
    protocol = dict(seeds=SEEDS,methods=METHODS,budget=7000,pairs=sha(src/'freeze.json'),
                    pose=sha(D/'variance.json'),code=sha(__file__),iterations=8,prior=.2,threshold=.1)
    for root in roots.values():
        root.mkdir(exist_ok=True,parents=True)
        assert not (root/'freeze.json').exists()
        write(root/'protocol.json',protocol)
    tic = time.perf_counter()
    for j,(key,h) in enumerate(hashes.items()):
        p = src/(key+'.npz')
        assert sha(p)==h
        with np.load(p,allow_pickle=False) as z:
            v = {k:z[k] for k in ('xyz','x','masks','ismain','P')}
        d = displacement(v,var[key])
        opts,diag = methods(v)
        x = v['x'].astype(float)
        for s,root in roots.items():
            fields = {}
            for tag,(xyz,w) in zip(METHODS,opts,strict=True):
                value = sample_weights(xyz,w,s)+d
                delta = (value-x).astype('f')
                assert delta.shape==(7000,3) and np.all(np.isfinite(delta))
                fields[tag] = np.broadcast_to(delta,(12,7000,3))
            target = root/(key+'.npz')
            np.savez_compressed(target,**fields)
            records[s][key] = dict(sha=sha(target),methods=METHODS,d=d.tolist(),input=h,**diag)
        del v,opts,xyz,w
        print('pairs',j+1,round(time.perf_counter()-tic,2),flush=True)
    for seed,root in roots.items():
        write(root/'freeze.json',records[seed])
    lock = {str(s):sha(r/'freeze.json') for s,r in roots.items()}
    for root in roots.values():
        write(root/'both.json',lock)
    print('both seeds frozen',flush=True)


if __name__=='__main__':
    main()
