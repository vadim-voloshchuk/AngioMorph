"""Prospective sampling rules on retrospectively used inputs.

One source-volume mass per occupied voxel. Round expected counts in Morton
cell order, then conditionally sample within cells. No held input is needed
for the model, output indices or the synthetic self-test.
"""
import os
for _env in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[_env]='1'
from pathlib import Path
import numpy as np
import hashlib,json,time,itertools,sys,gc,csv

BASE=Path(__file__).resolve().parents[1]
OUT=BASE/'out'/'eight'/'strata'
LOG=BASE/'log'
SEEDS=(7,19,47,83,151,233,311,499)
BUDGET=7000
WIDTHS=(8,16)
SAMPLERS=('systematic','cube8','cube16')
KINDS=('uniform','soft','axis','mix')
METRICS=('dice','axis_f1','thin','axis_precision','coverage')
SUBSETS=('all457','selected173','other284')
PROTOCOL=OUT/'protocol.json'
LOCK=LOG/'strata8_freeze.json'
TOL=1.e-10


def morton(xyz):
    """Integer lattice -> 30-bit Morton rank. Top log2(width) suffixes define cells."""
    xyz=np.asarray(xyz)
    assert np.issubdtype(xyz.dtype,np.integer) and xyz.min()>=0 and xyz.max()<1024
    x=np.arange(1024,dtype=np.uint32)
    lookup=np.zeros_like(x)
    for i in range(10):
        lookup|=((x>>i)&1)<<(3*i)
    return lookup[xyz[:,0]] | lookup[xyz[:,1]]<<1 | lookup[xyz[:,2]]<<2


def stratify(order,rank,width,weights,seeds=SEEDS,k=BUDGET):
    """Preserve each cell's unweighted mass up to one sample.

    A shared (across methods) phase allocates the integer budget to cells.
    Conditional selection uses one independent systematic phase per cell,
    shared across weighting choices. For high local fractions shrink weight
    contrasts minimally so no individual can occupy two consecutive slots.
    """
    assert width>0 and width&(width-1)==0 and k<=len(order)
    cells=rank[order]>>(3*(int(width).bit_length()-1))
    first=np.r_[0,np.flatnonzero(cells[1:]!=cells[:-1])+1]
    count=np.diff(np.r_[first,len(cells)])
    cell=np.repeat(np.arange(len(count),dtype='i'),count)
    cum=count.cumsum(dtype=float)*(k/len(order))
    cum[-1]=k
    decisions=[]
    qmax=np.zeros_like(count)
    expected=count*(k/len(order))
    deviation=0.
    for seed in seeds:
        rng=np.random.default_rng(seed)
        end=np.floor(cum+rng.random()).astype('i')
        quota=np.diff(np.r_[0,end])
        assert quota.sum()==k and (quota<=count).all() and (quota>=0).all()
        deviation=max(deviation,float(np.max(abs(quota-expected))))
        assert deviation<1.+1.e-9
        qmax=np.maximum(qmax,quota)
        group=np.repeat(np.arange(len(count),dtype='i'),quota)
        phase=rng.random(len(count))
        frac=(np.arange(k)-np.repeat(end-quota,quota)+phase[group])/quota[group]
        decisions.append((group,frac))
    draws=np.empty((len(seeds),len(weights),k),'i')
    clipped=[]
    for j,w in enumerate(weights):
        values=w[order].astype(float)
        assert np.isfinite(values).all() and values.min()>0
        means=np.add.reduceat(values,first)/count
        values/=means[cell]
        top=np.maximum.reduceat(values,first)
        allowable=count/np.maximum(qmax,1)
        alpha=np.ones(len(first))
        over=(top>allowable)&(qmax>1)
        alpha[over]=(allowable[over]-1)/(top[over]-1)
        # One set of quotas per seed. The precomputed envelope avoids
        # seed-dependent maps, including in the few near-saturated cells.
        values=1.+(values-1.)*alpha[cell]
        clipped.append(int(over.sum()))
        edges=np.cumsum(values,dtype=float)
        start=np.r_[0.,edges[first[1:]-1]]
        mass=np.diff(np.r_[start,edges[-1]])
        for i,(group,frac) in enumerate(decisions):
            q=np.searchsorted(edges,start[group]+frac*mass[group],side='right')
            assert np.array_equal(cell[q],group) and np.all(np.diff(q)>0)
            draws[i,j]=order[q]
    return draws,dict(cells=len(count),worst_quota_error=deviation,
                      mean_occupied=float(np.mean([1+np.count_nonzero(np.diff(g)) for g,_ in decisions])),
                      capped_cell_maps=sum(clipped))


def test():
    # Known lattice, holes, a singleton, an artificially concentrated point.
    rng=np.random.default_rng(814)
    ijk=np.indices((19,21,17)).reshape(3,-1).T
    ijk=ijk[rng.random(len(ijk))>.4]
    ijk=np.vstack([ijk,[[99,99,99]]])
    rank=morton(ijk)
    ids=np.argsort(rank)
    assert (np.diff(rank[ids])>0).all()
    uniform=np.ones(len(ijk))
    extreme=uniform.copy()
    extreme[ids[0]]=1.e5
    for width in (4,8):
        out,info=stratify(ids,rank,width,[uniform,2*uniform,extreme],k=len(ids)//3)
        assert np.array_equal(out[:,0],out[:,1])
        assert info['capped_cell_maps']>=1
        for row in out:
            assert all(len(np.unique(a))==len(a) for a in row)
            cell=morton(ijk//width)
            counts=[np.unique(cell[a],return_counts=True) for a in row]
            for u,v in zip(counts[0],counts[-1]):assert np.array_equal(u,v)
    # A two-cell example with known fractional quotas across many phases.
    cells=np.array([[0,0,i] for i in range(4)]+[[8,0,i] for i in range(6)])
    rank=morton(cells)
    a,_=stratify(np.argsort(rank),rank,8,[np.ones(10)],seeds=range(2048),k=3)
    assert abs(np.sum(a<4)/len(a)-1.2)<.04
    print('known quotas, non-replacement, extreme weights, scaling and shared counts pass',flush=True)


def path(i):
    return LOG/('strata8_%02d.npz'%i)


def create(i,key,src,old):
    import radius7_keys as r
    from dc6_select import D,read,sha,sample_weights
    p=D/'pairs'/(key+'.npz')
    f=r.ROOT/'repeat'/p.name
    n=r.ROOT/'unet'/p.name
    assert r.file_digest(p)==src==old['source']
    assert r.file_digest(f)==old['repeat'] and r.file_digest(n)==old['unet']
    with np.load(n,allow_pickle=False) as z:
        net=z['31']
        assert np.array_equal(net,z['129'])
    with np.load(p,allow_pickle=False) as z:
        xyz=z['xyz'][z['ismain']].astype(float)
        center=z['center']
        size=float(z['size'])
        _,soft=r.network_maps(net,xyz,center,size,z['P'],z['masks'])
        x=z['x']
    with np.load(f,allow_pickle=False) as z:
        offset=z['translation']
        assert np.array_equal(x,z['x'])
        a,b=z['paired'],z['share']
    assert [r.digest(w) for w in (a,b,soft)]==[old['weights'][j] for j in (1,2,4)]
    axis=.5*(a/a.mean()+b/b.mean())
    mix=.25*(soft/soft.mean())+.75*axis
    weights=[np.ones(len(xyz)),soft,axis,mix]
    loc=(xyz-center)*(400./size)+199.5
    ijk=np.rint(loc).astype('i')
    assert np.max(abs(ijk-loc))<1.e-3 and ijk.min()>=0 and ijk.max()<400
    rank=morton(ijk)
    ids=np.arange(len(xyz))
    order=np.argsort(rank,kind='stable')
    assert (np.diff(rank[order])>0).all()
    del loc,ijk,a,b,net,_
    choices=np.empty((len(SEEDS),len(SAMPLERS),len(KINDS),BUDGET),'i')
    for s,seed in enumerate(SEEDS):
        for j,w in enumerate(weights):
            choices[s,0,j]=sample_weights(ids,w,seed)
    assert r.file_digest(r.artifact(key))==old['sha']
    with np.load(r.artifact(key),allow_pickle=False) as z:
        ref=z['indices'][len(r.CHECK):,0]
        assert np.array_equal(choices[:,0,0],ref[:,0])
        assert np.array_equal(choices[:,0,1],ref[:,4])
    details=[]
    for j,width in enumerate(WIDTHS,1):
        choices[:,j],diag=stratify(order,rank,width,weights)
        details.append(diag)
    # The locked grid and these indices determine every prediction.
    # Preserve the original float32 displacement roundtrip when rendering.
    np.savez(path(i),indices=choices)
    return dict(file=r.file_digest(path(i)),inputs=src,
                weights=[r.digest(v) for v in weights],cells=details)


def freeze():
    import radius7_keys as r
    from dc6_select import D,read,sha,write
    OUT.mkdir(exist_ok=True,parents=True)
    LOG.mkdir(exist_ok=True,parents=True)
    assert tuple(r.SEEDS)==SEEDS
    protocol=dict(source=sha(__file__),sampler=sha(r.__file__),pair_sha=sha(D/'pairs/freeze.json'),
                  prior=sha(r.FREEZE),seeds=list(SEEDS),budget=BUDGET,
                  samplers=list(SAMPLERS),weights=list(KINDS),widths=list(WIDTHS),
                  soft_in_mix=.25,paired_in_axis=.5,subsets=list(SUBSETS),metrics=list(METRICS),
                  primary='all_manual',success='positive thin with no Dice or axis precision decrease')
    if PROTOCOL.exists():
        assert read(PROTOCOL)==protocol
    else:
        write(PROTOCOL,protocol)
    if LOCK.exists():
        assert read(LOCK)['protocol']==sha(PROTOCOL)
        return
    tic=time.monotonic()
    prior=read(r.FREEZE)['pairs']
    rec=[]
    for i,(key,h) in enumerate(sorted(read(D/'pairs/freeze.json').items())):
        rec.append(create(i,key,h,prior[key]))
        gc.collect()
        print('locked',i+1,r.peak(),round(time.monotonic()-tic,1),flush=True)
    assert len(rec)==16
    write(LOCK,dict(protocol=sha(PROTOCOL),cases=rec))
    print('16 source grids and all sample indices frozen',flush=True)


def load_points(i,key):
    from dc6_select import D
    p=D/'pairs'/(key+'.npz')
    prev=D.parent/'seven'/'repeat'/p.name
    with np.load(p,allow_pickle=False) as z:
        xyz=z['xyz'][z['ismain']].astype(float)
        x=z['x']
    with np.load(prev,allow_pickle=False) as z:
        offset=z['translation']
    with np.load(path(i),allow_pickle=False) as z:
        choices=z['indices']
    pos=np.empty(choices.shape+(3,),dtype=np.result_type(x.dtype,np.float32))
    for j,ids in enumerate(choices):
        pos[j]=x+(xyz[ids]+offset-x.astype(float)).astype('f')
    return pos


def fold_score(ev,key,pos,selected):
    meta=ev.BASE/key/'fit.json'
    assert ev.sha(meta)==ev.read(ev.BASE.parent/'freeze.json')[key]
    info=ev.read(meta)
    c,h=info['case'],info['held']
    assert h and h not in info['pair']
    P=np.asarray(info['cameras'][h],float)
    refs=[]
    selected_mask=[]
    with ev.ZipFile(ev.ARCH/(c+'.zip')) as z:
        full=ev.manifest(z,c,h)
        peak=max(r[2] for r in full.values())
        assert {j for j,v in full.items() if v[2]*4>=peak*3}==selected
        for frame,item in sorted(full.items()):
            m=ev.verified(z,c,item)
            ref=ev.describe(m)
            d=ev.cv.distanceTransform(m,ev.cv.DIST_L2,ev.cv.DIST_MASK_PRECISE)
            thin=(ref[1]&((d-.5)*512./len(m)<=2.)).astype('u1')
            refs.append((ref,thin,item[2]/peak))
            selected_mask.append(frame in selected)
    keep=np.array(selected_mask)
    assert keep.any() and (~keep).any()
    by_frame=np.empty((len(refs),*pos.shape[:3],len(METRICS)))
    for index in np.ndindex(pos.shape[:3]):
        pred=ev.describe(ev.render(P,pos[index],len(m)))
        by_frame[(slice(None),*index)]=[ev.metric(r,t,pred,a)[:5] for r,t,a in refs]
    partitions=(np.ones(len(refs),bool),keep,~keep)
    med=np.stack([np.nanmedian(by_frame[u],axis=0) for u in partitions])
    assert np.isfinite(med).all()
    return c,med,np.array([u.sum() for u in partitions])


def summarize(ev,cases,count):
    # Shape [study, subset, seed, sampler, map, metric].
    all_views=cases.mean(0)
    signs=np.array(list(itertools.product((-1.,1.),repeat=len(cases))))
    old={(int(r['seed']),r['method']):np.array([float(r[k]) for k in METRICS])
         for r in ev.table(BASE/'out'/'seven'/'keys'/'seeds.csv') if r['sampler']=='systematic'}
    replay=0.
    for j,s in enumerate(SEEDS):
        for v,label in enumerate(('resample','soft')):
            err=abs(all_views[1,j,0,v]-old[s,label])
            replay=max(replay,float(err.max()))
    assert replay<TOL
    long=[]
    summary=[]
    for group,subset in enumerate(SUBSETS):
        z=cases[:,group]
        for j,sampler in enumerate(SAMPLERS):
            for k,kind in enumerate(KINDS):
                x=z[:,:,j,k]
                for i,s in enumerate(SEEDS):
                    row=dict(subset=subset,seed=s,sampler=sampler,weight=kind)
                    for t,key in enumerate(METRICS):
                        row[key]=x[:,i,t].mean()
                    long.append(row)
                for ref,base in [('own_uniform',z[:,:,j,0]),('systematic_uniform',z[:,:,0,0]),
                                 ('systematic_same',z[:,:,0,k])]:
                    diff=x-base
                    ds=diff.mean(0)
                    dc=diff.mean(1)
                    joint=lambda a:(a[:,2]>TOL)&(a[:,0]>=-TOL)&(a[:,3]>=-TOL)
                    row=dict(subset=subset,frames=int(count[group]),seeds=len(SEEDS),studies=len(x),
                             sampler=sampler,weight=kind,reference=ref,
                             joint_seeds=int(joint(ds).sum()),joint_studies=int(joint(dc).sum()))
                    for t,key in enumerate(METRICS):
                        trial=ds[:,t]
                        effect=dc[:,t]
                        loo=(effect.sum()-effect)/(len(effect)-1)
                        row[key]=x[:,:,t].mean()
                        row['delta_'+key]=trial.mean()
                        row['wins_seeds_'+key]=int((trial>TOL).sum())
                        row['wins_studies_'+key]=int((effect>TOL).sum())
                        row['sd_seed_'+key]=trial.std(ddof=1)
                        row['loo_min_'+key]=loo.min()
                        row['loo_max_'+key]=loo.max()
                        row['sign_p_'+key]=np.mean(abs(signs@effect)>=abs(effect.sum())-TOL)
                    summary.append(row)
                    if ref=='systematic_uniform' and group<2:
                        print(subset,sampler,kind,*np.round(x.mean((0,1)),6),
                              row['wins_studies_thin'],row['joint_studies'],flush=True)
    ev.csvout(OUT/'summary.csv',summary)
    ev.csvout(OUT/'seeds.csv',long)
    return replay


def score():
    import radius7_keys as r
    from dc6_select import D,read,sha,write
    lock=read(LOCK)
    assert lock['protocol']==sha(PROTOCOL)
    inputs=sorted(read(D/'pairs/freeze.json').items())
    assert len(lock['cases'])==len(inputs)==16
    old=read(r.FREEZE)['pairs']
    for i,(k,h) in enumerate(inputs):
        row=lock['cases'][i]
        assert row['inputs']==h==r.file_digest(D/'pairs'/(k+'.npz'))
        assert r.file_digest(r.ROOT/'repeat'/(k+'.npz'))==old[k]['repeat']
        assert r.file_digest(path(i))==row['file']
    # Held-camera metadata and manual control masks enter at this point only.
    import cal6_visibility as ev
    assert ev.KEYS[:5]==METRICS
    chosen=[(a['key'],int(a['frame'])) for a in ev.table(ev.CYCLE/'frames.csv')
            if a['cut']=='largest' and a['offset']=='0']
    assert len(chosen)==len(set(chosen))==173
    cases={}
    count=np.zeros(3,'i')
    tic=time.monotonic()
    for i,(k,h) in enumerate(inputs):
        selected={j for name,j in chosen if name==k}
        if not selected:continue
        c,values,n=fold_score(ev,k,load_points(i,k),selected)
        cases.setdefault(c,[]).append(values)
        count+=n
        gc.collect()
        print('evaluated',int(count[0]),ev.peak(),round(time.monotonic()-tic,1),flush=True)
    assert tuple(count)==(457,173,284)
    assert len(cases)==5 and all(len(a)==3 for a in cases.values())
    by_study=np.stack([np.mean(cases[c],axis=0) for c in sorted(cases)])
    replay=summarize(ev,by_study,count)
    diag=[]
    for i,w in enumerate(WIDTHS):
        info=[u['cells'][i] for u in lock['cases']]
        diag.append(dict(width=w,cell_mean=float(np.mean([q['cells'] for q in info])),
                         occupied_mean=float(np.mean([q['mean_occupied'] for q in info])),
                         capped_cell_maps=sum(q['capped_cell_maps'] for q in info),
                         worst_quota_error=max(q['worst_quota_error'] for q in info)))
    write(OUT/'checks.json',dict(locked=sha(LOCK),source_pairs=16,control_pairs=15,
          masks=count.tolist(),selected_prior_values=80,selected_max_error=replay,
          grid_checks=diag,peak_mib=ev.peak(),seconds_score=round(time.monotonic()-tic,2)))
    print('done',replay,ev.peak(),flush=True)


if __name__=='__main__':
    test()
    if '--test' not in sys.argv:
        freeze()
        if '--lock-only' not in sys.argv:
            score()
