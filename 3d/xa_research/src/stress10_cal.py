"""Synthetic calibration stress test on the locked stress10 trees.

Only projected inputs are supplied to the blind methods. The node control uses
simulated 2D annotations and paired identities, without depth or 3D coordinates.
"""
import os
for v in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[v]='1'
from pathlib import Path
import numpy as np
from scipy import sparse
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree
import json,csv,hashlib,time,gc,sys
import stress10 as s
import epi8_core as epi
from stress10 import cp,ph,st,TREES,SEEDS,PAIRS,INPUT,BUDGET,EPS
OUT=Path(__file__).resolve().parents[1]/'out/ten/stress_cal'
CAL=('pair','edge','gradient','bounded','gate','nodes','normal_oracle','full_oracle')
KIND=('cube16_uniform','axis')
MET=('point_inside','volume_dice','volume_precision','volume_recall','thin_own','thin_072',
     'axis_072','false_volume_relative','axis_own')
DIAG=('normal_abs_px','tangent_abs_px','residual_px','correction_px','active','fallback','voxel_ratio')
SIGMA=.5
GATE_MIN=1.5
GATE_SPREAD=1.875
GATE_MAX=6.
N=ph.N


def write(name,obj):
    (OUT/name).write_text(json.dumps(obj,indent=2,allow_nan=False),encoding='utf-8')


def csvout(name,rows):
    with (OUT/name).open('w',encoding='utf-8',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def node_observations(x,angles,i,j):
    """Synthesize manually confirmed locations at duplicated parent/child starts."""
    pts,counts=np.unique(np.round(x,7),axis=0,return_counts=True)
    branches=pts[counts>1]
    assert len(branches)==11
    rng=np.random.default_rng([71019,i,j])
    a,b=[s.project(branches,r,scale=ph.F,centre=ph.C)[0] for r in angles]
    # New independent errors at each landmark and view. Same errors for the
    # matched clean and shifted conditions of a given pair.
    return np.rint(np.stack([a,b])+rng.normal(0,SIGMA,(2,len(a),2)))


def node_estimate(P,shape,xy):
    H,n=epi.geometry(P,shape)
    a,b=xy
    ua,va=H[0]@np.column_stack([a,np.ones(len(a))]).T
    lines=H[1,0]-(ua/va)[:,None]*H[1,1]
    gap=np.sum(lines*np.column_stack([b,np.ones(len(b))]),axis=1)/(lines[:,:2]@n)
    median=float(np.median(gap))
    mad=float(np.median(abs(gap-median)))
    # Central normal only. No triangulated depth and no tangent prior.
    return median if abs(median)>1.25 and mad<=1.5 else 0.


def corrections(P,masks,annotations):
    """Observed B displacement, positive when the B camera projects right/down."""
    raw,n=epi.solve(P,masks)
    q=np.array([raw[k] for k in ('edge','gradient','bounded')])
    med=float(np.median(q))
    gate=med if GATE_MIN<=abs(med)<=GATE_MAX and np.ptp(q)<=GATE_SPREAD else 0.
    raw.update(gate=gate,nodes=node_estimate(P,masks[1].shape,annotations))
    return {k:n*raw[k] for k in CAL[:-2]},n


def largest(ids):
    """Six-connected components by x runs, parameterised for this smaller grid."""
    if not len(ids):return ids
    cut=np.flatnonzero((np.diff(ids)!=1)|(ids[1:]%N==0))+1
    start=ids[np.r_[0,cut]]
    end=ids[np.r_[cut,len(ids)]-1]
    edges=[]
    for step in (N,N*N):
        lo=np.searchsorted(end,start+step)
        hi=np.searchsorted(start,end+step,side='right')
        counts=np.where((start//step)%N<N-1,hi-lo,0)
        left=np.repeat(np.arange(len(lo),dtype='i'),counts)
        right=np.arange(len(left))+np.repeat(lo+counts-np.cumsum(counts),counts)
        edges.append(np.stack([left,right]))
    i,j=np.hstack(edges)
    adj=sparse.csr_matrix((np.ones(len(i),'u1'),(i,j)),shape=(len(start),len(start)))
    _,labels=connected_components(adj,directed=False)
    weight=end-start+1
    keep=labels==np.argmax(np.bincount(labels,weights=weight))
    return ids[np.repeat(keep,weight)]


def prepare(angles,a):
    """Reuse the A cone and nominal B coordinates for each perturbed observation."""
    m0,m1=map(ph.sensor,angles)
    t=ph.GRID
    gi=t[None,:]
    gj=t[:,None]
    ids=[]
    coords=[]
    for k,z in enumerate(t):
        u,v,w=[i*gi+j*gj+c*z for i,j,c in m0]
        scale=ph.F/(ph.D+w)
        xx=np.floor(ph.C+.5+u*scale).astype('i')
        yy=np.floor(ph.C+.5+v*scale).astype('i')
        valid=(xx>=0)&(yy>=0)&(xx<ph.SIDE)&(yy<ph.SIDE)
        i,j=np.nonzero(valid&a[yy.clip(0,ph.SIDE-1),xx.clip(0,ph.SIDE-1)])
        if not len(i):continue
        u,v,w=[a1*t[j]+b*t[i]+c*z for a1,b,c in m1]
        scale=ph.F/(ph.D+w)
        ids.append(((k*N+i)*N+j).astype('i'))
        coords.append(np.column_stack((ph.C+.5+u*scale,ph.C+.5+v*scale)))
    return np.concatenate(ids),np.concatenate(coords)


def carve(pre,b,correction):
    ids,coords=pre
    px=np.floor(coords+correction).astype('i')
    ok=(px>=0).all(1)&(px<ph.SIDE).all(1)
    x,y=px.clip(0,ph.SIDE-1).T
    return largest(ids[ok&b[y,x]])


def winners(order,rank,initial,score):
    lo,hi=cp.intervals(order,rank,initial)
    counts=hi-lo
    start=np.cumsum(counts)-counts
    owner=np.repeat(np.arange(len(initial)),counts)
    local=np.arange(len(owner))
    candidates=order[local+(lo-start)[owner]]
    merit=score[candidates]
    best=np.maximum.reduceat(merit,start)
    win=np.minimum.reduceat(np.where(merit==best[owner],local,len(local)),start)
    result=candidates[win]
    assert np.all(rank[result]>>12==rank[initial]>>12)
    return result


def draw(ids,P,masks,correction):
    loc=ph.lattice(ids).astype('i')
    xyz=ph.GRID[loc]
    rank=st.morton(loc)
    del loc
    order=np.argsort(rank)
    cube,_=st.stratify(order,rank,16,[np.ones(len(ids))],SEEDS,k=BUDGET)
    corrected=P.copy()
    corrected[1,:2]+=correction[:,None]*P[1,2]
    score=cp.support(xyz,masks,corrected)
    selected=np.stack([np.stack((base,winners(order,rank,base,score))) for base in cube[:,0]])
    assert np.all(np.diff(np.sort(selected,axis=-1),axis=-1)>0)
    return ids[selected]


def freeze():
    start=time.monotonic()
    pred=np.empty((4,2,4,len(CAL),2,2,BUDGET),dtype='<i4')
    diag=np.empty((4,2,4,len(CAL),len(DIAG)))
    for i,seed in enumerate(TREES):
        x,r,_,in_b,_=s.tree(seed)
        for j,angles in enumerate(PAIRS):
            P=np.stack(list(map(cp.matrix,angles)))
            a=ph.silhouette(x,r,ph.sensor(angles[0]))
            b=ph.silhouette(x,r,ph.sensor(angles[1]))
            cut=ph.silhouette(x[in_b],r[in_b],ph.sensor(angles[1]))
            clicks=node_observations(x,angles,i,j)
            cache={}
            pre=prepare(angles,a)
            for u,base in enumerate((b,b,cut,cut)):
                sign=(-1)**(i+j)
                observed=s.shift(base,sign) if u&1 else base
                shift=np.array([4.,-3.])*sign*(u&1)
                annot=clicks.copy()
                annot[1]+=shift
                values,n=corrections(P,[a,observed],annot)
                values['normal_oracle']=n*(n@shift)
                values['full_oracle']=shift
                tangent=np.array([-n[1],n[0]])
                for m,name in enumerate(CAL):
                    correction=values[name]
                    residual=shift-correction
                    # An integral shift of B and an equal camera translation
                    # cancel exactly. No interpolation or resampling of B.
                    key=(u>>1,tuple(np.round(residual,12)))
                    if key not in cache:
                        ids=carve(pre,observed,correction)
                        if i==0 and m==0 and u==0:
                            assert np.array_equal(ids,ph.carve(angles,[a,observed]))
                        result=draw(ids,P,[a,observed],correction) if len(ids)>=BUDGET else None
                        cache[key]=(result,len(ids))
                    selected,count=cache[key]
                    if not m:
                        assert selected is not None
                        original=count
                    fallback=selected is None
                    pred[i,j,u,m]=pred[i,j,u,0] if fallback else selected
                    diag[i,j,u,m]=[abs(residual@n),abs(residual@tangent),np.linalg.norm(residual),
                                   np.linalg.norm(correction),np.linalg.norm(correction)>EPS,
                                   fallback,count/original]
                assert np.array_equal(pred[i,j,u,-1],pred[i,j,u&2,0])
                print('inputs',1+8*i+4*j+u,'/32',round(time.monotonic()-start,1),cp.peak(),flush=True)
                gc.collect()
            del pre,cache
            gc.collect()
    pred.flags.writeable=False
    token=s.digest(pred)
    write('freeze.json',dict(sha256=token,shape=list(pred.shape),dtype=pred.dtype.str,
        protocol_sha256=hashlib.sha256((OUT/'protocol.json').read_bytes()).hexdigest()))
    return pred,diag,token


def metrics(ref,chosen):
    full,padded,total,x,r,thin=ref
    loc=ph.lattice(chosen)
    centers=(loc+2)@[1,N+4,(N+4)**2]
    occupied=np.unique((centers[:,None]+ph.OFF).ravel())
    inter=int(padded[occupied].sum())
    dist=cKDTree(ph.GRID[loc]).query(x,workers=1)[0]
    return np.array([full[chosen].mean(),2*inter/(len(occupied)+total),inter/len(occupied),inter/total,
        (dist[thin]<=r[thin]+EPS).mean(),(dist[thin]<=.72+EPS).mean(),(dist<=.72+EPS).mean(),
        (len(occupied)-inter)/total,(dist<=r+EPS).mean()])


def score(pred):
    tic=time.monotonic()
    v=np.empty(pred.shape[:-1]+(len(MET),))
    for i,seed in enumerate(TREES):
        x,r,thin,_,_=s.tree(seed)
        vol=ph.truth(x,r)
        ref=(vol.ravel(),np.pad(vol,2).ravel(),int(vol.sum()),x,r,thin)
        cache={}
        for idx in np.ndindex(pred[i].shape[:-1]):
            selected=pred[i][idx]
            key=s.digest(selected)
            if key not in cache:
                cache[key]=metrics(ref,selected)
            v[i][idx]=cache[key]
        print('evaluated',i+1,'/4',round(time.monotonic()-tic,1),cp.peak(),flush=True)
        del vol,ref,cache
        gc.collect()
    assert np.isfinite(v).all()
    return v


def summarize(v,diag):
    # Baseline reproduction after all reconstructions and scores are frozen.
    with (s.OUT/'volume.csv').open(encoding='utf-8') as f:
        control={(row['input'],row['method']):row for row in csv.DictReader(f)}
    error=0.
    summary=[]
    shift=[]
    joint=[]
    for u,name in enumerate(INPUT):
        for j,group in enumerate(('pooled','camera_1','camera_2')):
            sl=slice(None) if j==0 else slice(j-1,j)
            for m,method in enumerate(CAL):
                tag=dict(input=name,group=group,method=method)
                d=diag[:,sl,u,m]
                shift.append(dict(**tag,**dict(zip(DIAG,d.mean((0,1))))))
                for k,kind in enumerate(KIND):
                    scores=v[:,sl,u,m,:,k]
                    base=v[:,sl,u,0,:,k]
                    delta=scores-base
                    keys=dict(**tag,sampling=kind)
                    row=dict(**keys)
                    for q,label in enumerate(MET):
                        diff=delta[...,q].mean((1,2))
                        loo=(diff.sum()-diff)/3
                        row[label]=scores[...,q].mean()
                        row['delta_'+label]=diff.mean()
                        row['loo_min_'+label]=loo.min()
                        row['loo_max_'+label]=loo.max()
                        if not j and not m and label in control[name,kind]:
                            error=max(error,abs(row[label]-float(control[name,kind][label])))
                    summary.append(row)
                    a=delta[...,1]
                    b=delta[...,4]
                    c=delta[...,6]
                    weak=(a>=-EPS)&(b>=-EPS)
                    same=np.all(abs(delta)<=EPS,axis=-1)
                    joint.append(dict(**keys,trials=int(a.size),identical=int(same.sum()),
                        strict_joint=int(((a>EPS)&(b>EPS)).sum()),
                        strict_including_all_axes=int(((a>EPS)&(b>EPS)&(c>EPS)).sum()),
                        no_loss=int(weak.sum()),no_loss_including_all_axes=int((weak&(c>=-EPS)).sum()),
                        lost_dice=int((a<-EPS).sum()),lost_thin=int((b<-EPS).sum()),
                        lost_axes=int((c<-EPS).sum())))
                    if not j and not k:
                        print(name,method,*np.round([d[...,0].mean(),row['volume_dice'],row['thin_own']],5),flush=True)
    assert error<1.e-10
    csvout('summary.csv',summary)
    csvout('calibration.csv',shift)
    csvout('joint.csv',joint)
    return error


def test():
    s.test()
    rng=np.random.default_rng(1283)
    loc=np.indices((19,20,20)).reshape(3,-1).T
    rank=st.morton(loc)
    order=np.argsort(rank)
    cube,_=st.stratify(order,rank,16,[np.ones(len(loc))],SEEDS,k=97)
    scores=rng.integers(10,size=len(loc))
    initial=cube[0,0]
    assert np.array_equal(cp.select(loc,order,rank,initial,scores)[2],winners(order,rank,initial,scores))
    x,r,_,_,_=s.tree(TREES[0])
    P=np.stack(list(map(cp.matrix,PAIRS[0])))
    ann=node_observations(x,PAIRS[0],0,0)
    assert node_estimate(P,(ph.SIDE,ph.SIDE),ann)==0.
    perfect=np.stack([s.project(x[:500:15],a,ph.F,ph.C)[0] for a in PAIRS[0]])
    _,n=epi.geometry(P,(ph.SIDE,ph.SIDE))
    perfect[1]+=3.*n
    assert abs(node_estimate(P,(ph.SIDE,ph.SIDE),perfect)-3.)<1.e-8
    print('Calibration invariants passed',flush=True)


def main():
    start=time.monotonic()
    test()
    if '--test' in sys.argv:return
    OUT.mkdir(exist_ok=True,parents=True)
    source={name:hashlib.sha256((Path(__file__).parent/name).read_bytes()).hexdigest() for name in
            ['stress10_cal.py','stress10.py','compact9.py','strata8.py','radius7.py','spread8_phantom.py',
             'epi8_core.py','cal6_offset.py']}
    assert json.loads((s.OUT/'protocol.json').read_text())['source_sha256']['stress10.py']==source['stress10.py']
    write('protocol.json',dict(trees=TREES,angles=PAIRS,seeds=SEEDS,methods=CAL,selection=KIND,
        input_conditions=INPUT,mask_shift_px=[4,-3],camera_shift='B continuous, A fixed',
        nodes='11 confirmed 2D branch correspondences, rounded clicks, median >1.25, MAD <=1.5',
        annotation_sigma_px=SIGMA,gate_min_abs=GATE_MIN,gate_spread=GATE_SPREAD,gate_max_abs=GATE_MAX,
        grid=N,step=ph.STEP,ball=ph.TOL,budget=BUDGET,metrics=MET,diagnostics=DIAG,source_sha256=source,
        stress_protocol=hashlib.sha256((s.OUT/'protocol.json').read_bytes()).hexdigest(),
        primary='3D Dice and thin own radius improvement in both shifted conditions without losses when aligned',
        stricter='also check full-axis coverage at .72 in each paired trial',fallback='pair if fewer than 7000 voxels'))
    pred,diag,token=freeze()
    v=score(pred)
    assert token==s.digest(pred)
    error=summarize(v,diag)
    write('checks.json',dict(seconds=round(time.monotonic()-start,1),peak_mib=cp.peak(),
        locked_before_truth=True,unchanged=True,reference_max_error=error,oracle_matches=True,
        forecasts=int(np.prod(v.shape[:-1])),fallbacks=int(diag[...,5].sum())))


if __name__=='__main__':
    main()
