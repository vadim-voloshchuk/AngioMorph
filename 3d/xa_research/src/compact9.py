"""Synthetic-only two-view test. All 288 samples frozen before reference scoring."""
import os
for v in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[v]='1'
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist
import hashlib, gc, csv, json, time, sys, ctypes
import spread8_phantom as ph
import strata8 as st
from radius7 import axis_geometry

OUT=Path(__file__).resolve().parents[1]/'out/nine/compact'
SPLITS=('initial','repeat')
TREES=((9101,9102,9103),(9201,9202,9203))
PAIRS=((((-14,8),(17,-13)),((-46,-2),(14,10)),((-68,13),(14,-21))),
       (((-32,12),(-3,-8)),((-7,-16),(46,16)),((-20,-9),(73,8))))
HOLD=(((71,9),(72,-14),(-25,22)),((41,-13),(-65,8),(24,-24)))
SEEDS=((11,53,167,313),(23,89,223,463))
METHODS=('cube16_uniform','medoid','axis','blend')
METRICS=ph.NAMES+('false_volume_relative','false_area_relative','held_dice','held_precision')
BUDGET=7000
BLEND=(.50,.35,.15)
DISTANCE=.72


def peak():
    if os.name!='nt':
        return None
    stats=(ctypes.c_size_t*10)()
    stats[0]=ctypes.sizeof(stats)
    assert ctypes.windll.psapi.GetProcessMemoryInfo(ctypes.c_void_p(-1),ctypes.byref(stats),ctypes.sizeof(stats))
    return round(stats[1]/2**20,2)


def save(name,data):
    (OUT/name).write_text(json.dumps(data,ensure_ascii=False,allow_nan=False,indent=2),encoding='utf-8')


def tree(which):
    """Randomized staggered takeoffs or a separate early-fork family."""
    rng=np.random.default_rng(which)
    parts=[]
    def limb(start,end,r0,r1,fine=False):
        bend=rng.uniform(-1,1,3)*(2.7 if fine else 5.2)
        twist=rng.uniform(-1,1,3)*(.65 if fine else 1.65)
        end=np.array(end)+rng.uniform(-2.2,2.2,3)
        t=np.linspace(0,1,1001)[:,None]
        arc=(1-t)*start+t*end+np.sin(np.pi*t)*bend+np.sin(2*np.pi*t)*twist
        length=np.r_[0,np.cumsum(np.linalg.norm(np.diff(arc,axis=0),axis=1))]
        d=np.linspace(0,length[-1],1+int(np.ceil(length[-1]/.18)))
        p=np.stack([np.interp(d,length,q) for q in arc.T],axis=1)
        radius=r0+(r1-r0)*(d/d[-1])
        parts.append((p,radius,(radius<=.90)&(d>=3.)&fine))
        return lambda f:p[int(round(f*(len(p)-1)))]
    root=[-5,-35,-2]+rng.uniform(-2,2,3)
    if which in TREES[0]:
        trunk=limb(root,[8,34,-2],2.42,1.05)
        a=limb(trunk(.24),[25,6,16],1.90,1.02)
        b=limb(trunk(.41),[-25,17,-15],1.74,1.03)
        c=limb(trunk(.58),[31,23,-12],1.45,.95)
        terminals=((a,.34,[26,-26,13]),(a,.68,[18,8,28]),
                   (b,.25,[-26,-7,16]),(b,.7,[-31,27,5]),
                   (c,.38,[24,-3,-23]),(c,.71,[18,33,-18]),
                   (trunk,.69,[-19,31,16]),(trunk,.15,[-26,-28,-14]))
    else:
        stem=limb(root,[-2,-16,3],2.65,2.25)
        a=limb(stem(1.),[-17,32,8],1.96,1.05)
        b=limb(stem(1.),[23,29,-7],1.85,1.08)
        c=limb(a(.37),[-32,17,-11],1.37,.96)
        d=limb(b(.42),[29,16,16],1.46,1.02)
        terminals=((stem,.45,[16,-20,-22]),
                   (a,.22,[-27,-24,18]),(a,.74,[3,32,19]),
                   (b,.27,[31,-17,-17]),(b,.61,[6,25,-25]),
                   (c,.36,[-24,-6,-22]),(c,.7,[-29,26,-4]),
                   (d,.42,[26,-7,26]),(d,.76,[19,27,21]))
    for parent,fraction,end in terminals:
        limb(parent(fraction),end,.89,.52,True)
    p,r,thin=(np.concatenate(seq) for seq in zip(*parts))
    assert np.max(abs(p))+r.max()<ph.GRID[-1] and thin.any()
    return p,r,thin


def matrix(angle):
    intrinsic=np.array([[ph.F,0,ph.C],[0,ph.F,ph.C],[0,0,1.]])
    return intrinsic@np.column_stack((ph.sensor(angle),[0.,0.,ph.D]))


def support(xyz,masks,P):
    """Unitless, symmetric score. Pixel radii are corrected for perspective."""
    score=np.empty(len(xyz),'f')
    for start in range(0,len(xyz),60000):
        part=xyz[start:start+60000]
        a,b=[axis_geometry(m,p,part) for m,p in zip(masks,P)]
        dot=np.einsum('ij,ij->i',a['plane'][a['i']],b['plane'][b['i']])
        conditioning=np.sqrt((1-dot*dot).clip(0,1))
        match=np.exp(-.5*(np.log(a['r']/b['r'])/.68)**2)*(.2+.8*conditioning)
        score[start:start+len(part)]=np.sqrt(a['fit']*b['fit'])*match
        del a,b
    assert np.isfinite(score).all() and score.min()>=0 and score.max()<=1.00001
    return score


def intervals(order,rank,initial):
    """Disjoint intervals per cube, with endpoints halfway between anchors."""
    sorted_rank=rank[order]
    keys=sorted_rank>>12
    start=np.r_[0,np.flatnonzero(keys[1:]!=keys[:-1])+1]
    stop=np.r_[start[1:],len(keys)]
    at=np.searchsorted(sorted_rank,rank[initial])
    assert np.array_equal(order[at],initial) and np.all(np.diff(at)>0)
    cell=np.searchsorted(start,at,side='right')-1
    bounds=(at[1:]+at[:-1])//2+1
    lo=np.where(np.r_[True,np.diff(cell)!=0],start[cell],np.r_[0,bounds])
    hi=np.where(np.r_[np.diff(cell)!=0,True],stop[cell],np.r_[bounds,len(keys)])
    assert np.all((lo<=at)&(at<hi)) and np.all(lo[1:]>=hi[:-1])
    return lo,hi


def medoid_cost(points):
    """Sum of Euclidean distances to the full interval, not squared distances."""
    if len(points)<=256:
        return cdist(points,points).sum(1)
    return np.concatenate([cdist(points[i:i+64],points).sum(1) for i in range(0,len(points),64)])


def select(xyz,order,rank,initial,score):
    lo,hi=intervals(order,rank,initial)
    tree0=cKDTree(xyz[initial])
    selected=np.empty((4,len(initial)),'i')
    selected[0]=initial
    a,b,c=BLEND
    # Distances use the same fixed anchors throughout, excluding one's own slot.
    # No sequential substitutions and no dependence on the order of the slots.
    for j in range(0,len(initial),384):
        stop=min(j+384,len(initial))
        p,q=lo[j],hi[stop-1]
        cand=order[p:q]
        d,idx=tree0.query(xyz[cand],k=2,workers=1)
        who=np.searchsorted(hi[j:stop],np.arange(p,q),side='right')+j
        sep=np.where(idx[:,0]==who,d[:,1],d[:,0])
        weighted=a*score[cand]+c*(1-np.exp(-.5*(sep/DISTANCE)**2))
        for t in range(j,stop):
            sl=slice(lo[t]-p,hi[t]-p)
            local=cand[sl]
            cost=medoid_cost(xyz[local])
            best=cost.argmin()
            compact=cost[best]/cost if cost[best]>0 else 1.
            selected[1,t]=local[best]
            selected[2,t]=local[score[local].argmax()]
            selected[3,t]=local[(weighted[sl]+b*compact).argmax()]
        del cand,d,idx,who,sep,weighted
    assert np.all(rank[selected]>>12==rank[initial]>>12)
    assert np.all(np.diff(np.sort(selected,axis=-1),axis=-1)>0)
    return selected


def draw(angles,masks,seeds):
    ids=ph.carve(angles,masks)
    assert len(ids)>BUDGET
    loc=ph.lattice(ids).astype('i')
    xyz=ph.GRID[loc]
    rank=st.morton(loc)
    del loc
    order=np.argsort(rank)
    cube,_=st.stratify(order,rank,16,[np.ones(len(ids))],seeds,k=BUDGET)
    score=support(xyz,masks,list(map(matrix,angles)))
    return np.stack([ids[select(xyz,order,rank,anchors[0],score)] for anchors in cube]).astype('<i4')


def project(points,angle):
    """Analytic intersection of detector rays with equal-radius sample balls."""
    r=ph.TOL
    R=ph.sensor(angle)
    yoff,xoff=np.indices((9,9)).reshape(2,1,-1)-4
    image=np.zeros((ph.SIDE,ph.SIDE),bool)
    for k in range(0,len(points),640):
        x,y,z=(points[k:k+640]@R.T+[0.,0.,ph.D]).T[:,:,None]
        assert np.max(ph.F*r/(z-r)*(1.+np.maximum(abs(x),abs(y))/z))<4
        i=np.floor(ph.C+.5+ph.F*x/z).astype('i')+xoff
        j=np.floor(ph.C+.5+ph.F*y/z).astype('i')+yoff
        xx=(i-ph.C)/ph.F
        yy=(j-ph.C)/ph.F
        ok=(xx*x+yy*y+z)**2>=(x*x+y*y+z*z-r*r)*(1.+xx*xx+yy*yy)
        ok&=(i>=0)&(i<ph.SIDE)&(j>=0)&(j<ph.SIDE)
        image[j[ok],i[ok]]=True
    return image


def test():
    assert medoid_cost(np.array([[0,0,1],[0,0,2],[0,0,9]])).tolist()==[9.,8.,15.]
    rng=np.random.default_rng(2029)
    points=rng.uniform(-15,15,(173,3))
    angle=(35,-10)
    pred=project(points,angle)
    ideal=ph.silhouette(points,np.full(len(points),ph.TOL),ph.sensor(angle))
    assert np.array_equal(pred,ideal)
    angles=PAIRS[0][0]
    masks=[ph.silhouette(points,np.full(len(points),ph.TOL),ph.sensor(a)) for a in angles]
    P=list(map(matrix,angles))
    assert np.allclose(support(points,masks,P),support(points,masks[::-1],P[::-1]),atol=2.e-6)
    xyz=np.column_stack((np.arange(24),np.zeros((24,2),'i'))).astype('i')
    rank=st.morton(xyz)
    order=np.argsort(rank)
    initial=np.array([1,5,11,18,22])
    lo,hi=intervals(order,rank,initial)
    result=select(xyz,order,rank,initial,np.arange(24)/24.)
    assert np.array_equal(result[2],hi-1)
    assert np.all((result>=lo)&(result<hi))
    assert np.array_equal(result[1],(lo+hi-1)//2)
    print('Synthetic invariants passed.',flush=True)


def summarize(data):
    rows=[]
    joint=[]
    criterion=['point_inside','volume_dice','thin_inside_own_radius','false_volume_relative','false_area_relative']
    def passes(delta):
        return np.logical_and.reduce([delta[...,METRICS.index(name)]<=1.e-10 if name.startswith('false')
            else delta[...,METRICS.index(name)]>1.e-10 for name in criterion])
    for q,split in enumerate(SPLITS):
        for k,method in enumerate(METHODS):
            scores=data[q,:,:,:,k,:]
            change=scores-data[q,:,:,:,0,:]
            joint.append(dict(split=split,method=method,success=int(passes(change.mean((0,1,2)))),
                trees=int(passes(change.mean((1,2))).sum()),pairs=int(passes(change.mean(2)).sum()),
                seeds=int(passes(change.mean((0,1))).sum()),runs=int(passes(change).sum())))
            for m,name in enumerate(METRICS):
                delta=change[...,m]
                trees=delta.mean((1,2))
                loo=(trees.sum()-trees)/2
                sign=-1. if name.endswith('_u') or name.startswith('false_') else 1.
                wins=dict(better_trees=int((sign*trees>1.e-10).sum()),
                          better_pairs=int((sign*delta.mean(2)>1.e-10).sum()),
                          better_seeds=int((sign*delta.mean((0,1))>1.e-10).sum()))
                if name in ('volume_ratio','edge_fraction'):
                    wins=dict.fromkeys(wins,'')
                rows.append(dict(split=split,method=method,metric=name,mean=scores[...,m].mean(),
                    delta=delta.mean(),loo_min=loo.min(),loo_max=loo.max(),**wins))
            print(split,method,*np.round([scores[...,METRICS.index(name)].mean() for name in criterion],6),flush=True)
    for path,table in [('summary.csv',rows),('joint.csv',joint)]:
        with (OUT/path).open('w',encoding='utf-8',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=table[0].keys())
            writer.writeheader()
            writer.writerows(table)


def main():
    start=time.monotonic()
    OUT.mkdir(exist_ok=True,parents=True)
    source={name:hashlib.sha256((Path(__file__).parent/name).read_bytes()).hexdigest() for name in
            ['compact9.py','strata8.py','radius7.py','spread8_phantom.py','spread8.py']}
    save('protocol.json',dict(methods=METHODS,trees=TREES,angles=PAIRS,held=HOLD,seeds=SEEDS,
        methods_blend_axis_compact_spread=BLEND,distance= DISTANCE,budget=BUDGET,metrics=METRICS,
        accept='point_inside, volume_dice, thin_inside_own_radius strictly rise; false_volume_relative and false_area_relative do not rise in each split',
        grid=ph.N,step=ph.STEP,ball=ph.TOL,source_sha256=source))
    test()
    forecast=np.empty((2,3,3,4,4,BUDGET),dtype='<i4')
    for split,i,j in np.ndindex(2,3,3):
        points,radii,_=tree(TREES[split][i])
        angles=PAIRS[split][j]
        masks=[ph.silhouette(points,radii,ph.sensor(a)) for a in angles]
        forecast[split,i,j]=draw(angles,masks,SEEDS[split])
        gc.collect()
        print('Generated',1+9*split+3*i+j,'/18',round(time.monotonic()-start,1),'s',peak(),'MiB peak',flush=True)
    digest=hashlib.sha256(memoryview(forecast)).hexdigest()
    save('freeze.json',dict(predictions_sha256=digest,layout=list(forecast.shape),dtype=forecast.dtype.str,
        protocol_sha256=hashlib.sha256((OUT/'protocol.json').read_bytes()).hexdigest()))
    forecast.flags.writeable=False
    data=np.empty(forecast.shape[:-1]+(len(METRICS),))
    for split,i in np.ndindex(2,3):
        points,radii,thin=tree(TREES[split][i])
        vol=ph.truth(points,radii)
        true_ids=np.flatnonzero(vol)
        ref=(vol.ravel(),np.pad(vol,2).ravel(),cKDTree(ph.GRID[ph.lattice(true_ids)]),len(true_ids),points,radii,thin)
        for j,angle in enumerate(HOLD[split]):
            ideal=ph.silhouette(points,radii,ph.sensor(angle))
            for s,k in np.ndindex(4,4):
                chosen=forecast[split,i,j,s,k]
                m=ph.metrics(ref,chosen)
                image=project(ph.GRID[ph.lattice(chosen)],angle)
                overlap=(image&ideal).sum()
                data[split,i,j,s,k]=np.r_[m,m[4]-m[2],(image.sum()-overlap)/ideal.sum(),
                                              2*overlap/(image.sum()+ideal.sum()),overlap/image.sum()]
        print('Evaluated',1+3*split+i,'/6',round(time.monotonic()-start,1),'s',peak(),'MiB peak',flush=True)
        del vol,true_ids,ref
        gc.collect()
    assert np.isfinite(data).all() and digest==hashlib.sha256(memoryview(forecast)).hexdigest()
    summarize(data)
    save('checks.json',dict(invariants=True,unchanged=True,peak_mib=peak(),seconds=round(time.monotonic()-start,1),
                            samples=int(np.prod(forecast.shape[:-1]))))


if __name__=='__main__':
    test() if '--test' in sys.argv else main()
