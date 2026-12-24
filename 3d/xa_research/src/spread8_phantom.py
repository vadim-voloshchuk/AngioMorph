"""Independent synthetic 3-D control. No clinical source, no held labels."""
import os
for v in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[v]='1'
from pathlib import Path
import numpy as np
from scipy import ndimage as ndi
from scipy.spatial import cKDTree
import csv,time,gc,hashlib
import spread8 as spread

N=256
STEP=.36
D=600.
SIDE=384
F=3.45*D
C=(SIDE-1)*.5
GRID=(np.arange(N)+.5-N*.5)*STEP
SEEDS=(37,61,101,173,257,347,433,571)
PAIRS=(((7,-9),(35,12)),((-39,16),(15,-8)),((-52,-17),(40,11)))
METHODS=('uniform_pps','cube16_uniform','best4')
OUT=Path(__file__).resolve().parents[1]/'out/eight/spread/phantom.csv'
BUDGET=7000
TOL=.72
FINE=.90


def tree(which):
    """Union of balls sampled at approximately .18 u along nonplanar curves."""
    parts=[]
    def limb(start,stop,bending,twist,r0,r1,terminal=False):
        t=np.linspace(0,1,1001)[:,None]
        arc=(1-t)*start+t*stop+np.sin(np.pi*t)*bending+np.sin(2*np.pi*t)*twist
        length=np.r_[0,np.cumsum(np.linalg.norm(np.diff(arc,axis=0),axis=1))]
        d=np.linspace(0,length[-1],1+int(np.ceil(length[-1]/.18)))
        p=np.stack([np.interp(d,length,q) for q in arc.T],axis=1)
        radius=r0+(r1-r0)*(d/d[-1])
        fine=(radius<=FINE)&(d>=3.)&terminal
        parts.append((p,radius,fine))
        return lambda f:p[int(round(f*(len(p)-1)))]
    z=[1.,-1.,.55][which]
    y=[.6,1.3,-1.][which]
    stem=limb([1,-37,-3],[8,35,3],[5*y,0,9*z],[3,0,-2],2.65,1.10)
    a=limb(stem(.32),[-31,18,6],[-3,5,4*z],[1,1,-1],1.96,1.08)
    b=limb(stem(.49),[30,22,-11],[3,-4,-4*y],[1,0,1],1.80,1.04)
    c=limb(stem(.62),[-14,34,-13],[1,4,4*y],[1,-1,0],1.45,.95)
    endings=[(a,.33,[-27,-12,8*z]),(a,.64,[-22,31,16*z]),
             (b,.28,[31,-13,-10*y]),(b,.7,[35,29,8*z]),
             (c,.48,[-25,27,-16*z]),(stem,.76,[23,36,13*y]),
             (stem,.17,[-24,-22,-12*y]),(stem,.54,[1,24,24*z])]
    for i,(parent,at,q) in enumerate(endings):
        sign=1 if i%2 else -1
        limb(parent(at),q,[2.*sign,-1.5,2.*y],[.5,0,.4*sign],.89,.52,True)
    p=np.concatenate([a[0] for a in parts])
    r=np.concatenate([a[1] for a in parts])
    thin=np.concatenate([a[2] for a in parts])
    assert np.max(abs(p))+r.max()<GRID[-1] and thin.any()
    return p,r,thin


def truth(points,radii):
    vol=np.zeros((N,)*3,bool)
    for (x,y,z),r in zip(points,radii):
        pos=np.array([z,y,x])
        lo=np.searchsorted(GRID,pos-r)
        hi=np.searchsorted(GRID,pos+r,side='right')
        a,b,c=(GRID[i:j]-u for i,j,u in zip(lo,hi,pos))
        vol[tuple(slice(i,j) for i,j in zip(lo,hi))]|=(
            a[:,None,None]**2+b[None,:,None]**2+c[None,None,:]**2<=r*r)
    return vol


def sensor(angles):
    yaw,pitch=np.deg2rad(angles)
    forward=np.array([np.sin(yaw)*np.cos(pitch),np.sin(pitch),np.cos(yaw)*np.cos(pitch)])
    horizontal=np.array([np.cos(yaw),0.,-np.sin(yaw)])
    R=np.stack([horizontal,np.cross(forward,horizontal),forward])
    assert np.allclose(R@R.T,np.eye(3))
    return R


def silhouette(points,radii,R):
    """Analytic positive ray/sphere intersection, independent of voxel carving."""
    rays=(np.arange(SIDE)-C)/F
    mask=np.zeros((SIDE,SIDE),bool)
    for (x,y,z),r in zip(points@R.T+[0.,0.,D],radii):
        margin=r/(z-r)*(1.+max(abs(x),abs(y))/z)
        xy=np.array([x,y])/z
        i,j=np.searchsorted(rays,xy-margin)
        k,l=np.searchsorted(rays,xy+margin,side='right')
        assert i>0 and j>0 and k<SIDE and l<SIDE
        xx=rays[None,i:k]
        yy=rays[j:l,None]
        mask[j:l,i:k]|=(xx*x+yy*y+z)**2>=(x*x+y*y+z*z-r*r)*(1.+xx*xx+yy*yy)
    return mask


def carve(angles,observed):
    mats=list(map(sensor,angles))
    vol=np.zeros((N,)*3,bool)
    coords=GRID.astype(float)
    gi=coords[None,:]
    gj=coords[:,None]
    for k,z in enumerate(coords):
        R=mats[0]
        u,v,w=[a*gi+b*gj+c*z for a,b,c in R]
        scale=F/(D+w)
        xx=np.floor(C+.5+u*scale).astype('i')
        yy=np.floor(C+.5+v*scale).astype('i')
        active=(xx>=0)&(yy>=0)&(xx<SIDE)&(yy<SIDE)
        i,j=np.nonzero(active&observed[0][np.clip(yy,0,SIDE-1),np.clip(xx,0,SIDE-1)])
        if len(i):
            R=mats[1]
            u,v,w=[a*coords[j]+b*coords[i]+c*z for a,b,c in R]
            scale=F/(D+w)
            sx=np.floor(C+.5+u*scale).astype('i')
            sy=np.floor(C+.5+v*scale).astype('i')
            inside=(sx>=0)&(sy>=0)&(sx<SIDE)&(sy<SIDE)
            ok=inside&observed[1][np.clip(sy,0,SIDE-1),np.clip(sx,0,SIDE-1)]
            vol[k,i[ok],j[ok]]=True
    labels,count=ndi.label(vol,output=np.uint16)
    sizes=np.bincount(labels[vol])
    assert count>0 and sizes.argmax()!=0
    return np.flatnonzero(labels==sizes.argmax())


def lattice(indices):
    return np.array(np.unravel_index(indices,(N,)*3)).T[:,::-1]


def draw(angles,masks):
    # The only sampling inputs are these binary silhouettes and two poses.
    ids=carve(angles,masks)
    assert len(ids)>BUDGET
    loc=lattice(ids)
    xyz=GRID[loc]
    rank=spread.st.morton(loc)
    order=np.argsort(rank)
    cube,_=spread.st.stratify(order,rank,16,[np.ones(len(ids))],SEEDS,k=BUDGET)
    out=np.empty((len(SEEDS),len(METHODS),BUDGET),'i')
    for s,seed in enumerate(SEEDS):
        phase=np.random.default_rng(seed).random()
        base=np.floor((np.arange(BUDGET)+phase)*(len(ids)/BUDGET)).astype(int)
        repelled=spread.choose4(xyz,order,rank,cube[s,0],seed)
        out[s]=ids[np.stack([base,cube[s,0],repelled])]
    assert np.all(np.diff(np.sort(out,axis=-1),axis=-1)>0)
    return out


OFF=np.indices((5,)*3).reshape(3,-1).T-2
OFF=OFF[(OFF**2).sum(1)<=4]@[(N+4)**2,N+4,1]


def metrics(ref,chosen):
    full,padded,tree_volume,target,points,radii,thin=ref
    loc=lattice(chosen)
    near_edge=((loc<2)|(loc>N-3)).any(axis=1)
    xyz=GRID[loc]
    # Pad the grid to avoid a wraparound where phantom shadows reach a face.
    # All voxels outside the original box count as false positives.
    centres=(loc.astype('i8')+2)@[1,N+4,(N+4)**2]
    rendered=np.unique((centres[:,None]+OFF).ravel())
    inter=int(padded[rendered].sum())
    axis_dist,nearest=cKDTree(xyz).query(points,k=1,workers=1)
    gap=tree_volume.query(xyz,k=1,workers=1)[0]
    axis_near=cKDTree(points).query(xyz,k=1,workers=1)[0]
    return np.array([full[chosen].mean(),inter/len(rendered),inter/target,2*inter/(len(rendered)+target),
        len(rendered)/target,gap.mean(),axis_near.mean(),(axis_dist<=TOL+1.e-10).mean(),
        (axis_dist[thin]<=TOL+1.e-10).mean(),(axis_dist[thin]<=radii[thin]+1.e-10).mean(),
        axis_dist.mean(),axis_dist[thin].mean(),np.quantile(axis_dist[thin],.95),
        (axis_dist[thin]<=1.08+1.e-10).mean(),near_edge.mean()])


NAMES=('point_inside','volume_precision','volume_recall','volume_dice','volume_ratio',
       'point_to_volume_u','point_to_axis_u','axis_recall_072','thin_recall_072','thin_inside_own_radius',
       'axis_to_point_u','thin_to_point_u','thin_to_point_p95_u','thin_recall_108','edge_fraction')


def main():
    start=time.monotonic()
    predictions=[]
    for i in range(3):
        points,radii,_=tree(i)
        for angles in PAIRS:
            masks=[silhouette(points,radii,sensor(p)) for p in angles]
            predictions.append(draw(angles,masks))
            print('input pair',len(predictions),round(time.monotonic()-start,1),flush=True)
            gc.collect()
    # Freeze all samples before constructing the reference occupancy grid.
    frozen=hashlib.sha256(np.stack(predictions).tobytes()).hexdigest()
    result=np.empty((3,len(PAIRS),len(SEEDS),len(METHODS),len(NAMES)))
    for i in range(3):
        points,radii,thin=tree(i)
        refvol=truth(points,radii)
        true_ids=np.flatnonzero(refvol)
        ref=(refvol.ravel(),np.pad(refvol,2).ravel(),cKDTree(GRID[lattice(true_ids)]),len(true_ids),points,radii,thin)
        for j in range(len(PAIRS)):
            pred=predictions[i*len(PAIRS)+j]
            for u,v in np.ndindex(pred.shape[:2]):
                result[i,j,u,v]=metrics(ref,pred[u,v])
        print('checked tree',i+1,round(time.monotonic()-start,1),flush=True)
    assert np.isfinite(result).all()
    rows=[]
    for q,name in enumerate(METHODS):
        for t,metric in enumerate(NAMES):
            score=result[:,:,:,q,t]
            diff=score-result[:,:,:,0,t]
            means=diff.mean((1,2))
            loo=(means.sum()-means)/2
            direction=-1. if metric.endswith('_u') else 1.
            row=dict(method=name,metric=metric,mean=score.mean(),delta=diff.mean(),
                     better_trees=int((direction*means>1.e-10).sum()),
                     better_pairs=int((direction*diff.mean(2)>1.e-10).sum()),
                     better_seeds=int((direction*diff.mean((0,1))>1.e-10).sum()),
                     loo_min=loo.min(),loo_max=loo.max(),sha256=frozen)
            if metric in ('volume_ratio','edge_fraction'):
                for label in ('better_trees','better_pairs','better_seeds'):row[label]=''
            rows.append(row)
        print(name,*np.round(result[:,:,:,q].mean((0,1,2)),6),flush=True)
    OUT.parent.mkdir(exist_ok=True,parents=True)
    with OUT.open('w',encoding='utf-8',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


if __name__=='__main__':
    main()
