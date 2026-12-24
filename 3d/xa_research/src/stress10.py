"""Static 3D versus projected agreement on fully synthetic trees.

Only A and B affect selection. The scoring program crosses the frozen samples
with eight control-view conditions, never recarving them against that view.
"""
import os
for v in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[v]='1'
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
import json,csv,hashlib,time,gc,sys,itertools
import cv2 as cv
from skimage.morphology import skeletonize
import compact9 as cp
import spread8 as sp
from compact9 import ph,st
cv.setNumThreads(1)
cv.ocl.setUseOpenCL(False)

OUT=Path(__file__).resolve().parents[1]/'out/ten/stress'
TREES=(11027,11113,11329,11519)
SEEDS=(197,383)
PAIRS=(((-24,7),(9,-14)),((-43,-11),(29,13)))
HELD=((61,10),(-5,27))
INPUT=('clean','shift','partial','shift_partial')
CONTROL=('correct','angle','motion','angle_motion','partial','angle_partial','motion_partial','all')
METHODS=('cube16_uniform','axis','blend')
RENDERS=('native','fixed_area')
BUDGET=7000
SIDE=512
C=(SIDE-1)*.5
F=2.6*ph.D
DISK=(np.sum((np.indices((5,5))-2)**2,axis=0)<=4).astype('u1')
ELLIPSE=cv.getStructuringElement(cv.MORPH_ELLIPSE,(5,5))
MET3=('point_inside','volume_precision','volume_recall','volume_dice','thin_own','thin_072',
      'false_volume_relative','thin_to_point_u','nn_median_u','edge_fraction')
MET2=('dice','axis_f1','thin','axis_precision','coverage','false_area_relative','area_to_pps',
      'centres_to_raw_own','centres_to_raw_2px','centres_to_skeleton_2px','thin_to_raw_2px',
      'thin_count','area_precision','area_recall')
EPS=1.e-10


def digest(a):
    return hashlib.sha256(memoryview(np.ascontiguousarray(a))).hexdigest()


def write(name,obj):
    (OUT/name).write_text(json.dumps(obj,indent=2,allow_nan=False),encoding='utf-8')


def csvout(name,rows):
    with (OUT/name).open('w',encoding='utf-8',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def tree(seed):
    """Four independent curves per trunk, tapering secondaries, eight tips."""
    rng=np.random.default_rng(seed)
    pieces=[]
    mirror=(-1.)**TREES.index(seed)
    def branch(a,b,r0,r1,tip=-1):
        t=np.linspace(0,1,1001)[:,None]
        b=np.array(b)+rng.uniform(-2.2,2.2,3)
        f=1. if tip<0 else .60
        p=(1-t)*a+t*b+f*(np.sin(np.pi*t)*rng.uniform(-5.,5.,3)+
                            np.sin(2*np.pi*t)*rng.uniform(-1.6,1.6,3))
        d=np.r_[0,np.cumsum(np.linalg.norm(np.diff(p,axis=0),axis=1))]
        u=np.linspace(0,d[-1],1+int(np.ceil(d[-1]/.18)))
        points=np.stack([np.interp(u,d,v) for v in p.T],axis=1)
        radius=r0+(r1-r0)*(u/d[-1])
        fine=(tip>=0)&(u>=3)&(radius<=.90)
        missing=(tip>=0)&(u>.25*d[-1])
        pieces.append((points,radius,fine,~(missing&(tip%2==0)),~(missing&(tip%2==1))))
        return lambda q:points[round(q*(len(points)-1))]
    a=branch([4,-35,-5],[-7,35,3],2.65,1.1)
    b=branch(a(rng.uniform(.15,.23)),[-26,7,18],1.89,1.02)
    c=branch(a(rng.uniform(.34,.47)),[25,21,-14],1.84,.96)
    d=branch(a(rng.uniform(.51,.68)),[-30,21,-6],1.51,.99)
    tips=((a,.31,[21,-20,-19]),(a,.71,[16,30,18]),
          (b,.28,[-28,-19,16]),(b,.7,[-18,9,29]),
          (c,.48,[33,-5,-11]),(c,.64,[27,23,11]),
          (d,.42,[-25,3,-23]),(d,.65,[-21,29,-17]))
    for k,(arm,t,b) in enumerate(tips):
        branch(arm(t+rng.uniform(-.07,.07)),b,.88,.48,k)
    x,r,thin,in_b,in_c=(np.concatenate(s) for s in zip(*pieces))
    x[:,2]*=mirror
    x=x@ph.sensor((rng.uniform(-12,12),rng.uniform(-8,8))).T
    assert np.max(abs(x))+r.max()<ph.GRID[-1] and np.linalg.matrix_rank(x-x.mean(0))==3
    assert (in_b|in_c).all() and (thin&~in_b).any() and (thin&~in_c).any()
    return x,r,thin,in_b,in_c


def shift(m,sign):
    """Integer translation with zero fill and a conserved foreground area."""
    a=cv.warpAffine(m.astype('u1'),np.array([[1.,0.,4*sign],[0.,1.,-3*sign]]),
        m.shape[::-1],flags=cv.INTER_NEAREST,borderMode=cv.BORDER_CONSTANT).astype(bool)
    assert a.sum()==m.sum() and np.any(a!=m)
    return a


def deform(points,sign):
    """Smooth non-rigid warp in synthetic length units, only on the held truth."""
    x,y,z=points.T
    return points+sign*np.column_stack((1.65*np.sin(y/16.)+.4*z/24.,
        1.35*np.sin(x/15.),1.2*np.cos(y/20.)+.3*x/20.))


def draw(angles,masks):
    ids=ph.carve(angles,masks)
    assert len(ids)>BUDGET
    loc=ph.lattice(ids).astype('i')
    xyz=ph.GRID[loc]
    rank=st.morton(loc)
    del loc
    order=np.argsort(rank)
    cube,_=st.stratify(order,rank,16,[np.ones(len(ids))],SEEDS,k=BUDGET)
    score=cp.support(xyz,masks,list(map(cp.matrix,angles)))
    output=[]
    for seed,anchor in zip(SEEDS,cube):
        selected=cp.select(xyz,order,rank,anchor[0],score)[[0,2,3]]
        phase=np.random.default_rng(seed).random()
        pps=np.floor((np.arange(BUDGET)+phase)*float(len(ids))/BUDGET).astype(int)
        # PPS calibrates the fixed area. It is not a fourth competing method.
        output.append(ids[np.vstack((selected,pps))])
    return np.stack(output).astype('<i4')


def freeze():
    start=time.monotonic()
    predictions=np.empty((4,2,4,2,4,BUDGET),dtype='<i4')
    for i,seed in enumerate(TREES):
        x,r,_,in_b,_=tree(seed)
        for j,angles in enumerate(PAIRS):
            a=ph.silhouette(x,r,ph.sensor(angles[0]))
            b=ph.silhouette(x,r,ph.sensor(angles[1]))
            cut=ph.silhouette(x[in_b],r[in_b],ph.sensor(angles[1]))
            assert (cut<=b).all() and cut.sum()<b.sum()
            direction=(-1)**(i+j)
            variants=(b,shift(b,direction),cut,shift(cut,direction))
            for u,second in enumerate(variants):
                predictions[i,j,u]=draw(angles,[a,second])
                gc.collect()
                print('inputs',1+8*i+4*j+u,'/32',round(time.monotonic()-start,1),cp.peak(),flush=True)
    predictions.flags.writeable=False
    token=digest(predictions)
    write('freeze.json',dict(sha256=token,shape=list(predictions.shape),dtype=predictions.dtype.str,
        protocol_sha256=hashlib.sha256((OUT/'protocol.json').read_bytes()).hexdigest()))
    return predictions,token


def project(x,angle,scale=F,centre=C):
    cam=x@ph.sensor(angle).T+[0,0,ph.D]
    return cam[:,:2]*(scale/cam[:,2:])+centre,cam[:,2]


def silhouette(points,radii,angle,scale=F,n=SIDE):
    """Exact analytical cone-beam silhouette of the tapered control tree."""
    R=ph.sensor(angle)
    rays=(np.arange(n)-(n-1)*.5)/scale
    image=np.zeros((n,n),'u1')
    for (x,y,z),r in zip(points@R.T+[0.,0.,ph.D],radii):
        margin=r/(z-r)*(1.+max(abs(x),abs(y))/z)
        xy=np.array([x,y])/z
        i,j=np.searchsorted(rays,xy-margin)
        k,l=np.searchsorted(rays,xy+margin,side='right')
        assert min(i,j)>0 and max(k,l)<n
        xx=rays[None,i:k]
        yy=rays[j:l,None]
        image[j:l,i:k]|=(xx*x+yy*y+z)**2>=(x*x+y*y+z*z-r*r)*(1.+xx*xx+yy*yy)
    return image


def native(xy):
    px=np.floor(xy+.5).astype('i')
    assert px.min()>=0 and px.max()<SIDE
    image=np.zeros((SIDE,SIDE),'u1')
    image[px[:,1],px[:,0]]=1
    return cv.dilate(image,ELLIPSE)


def describe(m):
    axis=skeletonize(m>0).astype('u1')
    return m,axis,cv.dilate(axis,DISK)


def control(x,r,thin,in_c,angle,sign,kind):
    # The geometry projected as the prediction never sees these disturbances.
    R=np.array(angle,dtype=float)
    if kind&1:
        R+=sign*np.array([3.,-2.])
    if kind&2:
        x=deform(x,sign)
    present=in_c if kind&4 else np.ones(len(x),bool)
    image=silhouette(x[present],r[present],R)
    d=cv.distanceTransform(image,cv.DIST_L2,cv.DIST_MASK_PRECISE)
    m,axis,near=describe(image)
    slim=(axis&((d-.5)<=2.)).astype('u1')
    assert slim.sum()>0
    coords=np.column_stack(np.nonzero(slim))[:,::-1]
    sel=present&thin
    uv,z=project(x[sel],R)
    return m,axis,near,slim,coords,uv,r[sel]*F/z


def metrics2(pred,ref,raw_tree,skel_tree,budget):
    m,ax,near,slim,coords,uv,r=ref
    mask,bx,around=pred
    a,b=cv.countNonZero(m),cv.countNonZero(mask)
    hit=cv.countNonZero(cv.bitwise_and(m,mask))
    coverage=cv.countNonZero(cv.bitwise_and(ax,around))/cv.countNonZero(ax)
    precision=cv.countNonZero(cv.bitwise_and(bx,near))/cv.countNonZero(bx)
    thin=cv.countNonZero(cv.bitwise_and(slim,around))/cv.countNonZero(slim)
    dist=raw_tree.query(uv,workers=1)[0]
    sd=skel_tree.query(uv,workers=1)[0]
    raw=raw_tree.query(coords,workers=1)[0]
    return [2*hit/(a+b),2*coverage*precision/max(coverage+precision,1.e-12),thin,precision,coverage,
        (b-hit)/a,b/budget,np.mean(dist<=r),np.mean(dist<=2),np.mean(sd<=2),np.mean(raw<=2),
        cv.countNonZero(slim),hit/b,hit/a]


def score(pred):
    tic=time.monotonic()
    # Tree, pair, input condition, seed, method, [control, raster], metric.
    shape=(4,2,4,2,3)
    v3=np.empty(shape+(len(MET3),))
    v2=np.empty(shape+(8,2,len(MET2)))
    for i,seed in enumerate(TREES):
        x,r,thin,_,in_c=tree(seed)
        vol=ph.truth(x,r)
        true_ids=np.flatnonzero(vol)
        ref=(vol.ravel(),np.pad(vol,2).ravel(),cKDTree(ph.GRID[ph.lattice(true_ids)]),len(true_ids),x,r,thin)
        for j,angle in enumerate(HELD):
            refs=[control(x,r,thin,in_c,angle,(-1)**(i+j),h) for h in range(8)]
            for u,s in np.ndindex(4,2):
                pps=ph.GRID[ph.lattice(pred[i,j,u,s,-1])]
                budget=int(native(project(pps,angle)[0]).sum())
                for k,chosen in enumerate(pred[i,j,u,s,:3]):
                    m=ph.metrics(ref,chosen)
                    pts=ph.GRID[ph.lattice(chosen)]
                    nn=cKDTree(pts).query(pts,k=2,workers=1)[0][:,1]
                    v3[i,j,u,s,k]=[m[0],m[1],m[2],m[3],m[9],m[8],m[4]-m[2],m[11],np.median(nn),m[14]]
                    xy=project(pts,angle)[0]
                    raw_tree=cKDTree(xy)
                    pair=sp.fixed_mask(xy,SIDE,budget)
                    assert np.array_equal(pair[0],native(xy)) and pair[1].sum()==budget
                    for b,image in enumerate(pair):
                        info=describe(image)
                        skel_tree=cKDTree(np.column_stack(np.nonzero(info[1]))[:,::-1])
                        for h,item in enumerate(refs):
                            v2[i,j,u,s,k,h,b]=metrics2(info,item,raw_tree,skel_tree,budget)
            print('scored',1+2*i+j,'/8',round(time.monotonic()-tic,1),cp.peak(),flush=True)
            del refs
            gc.collect()
        del vol,true_ids,ref
        gc.collect()
    assert np.isfinite(v3).all() and np.isfinite(v2).all()
    for metric in ('centres_to_raw_own','centres_to_raw_2px','thin_to_raw_2px'):
        assert np.all(v2[...,0,MET2.index(metric)]==v2[...,1,MET2.index(metric)])
    return v3,v2


def comparisons(v3,v2):
    rows3,rows2,flips,factors=[],[],[],[]
    def stats(x,ref,names):
        delta=x-ref
        row={}
        for i,k in enumerate(names):
            d=delta[...,i].mean((1,2))
            loo=(d.sum()-d)/3
            row[k]=float(x[...,i].mean())
            row['delta_'+k]=float(d.mean())
            row['loo_min_'+k]=float(loo.min())
            row['loo_max_'+k]=float(loo.max())
        return row
    for u,name in enumerate(INPUT):
        base=v3[:,:,u,:,0]
        for k,method in enumerate(METHODS):
            a=v3[:,:,u,:,k]
            rows3.append(dict(input=name,method=method,**stats(a,base,MET3)))
            strong=(a[...,4]>base[...,4]+EPS)&(a[...,3]>base[...,3]+EPS)&(a[...,0]>base[...,0]+EPS)
            for h,label in enumerate(CONTROL):
                for b,raster in enumerate(RENDERS):
                    v=v2[:,:,u,:,k,h,b]
                    ref=v2[:,:,u,:,0,h,b]
                    key=dict(input=name,method=method,held=label,raster=raster)
                    rows2.append(dict(**key,**stats(v,ref,MET2)))
                    if k==0:continue
                    gain3=a[...,4]-base[...,4]
                    gain2=v[...,2]-ref[...,2]
                    clean=v2[:,:,u,:,k,0,b,2]-v2[:,:,u,:,0,0,b,2]
                    true_dist=v[...,7]-ref[...,7]
                    slim=v[...,10]-ref[...,10]
                    flips.append(dict(**key,trials=int(gain3.size),
                        positive3=int((gain3>EPS).sum()),strong3=int(strong.sum()),
                        thin3_up_thin2_down=int(((gain3>EPS)&(gain2<-EPS)).sum()),
                        strong3_thin2_down=int((strong&(gain2<-EPS)).sum()),
                        strong3_thin2_and_dice2_down=int((strong&(gain2<-EPS)&(v[...,0]<ref[...,0]-EPS)).sum()),
                        positive3_true2_down=int(((gain3>EPS)&(true_dist<-EPS)).sum()),
                        raw2_up_thin2_down=int(((slim>EPS)&(gain2<-EPS)).sum()),
                        clean2_up_held2_down=int(((clean>EPS)&(gain2<-EPS)).sum()),
                        clean2_down_held2_up=int(((clean<-EPS)&(gain2>EPS)).sum()),
                        delta_thin3=gain3.mean(),delta_thin2=gain2.mean(),
                        delta_thin2_vs_clean=(gain2-clean).mean(),
                        trees_thin3_up_thin2_down=int(((gain3.mean((1,2))>EPS)&(gain2.mean((1,2))<-EPS)).sum())))
    # Main effects across the balanced factorial design. Within-tree differences.
    for index,factor in enumerate(('input_shift','input_partial','held_angle','held_motion','held_partial')):
        for k,name in enumerate(METHODS):
            for b,raster in enumerate(RENDERS):
                for dim,labs in [(3,MET3),(2,MET2)]:
                    if dim==3 and (index>=2 or b):continue
                    v=v3 if dim==3 else v2[...,b,:]
                    direction=2 if index<2 else 4
                    mask=(np.arange(v.shape[2 if index<2 else 5])&(1<<(index if index<2 else index-2)))>0
                    def effect(method):
                        d=v[:,:,:,:,method]
                        return np.take(d,np.flatnonzero(mask),axis=direction)-np.take(d,np.flatnonzero(~mask),axis=direction)
                    eff=effect(k)
                    did=eff-effect(0)
                    for q,metric in enumerate(labs):
                        change=did[...,q].reshape(4,-1).mean(1)
                        loo=(change.sum()-change)/3
                        factors.append(dict(factor=factor,dimension=dim,method=name,
                            raster=('-' if dim==3 else raster),metric=metric,effect=eff[...,q].mean(),
                            effect_minus_uniform=change.mean(),loo_min=loo.min(),loo_max=loo.max()))
    csvout('volume.csv',rows3)
    csvout('summary.csv',rows2)
    csvout('switches.csv',flips)
    csvout('effects.csv',factors)
    for row in rows3:
        print(row['input'],row['method'],*[round(row[j],5) for j in ('point_inside','volume_dice','thin_own')])
    for row in rows2:
        if row['input']=='clean' and row['raster']=='native' and row['held'] in ('correct','motion','all'):
            print(row['held'],row['method'],*[round(row[j],5) for j in ('dice','thin','centres_to_raw_own')])


def test():
    cp.test()
    sp.test()
    x,r,f,_,_=tree(TREES[0])
    assert np.array_equal(ph.silhouette(x,r,ph.sensor(HELD[0])),
                          silhouette(x,r,HELD[0],ph.F,ph.SIDE))
    mask=np.zeros((32,32),bool)
    mask[12:15,10:17]=True
    assert np.array_equal(mask,shift(shift(mask,1),-1))
    assert np.max(abs(deform(x,1)+deform(x,-1)-2*x))<1.e-10
    print('Synthetic stress checks passed',flush=True)


def main():
    start=time.monotonic()
    test()
    if '--test' in sys.argv:return
    OUT.mkdir(exist_ok=True,parents=True)
    source={name:hashlib.sha256((Path(__file__).parent/name).read_bytes()).hexdigest() for name in
            ['stress10.py','compact9.py','strata8.py','radius7.py','spread8_phantom.py','spread8.py']}
    write('protocol.json',dict(trees=TREES,angles=PAIRS,held=HELD,seeds=SEEDS,methods=METHODS,
        input_conditions=INPUT,control_conditions=CONTROL,sign='(-1)**(tree_index+pair_index)',
        mask_shift_px=[4,-3],camera_shift_deg=[3,-2],cut='B even and C odd tips beyond 25 percent',
        grid=ph.N,step=ph.STEP,ball=ph.TOL,budget=BUDGET,input_width=ph.SIDE,input_f=ph.F,
        evaluation_width=SIDE,evaluation_f=F,raster=RENDERS,area='matched uniform PPS',
        metrics3=MET3,metrics2=MET2,source_sha256=source,
        primary='3D thin own radius improvement and 2D thin skeleton decrease vs cube16_uniform',
        strict='joint 3D thin, Dice and point_inside improvement and 2D thin skeleton decrease'))
    predictions,sha=freeze()
    v3,v2=score(predictions)
    assert sha==digest(predictions)
    comparisons(v3,v2)
    write('checks.json',dict(seconds=round(time.monotonic()-start,1),peak_mib=cp.peak(),
        locked_before_truth=True,unchanged=True,reference_counts_confirmed=True,
        forecasts=int(np.prod(v3.shape[:-1])),renders=2*int(np.prod(v3.shape[:-1])),
        held_comparisons=int(np.prod(v2.shape[:-1]))))


if __name__=='__main__':
    main()
