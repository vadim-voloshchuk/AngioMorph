"""Epipolar support test. No frames, held views, or reference shapes in estimate().

The 1D profile is indexed by planes through the source baseline, expressed
in native B pixels at the detector centre.  A relative translation is put
entirely on B as a gauge choice.  The central tangent is fixed to zero, not
estimated.  Under perspective this is a local ambiguity: lines can fan out.
The two extrema of a complete silhouette must represent the same two planes.
When visibility changes, a smoothed profile offers weak secondary evidence.
Run --phantom for the synthetic subset only. Real tests are incremental
response to injected translations; baseline truth is unknown.
All distances are in native pixels. "edge_gap" measures disagreement of
the extremal-plane estimates. "edge_ok" flags disagreements within 1% of
the detector height for diagnosis only. "at_limit" indicates saturation
of the lag search at 80/512 of the frame. Neither changes the estimator.
The normal target in incremental rows uses the rounded integer offset's
actual projection. Tangent tests intentionally leave that component out.
"""
from pathlib import Path
import os
for k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[k]='1'
import hashlib, csv, json, sys
import cv2 as cv
import numpy as np
from scipy.ndimage import gaussian_filter1d
cv.setNumThreads(1)
cv.ocl.setUseOpenCL(False)
D=Path(__file__).resolve().parents[1]/'out/six'


def unit(v):
    norm=np.linalg.norm(v)
    if norm<1e-10:
        raise ValueError('Degenerate source geometry')
    return v/norm


def geometry(P, shape):
    a,b=[np.linalg.solve(M[:,:3],-M[:,3]) for M in P]
    axis=unit(b-a)
    z=sum(unit(m[2,:3]) for m in P)
    z=unit(z-axis*(axis@z))
    # For any common 3D point, baseline translations cancel in both rows.
    R=np.stack([np.cross(z,axis),z])
    H=R @ np.linalg.inv(P[:,:,:3])
    center=np.r_[(np.array(shape[::-1])-1.)/2.,1.]
    s,t=H[1]@center
    g=(H[1,0,:2]-s/t*H[1,1,:2])/t
    H[:,0]/=np.linalg.norm(g)
    return H,unit(g)


def rows(h,m):
    y,x=np.nonzero(m)
    if not len(x):
        raise ValueError('Empty silhouette')
    u,v=h@np.stack([x,y,np.ones_like(x)])
    if v.min()<=0:
        raise ValueError('Support across the rectification horizon')
    # Jacobian of the pinhole rectification, constant normalisation cancels.
    return u/v,(np.median(v)/v)**3


def estimate(P,masks):
    """Return observed signed displacement, normal and diagnostics in B pixels."""
    H,n=geometry(np.asarray(P,float),masks[1].shape)
    (a,wa),(b,wb)=[rows(h,m) for h,m in zip(H,masks)]
    scale=masks[1].shape[0]/512.
    # B - d*n is tangent to the two planes defining the extent of A.
    lines=H[1,0]-np.array([a.min(),a.max()])[:,None]*H[1,1]
    y,x=np.nonzero(masks[1])
    denominator=lines[:,:2]@n
    if denominator.min()<=1.e-10:
        raise ValueError('Epipolar pencil reverses on image support')
    distances=(lines@np.stack([x,y,np.ones_like(x)]))/denominator[:,None]
    edge=np.array([distances[0].min(),distances[1].max()])
    # Linear splatting, then compare smoothed area and band-pass structure.
    lo=min(a.min(),b.min())
    length=int(np.ceil((max(a.max(),b.max())-lo)/scale))+128
    if length>10000:
        raise ValueError('Ill-conditioned epipolar range')
    def profile(u,w):
        t=(u-lo)/scale+63
        i=t.astype(int)
        h=np.bincount(i,w*(1+i-t),length)+np.bincount(i+1,w*(t-i),length)
        s=gaussian_filter1d(h,3.)
        low=gaussian_filter1d(h,12.)
        return unit(np.sqrt(s)),unit(s-low)
    fa=profile(a,wa)
    fb=profile(b,wb)
    lag=np.arange(-80,81)
    score=sum(c*np.correlate(y,x,'full')[lag+length-1]
              for x,y,c in zip(fa,fb,[.75,.25]))
    # When both boundaries agree, their common shift dominates. If one
    # boundary is clipped, a bounded loss lets a single edge agree instead.
    diff=lag[:,None]-edge[None,:]/scale
    score+=.28*np.exp(-.5*(diff/4.)**2).sum(1)
    k=score.argmax()
    p=0.
    if 0<k<len(lag)-1:
        left,mid,right=score[k-1:k+2]
        p=.5*(right-left)/max(1e-12,2*mid-right-left)
    d=(lag[k]+p)*scale
    return d,n,abs(edge[0]-edge[1]),edge.mean()


def move(m,offset):
    M=np.column_stack([np.eye(2),np.asarray(offset)])
    return cv.warpAffine(m.astype('u1'),M,m.shape[::-1],flags=cv.INTER_NEAREST)>0


# Pure CPU reference from dc6_fit, kept here to avoid importing CUDA.
def uv(P,x):
    y=x@P[:,:3].T+P[:,3]
    assert np.min(y[:,2])>0
    return y[:,:2]/y[:,2:]
def coords(ids,side,pitch,o):
    return (np.stack([ids//(side**k)%side for k in range(3)],-1)+.5-.5*side)*pitch+o
def visual(P,masks,o,n,pitch):
    mask=np.empty(n**3,bool)
    for start in range(0,n**3,128**2*4):
        ids=np.arange(start,min(start+128**2*4,n**3))
        x=coords(ids,n,pitch,o)
        good=np.ones(len(ids),bool)
        for Q,m in zip(P,masks):
            q=np.floor(uv(Q,x)+.5).astype('i')
            hit=((q>=0)&(q<len(m))).all(1)
            i,j=q.clip(0,len(m)-1).T
            good&=hit&m[j,i]
        mask[start:start+len(ids)]=good
    return mask.reshape((n,)*3)
def synthetic(angle):
    # Independent analytic centre paths, fine tube projections rasterised in 2D.
    n=128
    p=np.linspace(0,1,160)
    curves=[]
    def add(x,y,z,r0,r1):
        curves.append((np.stack([x,y,z],1),r0+(r1-r0)*p))
    add(5*np.sin(2*np.pi*p),97*p-48,11*np.sin(np.pi*p),3.1,1.9)
    for j in range(5):
        c=curves[0][0][34+20*j]
        sign=(-1)**j
        x=sign*42*p+3*np.sin(6*p)
        y=p*(26-j)
        z=12*np.sin(p*(3+j))+(-1)**(j//2)*p*19
        add(c[0]+x,c[1]+y,c[2]+z,1.94,.94)
        b=curves[-1][0][72]
        add(b[0]+sign*p*13,b[1]+p*24,b[2]+6*np.sin(p*4),1.24,.82)
    masks=[];cams=[]
    for a in (-angle/2,angle/2):
        c=np.cos(np.deg2rad(a));s=np.sin(np.deg2rad(a))
        P=np.array([[1310,0,255.5],[0,1310,255.5],[0,0,1.]])@np.column_stack([np.array([[c,0,s],[0,1.,0],[-s,0,c]]),[0,0,412]])
        cams.append(P)
        m=np.zeros((512,512),'u1')
        for x,r in curves:
            pts=uv(P,x)
            radius=1310*r/(x@P[2,:3]+P[2,3])
            for point,size in zip(pts,radius):cv.circle(m,tuple(np.rint(point).astype(int)),int(round(size)),1,-1)
        masks.append(m>0)
    centers=np.vstack([x for x,r in curves]);rad=np.concatenate([r for x,r in curves])
    a=np.zeros((128,)*3,bool)
    delta=np.indices((9,)*3).reshape(3,-1).T-4
    for x,r in zip(centers,rad):
        g=np.rint(x+63.5).astype(int)+delta
        g=g[((g-63.5-x)**2).sum(1)<=r**2]
        a[tuple(g[:,::-1].T)]=1
    return dict(P=np.stack(cams),masks=np.stack(masks),center=np.zeros(3),size=n,truth=a)
def overlaps(a,b):
    return float(2*(a&b).sum()/(a.sum()+b.sum()))
def evaluate(P,m,delta,base=0.,ref=None):
    moved=(m[0],move(m[1],delta))
    d,n,gap,mid=estimate(P,moved)
    expected=delta@n
    err=d-base-expected
    tangent=delta@np.array([-n[1],n[0]])
    r=dict(normal_target_abs=abs(expected),normal_estimate_abs=abs(d-base),
           normal_mae=abs(err),signed_error=err,edge_gap=gap,
           edge_ok=float(gap<=.01*len(m[1])),at_limit=float(abs(d)>=80*len(m[1])/512),
           tangent_unresolved_abs=abs(tangent),full_mae=np.linalg.norm(delta),
           corrected_full_mae=np.hypot(err,tangent),
           worsened_1px=float(abs(err)>abs(expected)+1),within_2px=float(abs(err)<=2))
    if ref is not None:
        Q=P.copy()
        Q[1,:2]+=d*n[:,None]*Q[1,2]
        for name,cameras in [('before',P),('normal',Q)]:
            v=visual(cameras,moved,ref['center'],128,1.)
            r['hull_dice_'+name]=overlaps(v,ref['truth'])
        r['hull_delta']=r['hull_dice_normal']-r['hull_dice_before']
    return r


def phantom():
    for angle in [28,55]:
        x=synthetic(angle)
        for t in (0,4,12,-4,-12):
            yield 'stress_%d_%+d'%(angle,t),evaluate(x['P'],x['masks'],np.array([-t,t]),ref=x)
        yield 'tangent_%d'%angle,evaluate(x['P'],x['masks'],np.array([12,0]),ref=x)
        yield 'normal_%d'%angle,evaluate(x['P'],x['masks'],np.array([0,12]),ref=x)


def branches(rng):
    # Independent random trees. Different SID, roll, baseline, thickness,
    # attachment points, orientation and visibility of the branches.
    from scipy.spatial.transform import Rotation
    p=np.linspace(0,1,100)
    trunk=np.stack([rng.uniform(-1,1)*18*np.sin(p*4),95*p-47,
                    rng.uniform(-1,1)*24*np.cos(p*3)],1)
    tree=[trunk]
    for j in range(10):
        c=trunk[rng.integers(10,83)]
        vec=rng.uniform(-42,42,3)
        tree.append(c+p[:,None]*vec+np.sin(p*np.pi)[:,None]*rng.uniform(-9,9,3))
    obj=Rotation.random(random_state=rng).as_matrix()
    points=np.vstack(tree)@obj
    angle=rng.uniform(13,80)
    P=[];full=[];partial=[]
    for i,angle0 in enumerate([-.5*angle,.5*angle]):
        R=Rotation.from_euler('yz',[angle0,rng.uniform(-180,180)],degrees=True).as_matrix()
        f=rng.uniform(1000,1300)
        K=np.array([[f,0,255.5],[0,f,255.5],[0,0,1.]])
        Q=K@np.column_stack([R,[0,0,rng.uniform(410,485)]])
        P.append(Q)
        m=np.zeros((512,512),'u1')
        pts=np.rint(uv(Q,points)).astype('i').reshape(len(tree),-1,2)
        for j,xy in enumerate(pts):
            cv.polylines(m,[xy],False,1,13 if j==0 else 6)
            if j==5:partial.append(m.copy()>0)
        full.append(m>0)
    return np.array(P),full,partial


def controls():
    rng=np.random.default_rng(69279)
    for k in range(96):
        P,m,partial=branches(rng)
        delta=rng.integers(-20,21,2)
        yield 'random_full',evaluate(P,m,delta)
        cuts=m.copy()
        cuts[k%2]=partial[k%2]
        yield 'random_missing_branches',evaluate(P,cuts,delta)
        clipped=m.copy()
        h,n=geometry(P,m[1].shape)
        q,_=rows(h[k%2],m[k%2])
        modified=m[k%2].copy()
        modified[modified]=q>np.quantile(q,.18)
        clipped[k%2]=modified
        yield 'random_one_end_missing',evaluate(P,clipped,delta)
        # Restrict the two masks to different sections of the same tree.
        truncated=[]
        for i in [0,1]:
            q,_=rows(h[i],m[i])
            r=m[i].copy()
            r[r]=(q<np.quantile(q,.75)) if i else (q>np.quantile(q,.25))
            truncated.append(r)
        yield 'random_opposite_ends_missing',evaluate(P,truncated,delta)


def incremental():
    folder=D/'pairs'
    locked=json.loads((folder/'freeze.json').read_bytes())
    assert len(locked)==16
    for key,sha in locked.items():
        path=folder/(key+'.npz')
        assert hashlib.sha256(path.read_bytes()).hexdigest()==sha
        with np.load(path,allow_pickle=False) as x:
            P,m=x['P'],x['masks']
        # Keep the native rectangle. Report edge losses from perturbations.
        base,n,gap,mid=estimate(P,m)
        yield 'pair_unknown_baseline',dict(normal_estimate_abs=abs(base),edge_gap=gap,
             edge_ok=float(gap<=.01*len(m[1])),at_limit=float(abs(base)>=80*len(m[1])/512))
        tangent=np.array([-n[1],n[0]])
        for direction,v in [('normal',n),('tangent',tangent)]:
            for t in (-12,-4,4,12):
                delta=np.rint(t*v).astype(int)
                r=evaluate(P,m,delta,base)
                r['clipped_fraction']=1.-move(m[1],delta).sum()/m[1].sum()
                yield 'pair_increment_%s_%02d'%(direction,abs(t)),r


def test():
    # Rectified parallel cameras: tangent shift leaves both epipolar
    # profiles invariant, yet the 3D depth can be arbitrarily different.
    P=np.array([[[500.,0,127.5,tx],[0,500,127.5,0],[0,0,1,0]]
                for tx in [0.,-5000.]])
    m=np.zeros((256,256),'u1')
    cv.line(m,(41,55),(150,145),1,7)
    for shift in (-11,0,9):
        d,n,*_=estimate(P,[m,move(m,(19,shift))])
        assert np.allclose(n*d,[0,shift],atol=.01)
    x=np.array([[.2,.3,100],[.3,.7,180]])
    z=x/(1.-10*x[:,2:]/5000)
    assert np.allclose(uv(P[0],x),uv(P[0],z))
    assert np.allclose(uv(P[1],z)-uv(P[1],x),[10,0])


def main():
    test()
    groups={}
    seq=[phantom(),controls()]
    if '--phantom' not in sys.argv:seq.append(incremental())
    for batch in seq:
        for label,r in batch:
            groups.setdefault(label,[]).append(r)
    results=[]
    for label,rr in groups.items():
        row=dict(group=label,n=len(rr))
        for key in rr[0]:
            values=[r[key] for r in rr]
            row[key]=np.mean(values)
            if key=='normal_mae':row['normal_abs_p90']=np.quantile(values,.9)
        results.append(row)
    path=D/'calibration'/('offset_phantom.csv' if '--phantom' in sys.argv else 'offset.csv')
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('w',newline='',encoding='ascii') as f:
        writer=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in results for k in r)))
        writer.writeheader()
        writer.writerows(results)
    for r in results:
        print(r['group'],r['n'],*[round(r[k],4) for k in (
            'normal_target_abs','normal_estimate_abs','normal_mae','normal_abs_p90',
            'hull_dice_before','hull_dice_normal') if k in r])


if __name__=='__main__':main()

