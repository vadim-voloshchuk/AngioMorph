"""Local epipolar alignment of two manual silhouettes.

Two images in, no third view or case-dependent parameters.  This estimates
supported *fragments*, with no assumption that a crossing observed on either
detector is a bifurcation in 3D.  All camera-space math is binary64.
"""
import numpy as np
from numpy.linalg import norm
from scipy import ndimage as ndi

from angio import geometry as geom
from angio.xa_graph import _trace


def _arc(p):
    return np.r_[0., np.cumsum(norm(np.diff(p, axis=0), axis=1))]


def _sample(im, points):
    return ndi.map_coordinates(im, points[:, ::-1].T, order=1, mode='constant')


def _blur(p, sigma):
    q=ndi.gaussian_filter1d(p,sigma,axis=0,mode='nearest')
    q[[0,-1]]=p[[0,-1]]
    return q


def _chains(mask, scale):
    # Fill annotation pinholes only for tracing, never for the support test.
    labels,_=ndi.label(~mask)
    holes=np.bincount(labels.ravel()) < 25*scale**2
    holes[0]=False
    holes[np.unique(np.r_[labels[:,0],labels[:,-1],labels[0],labels[-1]])]=False
    edt=ndi.distance_transform_edt(np.pad(mask,1))[1:-1,1:-1]
    nodes,edges,_=_trace(mask|holes[labels])
    # Suppress short terminal skeleton spurs and remove degree-2 seams.
    # Preserve all genuine gaps. Never treat a 2D crossing as a 3D union.
    while edges:
        incidence=[[] for _ in nodes]
        for i,(u,v,p) in enumerate(edges):
            incidence[u].append(i)
            incidence[v].append(i)
        discard=set()
        for i,(u,v,p) in enumerate(edges):
            if u==v or (min(len(incidence[u]),len(incidence[v]))==1 and
                       _arc(p)[-1] < 9*scale):
                discard.add(i)
        if discard:
            edges=[e for i,e in enumerate(edges) if i not in discard]
            continue
        join=next(((k,*v) for k,v in enumerate(incidence) if len(v)==2),None)
        if not join:
            break
        m,i,j=join
        c,d,q=edges.pop(j)
        a,b,p=edges.pop(i)
        if a==m:
            a,b,p=b,a,p[::-1]
        if d==m:
            c,d,q=d,c,q[::-1]
        edges.append((a,d,np.vstack([p,q[1:]])))

    chunks=[]
    step=1.85*scale
    for _,_,p in edges:
        p=_blur(p,1.1*scale)
        s=_arc(p)
        if s[-1] < 12*scale:
            continue
        v=np.linspace(0,s[-1],1+int(np.round(s[-1]/step)))
        uv=np.column_stack([np.interp(v,s,c) for c in p.T])
        r=_sample(edt,uv)
        # A local EDT overestimates radius at a superposition or fork.
        r=ndi.median_filter(r,size=5,mode="nearest")
        r=np.minimum(r,ndi.minimum_filter1d(r,5,mode="nearest")+.7*scale)
        r[0:2]=np.minimum(r[0:2],r[2])
        r[-2:]=np.minimum(r[-2:],r[-3])
        chunks.append(np.column_stack([uv,np.maximum(.5,r-.32),np.full(len(r),len(chunks))]))
    return (np.vstack(chunks) if chunks else np.empty((0,4))),edt


def _pitch(P):
    f=P[:2,:3]-(P[:2,:3] @ P[2,:3])[:,None]*P[2,:3]
    return 1/np.mean(norm(f,axis=1))


def _local(A,B,scores):
    """Local sequence alignment on chains in one direction.

    DP transitions consume 1-3 points per view with strictly increasing
    indices in both views. The chain ids forbid jumping between branches.
    """
    na,nb=scores.shape
    h=np.zeros((na+3,nb+3))
    pred=np.zeros((na,nb),np.int8)
    h[3,3:]=np.maximum(scores[0],0)
    adjacent=B[1:,3]==B[:-1,3]
    two=B[2:,3]==B[:-2,3]
    # Trace indices are local chain samples in ordered detector coordinates.
    transitions=[(0,0),(1,1),(1,2),(2,1),(1,3),(3,1)]
    for i in range(1,na):
        if A[i-1,3]!=A[i,3]:
            h[i+3,3:]=np.maximum(scores[i],0)
            continue
        buf=np.zeros((6,nb))
        buf[1,1:]=adjacent*h[i+2,3:-1]
        buf[2,2:]=two*(h[i+2,3:-2]-.16)
        buf[4,3:]=(B[3:,3]==B[:-3,3])*(h[i+2,3:-3]-.48)
        if i>=2 and A[i-2,3]==A[i,3]:
            buf[3,1:]=adjacent*(h[i+1,3:-1]-.16)
        if i>=3 and A[i-3,3]==A[i,3]:
            buf[5,1:]=adjacent*(h[i,3:-1]-.48)
        pred[i]=np.argmax(buf,axis=0)
        h[i+3,3:]=np.maximum(0,buf.max(axis=0)+scores[i])
    h=h[3:,3:]
    # Across chain boundaries an independent local optimum can be very close.
    peaks=(h>=4.4)&(h==ndi.maximum_filter(h,size=(3,3)))
    visited=np.zeros_like(peaks)
    x,y=np.nonzero(peaks)
    for idx in np.argsort(-h[x,y],kind='stable'):
        i,j=int(x[idx]),int(y[idx])
        if visited[i,j]:
            continue
        path=[]
        while h[i,j]>0:
            path.append((i,j))
            visited[i,j]=True
            k=pred[i,j]
            if not k:
                break
            di,dj=transitions[k]
            i-=di
            j-=dj
        if len(path)>=7:
            yield np.array(path[::-1]).T


def _depth_cost(A,B,P,Q,valid):
    """Weak compactness prior only, centred on the two image clouds.

    Both clouds are centred on their own median. For each epipolar match
    evaluate the disparity relative to these medians along the approximate
    stereo baseline. This is a soft tie breaker, not a depth observation.
    """
    a,u=geom.rays(P,A[:,:2])
    b,v=geom.rays(Q,B[:,:2])
    u=(u/(u@P[2,:3])[:,None]-P[2,:3])*P[2,3]
    v=(v/(v@Q[2,:3])[:,None]-Q[2,:3])*Q[2,3]
    e=(b-a)/norm(b-a)
    da=u@e
    db=v@e
    da-=np.median(da)
    db-=np.median(db)
    sine=abs(e@(P[2,:3]-Q[2,:3]))
    spread=max(10.,.5*(np.std(da)+np.std(db)))
    jj,kk=np.nonzero(valid)
    disparity=(da[jj]-db[kk])/max(.3,sine)
    return jj,kk,.1*(disparity/(1.55*spread))**2


def _hypotheses(A,B,P,Q,px):
    F=geom.fundamental(P,Q)
    epi=geom._epi(F,A[:,:2],B[:,:2])/px
    pitch_a=_pitch(P)*P[2,3]
    pitch_b=_pitch(Q)*Q[2,3]
    # Estimate a nominal radius ratio before triangulation.
    ar=A[:,2]*pitch_a
    br=B[:,2]*pitch_b
    allowance=2.2+np.minimum(A[:,2,None],B[None,:,2])/px*.56
    ratio=np.log((ar[:,None]+.14)/(br[None,:]+.14))
    score=1.-.75*(epi/allowance)**2-1.6*ratio**2
    score[np.abs(epi)>1.65*allowance]=-1e5
    u,v,penalty=_depth_cost(A,B,P,Q,score>-2.)
    score[u,v]-=penalty
    for rev in [False,True]:
        sel=slice(None,None,-1 if rev else 1)
        for x,y in _local(A,B[sel],score[:,sel]):
            if rev:
                y=len(B)-1-y
            # A nearly epipolar trace is locally ambiguous in depth.
            span=max(np.ptp(epi[x,y[0]]),np.ptp(epi[x[0],y]))
            if span<3.:
                continue
            quality=np.mean(score[x,y])
            if quality<.45:
                continue
            weight=(.35+np.mean(np.sqrt(ar[x]*br[y])))**.58
            priority=quality*weight*len(x)**.72*min(1.,.55+span/25)
            yield priority,x,y


def _runs(ok):
    return np.flatnonzero(np.diff(np.r_[False,ok,False])).reshape(-1,2)


def _reconstruct(P,Q,A,B,px,edt_a,edt_b):
    xyz,_,err,_,_=geom.triangulate([P,Q],[A[:,:2],B[:,:2]])
    xyz=_blur(xyz,1.25)
    pa=geom.project(P,xyz)
    pb=geom.project(Q,xyz)
    da=_sample(edt_a,pa)
    db=_sample(edt_b,pb)
    r1=A[:,2]*(xyz @ P[2,:3]+P[2,3])*_pitch(P)
    r2=B[:,2]*(xyz @ Q[2,:3]+Q[2,3])*_pitch(Q)
    radius=ndi.gaussian_filter1d(.65*np.minimum(r1,r2)+.35*np.maximum(r1,r2),1.)
    ok=(da>.4)&(db>.4)&(err.max(axis=0)<(1.7*px+.25*np.minimum(A[:,2],B[:,2])))
    ok &= (np.maximum(r1,r2) < 2.4*np.minimum(r1,r2)+.15)
    # Check every subpixel interval against the native binary mask. Includes
    # pinholes provisionally filled during skeleton tracing.
    for e,p in [(edt_a,pa),(edt_b,pb)]:
        n=max(1,int(np.ceil(2*norm(np.diff(p,axis=0),axis=1).max())))
        t=np.linspace(0,1,n+1)
        sub=p[:-1,None]+np.diff(p,axis=0)[:,None]*t[None,:,None]
        hits=ndi.map_coordinates(e,sub[...,::-1].transpose(2,0,1),order=0)>0
        ok[1:] &= hits.all(axis=1)
    for i,j in _runs(ok):
        if j-i<7:
            continue
        a,b=pa[i:j],pb[i:j]
        if min(_arc(a)[-1],_arc(b)[-1])<10*px:
            continue
        pts=xyz[i:j]
        if np.max(norm(pts-pts.mean(axis=0),axis=1))>150:
            continue
        yield i,j,dict(xyz=pts,radii=radius[i:j])


def solve(a,b,P,Q):
    """Return mutually supported pieces in nominal camera units, no topology."""
    a,b=np.asarray(a,bool),np.asarray(b,bool)
    if a.ndim!=2 or b.ndim!=2:
        raise ValueError("two 2D masks required")
    if not a.any() or not b.any():
        return []
    P,Q=geom._matrix(P),geom._matrix(Q)
    if norm(np.cross(P[2,:3],Q[2,:3]))<np.sin(np.deg2rad(7)):
        return []
    scale=[max(.72,max(m.shape)/512.) for m in (a,b)]
    A,edt_a=_chains(a,scale[0])
    B,edt_b=_chains(b,scale[1])
    if min(len(A),len(B))<7:
        return []
    px=np.mean(scale)
    hypotheses=sorted(_hypotheses(A,B,P,Q,px),key=lambda q:-q[0])
    joined=[]
    used_a,used_b=np.zeros(len(A),bool),np.zeros(len(B),bool)
    for _,x,y in hypotheses:
        for start,end in _runs(~(used_a[x]|used_b[y])):
            if end-start<7:
                continue
            u,v=x[start:end],y[start:end]
            try:
                for i,j,path in _reconstruct(P,Q,A[u],B[v],px,edt_a,edt_b):
                    left,right=u[i:j],v[i:j]
                    used_a[left.min():left.max()+1]=True
                    used_b[right.min():right.max()+1]=True
                    joined.append(path)
            except (ValueError,np.linalg.LinAlgError):
                continue
    return joined
