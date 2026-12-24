"""Sparse bundle adjustment of fragmented ordered 3-D curves and a rig offset.

Only NumPy and SciPy are required. No image, archive, or filesystem access.
"""
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import spsolve
from scipy.spatial import cKDTree


def project(P,x):
    p=x@P[:,:3].T+P[:,3]
    if np.any(p[:,2]<=0):
        raise ValueError('Nonpositive depth')
    return p[:,:2]/p[:,2,None]


def directions(cameras):
    """Opposed detector shifts along observable epipolar-row normals."""
    a,b=[np.linalg.solve(P[:,:3],-P[:,3]) for P in cameras]
    e=b-a
    result=[]
    for P,s in zip(cameras,(-.5,.5)):
        axis=P[:2,:3]@e-(P[:2,:3]@P[2,:3])*(P[2,:3]@e)
        if np.linalg.norm(axis)<1e-8:
            raise ValueError('Degenerate baseline')
        result.append(s*np.array([-axis[1],axis[0]])/np.linalg.norm(axis))
    return np.array(result)


def shifted(cameras,delta):
    out=[]
    for P,d in zip(cameras,delta):
        Q=P.copy()
        Q[:2]+=d[:,None]*Q[2]
        out.append(Q)
    return out


def penalties(offsets):
    n=offsets[-1]
    d1=sparse.diags([-1.,1.],[0,1],shape=(n-1,n),format='csr')
    d2=sparse.diags([1.,-2.,1.],[0,1,2],shape=(n-2,n),format='csr')
    a,b=np.ones(n-1,bool),np.ones(n-2,bool)
    cut=offsets[1:-1]
    a[cut-1]=False
    b[cut-2]=False
    b[cut-1]=False
    d1,d2=d1[a],d2[b]
    return d1.T@d1,d2.T@d2


def refine(paths,cameras,targets,*,scale=1.,move=True,rig=True,steps=9,matched=False,
           max_rig=6.,max_move=2.5):
    """IRLS Gauss-Newton on 3-D points and one relative detector translation.

    All cameras must have a unit principal direction. Targets are two sets
    of detector centreline points. If matched=True, the targets must be in
    vertex order. This option is used only in the labelled phantom test.
    """
    if len(cameras)!=2 or len(targets)!=2 or not paths:
        raise ValueError('Two cameras, two target sets and nonempty paths required')
    offsets=np.cumsum([0]+[len(q) for q in paths])
    assert np.min(np.diff(offsets))>=3 and scale>0
    x0=np.vstack(paths).astype(float)
    n=len(x0)
    u=np.zeros_like(x0)
    tau=0.
    direction=directions(cameras)
    sets=[cKDTree(pts) for pts in targets]
    L,K=penalties(offsets)
    prior=.18*sparse.eye(n)+4.*L+17.*K
    reg=sparse.kron(prior,sparse.eye(3),format='csr')
    smooth=.24*(K@x0)
    # Anchor displacement and penalize first and second differences within
    # each path. The weak native curvature term regularizes triangulation noise.
    history=[]
    for iteration in range(steps+1):
        x=x0+u
        H=np.zeros((n,3,3))
        rhs=-prior@u-smooth
        coupling=np.zeros_like(x)
        c=.012*n
        h=-c*tau
        residual=[]
        for P,target,tree,d in zip(cameras,targets,sets,direction):
            uv=project(P,x)
            obs=uv+d*scale*tau
            near=target if matched else target[tree.query(obs,workers=1)[1]]
            r=(obs-near)/scale
            residual.append(np.linalg.norm(r,axis=1))
            w=1/np.sqrt(1.+(residual[-1]/1.65)**2)
            z=x@P[2,:3]+P[2,3]
            J=(P[None,:2,:3]-uv[:,:,None]*P[2,:3])/z[:,None,None]/scale
            H+=np.einsum('nji,njk,n->nik',J,J,w)
            rhs-=np.einsum('nji,nj,n->ni',J,r,w)
            coupling+=np.einsum('nji,j,n->ni',J,d,w)
            c+=w.sum()*(d@d)
            h-=w@(r@d)
        history.append(float(np.mean(residual)))
        if iteration==steps or not(move or rig):
            break
        if move:
            data=sparse.bsr_matrix((H,np.arange(n),np.arange(n+1)),shape=(3*n,3*n))
            A=reg+data.tocsr()
            # Eliminate the point block. The scalar Schur complement also
            # permits imposing the exact interval bound on the camera step.
            b=np.column_stack([rhs.ravel(),coupling.ravel()])
            y,z=spsolve(A.tocsc(),b,permc_spec='NATURAL').T
            c-=coupling.ravel()@z
            h-=coupling.ravel()@y
        dt=np.clip(h/max(c,1e-10),-max_rig-tau,max_rig-tau) if rig else 0.
        tau+=dt
        if move:
            u+=(y-z*dt).reshape(-1,3)
            u*=np.minimum(1.,max_move/np.maximum(np.linalg.norm(u,axis=1,keepdims=True),1.e-10))
    return dict(xyz=x0+u,offsets=offsets,shift=direction*tau*scale,tau=float(tau),
                before=history[0],after=history[-1],history=history,
                rms=float(np.sqrt((u*u).sum()/n)),max=float(np.linalg.norm(u,axis=1).max()))
