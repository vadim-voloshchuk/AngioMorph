"""Low-rank and local as-rigid-as-possible displacement fields with fixed point identities."""
import numpy as np
from scipy.spatial import cKDTree
from scipy.sparse import csr_matrix
def rankfield(v,quality,r):
    n=len(v);w=np.asarray(quality,dtype=float);w=w/w.sum()
    mean=np.einsum('t,tij->ij',w,v)
    x=(v-mean).reshape(n,-1)
    y=x*np.sqrt(w[:,None])
    _,V=np.linalg.eigh(y@y.T);B=V[:,-r:]
    return mean+(B@((B.T@y))/np.sqrt(w[:,None])).reshape(v.shape)
def graph(x):
    d,j=cKDTree(x).query(x,k=13)
    # Downweight long cross-tube edges. Node rotations are solved by polar decomposition.
    j=j[:,1:];d=d[:,1:]
    w=np.exp(-.5*(d/2.5)**2)
    w/=w.sum(axis=1,keepdims=True)+1e-10
    i=np.repeat(np.arange(len(x)),j.shape[1])
    W=csr_matrix((w.ravel(),(i,j.ravel())),shape=(len(x),len(x)))
    W=(W+W.T)*.5
    i,j=W.nonzero()
    val=np.asarray(W[i,j]).reshape(-1)
    return W,i,j,val
def relax(x,v,g,strength=3.0,loops=2):
    W,i,j,w=g
    deg=W.sum(axis=1).A
    a=x[i]-x[j]
    y=x+v
    for n in range(loops):
        b=y[i]-y[j]
        S=np.stack([np.bincount(i,w*a[:,k]*b[:,l],minlength=len(x)) for k in range(3) for l in range(3)],axis=1).reshape(-1,3,3)
        U,_,V=np.linalg.svd(S)
        det=np.linalg.det(U@V)
        U[:,:,2]*=np.where(det<0,-1.,1.)[:,None]
        R=U@V
        target=np.einsum('ei,eij->ej',a,(R[i]+R[j])*.5)
        rhs=v+strength*np.stack([np.bincount(i,w*z,minlength=len(x)) for z in (target-a).T],axis=1)
        d=y-x
        for _ in range(12):d=(rhs+strength*(W@d))/(1+strength*deg)
        y=x+d
    return y-x
def fields(x,v,c,quality):
    low=rankfield(v,quality,2)
    # Keep the canonical position fixed by subtracting the temporal DC mode.
    center=lambda a:a-a.mean(axis=0)
    shape=lambda a:a-np.median(a,axis=1,keepdims=True)
    g=graph(x)
    ar=np.stack([relax(x,d,g) for d in c])
    s=center(ar)
    out=dict(rank1=rankfield(v,quality,1),rank2=low,rank2_ac=center(low),arap=ar,arap_ac=s,arap_shape=shape(s),arap_half=.5*s)
    _,i,j,w=g
    a=np.linalg.norm(x[i]-x[j],axis=1)
    def strain(t):
        y=x+t
        return float(np.mean([np.average(abs(np.linalg.norm(Y[i]-Y[j],axis=1)-a),weights=w) for Y in y]))
    return out,dict(before=strain(c),after=strain(ar))
def test():
    rng=np.random.default_rng(92);x=rng.normal(size=(90,3))
    r=np.array([[.8,-.6,0.],[.6,.8,0.],[0,0,1.]])
    u=x@r+3-x
    g=graph(x)
    err=float(np.abs(relax(x,u,g)-u).max())
    assert err<1e-8
    t=np.arange(12)*np.pi/6.
    y=u[None]*np.sin(t[:,None,None])+x[None]*np.cos(t[:,None,None])
    assert abs(rankfield(y,np.ones(12),2)-y).max()<1.e-6
    y0=y+rng.normal(0,.35,y.shape)
    out,info=fields(x,y0,y0,np.ones(12))
    assert info['after']<info['before']
    return dict(rigid=err,**info)
def main():
    import challenger as h
    dst=h.ROOT/'out/rigidgraph';dst.mkdir(parents=True,exist_ok=True)
    h.rot.lock(dst/'protocol.json',dict(test=test(),sha=h.rot.sha(h.Path(__file__)),metric=h.rot.sha(h.Path(h.__file__)),scope='all frozen fits, no held masks'))
    fits={}
    for q in h.FOLDS:
        a=h.inp(q)
        y,info=fields(a['xyz'],a['local'],a['cardiac'],a['quality'])
        fits[h.K(q)]=h.save(dst,q,y,info)
        print(len(fits),h.rot.peak_mb(),flush=True)
    h.seal(dst,fits)
    h.assess(dst)
if __name__=='__main__':main()
