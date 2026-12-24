"""Differentiable projection and periodic 3-D displacement from two mask sequences.
All coordinates are in the input camera convention. This is a research approximation.
"""
import numpy as np
from scipy.spatial import cKDTree
from scipy import sparse
import cv2 as cv
cv.setNumThreads(1)
def project(P,x):
    y=x@P[:,:3].T+P[:,3]
    assert np.min(y[:,2])>0
    return y[:,:2]/y[:,2,None]
def jacobian(P,x):
    y=x@P[:,:3].T+P[:,3]
    return (P[None,:2,:3]-project(P,x)[:,:,None]*P[None,2:,:3])/y[:,2,None,None]
def smooth_op(x):
    d,j=cKDTree(x).query(x,k=min(18,len(x)))
    w=np.exp(-.5*(d/3.5)**2)
    w/=w.sum(axis=1,keepdims=True)
    return sparse.csr_matrix((w.ravel(),(np.repeat(np.arange(len(x)),j.shape[1]),j.ravel())),shape=(len(x),len(x)))
def lift(x,Ps,flow,weights,op=None):
    J=np.stack([jacobian(P,x) for P in Ps],axis=1)
    mat=J.reshape(len(x),-1,3)
    w=np.repeat(weights.T,2,axis=1)[:,:,None]
    b=flow.transpose(1,0,2).reshape(len(x),-1,1)
    a=mat.transpose(0,2,1)@(w*mat)
    prior=.0035*np.trace(a,axis1=1,axis2=2)+.02
    y=mat.transpose(0,2,1)@(w*b)
    dx=np.linalg.solve(a+prior[:,None,None]*np.eye(3),y)[:,:,0]
    dx*=np.minimum(1,18/np.maximum(np.linalg.norm(dx,axis=1),1.e-6))[:,None]
    if op is not None:
        for i in range(4):dx=.21*dx+.79*(op@dx)
    return dx
def template(m,side):
    im=cv.resize(m.astype('f'),(side,side),interpolation=cv.INTER_AREA)
    t=cv.GaussianBlur(im,(0,0),1.)*.65+cv.GaussianBlur(im,(0,0),4.)*.35
    return np.uint8(np.clip(t*271,0,255))
def motion2d(xy,m,m0,d,side=224):
    """Align the target by its global displacement before estimating residual flow."""
    ratio=side/len(m0)
    a=template(m0,side)
    b=cv.warpAffine(template(m,side),np.array([[1.,0.,-d[0]*ratio],[0.,1.,-d[1]*ratio]]),(side,side))
    def flow(img,ref):
        return cv.calcOpticalFlowFarneback(img,ref,None,.5,4,19,5,7,1.4,0)
    def sample(f,p):return cv.remap(f,p[:,None,:].astype('f'),None,cv.INTER_LINEAR)[:,0]
    p=(xy+.5)*ratio-.5
    delta=sample(flow(a,b),p)
    rev=sample(flow(b,a),p+delta)
    err=np.linalg.norm(delta+rev,axis=1)
    confidence=.08+.92*np.sqrt(sample(b,p+delta)/255.)/(1+(err/1.5)**2)
    return d+delta/ratio,confidence
def periodic(dx,quality,order=2):
    k=len(dx);u=np.arange(k)[:,None]*2*np.pi/k*np.arange(1,order+1)
    B=np.c_[np.ones(k),np.cos(u),np.sin(u)]
    W=B.T*quality
    D=np.diag(np.tile(np.arange(1,order+1),2)**4*.015)
    A=W@B;A[1:,1:]+=D
    result=B@np.linalg.solve(A,W@dx.reshape(k,-1))
    return result.reshape(dx.shape)
def reconstruct(x,Ps,masks,base,global_shift,slow,quality):
    """Use one row per point across all phases; no matching between independent clouds."""
    op=smooth_op(x);p=np.array([project(P,x) for P in Ps])
    out={m:[] for m in ['global','local','separated']}
    for t,ms in enumerate(masks):
        d=global_shift[t]
        f,w=map(np.asarray,zip(*(motion2d(z,m,m0,dd) for z,m,m0,dd in zip(p,ms,base,d))))
        out['global'].append(lift(x,Ps,np.repeat(d[:,None,:],len(x),axis=1),np.ones_like(w)))
        out['local'].append(lift(x,Ps,f,w,op))
        out['separated'].append(lift(x,Ps,f-slow[t,:,None,:],w,op))
    U={k:np.asarray(dx) for k,dx in out.items()}
    U['periodic']=periodic(U['local'],quality)
    U['cardiac']=periodic(U['separated'],quality)
    U['static']=np.zeros_like(U['local'])
    del U['separated']
    return U
def test():
    rng=np.random.default_rng(108)
    x=rng.uniform(-10,10,(200,3));P=np.array([[400.,0.,128.,12800.],[0,400.,128.,12800],[0.,0.,1.,100.]])
    Q=P.copy();Q[:,:3]=P[:,:3]@np.array([[.6,0,.8],[0,1,0],[-.8,0,.6]])
    u=np.arange(12)*np.pi/6
    dx=np.stack([np.column_stack([np.ones(len(x))*np.cos(k)*1.6,np.sin(2*k)*x[:,2]/8,np.sin(k)*x[:,0]/7]) for k in u])
    y=[]
    for d in dx:
        v=np.array([project(A,x+d)-project(A,x) for A in [P,Q]])
        y.append(lift(x,[P,Q],v+rng.normal(0,.35,v.shape),np.ones((2,len(x)))))
    y=np.array(y)
    def error(q):return float(np.sqrt(np.mean(np.sum((dx-q)**2,axis=2))))
    results=dict(static=error(0),triangulated=error(y),harmonic=error(periodic(y,np.ones(12))))
    assert results['harmonic']<results['triangulated']<results['static']
    return results
if __name__=='__main__':print(test())
