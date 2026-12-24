"""Separate cyclic and slow image translations, with no physiological labels.
Positions are unidentifiable up to a constant; both components have zero temporal mean.
"""
import numpy as np
def basis(phase,order):
    t=phase[:,None]*(np.arange(order)+1)[None,:]*2*np.pi
    return np.column_stack((np.sin(t),np.cos(t)))
def centered(x):
    return x-x.mean(axis=0)
def split(t,u,delta,weight,links,mode='joint',order=3):
    """IRLS on adjacent displacements and phase-corrected whole-beat links.
    links columns are start, end, dx, dy, weight. All units in the same 2-D system.
    """
    t=np.asarray(t);u=np.asarray(u);n=len(t)
    if mode not in ('slow','pulse','joint','wave'):raise ValueError(mode)
    assert np.all(np.diff(t)>0) and np.all(np.diff(u)>0)
    B=centered(basis(u,order))
    if mode=='wave':
        S=centered(np.c_[t,basis(t*.26,1)])
        prior=np.diag([.035,.035,.035])
    else:
        knots=np.linspace(t[0],t[-1],max(3,int(np.ceil(np.ptp(u)))+1))
        S=centered(np.maximum(0,1-abs(t[:,None]-knots)/(knots[1]-knots[0])))
        diff=np.diff(np.eye(S.shape[1]),axis=0)
        dd=np.diff(diff,axis=0)
        prior=.038*diff.T@diff+.22*dd.T@dd
    A=np.diff(np.c_[S,B],axis=0)
    Y=delta.copy()
    w=np.clip(weight,.03,1.)
    if len(links):
        a,b=links[:,:2].astype(int).T
        A=np.vstack([A,np.c_[S[b]-S[a],np.zeros((len(a),B.shape[1]))]])
        Y=np.vstack([Y,links[:,2:4]])
        w=np.r_[w,2.4*np.clip(links[:,4],0,1)]
    m=S.shape[1]
    if mode=='slow':A[:,m:]=0
    if mode=='pulse':A[:,:m]=0
    reg=np.eye(A.shape[1])*1.e-6
    reg[:m,:m]+=prior
    reg[m:,m:]+=np.diag(np.tile(.025*np.arange(1,order+1)**2,2))
    wr=w.copy()
    for _ in range(7):
        c=np.linalg.solve((A.T*wr)@A+reg,(A.T*wr)@Y)
        err=np.linalg.norm(A@c-Y,axis=1)
        wr=w/np.sqrt(1+(err/1.65)**2)
    return S@c[:m],B@c[m:]
def simulate():
    rng=np.random.default_rng(42)
    t=np.arange(82)/15;u=t*1.25
    slow=centered(np.c_[6*np.sin(t*2*np.pi*.26),3*np.cos(t*2*np.pi*.26)])
    periodic=centered(np.c_[4*np.cos(2*np.pi*u),-3*np.sin(2*np.pi*u)+1.4*np.cos(4*np.pi*u)])
    truth=slow+periodic
    delta=np.diff(truth,axis=0)+rng.normal(0,.15,(len(t)-1,2))
    delta[7::19]+=5.
    edges=np.array([[i,i+12,*list(slow[i+12]-slow[i]+rng.normal(0,.2,2)),.6] for i in range(len(t)-12)])
    def rmse(x):return float(np.sqrt(np.mean(np.sum(x*x,axis=1))))
    results={}
    for mode in ('pulse','slow','wave','joint'):
        a,b=split(t,u,delta,np.ones(len(delta)),edges,mode)
        results[mode]=dict(slow=rmse(a-slow),periodic=rmse(b-periodic),total=rmse(a+b-truth))
    assert results['wave']['total']<.35 and results['joint']['total']<results['slow']['total']
    return results
if __name__=='__main__':print(simulate())
