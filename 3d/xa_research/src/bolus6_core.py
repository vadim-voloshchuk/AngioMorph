"""Transport in cumulative displaced volume on a directed bifurcation.

Portable numerical core. NumPy only. Frame units and arbitrary concentration.
"""
import math
import numpy as np


def forward(x,q,volumes,split,stages=(3,5,4),steps=60):
    """Finite-volume train of well-mixed cells and one conservative split.

    The terminal fluxes plus the change in all stored mass must equal the
    inlet integral even if a bolus remains inside at the end of observation.
    """
    x=np.asarray(x,float);q=np.broadcast_to(q,x.shape).astype(float)
    frac=np.array([1.,split,1.-split])
    V=np.asarray(volumes,float)
    if (x.ndim!=1 or not np.isfinite(x).all() or np.any(x<0) or not np.isfinite(q).all()
       or V.shape!=(3,) or not np.isfinite(V).all() or np.any(V<=0) or np.any(q<=0)
       or not 0<split<1 or int(steps)!=steps or steps<1
       or len(stages)!=3 or any(int(m)!=m or m<1 for m in stages)):
        raise ValueError('Invalid circulating volume, split or flux')
    cell_v=np.repeat(V/np.array(stages),stages)
    factor=np.repeat(frac,stages)/cell_v/steps
    if factor.max()*q.max()>1:raise ValueError('Time step exceeds upwind stability limit')
    end=np.cumsum(stages)-1
    prev=np.arange(len(cell_v))-1
    prev[end[1]+1]=end[0]
    c=np.zeros(len(cell_v));traces=np.empty((len(x),3))
    incoming=0.;outgoing=np.zeros(2);max_error=0.
    for j,(a,b) in enumerate(zip(x,q)):
        last=np.zeros(3)
        for _ in range(steps):
            last+=c[end]
            start=c[prev];start[0]=a
            c+=b*factor*(start-c)
        traces[j]=last/steps
        incoming+=a*b
        outgoing+=traces[j,1:]*frac[1:]*b
        max_error=max(max_error,abs(incoming-outgoing.sum()-cell_v@c))
    return traces,dict(max_error=float(max_error),mass_in=float(incoming),
                       mass_out=float(outgoing.sum()),stored=float(cell_v@c))


def filled(x,gap=2):
    out=np.asarray(x,float).copy()
    idx=np.flatnonzero(np.isfinite(out))
    for i,j in zip(idx[:-1],idx[1:]):
        if 1<j-i<=gap+1:out[i:j+1]=np.linspace(out[i],out[j],j-i+1)
    return out


def window(x,horizon,sign=1,gap=2):
    if sign not in (-1,1):raise ValueError('Unknown direction')
    xx=filled(x,gap)
    idx=np.arange(len(xx))[:,None]-sign*np.arange(horizon+1)
    return np.where((idx>=0)&(idx<len(xx)),xx[idx.clip(0,len(xx)-1)],np.nan)


def pulse(phase,amplitude=.4):
    u=2*np.pi*np.asarray(phase,float)
    return np.column_stack((np.ones(len(u)),1+amplitude*np.cos(u),
               1-amplitude*np.cos(u),1+amplitude*np.sin(u),1-amplitude*np.sin(u)))


def kernel(q,tau,k,horizon,sign=1):
    """Normalized Erlang bin masses in the integral of a positive flow.

    Columns correspond to hypotheses. The right edge of each sample's bin
    is at half its instantaneous displaced volume beyond its centre.
    """
    q=np.asarray(q,float);tau=np.asarray(tau,float).ravel()
    if q.ndim==1:q=q[:,None]
    if np.any(q<=0) or np.any(tau<=0) or not np.isfinite(q).all() or not np.isfinite(tau).all():
        raise ValueError('Expected positive rates and transit volumes')
    if q.shape[1] not in (1,len(tau)):raise ValueError('Hypothesis mismatch')
    j=np.arange(len(q))[:,None]-sign*np.arange(horizon+1)
    rates=q[j.clip(0,len(q)-1)]
    end=rates.cumsum(1)-.5*rates[:,0:1]
    z=end*k/tau[None,None,:]
    surv=np.exp(-z)*sum(z**i/math.factorial(i) for i in range(k))
    weights=np.maximum(0.,-np.diff(surv,axis=1,prepend=1.))
    return weights/weights.sum(1,keepdims=True)


def bank(x,phase,h=5,sign=1,gap=2):
    """Candidate mean residence times, temporal dispersion and flow modulation."""
    data=window(x,h,sign,gap)
    rates=pulse(phase)
    taus=np.arange(.5,min(h+.1,4.1),.5)
    tau=np.tile(taus,5); idx=np.repeat(np.arange(5),len(taus))
    parts=[]
    for shape in (2,6):
        w=kernel(rates[:,idx],tau,shape,h,sign)
        parts.append(np.einsum('nt,ntp->np',data,w))
    signals=np.column_stack([data[:,0],*parts])
    times=np.r_[0.,tau,tau]
    clocks=np.r_[0,idx,idx]
    # Reserve mass for no transport and for stationary flow.
    prior=np.exp(-times/2.5)*np.where(clocks==0,1.,.25)
    prior[0]=prior[1:].sum()*.5
    signals[~np.isfinite(data).all(1)]=np.nan
    return signals,times,clocks,prior/prior.sum()


def covariance(phase,motion,kind='all'):
    """Conditional covariance for a stochastic residual about a transported mean."""
    t=np.arange(len(phase))
    d=np.abs(t[:,None]-t[None,:])
    C=.70*np.exp(-d/3.3)+.45*np.exp(-d/14.)+.11*np.eye(len(t))
    if kind in ('all','cardiac'):
        phi=2*np.pi*np.asarray(phase)
        C+=.35*np.cos(phi[:,None]-phi[None,:])*np.exp(-d/30.)
        C+=.10*np.cos(2*(phi[:,None]-phi[None,:]))*np.exp(-d/14.)
    if kind in ('all','drift'):
        m=np.asarray(motion,float)
        assert np.isfinite(m).all()
        z=np.clip((m-m.mean(0))/np.maximum(m.std(0),[3.,3.,5.]),-2.,2.)
        C+=.085*(z@z.T)
    return C


def fit(S,y,fit_ix,test_ix,C=None):
    """Profile additive offset and nonnegative gain against each input model."""
    i=np.asarray(fit_ix,int);j=np.asarray(test_ix,int)
    if len(np.intersect1d(i,j)):raise ValueError('Overlapping observations')
    y=np.asarray(y,float)[i]
    x=S[i]
    if not np.isfinite(x).all() or not np.isfinite(y).all():raise ValueError('Missing training datum')
    W=np.eye(len(i)) if C is None else np.linalg.inv(C[np.ix_(i,i)])
    w=W.sum(0)/W.sum()
    a=x-w@x;b=y-w@y
    Wa=W@a
    gain=np.clip((b@Wa)/((a*Wa).sum(0)+1e-10),0.,4.)
    offset=w@y-gain*(w@x)
    r=y[:,None]-x*gain-offset
    Q=W@r
    res=(r*Q).sum(0)
    pred=S[j]*gain+offset
    if C is not None:pred+=C[np.ix_(j,i)]@Q
    noise=max(.0025**2,res.min()/max(1,len(i)-2))
    # This regularizes a profile objective. It is not a calibrated posterior.
    return pred,-.5*(res-res.min())/noise


def weights(logscore,prior,mask=None):
    p=prior if mask is None else prior*np.asarray(mask,float)
    if not (p>0).any():raise ValueError('No eligible kernel')
    z=np.exp(np.minimum(0.,logscore-logscore[p>0].max()))*p
    return z/z.sum()


def infer(one,y,i,j,C):
    S,tau,clock,prior=one
    vals,logscore=fit(S,y,i,j,C)
    time=weights(logscore,prior)
    return dict(instant=vals[:,0],stationary=vals@weights(logscore,prior,clock==0),
           full=vals@time,positive=vals@weights(logscore,prior,tau>0)),logscore


def forkbank(x,phase,volumes,radii,h=3,sign=1,gap=2):
    """Shared parent volume, child volumes and positive conservative splitting.

    For effective transported volumes D_i=V_p+V_i/f_i, tau_i=D_i/Q.
    Unknown common flux is represented via the larger of the two delays.
    """
    V=np.asarray(volumes,float);r=np.asarray(radii,float)
    if not np.all(np.r_[V,r]>0):raise ValueError('Nonpositive arm geometry')
    f=np.arange(.1,1.,.1)
    lags=np.arange(.5,h+.1,.5)
    grid=np.stack(np.meshgrid(f,lags,np.arange(5),indexing='ij'),axis=-1).reshape(-1,3)
    split,slow,clock=grid.T
    frac=np.column_stack((split,1.-split))
    D=V[0]+V[1:]/frac
    Q=D.max(1)/slow
    times=D/Q[:,None]
    rates=pulse(phase)[:,clock.astype(int)]
    obs=window(x,h,sign,gap)
    banks=[]
    for tau in times.T:
        W=kernel(rates,tau,4,h,sign)
        banks.append(np.einsum('nt,ntp->np',obs,W))
    volume_prior=np.exp(-slow/2.5)*np.where(clock==0,1.,.25)
    cubic=np.clip(r[0]**3/(r**3).sum(),.1,.9)
    weak=volume_prior*np.exp(-.5*((split-cubic)/.24)**2)
    return banks,times,split,clock,volume_prior,weak
