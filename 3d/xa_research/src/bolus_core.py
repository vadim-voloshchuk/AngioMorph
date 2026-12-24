"""Causal discrete transport on directed trees. NumPy only.

Values denote a tracer signal, not a velocity. Offline blocked reconstruction
uses the measured upstream trace and unmasked downstream observations.
"""
import math
import numpy as np


def gamma_kernel(onset,mean,shape=2,horizon=5):
    """Erlang residence-time density integrated over frame bins, renormalized."""
    if mean<=0 or int(shape)!=shape or shape<=0 or not 0<=onset<horizon:
        raise ValueError('invalid transport parameters')
    z=np.maximum(np.arange(horizon+2)-.5-onset,0.)*shape/mean
    survival=np.exp(-z)*sum(z**k/math.factorial(k) for k in range(shape))
    k=np.maximum(0.,-np.diff(survival))
    return k/k.sum()


def kernels():
    pure=np.eye(6)
    gamma=[gamma_kernel(a,b,k) for a in (0,1,2) for b in (.75,1.5,2.25) for k in (2,5)]
    return np.vstack([pure,gamma])


K=kernels()
TAU=K@np.arange(K.shape[1])


def forward_tree(source,branches):
    """branches: (parent, child, flow_fraction, unit_mass_kernel) in topological order."""
    traces={0:np.asarray(source,float)}
    rates={0:1.}
    sums={}
    for parent,child,fraction,kernel in branches:
        kernel=np.asarray(kernel,float)
        if parent not in traces or child in traces or not 0<fraction<=1:
            raise ValueError('invalid branch')
        if np.any(kernel<0) or not np.isclose(kernel.sum(),1):
            raise ValueError('invalid kernel')
        sums[parent]=sums.get(parent,0)+fraction
        rates[child]=rates[parent]*fraction
        traces[child]=np.convolve(traces[parent],kernel)[:len(source)]
    if not all(np.isclose(s,1.) for s in sums.values()):
        raise ValueError('flow fractions must sum to one per junction')
    return traces,rates


def bridge(x,gap):
    """Only upstream internal gaps. Never extrapolate, never impute targets."""
    out=np.asarray(x,float).copy()
    idx=np.flatnonzero(np.isfinite(out))
    for i,j in zip(idx[:-1],idx[1:]):
        if 1<j-i<=gap+1:out[i:j+1]=np.linspace(out[i],out[j],j-i+1)
    return out


def t50(x):
    """First confirmed half-height, with a consecutive observed bracket."""
    a=np.asarray(x,float)
    idx=np.flatnonzero(np.isfinite(a))
    if len(idx)<6:return None
    peak=np.percentile(a[idx],95)
    if peak<.05:return None
    hits=idx[a[idx]>=peak*.5]
    if not len(hits):return None
    j=hits[0]
    if j<1 or j+1>=len(a) or not (a[j-1]<peak*.5<=a[j+1]):return None
    return float(j-1+(peak*.5-a[j-1])/(a[j]-a[j-1]))


def prepare(x,gap=2):
    a=bridge(x,gap)
    bank=np.lib.stride_tricks.sliding_window_view(np.r_[np.full(5,np.nan),a],6)[:,::-1]
    return bank@K.T


def reconstruct(x,y,bank,hidden):
    """Predict only withheld target times. Inputs y may contain genuine missing values."""
    hidden=np.asarray(hidden,bool)
    train=np.asarray(y,float).copy()
    train[hidden]=np.nan
    valid=np.isfinite(bank).all(1)
    fit=np.flatnonzero(valid&np.isfinite(train))
    probe=np.flatnonzero(valid&hidden)
    if len(fit)<7 or not len(probe):return {},{}
    target=train[fit]
    Z=bank[fit]
    zm=Z.mean(0)
    scale=np.sum((Z-zm)**2,axis=0)
    gain=np.clip((Z-zm).T@(target-target.mean())/(scale+1e-8),0.,4.)
    predicted=target.mean()+(bank-zm)*gain
    rss=np.sum((predicted[fit]-target[:,None])**2,axis=0)
    pure=int(np.argmin(rss[:6]))
    gamma=int(np.argmin(rss[6:])+6)
    winner=int(np.argmin(rss))
    # Average discrete kernel hypotheses using a data-dependent noise floor.
    # The null/instantaneous family gets one third of the prior mass.
    prior=np.r_[1/3,np.full(5,1/15),np.full(18,1/54)]
    likelihood=prior*np.exp(-.5*(rss-rss.min())/max(1e-6,rss.min()/max(1,len(fit)-3)))
    likelihood/=likelihood.sum()
    ensemble=predicted@likelihood
    def local(q):
        return q[probe]+np.interp(probe,fit,target-q[fit])
    out={'constant':np.full(len(probe),target.mean()),
         'local':np.interp(probe,fit,target),
         'instant':predicted[probe,0],
         'delay':predicted[probe,pure],
         'gamma':predicted[probe,gamma],
         'best_fit':predicted[probe,winner],
         'mixture':ensemble[probe],
         'instant_local':local(predicted[:,0]),
         'mixture_local':local(ensemble)}
    delays=dict(delay=float(pure),gamma=float(TAU[gamma]),best_fit=float(TAU[winner]),
                mixture=float(TAU@likelihood),sd=float(np.sqrt((TAU**2)@likelihood-(TAU@likelihood)**2+1e-12)))
    tx,ty=t50(x),t50(train)
    if tx is not None and ty is not None:
        delays['t50_signed']=ty-tx
        if 0<=ty-tx<=5:
            lag=int(np.rint(ty-tx))
            out['t50']=predicted[probe,lag]
    return out,delays


def blend(x,y,bank,hidden,block,guard,pred):
    """Exploratory nested blocked blend. All downstream test samples stay masked."""
    masked=np.asarray(y,float).copy()
    masked[hidden]=np.nan
    valid=np.isfinite(bank).all(1)&np.isfinite(masked)
    alternatives=('local','mixture_local','instant','mixture','constant')
    losses=[]
    for j in range(5,len(y)-block+1,block):
        test=np.flatnonzero(valid[j:j+block])+j
        if len(test)<2:continue
        inner=np.zeros(len(y),bool)
        inner[max(0,j-guard):j+block+guard]=True
        candidates,_=reconstruct(x,masked,bank,inner)
        if not candidates:continue
        ids=np.flatnonzero(np.isfinite(bank).all(1)&inner)
        subset=np.searchsorted(ids,test)
        losses.append([np.mean(abs(candidates[k][subset]-masked[test])) for k in alternatives])
    prior=np.array([.40,.20,.15,.15,.10])
    if losses:
        e=np.mean(losses,axis=0)
        w=prior/np.maximum(.001,e)**min(3.,len(losses)/3.)
    else:w=prior
    return np.average(np.stack([pred[k] for k in alternatives]),axis=0,weights=w)


def validate(x,y,block=3,gap=2,guard=0,adaptive=False):
    """Nonoverlapping time blocks. No downstream sample in the block or guard is fitted."""
    bank=prepare(x,gap)
    valid=np.isfinite(bank).all(1)&np.isfinite(y)
    if valid.sum()<10:return
    for left in range(5,len(y)-block+1,block):
        rows=np.arange(left,left+block)
        test=rows[valid[rows]]
        if len(test)<2:continue
        hidden=np.zeros(len(y),bool)
        hidden[max(0,left-guard):left+block+guard]=True
        pred,delays=reconstruct(x,y,bank,hidden)
        if not pred:continue
        if adaptive:pred['adaptive']=blend(x,y,bank,hidden,block,guard,pred)
        probe=np.flatnonzero(np.isfinite(bank).all(1)&hidden)
        subset=np.searchsorted(probe,test)
        yield left,test,{k:v[subset] for k,v in pred.items()},delays
