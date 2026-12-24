"""Reproducible, imaging-free tests of bolus_core. Run as a Python file."""
import numpy as np
import bolus_core as b


def phantom():
    t=np.arange(100)
    def pulse(k):
        x=np.maximum(t-k,0)
        p=x**3*np.exp(-x/2.35)
        return p/p.max()
    root=.33*pulse(8)+.14*pulse(39)
    # One asymmetric tree, two junctions, three leaves.
    branches=[(0,1,.65,b.gamma_kernel(.35,1.8,3)),
              (0,2,.35,b.gamma_kernel(1.4,1.6,4)),
              (1,3,.40,b.gamma_kernel(.2,1.1,3)),
              (1,4,.60,b.gamma_kernel(1.25,2.1,4))]
    clean,rates=b.forward_tree(root,branches)
    delivered=sum(rates[x]*np.sum(clean[x]) for x in (2,3,4))
    mass_error=abs(delivered/root.sum()-1.)
    return clean,branches,mass_error


def synthetic(trials=12):
    clean,branches,mass_error=phantom()
    rng=np.random.default_rng(76324)
    results=[]
    for level in ('clean','noise','motion'):
        for trial in range(1 if level=='clean' else trials):
            obs={};t=np.arange(len(clean[0]))
            for idx,c in clean.items():
                a=c.copy()
                if level=='motion':
                    a*=1+.17*np.sin(2*np.pi*t/12+rng.uniform(0,2*np.pi))
                    a+=.008*np.sin(2*np.pi*t/37+rng.uniform(0,2*np.pi))
                if level!='clean':a+=rng.normal(0,.007,len(a))
                obs[idx]=a
            for parent,child,f,k in branches:
                dt=float(k@np.arange(len(k)))
                x,y=obs[parent],obs[child]
                for start,test,pred,lag in b.validate(x,y,block=4,gap=0):
                    if start>65:continue
                    rec=dict(level=level,trial=trial,edge=child,true_delay=dt,block=start)
                    for method,q in pred.items():rec[method]=float(np.mean(np.abs(q-y[test])))
                    for method,tau in lag.items():
                        if method!='sd':rec['lag_'+method]=abs(tau-dt)
                    results.append(rec)
    report={}
    for level in ('clean','noise','motion'):
        rows=[r for r in results if r['level']==level]
        fields=sorted(set.union(*(set(r) for r in rows))-{'trial','level','edge','block','true_delay'})
        report[level]=dict(blocks=len(rows),scores={k:dict(mae=float(np.mean([r[k] for r in rows if k in r])),
            blocks=sum(k in r for r in rows)) for k in fields})
    return dict(mass_relative_error=mass_error,true_lags_frames=[float(k@np.arange(len(k))) for *_,k in branches],
                scores=report)


def test_core():
    clean,edges,error=phantom()
    assert error<1e-5 and np.allclose(b.K.sum(1),1) and np.min(b.K)>=0
    for p,c,f,k in edges:
        assert np.isclose(np.sum(clean[p]),np.sum(clean[c]),rtol=1e-5)
        assert np.argmax(clean[c]>.001)>=np.argmax(clean[p]>.001)
    # A target interval cannot affect its own predictions.
    x=clean[0];y=clean[1]
    blind=np.zeros(len(y),bool);blind[13:19]=True
    p0,d0=b.reconstruct(x,y,b.prepare(x,0),blind)
    corrupt=y.copy();corrupt[blind]=1e8
    p1,d1=b.reconstruct(x,corrupt,b.prepare(x,0),blind)
    assert d0==d1 and all(np.array_equal(p0[k],p1[k]) for k in p0)
    assert np.allclose(b.blend(x,y,b.prepare(x,0),blind,3,0,p0),
                       b.blend(x,corrupt,b.prepare(x,0),blind,3,0,p1))
    # No future sample can alter the causal transfer matrix up to time 24.
    changed=x.copy();changed[25:]=3.
    assert np.allclose(b.prepare(x,0)[5:25],b.prepare(changed,0)[5:25])
    assert not np.isfinite(b.bridge([np.nan,1.,np.nan,np.nan,np.nan,2.],2)[2])
    # Exact on-grid identity in noiseless data.
    for j in (0,2,5,12,19):
        out=np.convolve(x,b.K[j])[:len(x)]
        p,d=b.reconstruct(x,out,b.prepare(x),blind)
        assert abs(d['best_fit']-b.TAU[j])<1e-6
    try:b.forward_tree(x,[(0,1,.6,b.K[1])])
    except ValueError:pass
    else:raise AssertionError('missing flow conservation check')


if __name__=='__main__':
    test_core()
    print('Synthetic checks passed')
