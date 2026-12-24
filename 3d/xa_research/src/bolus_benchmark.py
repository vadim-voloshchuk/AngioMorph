"""Reproduce the masked-interval tracer benchmark using only NumPy and bolus_core.

    python -B bolus_benchmark.py
    python -B bolus_benchmark.py --input signals.npz --output metrics.json
    python -B bolus_benchmark.py --block 5 --gap 0 --guard 1 --shift 4
    python -B bolus_benchmark.py --self-test

NPZ keys: parent, daughter and t (seconds). Signal shape is (time,) or
(edge,time); use NaN for missing observations. Time is one common uniform
grid or one equally spaced grid per edge. Each row represents one edge in
one view. Optional arrays: false_parent (same shape), group (integer per
edge, for equal weighting across groups), true_lag_frames (per edge).
Groups default to one group containing all edges. Do not mix units in a run.

All metrics are numerical aggregates. No data are downloaded. The default
run generates a synthetic branching tracer system. The causal constraint
is on the forward kernel, not on the offline fitting procedure: unmasked
daughter samples on either side of the gap are available.

The primary analysis uses core.validate unchanged. Matched analyses use
identical eligible upstream windows and target times in each control.
The wrong-phase input is delayed by --shift samples without wrapping.
The false-parent comparison appears only if false_parent was provided.
For each signal, macro_mae averages over times within edges, edges within
groups, and groups. For delay errors each held block contributes one lag.
The t50_matched section is restricted to blocks with accepted thresholds.
Lag errors for deliberately wrong inputs are sensitivity measures only:
when the fitted gain collapses to zero, the delay is unidentifiable even
though a finite numerical value can still be returned by the estimator.
No fit score identifies a true branch or a physical velocity.
"""
import argparse
import json
import numpy as np
import bolus_core as core


def demo(seed=76324, modulation=.17):
    """Two junctions with specified flow fractions and known residence kernels."""
    rng=np.random.default_rng(seed)
    ticks=np.arange(82)
    def pulse(start,width):
        x=np.maximum(ticks-start,0)/width
        z=x**3*np.exp(-x)
        return z/z.max()
    root=.33*pulse(8,2.35)+.14*pulse(39,2.35)
    decoy=.29*pulse(21,3.2)+.18*pulse(49,1.5)
    branches=[(0,1,.65,core.gamma_kernel(.35,1.8,3)),
              (0,2,.35,core.gamma_kernel(1.4,1.6,4)),
              (1,3,.40,core.gamma_kernel(.2,1.1,3)),
              (1,4,.60,core.gamma_kernel(1.25,2.1,4))]
    clean,_=core.forward_tree(root,branches)
    wrong,_=core.forward_tree(decoy,branches)
    def observe(x):
        phase=rng.uniform(0,2*np.pi)
        return x*(1+modulation*np.sin(2*np.pi*ticks/12+phase))+rng.normal(0,.007,len(x))
    measured={i:observe(x) for i,x in clean.items()}
    distractor={i:observe(x) for i,x in wrong.items()}
    return dict(parent=np.stack([measured[p] for p,_,_,_ in branches]),
                daughter=np.stack([measured[c] for _,c,_,_ in branches]),
                false_parent=np.stack([distractor[p] for p,_,_,_ in branches]),
                true_lag_frames=np.array([k@np.arange(len(k)) for _,_,_,k in branches]),
                t=ticks/15.)


def rows(data):
    def signal(key):
        a=np.asarray(data[key],float)
        if a.ndim not in (1,2) or np.any(np.isinf(a)):
            raise ValueError('Expected a 1D or 2D real signal with NaN gaps')
        return np.atleast_2d(a)
    X,Y=signal('parent'),signal('daughter')
    if X.shape!=Y.shape or X.shape[1]<15 or not X.shape[0]:
        raise ValueError('Need matching parent/daughter arrays, at least 15 samples long')
    n,m=X.shape
    T=np.asarray(data['t'],float)
    if T.shape==(m,):T=np.broadcast_to(T,(n,m))
    if T.shape!=(n,m) or not np.isfinite(T).all():
        raise ValueError('Expected one time vector or one per edge')
    dt=np.diff(T,axis=1)
    if np.any(dt<=0) or not np.allclose(dt,dt.mean(1)[:,None],rtol=1.e-3,atol=1.e-8):
        raise ValueError('Nonuniform clock: supply a uniform grid with NaNs at lost samples')
    Z=signal('false_parent') if 'false_parent' in data else None
    if Z is not None and Z.shape!=X.shape:raise ValueError('false_parent shape mismatch')
    groups=np.atleast_1d(np.asarray(data.get('group',np.zeros(n,int))))
    if groups.shape!=(n,) or groups.dtype.kind not in 'iu':
        raise ValueError('Expected one integer group per edge')
    truth=np.atleast_1d(np.asarray(data.get('true_lag_frames',np.full(n,np.nan)),float))
    if truth.shape!=(n,) or np.any(np.isinf(truth)) or np.any(truth<0):
        raise ValueError('Expected nonnegative true_lag_frames per edge or NaN')
    for i in range(n):
        yield i,int(groups[i]),X[i],Y[i],None if Z is None else Z[i],float(dt[i].mean()),truth[i]


def aggregate(records):
    """Time-weighted MAE per edge, then equal weights per edge within group and group."""
    groups={}
    error=0.;samples=0
    for e,g,n,mae in records:
        sums=groups.setdefault(g,{}).setdefault(e,[0.,0])
        sums[0]+=n*mae;sums[1]+=n
        error+=n*mae;samples+=n
    return dict(groups=len(groups),edges=sum(map(len,groups.values())),blocks=len(records),
                samples=samples,pooled_mae=float(error/samples),
                macro_mae=float(np.mean([np.mean([s/n for s,n in edges.values()])
                                         for edges in groups.values()])))


def matched(x,y,false_parent,block,gap,guard,shift):
    # Positive shift delays the input without wrapping its tail into the past.
    delayed=np.full(len(x),np.nan)
    delayed[shift:]=x[:-shift]
    alternatives={'observed':x,'wrong_phase':delayed}
    if false_parent is not None:alternatives['false_parent']=false_parent
    banks={k:core.prepare(v,gap) for k,v in alternatives.items()}
    common=np.isfinite(y)
    for a in banks.values():common &= np.isfinite(a).all(1)
    if common.sum()<10:return
    for a in banks.values():a[~common]=np.nan
    for left in range(5,len(y)-block+1,block):
        probe=np.flatnonzero(common[left:left+block])+left
        if len(probe)<2:continue
        mask=np.zeros(len(y),bool)
        mask[max(0,left-guard):left+block+guard]=True
        if (common&~mask).sum()<7:continue
        index=np.searchsorted(np.flatnonzero(common&mask),probe)
        for key,a in banks.items():
            parent=alternatives[key]
            forecasts,lag=core.reconstruct(parent,y,a,mask)
            forecasts['adaptive']=core.blend(parent,y,a,mask,block,guard,forecasts)
            # A threshold may not be observable across all conditions.
            forecasts.pop('t50',None)
            lag.pop('t50_signed',None)
            yield key,probe,{k:v[index] for k,v in forecasts.items()},lag


def run(data,block=3,gap=2,guard=0,shift=4):
    if block<2 or gap<0 or guard<0 or shift<=0:raise ValueError('Invalid interval settings')
    settings=dict(block=block,gap=gap,guard=guard,shift=shift)
    scores={};lags={};nrows=0
    for edge,g,x,y,z,dt,truth in rows(data):
        if shift>=len(x):raise ValueError('Phase shift must be shorter than the input')
        nrows+=1
        def add(kind,probe,pred,lag):
            errors=scores.setdefault(kind,{})
            for name,q in pred.items():
                err=float(np.mean(abs(q-y[probe])))
                errors.setdefault(name,[]).append((edge,g,len(probe),err))
            if np.isfinite(truth):
                bucket=lags.setdefault(kind,{})
                for name,estimate in lag.items():
                    if name=='sd':continue
                    # Reference remains the original true delay even for a
                    # deliberately incorrect input; this measures sensitivity.
                    err=float(abs(estimate-truth))
                    for unit,factor in [('frames',1.),('seconds',dt)]:
                        bucket.setdefault(name+'_'+unit,[]).append((edge,g,1,err*factor))
        for _,idx,pred,lag in core.validate(x,y,block,gap,guard,adaptive=True):
            add('primary',idx,pred,lag)
            if 't50' in pred:add('t50_matched',idx,pred,lag)
        for name,idx,pred,lag in matched(x,y,z,**settings):
            add('matched_'+name,idx,pred,lag)
    def summarize(table):return {k:{m:aggregate(r) for m,r in values.items()} for k,values in table.items()}
    return dict(settings=settings,input_edges=nrows,eligible='primary' in scores,
                signal_error=summarize(scores),delay_error=summarize(lags))


def self_test():
    data=demo()
    d=run(data)
    s=d['signal_error']
    assert d['eligible'] and s['primary']['gamma']['edges']==4
    assert s['matched_observed']['gamma']['macro_mae']<s['matched_false_parent']['gamma']['macro_mae']
    for k in ('wrong_phase','false_parent'):
        assert s['matched_observed']['local']==s['matched_'+k]['local']
    check=aggregate([(0,0,1,1.),(0,0,3,3.),(1,0,1,0.),(2,1,1,2.)])
    assert np.isclose(check['macro_mae'],1.625) and np.isclose(check['pooled_mae'],2.)
    # NPZ-style single trace, missing source and target observations, guard band.
    small={k:data[k][0].copy() for k in ('parent','daughter')}
    small['t']=data['t'];small['parent'][15:17]=np.nan;small['daughter'][30:32]=np.nan
    assert run(small,block=5,gap=0,guard=1)['eligible']
    small['daughter'][:]=np.nan
    assert not run(small)['eligible']
    small['t']=small['t'].copy();small['t'][8]+=.02
    try:run(small)
    except ValueError:pass
    else:raise AssertionError('irregular clock accepted')


def main():
    parser=argparse.ArgumentParser(description='Offline masked-interval tracer benchmark')
    parser.add_argument('--input',help='optional NPZ; default uses a synthetic tree')
    parser.add_argument('--output',help='optional JSON report; default prints to stdout')
    parser.add_argument('--self-test',action='store_true')
    for k,v in [('block',3),('gap',2),('guard',0),('shift',4)]:
        parser.add_argument('--'+k,type=int,default=v)
    args=parser.parse_args()
    if args.self_test:
        self_test();print('Benchmark checks passed');return
    if args.input:
        with np.load(args.input,allow_pickle=False) as z:
            data={k:z[k] for k in ('parent','daughter','t','group','false_parent','true_lag_frames') if k in z}
    else:data=demo()
    report=run(data,args.block,args.gap,args.guard,args.shift)
    report['source']='npz' if args.input else 'synthetic'
    result=json.dumps(report,indent=2,allow_nan=False)
    if args.output:
        with open(args.output,'x',encoding='utf-8') as f:f.write(result+'\n')
    else:print(result)


if __name__=='__main__':main()
