"""Matched hold-outs and direction controls for derived attenuation curves."""
import numpy as np
from collections import defaultdict
import bolus6_core as b
import bolus_core as previous


def intervals(valid,start,length=3,guard=0,forecast=False):
    if valid.sum()<10:return
    for k in range(start,len(valid)-length+1,length):
        test=np.flatnonzero(valid[k:k+length])+k
        if len(test)<2:continue
        hide=np.zeros(len(valid),bool)
        hide[max(0,k-guard):len(valid) if forecast else k+length+guard]=True
        fit=np.flatnonzero(valid&~hide)
        if len(fit)>=7:yield fit,test,hide


def guarded_input(primary,y,tr,te,C):
    """Exploratory null-model control against a gratuitous parent assignment."""
    S,_,_,prior=primary
    Z=np.column_stack([np.zeros(len(y)),S])
    values,profile=b.fit(Z,y,tr,te,C)
    # One extra fitted gain for every non-null suggestion. A BIC-style
    # penalty is used for shrinkage, not a significance or probability claim.
    profile[1:]-=.5*np.log(len(tr))
    w=b.weights(profile,np.r_[.8,.2*prior])
    return values@w


def blocks(r,kind):
    u,m=r['phase'],r['motion']
    x,y=r['flank'] if kind=='flank' else (r['x'],r['y'])
    h=5
    gap=0 if kind in ('no_bridge','forecast') else 2
    length=5 if kind=='long' else 3
    guard=int(kind=='guard')
    primary=b.bank(x,u,h,gap=gap)
    eligible=np.isfinite(y)&np.isfinite(primary[0]).all(1)
    if eligible.sum()<10:return
    control=None
    if kind=='reverse':control=b.bank(x,u,h,-1,gap)
    if kind=='other':
        if r['wrong'] is None:return
        control=b.bank(r['wrong'],u,h,1,gap)
    if control is not None:eligible&=np.isfinite(control[0]).all(1)
    stationary=b.covariance(u,m,'time')
    cardiac=b.covariance(u,m,'cardiac')
    drift=b.covariance(u,m,'drift')
    both=b.covariance(u,m,'all')
    linear=np.linspace(u[0],u[-1],len(u))
    fixed=b.covariance(linear,m,'cardiac')
    mistimed=b.covariance(linear*1.37,m,'cardiac')
    wrong_motion=b.covariance(linear*1.37,m[::-1],'all')
    legacy=previous.prepare(x,gap)
    legacy[~eligible]=np.nan
    blank=np.zeros((len(y),1))
    for tr,te,hidden in intervals(eligible,h,length,guard,kind=='forecast'):
        # Mask before calling any model, including calculations of normalization.
        available=np.full(len(y),np.nan);available[tr]=y[tr]
        old,_=previous.reconstruct(x,available,legacy,hidden)
        if kind!='forecast':
            old['adaptive']=previous.blend(x,available,legacy,hidden,length,guard,old)
        idx=np.flatnonzero(hidden&eligible)
        q=np.searchsorted(idx,te)
        pred={k:old[k][q] for k in ('local','constant','instant','gamma','adaptive') if k in old}
        assert np.allclose(pred['local'],np.interp(te,tr,available[tr]))
        for label,C in [('time',stationary),('cardiac',cardiac),('drift',drift),('motion',both),
                        ('cadence',fixed),('wrong_cadence',mistimed),('wrong_motion',wrong_motion)]:
            pred['gp_'+label]=b.fit(blank,available,tr,te,C)[0][:,0]
        pred['guarded_input']=guarded_input(primary,available,tr,te,both)
        if control is not None:pred['guarded_control']=guarded_input(control,available,tr,te,both)
        for label,C in [('plain',None),('time',stationary),('motion',both)]:
            out,_=b.infer(primary,available,tr,te,C)
            for name in ('full','instant','stationary','positive'):
                pred[label+'_'+name]=out[name]
            if control is not None:
                controlled,_=b.infer(control,available,tr,te,C)
                for name in ('full','positive'):
                    pred[label+'_'+name+'_control']=controlled[name]
        yield te,pred


def profiles(traces,horizon=3,minimum=10):
    results=[]
    for r in traces:
        x,y,u,m=(r[k] for k in ('x','y','phase','motion'))
        a,t,c,w=b.bank(x,u,horizon)
        rev=b.bank(x,u,horizon,-1)[0][:,1:]
        S=np.column_stack([a,rev])
        ok=np.flatnonzero(np.isfinite(S).all(1)&np.isfinite(y))
        if len(ok)<minimum:continue
        tau=np.r_[t,-t[1:]]
        setup={}
        for name,C in [('raw',None),('adjusted',b.covariance(u,m))]:
            _,score=b.fit(S,y,ok,[],C)
            support=tau[score>=-2.]
            setup[name]=dict(best=float(tau[score.argmax()]),width=float(np.ptp(support)),
                     sign=int((support.min()>0)*1-(support.max()<0)*1),
                     spans_both=bool(support.min()<0<support.max()),zero=bool(0 in support),
                     close=bool(np.ptp(support)<=1.5))
        results.append(setup)
    rows=[]
    for name in ('raw','adjusted'):
        q=[r[name] for r in results]
        rows.append(dict(kind=name,links=len(q),median_width=float(np.median([z['width'] for z in q])),
                  includes_zero=sum(z['zero'] for z in q),both_signs=sum(z['spans_both'] for z in q),
                  forward=sum(z['sign']==1 for z in q),reverse=sum(z['sign']==-1 for z in q),
                  narrow_forward=sum(z['sign']==1 and z['close'] for z in q),
                  narrow_reverse=sum(z['sign']==-1 and z['close'] for z in q),
                  agreement_with_other=sum(z['raw']['sign']==z['adjusted']['sign']!=0 for z in results)))
    return rows


def transfer(traces,horizon=3):
    """Entire downstream trace of a separate injection stays withheld.

    Only the residence-time and dispersion profile transfers. Absolute clock,
    image gain and phase origin must not be copied between injections.
    """
    grouped=defaultdict(list)
    for r in traces:
        x,y,u,m=(r[k] for k in ('x','y','phase','motion'))
        a,t,c,w=b.bank(x,u,horizon)
        rev=b.bank(x,u,horizon,-1)[0]
        ix=np.flatnonzero(np.isfinite(a).all(1)&np.isfinite(rev).all(1)&np.isfinite(y))
        if len(ix)<10:continue
        steady=c==0
        grouped[r['edge']].append((r,a[:,steady],rev[:,steady],ix,w[steady]))
    for entries in grouped.values():
        if len(entries)<2:continue
        for j,(test,F,R,ix,w) in enumerate(entries):
            scores=[]
            for k,(train,A,B,tr,wt) in enumerate(entries):
                if j==k:continue
                assert train['view']!=test['view']
                C=b.covariance(train['phase'],train['motion'])
                _,s=b.fit(A,train['y'],tr,[],C)
                scores.append(s)
            profile=b.weights(np.mean(scores,axis=0),w)
            # No test y amplitudes enter the weights or predicted shapes.
            models={'instant':F[ix,0],'prior':F[ix]@(w/w.sum()),
                    'transfer':F[ix]@profile,'reverse':R[ix]@profile}
            target=test['y'][ix]
            def rscore(xx):
                z=xx-xx.mean();v=target-target.mean()
                return float((z@v)/max(1e-10,np.linalg.norm(z)*np.linalg.norm(v)))
            yield test,len(ix),{name:rscore(z) for name,z in models.items()}


def fork_blocks(r,horizon=3):
    x,y,z,u,m=(r[k] for k in ('x','y','z','phase','motion'))
    F,_,split,clock,prior,weak=b.forkbank(x,u,r['volumes'],r['radii'],horizon)
    R=b.forkbank(x,u,r['volumes'],r['radii'],horizon,-1)[0]
    valid=np.isfinite(y)&np.isfinite(z)&np.isfinite(F[0]).all(1)&np.isfinite(R[0]).all(1)
    C=b.covariance(u,m)
    arrays=[y,z]
    for tr,te,_ in intervals(valid,horizon):
        # The two daughter intervals are hidden together, including in the
        # joint fit. Unknown split is marginalized, never regressed from gain.
        targets=[np.full(len(y),np.nan) for _ in arrays]
        for a,b0 in zip(targets,arrays):a[tr]=b0[tr]
        pred={'local':np.stack([np.interp(te,tr,a[tr]) for a in targets]),
              'gp_motion':np.stack([b.fit(np.zeros((len(x),1)),a,tr,te,C)[0][:,0] for a in targets]),
              'instant':np.stack([b.fit(b.filled(x)[:,None],a,tr,te,C)[0][:,0] for a in targets])}
        for tag,S in [('forward',F),('reverse',R)]:
            fitted=[b.fit(H,a,tr,te,C) for H,a in zip(S,targets)]
            L=sum(out[1] for out in fitted)
            vals=np.stack([out[0] for out in fitted])
            pred[tag]=vals @ b.weights(L,prior)
            if tag=='forward':
                pred['radius_prior']=vals @ b.weights(L,weak)
                pred['equal_split']=vals @ b.weights(L,prior,np.isclose(split,.5))
                pred['steady']=vals @ b.weights(L,prior,clock==0)
                pred['separate']=np.stack([q @ b.weights(s,prior) for q,s in fitted])
                lo,hi=np.percentile(split[L>=L.max()-2.],[0,100])
                width=float(hi-lo)
        yield te,pred,width


def errors(records):
    """Return one row per model with case-equal MAE and paired sensitivity."""
    data=defaultdict(lambda:defaultdict(lambda:defaultdict(list)))
    samples=blocks_n=0
    for r,te,pred in records:
        i=r['group'];key=(r['edge'],r['view'])
        target=r['y'][te]
        if 'z' in r:target=np.stack([target,r['z'][te]])
        for name,q in pred.items():
            assert target.shape==q.shape and np.isfinite(q).all()
            data[name][i][key].extend(np.abs(target-q).ravel())
        samples+=target.size;blocks_n+=1
    if not data:return []
    macro={};rows=[]
    for method,group in data.items():
        macro[method]=np.array([np.mean([np.mean(v) for v in group[k].values()]) for k in sorted(group)])
    for name,group in data.items():
        v=macro[name]
        groups=[z for q in group.values() for z in q.values()]
        row=dict(method=name,cases=len(v),links=len(groups),blocks=blocks_n,points=samples,
                 mae=float(v.mean()),pooled_mae=float(np.mean(np.concatenate(groups))))
        for ref in ('local','adaptive','gp_time','gp_motion','gp_wrong_motion','gp_wrong_cadence',
                    'motion_instant','motion_full_control','guarded_control',
                    'plain_positive_control','motion_positive_control','reverse'):
            if ref not in macro:continue
            gain=macro[ref]-v
            row['improvement_over_'+ref]=float(gain.mean())
            row['wins_over_'+ref]=int(np.sum(gain>1.e-10))
            if len(v)>1:
                loo=(gain.sum()-gain)/(len(v)-1)
                row['loo_min_over_'+ref]=float(loo.min())
                row['loo_max_over_'+ref]=float(loo.max())
        rows.append(row)
    return rows
