"""Reproducible conservative-flow phantom and non-identifiability checks."""
import json
import numpy as np
import bolus6_core as b
import bolus6_validation as val


def injection(n,start,width):
    a=np.maximum(0,(np.arange(n)-start)/width)
    return .30*a**3*np.exp(3*(1-a))+.045*np.exp(-((a-4)/.86)**2)


def structural():
    n=72;u=np.arange(n)/12.1
    c=injection(n,8,4.6)
    rate=1.+.4*np.cos(2*np.pi*u)
    V=np.array([.56,.84,.64]);p=.57
    a,balance=b.forward(c,rate,V,p)
    changed=.27
    alt=V*[1.,changed/p,(1.-changed)/(1.-p)]
    x,_=b.forward(c,rate,alt,changed)
    y,_=b.forward(c,1.9*rate,1.9*V,p)
    short,stats=b.forward(c[:15],rate[:15],V,p)
    assert stats['stored']>.01 and stats['max_error']<1e-10
    assert np.allclose(x,a,rtol=0,atol=2e-13)
    assert np.allclose(y,a,rtol=0,atol=2e-13)
    # Five unknowns. Sensitivity is local, evaluated on both output branches.
    theta=np.r_[np.log([1.,*V]),np.log(p/(1-p))]
    def fun(t):
        z,_=b.forward(c,rate*np.exp(t[0]),np.exp(t[1:4]),1./(1.+np.exp(-t[4])))
        return z[:,1:].ravel()
    D=np.eye(5)*1e-5
    J=np.stack([(fun(theta+d)-fun(theta-d))/2e-5 for d in D],1)
    s=np.linalg.svd(J,compute_uv=False)
    assert np.sum(s>s.max()*1e-7)==3
    assert np.linalg.matrix_rank(J[:,[0,4]],tol=s.max()*1.e-7)==2
    return dict(free_parameters=5,conditional_rank=3,rank_known_volumes=2,
                singular_values=s.tolist(),max_effect_split_volume=float(abs(x-a).max()),
                max_effect_rate_volume=float(abs(y-a).max()),split=[p,changed],
                nominal_mass_balance=balance,truncated_mass_balance=stats)


def sample(idx,condition,view):
    rng=np.random.default_rng(814772+idx)
    split=rng.uniform(.36,.64)
    V=np.array([rng.uniform(.4,.7),split*rng.uniform(.92,1.52),(1.-split)*rng.uniform(1.38,2.1)])
    rng=np.random.default_rng(10013+idx*7+view)
    n=59
    t=np.arange(n)
    u=t/rng.uniform(10.3,14.)+rng.random()
    breath=t/rng.uniform(34.,65.)+rng.random()
    motion=np.column_stack([5*np.sin(2*np.pi*breath),3*np.cos(2*np.pi*breath),
                            12+7*np.sin(2*np.pi*u+.8)])
    src=injection(n,7+5*view+rng.random()*2,4.5+2.6*view+rng.uniform(-.7,.7))
    rate=1.+.4*np.cos(2*np.pi*u)
    traces,balance=b.forward(src,rate,V,split)
    data=np.column_stack([src,traces[:,1:]])
    if condition!='clean':
        data=data*rng.uniform(.75,1.4,(1,3))+rng.normal(0,.007,data.shape)
        if condition=='motion':
            data+=.035*np.sin(2*np.pi*u[:,None]+rng.uniform(0,2*np.pi,(1,3)))
            data+=.022*np.cos(2*np.pi*breath[:,None]+rng.uniform(0,2*np.pi,(1,3)))
            data*=1+.18*np.sin(2*np.pi*u[:,None]+rng.uniform(0,2*np.pi,(1,3)))
    r=dict(group=idx,edge=(idx,'fork'),view=view,x=data[:,0],y=data[:,1],z=data[:,2],
           phase=u,motion=motion,volumes=V,radii=np.array([split,1.-split])**(1/3))
    return r,split,balance['max_error']/balance['mass_in']


def phantom(repeats=12):
    result=dict(structural=structural(),repeats=repeats,scenarios={})
    for mode in ('clean','noise','motion'):
        seq=[];scores=[];splits=[];lags=[];wins=[];widths=[];mass=[];profile=[]
        for rep in range(repeats):
            for view in range(2):
                r,p,e=sample(rep,mode,view)
                seq.append(r);mass.append(e)
                X,T,S,L,prior,_=b.forkbank(r['x'],r['phase'],r['volumes'],r['radii'],5)
                R=b.forkbank(r['x'],r['phase'],r['volumes'],r['radii'],5,-1)[0]
                tr=np.arange(5,len(r['x'])-5)
                C=b.covariance(r['phase'],r['motion'])
                obs=(r['y'],r['z'])
                def logs(arms):
                    return sum(b.fit(s,y,tr,[],C)[1] for s,y in zip(arms,obs))
                score=logs(X)
                w=b.weights(score,prior)
                splits.append(abs(w@S-p))
                tau=r['volumes'][0]+r['volumes'][1:]/np.array([p,1.-p])
                lags.extend(abs(w@T-tau))
                widths.append(np.ptp(S[score>=score.max()-2.]))
                # Common likelihood normalization, comparing directions on
                # identical observations for both daughters.
                joint=sum(b.fit(np.column_stack([s,z]),y,tr,[],C)[1]
                          for s,z,y in zip(X,R,obs))
                wins.append(int(joint[:len(w)].max()>joint[len(w):].max()))
                for te,out,width in val.fork_blocks(r,horizon=5):scores.append((r,te,out))
        mae={row['method']:row['mae'] for row in val.errors(scores)}
        by_view=list(val.transfer(seq,horizon=3))
        by_view={key:float(np.mean([m[key] for r,n,m in by_view])) for key in by_view[0][2]}
        result['scenarios'][mode]=dict(max_mass_error=float(max(mass)),lag_mae=float(np.mean(lags)),
                 split_mae=float(np.mean(splits)),median_split_width=float(np.median(widths)),
                 correct_direction=int(sum(wins)),injections=len(seq),held_mae=mae,
                 held_injection_correlation=by_view)
        assert max(mass)<1e-10
    return result


def checks():
    r,_,_=sample(1,'noise',0)
    for sign in (-1,1):
        w=b.kernel(b.pulse(r['phase']),np.arange(1,6),4,5,sign)
        assert np.min(w)>=0 and np.allclose(w.sum(1),1.)
    x=np.arange(23,dtype=float);u=x/10
    original=b.bank(x,u)[0]
    changed=x.copy();changed[15:]=-7
    assert np.allclose(original[5:15],b.bank(changed,u)[0][5:15])
    assert np.allclose(b.bank(np.ones_like(x),u)[0][5:],1.)
    for kw in [dict(split=0),dict(split=1.1),dict(split=.5,steps=1)]:
        try:b.forward(np.ones(5),1.,[.5,.5,.5],**kw)
        except ValueError:pass
        else:raise AssertionError('Physical bounds not enforced')
    pair={k:v for k,v in r.items() if k!='z'}
    pair['wrong']=r['z']
    for mode in ('primary','reverse','other','forecast','guard'):
        ix,base=next(val.blocks(pair,mode))
        new=pair['y'].copy();new[ix]+=4.
        jx,pred=next(val.blocks(dict(pair,y=new),mode))
        assert np.array_equal(ix,jx) and all(np.array_equal(base[k],pred[k]) for k in pred)
    ix,base,_=next(val.fork_blocks(r))
    y,z=r['y'].copy(),r['z'].copy()
    y[ix]+=100;z[ix]-=5.
    jx,pred,_=next(val.fork_blocks(dict(r,y=y,z=z)))
    assert np.array_equal(ix,jx) and all(np.array_equal(base[k],pred[k]) for k in pred)


if __name__=='__main__':
    checks()
    print(json.dumps(phantom(),indent=2,allow_nan=False))
