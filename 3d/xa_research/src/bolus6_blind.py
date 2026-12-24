"""Temporal controls with no access to the target cine's motion estimates."""
import numpy as np
import bolus6_core as b
import bolus6_validation as v
from collections import defaultdict


def periods(traces):
    observed={}
    for r in traces:
        u=r['phase']
        observed[r['group'],r['view']]=(len(u)-1)/(u[-1]-u[0])
    return observed


def predict(y,tr,te,periods):
    # Flat offset is integrated out. Profile out a common signal scale.
    # Target samples outside tr are not read, even for model selection.
    t=np.arange(len(y))
    train=y[tr]
    curves=[]
    for period in periods:
        C=b.covariance(t/period,None,'cardiac')
        K=C[np.ix_(tr,tr)]
        ones=np.ones(len(tr))
        P=np.linalg.inv(K)
        p=P@ones
        mu=p@train/p.sum()
        residual=train-mu
        z=P@residual
        score=-.5*(np.linalg.slogdet(K)[1]+np.log(p.sum())+
                   (len(tr)-1)*np.log(max(1.e-10,z@residual)))
        curves.append((score,mu+C[np.ix_(te,tr)]@z))
    scores,estimates=zip(*curves)
    w=np.exp(np.array(scores)-max(scores))
    return np.average(estimates,weights=w,axis=0)


def blocks(traces,mode):
    available=periods(traces)
    for r in traces:
        g=r['group'];view=r['view']
        other=[p for (i,q),p in available.items() if i==g and q!=view]
        external=[p for (i,q),p in available.items() if i!=g]
        assert other and external
        gap=0 if mode=='forecast' else 2
        y=r['y']
        valid=np.isfinite(y)&np.isfinite(b.window(r['x'],5,gap=gap)).all(1)
        for tr,te,_ in v.intervals(valid,5,5 if mode=='long' else 3,int(mode=='guard'),mode=='forecast'):
            hidden=np.full(len(y),np.nan)
            hidden[tr]=y[tr]
            row={'local':np.interp(te,tr,hidden[tr]),
                 'other_injection':predict(hidden,tr,te,[np.median(other)]),
                 'other_people':predict(hidden,tr,te,[np.median(external)]),
                 'own_training_only':predict(hidden,tr,te,15*np.arange(.45,1.51,.05)),
                 'wrong_clock':predict(hidden,tr,te,[np.median(other)/1.37])}
            yield r,te,row


def main():
    import bolus6
    traces=bolus6.d.paired()
    if not traces:raise SystemExit('No local branch observations in BOLUS6_HOME')
    bolus6.OUT.mkdir(exist_ok=True,parents=True)
    scores=[]
    for mode in ('primary','long','guard','forecast'):
        values=v.errors(blocks(traces,mode))
        scores.extend(dict(protocol=mode,**a) for a in values)
        print(mode,{a['method']:round(a['mae'],6) for a in values},flush=True)
    bolus6.write(bolus6.OUT/'blind.csv',scores)


if __name__=='__main__':main()
