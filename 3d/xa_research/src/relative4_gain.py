"""Exploratory leave-one-study-out attenuation fitted only to image tracks."""
from relative4 import (np,OUT,BASE,FIELDS,read,run,write,peak,gc,defaultdict,digest)


def gain(data,exclude):
    rows=[(xy,xx) for c,(xy,xx) in data.items() if c!=exclude]
    return float(np.clip(np.sum([x for x,_ in rows])/max(1e-12,sum(y for _,y in rows)),0.,1.))


def rms(q,a):
    return np.sqrt(np.maximum(0,q[:,0]**2-2*a*q[:,1]+(a*q[:,2])**2))


def main():
    plan=read(BASE/'plan.json')
    assert digest(BASE/'plan.json')==read(BASE/'verified.json')['plan']
    raw={}
    for k,jobs in plan['plans'].items():
        pairs=defaultdict(list)
        for r in run(k,jobs):
            if r['tracks'] and r['gain']==1.:pairs[r['method'],r['offset']].append(r)
        for m in FIELDS:
            for off in [0,6]:
                subset=pairs[m,off]
                assert len(subset)==len(pairs['static',0])
                rec=[]
                for a,b in zip(pairs['static',0],subset):
                    assert (a['tracks'],a['lag'])==(b['tracks'],b['lag'])
                    y,x=a['residual'],b['amplitude']
                    rec.append([y,y*x*b['cosine'],x,a['lag'],b['residual']])
                t=np.array(rec)
                assert np.allclose(rms(t,1.),t[:,4],atol=2e-5,rtol=2e-5)
                raw[m,off,k]=t
        del pairs
        gc.collect()
    folds=list(plan['plans'])
    cases=sorted(set(k.split('_')[0] for k in folds))
    result=[];group=[]
    for m in FIELDS:
        moments={}
        for c in cases:
            rows=[raw[m,0,k] for k in folds if k.startswith(c+'_')]
            moments[c]=np.mean([[np.mean(x[:,1]),np.mean(x[:,2]**2)] for x in rows],axis=0)
        weights={c:gain(moments,c) for c in cases}
        for c in cases:
            assert weights[c]==gain({**moments,c:(1e9,1.)},c)
        for label in ('all','close','far'):
            group_rows=[]
            for c in cases:
                alpha=weights[c]
                agg=[]
                for k in folds:
                    if not k.startswith(c+'_'):continue
                    x,w=raw[m,0,k],raw[m,6,k]
                    idx=(x[:,3]>0) if label=='all' else ((x[:,3]<=2) if label=='close' else (x[:,3]>=6))
                    if idx.any():
                        agg.append([np.median(x[idx,0]),np.median(rms(x[idx],alpha)),
                                    np.median(rms(w[idx],alpha))])
                if agg:
                    a,b,d=np.mean(agg,axis=0)
                    result.append(dict(case=c,interval=label,method=m,gain=alpha,
                                       static=a,scaled=b,wrong=d))
                    group_rows.append([a,b,d])
            a,b,d=np.array(group_rows).T
            row=dict(interval=label,method=m,studies=len(a),gain_min=min(weights.values()),
                     gain_max=max(weights.values()),static=a.mean(),scaled=b.mean(),wrong=d.mean(),
                     wins_static=int((b<a-1e-9).sum()),wins_wrong=int((b<d-1e-9).sum()))
            print(label,m,np.round(list(row.values())[2:],5),flush=True)
            group.append(row)
    write(OUT/'gain_cases.csv',result);write(OUT/'gain.csv',group)
    print('peak',peak())


if __name__=='__main__':main()
