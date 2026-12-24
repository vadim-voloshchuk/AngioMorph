"""Case-blocked cyclic-shift diagnostic for a locked two-view motion field."""
from cal6_run import (np,OUT,SRC,CYCLE,BASE,ARCH,ZipFile,mask,render,read,sha,
                      csvout,table,peak,time,gc)
from itertools import product

LABELS=('static','pair','raw_flow','pair_flow','raw_local','pair_local','raw_bulk','pair_bulk')
EPS=1.e-12


def grouped(values):
    """Sort explicitly by study and verify the constituent paired observations."""
    by_case={}
    for (study,view_pair),v in values.items():
        by_case.setdefault(study,{})[view_pair]=v
    result=[]
    for study in sorted(by_case):
        block=by_case[study]
        assert set(block)=={'AB','AC','BC'}
        result.append(np.mean([block[p] for p in sorted(block)],axis=0))
    return np.stack(result)


def exact(scores):
    """All independent study shifts, including the observed tuple."""
    ref=scores[:,0].sum()
    options=np.array([0.])
    for v in scores:
        options=np.add.outer(options,v).ravel()
    return int(np.count_nonzero(options>=ref-EPS)),int(len(options))


def test():
    # Deliberately interleaved studies and orderings.
    raw={(s,p):np.array([a+b,a-b]) for b,p in enumerate(('AC','AB','BC')) for a,s in [(8,'y'),(2,'x')]}
    assert np.array_equal(grouped(raw),[[3,1],[9,7]])
    x=np.array([[4,2,1],[2,5,0],[1,1,1]])
    brute=sum(sum(x[i,v] for i,v in enumerate(q))>=x[:,0].sum() for q in product(range(3),repeat=3))
    assert exact(x)==(brute,27) and exact(np.ones((5,12)))==(12**5,12**5)
    return True


def fields(folder,key):
    p=folder/(key+'.npz')
    assert read(folder/'freeze.json')[key]['sha']==sha(p)
    with np.load(p,allow_pickle=False) as d:
        pair=d['pair']
        full=d['pair_flow']
    assert np.array_equal(pair,np.broadcast_to(pair[:1],pair.shape))
    raw=full.astype(float)-pair
    assert np.max(abs(raw.mean(0)))<2.e-5
    bulk=raw.mean(1,keepdims=True)
    loc=raw-bulk
    return dict(static=np.zeros_like(pair[:1]),pair=pair[:1],raw_flow=raw,pair_flow=full,
                raw_local=loc,pair_local=loc+pair,raw_bulk=bulk,pair_bulk=bulk+pair)


def evaluate(key,selection,folder):
    info=read(BASE/key/'fit.json')
    c,h=info['case'],info['held']
    assert h and h not in info['pair']
    P=np.asarray(info['cameras'][h])
    p=SRC/key/'motion.npz'
    assert read(SRC/key/'fit.json')['sha']==sha(p)
    with np.load(p,allow_pickle=False) as v:
        x=v['xyz']
    data=fields(folder,key)
    with ZipFile(ARCH/(c+'.zip')) as z:
        truth=np.stack([mask(z,c,h,j) for j,t in selection])
    n=truth.shape[-1]
    truth=truth.reshape(len(truth),-1)
    sizes=truth.sum(axis=1)
    shifts=np.array([t for j,t in selection])[:,None]+np.arange(12)[None,:]
    rows=[]
    for name in LABELS:
        predicted=[]
        for d in data[name]:
            ids=np.flatnonzero(render(P,x+d,n))
            predicted.append(2.*truth[:,ids].sum(axis=1)/(sizes+len(ids)))
        dice=np.asarray(predicted).T
        values=dice[np.arange(len(truth))[:,None],shifts%len(predicted)]
        rows.append(np.median(values,axis=0))
    return (c,info['pair']),np.array(rows)


def summarize(seed,values):
    scores=grouped(values)
    assert scores.shape==(5,len(LABELS),12)
    out=[]
    for j,m in enumerate(LABELS):
        v=scores[:,j]
        s=v.mean(0)
        anchor='pair' if m.startswith('pair') else 'static'
        d=v[:,0]-scores[:,LABELS.index(anchor),0]
        phase=v[:,0]-v[:,1:].mean(1)
        prob,total=exact(v)
        against_opposite=v[:,0]-v[:,6]
        out.append(dict(run=seed,method=m,reference=anchor,frames=173,folds=15,studies=5,
            dice=s[0],wrong_mean=s[1:].mean(),opposite=s[6],phase_vs_mean=phase.mean(),
            phase_cases=int((phase>EPS).sum()),opposite_cases=int((against_opposite>EPS).sum()),
            best_or_tied_cases=int((v[:,0]>=v.max(1)-EPS).sum()),
            phase_loo_min=float((phase.sum()-phase.max())/4),
            delta_anchor=d.mean(),anchor_wins=int((d>EPS).sum()),anchor_loo_min=float((d.sum()-d.max())/4),
            permutations=total,at_least_observed=prob,exact_tail=prob/total,
            shared_shifts_higher=int((s[1:]>s[0]+EPS).sum()),**{'shift_%02d'%i:s[i] for i in range(12)}))
    return out


def main():
    test()
    t0=time.monotonic()
    selected=[(a['key'],int(a['frame']),int(a['bin'])) for a in table(CYCLE/'frames.csv')
              if a['cut']=='largest' and a['offset']=='0']
    assert len(selected)==173
    keys=sorted(set(k for k,j,t in selected))
    assert len(keys)==15
    output=[]
    replicates=[]
    for suffix in ('','817'):
        folder=OUT.parent/('adaptive'+suffix)
        results={}
        for key in keys:
            k,v=evaluate(key,[(j,t) for l,j,t in selected if key==l],folder)
            assert k not in results
            results[k]=v
            gc.collect()
        assert len(results)==15
        # Independent consistency check against the previously frozen per-fold permutations.
        prior=[v for v in table(folder/'permutation.csv') if v['method'] in ('pair_flow','pair','static')]
        assert len(prior)==15*3*12
        for r in prior:
            actual=results[(r['case'],r['pair'])][LABELS.index(r['method']),int(r['shift'])]
            assert abs(float(r['dice'])-actual)<EPS
        output.extend(summarize('second' if suffix else 'first',results))
        replicates.append(results)
    mean={k:(replicates[0][k]+replicates[1][k])/2 for k in replicates[0]}
    output.extend(summarize('mean_of_scores',mean))
    for r in output:
        if r['method'] in ('raw_flow','pair_flow','pair_bulk','pair_local'):
            print(r['run'],r['method'],[round(r[k],7) for k in ('dice','delta_anchor','phase_vs_mean','exact_tail')],
                  r['phase_cases'],r['anchor_wins'],r['best_or_tied_cases'],flush=True)
    csvout(OUT/'phase.csv',output)
    print('done',peak(),round(time.monotonic()-t0,1),flush=True)


if __name__=='__main__':
    main()

