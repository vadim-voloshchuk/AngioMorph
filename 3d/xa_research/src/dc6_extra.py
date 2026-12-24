"""Reproject fixed alternative static clouds with the previously frozen XA warp.

The static reference, zoom, shifts, and local field remain identical to the
original assisted evaluation. No new registration is fitted per alternative.
"""
import os
for variable in ('OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','OPENBLAS_NUM_THREADS'):
    os.environ[variable]='1'
import gc
import time
import numpy as np
import dc6_regscore as s

s.cv.setNumThreads(1)
s.cv.ocl.setUseOpenCL(False)
OUT=s.R6/'assisted_extra'
SEEDS=('31','129')
METRICS=('dice','axis_f1','thin','axis_precision','coverage','opposite')
CHECK=('local','resample31','resample129')


def verify(values,prior):
    a=np.asarray([float(values[k]) for k in METRICS])
    b=np.asarray([float(prior[k]) for k in METRICS])
    np.testing.assert_allclose(a,b,rtol=0.,atol=1.e-10,equal_nan=True)


def load_field(prefix,key):
    root=s.R6/prefix
    lock=s.read(root/'freeze.json')[key]
    path=root/(key+'.npz')
    assert s.rot.sha(path)==lock['sha']
    if prefix.startswith('balance'):
        assert lock['input']==s.read(s.R6/'pairs/freeze.json')[key]
        assert s.read(root/'both.json')[prefix.removeprefix('balance')]==s.rot.sha(root/'freeze.json')
    return path,np.array(lock['d'])


def supports(q):
    key=s.K(q)
    x=s.inp(q)['xyz']
    assert x.shape==(7000,3)
    positions={'local':x+np.zeros_like(x,dtype='f')}
    for seed in SEEDS:
        p,delta=load_field('fields'+seed,key)
        p2,d2=load_field('balance'+seed,key)
        np.testing.assert_array_equal(delta,d2)
        with np.load(p,allow_pickle=False) as one,np.load(p2,allow_pickle=False) as two:
            np.testing.assert_array_equal(one['resample'],two['resample'])
            for name in ('resample','whole','chord','balanced','balanced_all'):
                a=one[name] if name in ('resample','whole') else two[name]
                assert a.shape==(12,7000,3) and np.isfinite(a).all() and (a==a[0]).all()
                positions[name+seed]=x+(a[0]-delta)
    return positions


def score(q,frames,old):
    key=s.K(q)
    positions=supports(q)
    view=q['held']
    assert view and view not in q['pair']
    P=np.asarray(s.fold(q)['cameras'][view])
    record=s.read(s.REG/'freeze.json')[key]
    path=s.REG/(key+'.npz')
    assert s.rot.sha(path)==record['sha'] and record['negative']==0
    with np.load(path,allow_pickle=False) as frozen:
        params=frozen['params']
        grid=frozen['disp']
    records={k:[] for k in positions}
    projections={}
    with s.ZipFile(s.ARCH/(q['case']+'.zip')) as z:
        for j in frames:
            mask=s.rot.mask(z,q['case'],view,j)
            if not projections:
                projections={k:s.render(P,x,len(mask)) for k,x in positions.items()}
            ref=s.rot.reference(mask)
            for k,raw in projections.items():
                assert raw.shape==mask.shape
                y=s.corrected(raw,grid[j],params[j],1.)
                metrics=s.rot.compare(ref,y,s.rot.axis(y))
                metrics['opposite']=metrics['dice'] # static in every phase
                if k in CHECK:verify(metrics,old[key,k,j])
                records[k].append([metrics[a] for a in METRICS])
    assert all(len(obs)==len(frames) for obs in records.values())
    return [dict(**q,method=k,**dict(zip(METRICS,np.nanmedian(arr,axis=0))))
            for k,arr in records.items()]


def main():
    tic=time.monotonic()
    folders=[s.R6/'assisted_base',s.R6/'assisted_diff']
    old={(s.K(v),v['method'],int(v['frame'])):v for d in folders
         for v in s.rows(d/'frames.csv') if v['method'] in CHECK}
    reference={(s.K(v),v['method']):v for d in folders for v in s.rows(d/'folds.csv')}
    summary_old={v['method']:v for d in folders for v in s.rows(d/'summary.csv')}
    assert len(old)==173*len(CHECK)
    plan=s.objectives();folds=s.FOLDS[:-1]
    assert len(plan)==173 and len(folds)==15
    table=[];count=0
    for i,q in enumerate(folds):
        js=[int(x['frame']) for x in plan if x['key']==s.K(q)]
        assert len(js)==len(set(js))>0
        table.extend(score(q,js,old))
        count+=len(js)
        gc.collect()
        print('folds evaluated',i+1,round(time.monotonic()-tic,1),flush=True)
    assert count==173
    methods=list(dict.fromkeys(r['method'] for r in table))
    assert len(methods)==11 and len(table)==11*15
    results=[];ordered=[]
    for label in methods:
        obs=[r for r in table if r['method']==label]
        assert list(map(s.K,obs))==list(map(s.K,folds))
        assert [len({r['case'] for r in obs[j:j+3]}) for j in range(0,15,3)]==[1]*5
        delta=np.array([r['dice']-float(reference[s.K(r),'anchor']['dice']) for r in obs])
        case_delta=delta.reshape(5,3).mean(1)
        row=dict(method=label,**{k:float(np.mean([r[k] for r in obs])) for k in METRICS},
                 delta=float(case_delta.mean()),better_cases=int(sum(case_delta>0)),
                 min_loo=float((case_delta.sum()-case_delta.max())/4.))
        if label in CHECK:
            for v in obs:verify(v,reference[s.K(v),label])
            verify(row,summary_old[label])
            for k in ('delta','better_cases','min_loo'):
                assert abs(row[k]-float(summary_old[label][k]))<1.e-10
        ordered.extend(obs);results.append(row)
        print(label,*[round(row[k],6) for k in METRICS[:4]])
    OUT.mkdir(exist_ok=True,parents=True)
    s.rot.writecsv(OUT/'folds.csv',ordered)
    s.rot.writecsv(OUT/'summary.csv',results)
    print('frames per method',count,'peak MiB',s.rot.peak_mb(),'elapsed',round(time.monotonic()-tic,1))


if __name__=='__main__':main()
