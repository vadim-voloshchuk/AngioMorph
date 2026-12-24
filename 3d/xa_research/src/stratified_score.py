"""Use previously frozen subsets and compare in the same held projections."""
import stratified as st
from stratified import np,ROOT,OUT,digest,read,tg,gc,peak,time
import temporal_gate_score as s
import csv,zipfile
from scipy.spatial import cKDTree
from pathlib import Path
cv=tg.cv
METRICS=('dice','axis_f1','thin','near_2u','p95_u')


def write(name,items):
    with (OUT/name).open('w',encoding='utf-8-sig',newline='') as f:
        wr=csv.DictWriter(f,fieldnames=items[0]);wr.writeheader();wr.writerows(items)


def run(k,jobs,prior):
    meta=read(ROOT/'sync/out/check3d/pred'/k/'fit.json')
    h=meta['held'];assert h not in meta['pair']
    P=np.asarray(meta['cameras'][h]);c=meta['case']
    with np.load(tg.SRC/(k+'-train.npz')) as z:x=z['xyz']
    with np.load(tg.OUT/(k+'.npz')) as z:
        keep={m:z[m] for m in ['full','profile',*['random_'+str(q) for q in tg.SEEDS]]}
    with np.load(OUT/(k+'.npz')) as z:keep.update(dict(z))
    refs=[]
    with zipfile.ZipFile(Path('../work/batch/archives')/(c+'.zip')) as z:
        for j in jobs:
            buf=z.read(f'{c}/{h}/masks/frame_{int(j):04d}.png')
            m=np.uint8(cv.imdecode(np.frombuffer(buf,np.uint8),0)>0)
            refs.append(s.target(m))
    uv=tg.project(P,x)
    stats={}
    for mode,idx in keep.items():
        assert len(np.unique(idx))==len(idx)==(7000 if mode=='full' else st.KEEP)
        p=s.pack(s.scatter(uv[idx],len(m)))
        metrics=np.nanmedian(np.array([s.compare(ref,p) for ref in refs]),axis=0)
        if (k,mode) in prior:assert np.allclose(prior[k,mode],metrics,rtol=0,atol=1.e-9)
        distances=cKDTree(x[idx]).query(x,workers=1)[0]
        stats[mode]=np.r_[metrics,np.mean(distances<=2.),np.percentile(distances,95)]
    stats['random']=np.mean([stats['random_'+str(q)] for q in tg.SEEDS],axis=0)
    return stats


def main():
    t=time.monotonic()
    cfg=read(OUT/'freeze.json')
    assert cfg['script']==digest(Path(st.__file__)) and cfg['previous']==digest(tg.OUT/'freeze.json')
    previous=read(tg.OUT/'freeze.json')
    for k,h in cfg['files'].items():
        assert digest(OUT/(k+'.npz'))==h
        assert digest(tg.OUT/(k+'.npz'))==previous['outputs'][k]
        assert digest(tg.SRC/(k+'-train.npz'))==previous['inputs'][k]
    jobs=read(OUT.parent/'assist4/plan.json')['plans']
    assert len(jobs)==15 and sum(map(len,jobs.values()))==173
    prior={(r['fold'],r['method']):[float(r[q]) for q in s.METRICS]
           for r in s.rows(tg.OUT/'folds.csv') if r['rendering']=='static'}
    data={};folds=[]
    for k,f in jobs.items():
        data[k]=run(k,f,prior)
        for method,v in data[k].items():folds.append(dict(fold=k,method=method,**dict(zip(METRICS,v))))
        gc.collect()
    cases=sorted(set(k.split('_')[0] for k in jobs))
    table={};case_rows=[]
    for m in next(iter(data.values())):
        a=[]
        for c in cases:
            group=[d[m] for k,d in data.items() if k.startswith(c+'_')]
            assert len(group)==3
            v=np.mean(group,axis=0)
            case_rows.append(dict(case=c,method=m,**dict(zip(METRICS,v))))
            a.append(v)
        table[m]=np.array(a)
    report=[]
    for m,a in table.items():
        row=dict(method=m,n=7000 if m=='full' else st.KEEP,**dict(zip(METRICS,a.mean(0))))
        for other in ('full','random','strat_random'):
            for j,name in enumerate(s.METRICS):
                change=a[:,j]-table[other][:,j]
                row[name+'_vs_'+other]=change.mean()
                row[name+'_wins_'+other]=int((change>0).sum())
        report.append(row)
        print(m,np.round(a.mean(0),5),(a[:,:3]>table['random'][:,:3]).sum(0))
    write('summary.csv',report);write('cases.csv',case_rows);write('folds.csv',folds)
    print('seconds',round(time.monotonic()-t,1),'peak',peak())


if __name__=='__main__':main()
