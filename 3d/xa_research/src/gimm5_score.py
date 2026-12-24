"""Verify previously frozen, pair-only geometry on unseen masks. Aggregates only."""
from pathlib import Path
import csv, gc, json, time, zipfile
from collections import defaultdict
import temporal_gate as tg
from temporal_gate import ROOT, np, cv, read, digest
import temporal_gate_score as s
import gimm5_geometry as match

OUT=ROOT/'research/out/five/gimm'
BASE=ROOT/'research/out'
METRICS=(*s.METRICS,'axis_precision','axis_recall')


def masks(points, P, n, cfg):
    baseline=s.scatter(tg.project(P,points['reference']),n)
    yield 'reference',baseline
    for m in cfg['methods']:
        for suffix in ('','_mutual'):
            name=m+suffix
            q=points[name]
            assert np.isfinite(q).all() and (q[:,3]>0).all()
            uv=tg.project(P,q[:,:3])
            xy=np.floor(uv+.5).astype('i')
            radii=np.clip(np.rint(q[:,3]/match.pitch(P,q[:,:3])).astype(int),
                          1,int(np.ceil(.05*n)))
            img=np.zeros((n,n),'u1')
            for center,r in zip(xy,radii):
                cv.circle(img,tuple(center),int(r),1,-1,cv.LINE_8)
            yield name,img
            if not suffix:
                # Common raster kernel as the reference, to isolate the width prior.
                yield name+'_fixed',s.scatter(uv,n)
                if m in cfg['unions']:
                    yield name+'_union',np.maximum(img,baseline)


def measure(k, jobs, cfg, old):
    meta=read(ROOT/'sync/out/check3d/pred'/k/'fit.json')
    h=meta['held']
    assert h not in meta['pair'] and k==meta['case']+'_'+meta['pair']
    P=np.asarray(meta['cameras'][h]);c=meta['case']
    targets=[]
    with zipfile.ZipFile(Path('../work/batch/archives')/(c+'.zip')) as z:
        for j in jobs:
            buf=z.read(f'{c}/{h}/masks/frame_{int(j):04d}.png')
            mask=np.uint8(cv.imdecode(np.frombuffer(buf,np.uint8),0)>0)
            targets.append(s.target(mask))
    summary={}
    with np.load(OUT/(k+'.npz'),allow_pickle=False) as z:
        assert z['reference'].shape==(7000,3)
        for method,image in masks(z,P,len(mask),cfg):
            packed=s.pack(image)
            vals=np.stack([s.compare(ref,packed) for ref in targets])
            if method=='reference':
                assert np.allclose(vals,[old[k,int(j)] for j in jobs],rtol=0,
                                   atol=1e-9,equal_nan=True)
            precision=[ref[3][packed[1]].mean() if len(packed[1]) else 0. for ref in targets]
            recall=[packed[2][ref[2]].mean() for ref in targets]
            summary[method]=np.nanmedian(np.column_stack([vals,precision,recall]),axis=0)
    return summary


def main():
    start=time.monotonic()
    cfg=read(OUT/'freeze.json')
    assert digest(Path(__file__).with_name('gimm5_predict.py'))==cfg['source']
    assert digest(OUT/'trained.npz')==cfg['learned']
    assert digest(Path(__file__).with_name('gimm5.py'))==read(OUT/'training.json')['source']
    for k,item in cfg['files'].items():
        assert digest(OUT/(k+'.npz'))==item['output_sha']
    assert len(cfg['files'])==16
    src=BASE/'assist4'
    assert read(src/'verified.json')['plan']==digest(src/'plan.json')
    jobs=read(src/'plan.json')['plans']
    old={(r['case']+'_'+r['pair'],int(r['frame'])):np.array([float(r[q]) for q in s.METRICS])
         for r in s.rows(BASE/'four/frames.csv') if r['method']=='static'}
    assert len(jobs)==15 and sum(map(len,jobs.values()))==len(old)==173
    assert jobs.keys()<=cfg['files'].keys()
    cases=sorted(set(k.split('_')[0] for k in jobs))
    assert len(cases)==5
    table=defaultdict(lambda:defaultdict(list))
    for k,frames in jobs.items():
        result=measure(k,frames,cfg,old)
        for method,val in result.items():
            table[method][k.split('_')[0]].append(val)
        gc.collect()
    assert all(len(q[c])==3 for q in table.values() for c in cases)
    avg={m:np.array([np.mean(q[c],axis=0) for c in cases]) for m,q in table.items()}
    rows=[]
    for method,v in avg.items():
        assert np.isfinite(v).all()
        row=dict(method=method,cases=len(cases),folds=len(jobs),frames=len(old),
                 **dict(zip(METRICS,v.mean(0))))
        suffix=next((x for x in ('_fixed','_mutual','_union') if method.endswith(x)),'')
        for ref in ('geometry'+suffix,'reference'):
            delta=v-avg[ref]
            for j,name in enumerate(METRICS):
                d=delta[:,j]
                key=name+'_vs_'+ref.split('_')[0]
                row[key]=d.mean()
                row[key+'_cases_better']=int((d>0).sum())
                row[key+'_min_loo']=float(((d.sum()-d)/4).min())
                row[key+'_max_loo']=float(((d.sum()-d)/4).max())
        rows.append(row)
        print(method,np.round(v.mean(0),6),row['dice_vs_geometry_cases_better'])
    with (OUT/'summary.csv').open('w',encoding='utf-8-sig',newline='') as f:
        wr=csv.DictWriter(f,fieldnames=rows[0]);wr.writeheader();wr.writerows(rows)
    summary=dict(peak_mib=tg.peak(),seconds=round(time.monotonic()-start,1),
                 verified_reference=len(old),freeze_sha=digest(OUT/'freeze.json'),
                 scored_pairs=len(jobs),pairs_total=len(cfg['files']),plan_sha=digest(src/'plan.json'))
    (OUT/'verified.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    print(summary['peak_mib'],summary['seconds'])


if __name__=='__main__':main()
