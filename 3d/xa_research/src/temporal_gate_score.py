"""Evaluate only previously frozen support subsets on the third projection."""
import temporal_gate as tg
from temporal_gate import np,cv,OUT,ROOT,read,digest,peak,gc,time
from collections import defaultdict
from skimage.morphology import skeletonize
import csv,zipfile,json
from pathlib import Path
METRICS=('dice','axis_f1','thin')
DISK=(np.sum((np.indices((5,5))-2)**2,axis=0)<=4).astype('u1')
KERNEL=cv.getStructuringElement(cv.MORPH_ELLIPSE,(5,5))


def write(name,items):
    with (OUT/name).open('w',encoding='utf-8-sig',newline='') as f:
        wr=csv.DictWriter(f,fieldnames=items[0]);wr.writeheader();wr.writerows(items)


def rows(path):
    with path.open(encoding='utf-8-sig') as f:yield from csv.DictReader(f)


def scatter(x,n):
    out=np.zeros((n,n),'u1')
    p=np.floor(x+.5).astype('i')
    p=p[((p>=0)&(p<n)).all(1)]
    out[p[:,1],p[:,0]]=1
    return cv.dilate(out,KERNEL)


def pack(m):
    axis=skeletonize(m).astype('u1')
    return (np.flatnonzero(m).astype('i'),np.flatnonzero(axis).astype('i'),
            cv.dilate(axis,DISK).ravel())


def target(m):
    _,ax,expanded=pack(m)
    width=cv.distanceTransform(m,cv.DIST_L2,cv.DIST_MASK_PRECISE).ravel()[ax]
    return m.ravel(),m.sum(),ax,expanded,ax[(width-.5)*512./len(m)<=2.]


def compare(ref,pred):
    m,count,a,aa,thin=ref
    p,b,bb=pred
    overlap=m[p].sum()
    precision=aa[b].mean() if len(b) else 0.
    recall=bb[a].mean()
    return np.array([2*overlap/(count+len(p)),2*precision*recall/max(precision+recall,1e-10),
                     bb[thin].mean() if len(thin) else np.nan])


def run(k,jobs,old):
    with np.load(OUT/(k+'.npz'),allow_pickle=False) as z:decisions=dict(z)
    for m,ix in decisions.items():
        assert len(np.unique(ix))==len(ix)==(7000 if m=='full' else tg.KEEP)
    with np.load(tg.SRC/(k+'-train.npz')) as z:
        x=z['xyz'];U=z['cardiac']
    meta=read(ROOT/'sync/out/check3d/pred'/k/'fit.json')
    h=meta['held'];assert h not in meta['pair']
    P=np.asarray(meta['cameras'][h]);c=meta['case']
    by_phase=defaultdict(list)
    for j,r in jobs.items():by_phase[r['phase']].append(int(j))
    samples=defaultdict(list)
    with zipfile.ZipFile(Path('../work/batch/archives')/(c+'.zip')) as z:
        for phase,frames in by_phase.items():
            targets=[]
            for frame in frames:
                buf=z.read(f'{c}/{h}/masks/frame_{frame:04d}.png')
                mask=np.uint8(cv.imdecode(np.frombuffer(buf,np.uint8),0)>0)
                targets.append(target(mask))
            for rendering,pos in [('static',x),('cardiac',x+U[phase])]:
                uv=tg.project(P,pos)
                for method,indices in decisions.items():
                    pred=pack(scatter(uv[indices],len(mask)))
                    for j,ref in zip(frames,targets):
                        result=compare(ref,pred)
                        if method=='full':
                            assert np.allclose(old[k,j,rendering],result,rtol=0,atol=1.e-9,equal_nan=True)
                        samples[rendering,method].append(result)
    results=[]
    for rendering in ('static','cardiac'):
        values={m:np.nanmedian(samples[rendering,m],axis=0) for m in decisions}
        values['random']=np.mean([values['random_'+str(seed)] for seed in tg.SEEDS],axis=0)
        for m,v in values.items():
            results.append(dict(fold=k,rendering=rendering,method=m,frames=len(jobs),
                                **dict(zip(METRICS,v))))
    return results


def main():
    t=time.monotonic()
    locked=read(OUT/'freeze.json')
    assert locked['source']==digest(Path(tg.__file__))
    for k,h in locked['outputs'].items():
        assert digest(OUT/(k+'.npz'))==h
        assert digest(tg.SRC/(k+'-train.npz'))==locked['inputs'][k]
    src=OUT.parent/'assist4'
    assert read(src/'verified.json')['plan']==digest(src/'plan.json')
    jobs=read(src/'plan.json')['plans']
    old={(r['case']+'_'+r['pair'],int(r['frame']),r['method']):np.array([float(r[q]) for q in METRICS])
         for r in rows(OUT.parent/'four/frames.csv') if r['method'] in ('static','cardiac')}
    assert len(old)==346
    records=[]
    for k,frames in jobs.items():
        records+=run(k,frames,old)
        gc.collect()
    write('folds.csv',records)
    cases=sorted(set(r['fold'].split('_')[0] for r in records))
    assert len(cases)==5 and sum(map(len,jobs.values()))==173 and len(jobs)==15
    output=[];bycase=[]
    for rendering in ('static','cardiac'):
        table={}
        for method in ('full','random',*tg.VARIANTS,*['random_'+str(s) for s in tg.SEEDS]):
            table[method]=[]
            for c in cases:
                v=[r for r in records if r['fold'].startswith(c+'_') and
                   r['method']==method and r['rendering']==rendering]
                assert len(v)==3
                avg=np.mean([[r[q] for q in METRICS] for r in v],axis=0)
                table[method].append(avg)
                bycase.append(dict(case=c,method=method,rendering=rendering,**dict(zip(METRICS,avg))))
            table[method]=np.array(table[method])
        for m,a in table.items():
            row=dict(rendering=rendering,method=m,n=7000 if m=='full' else tg.KEEP,
                     **dict(zip(METRICS,a.mean(0))))
            for comp in ('random','full'):
                delta=a-table[comp]
                for i,q in enumerate(METRICS):
                    change=delta[:,i]
                    leave=(change.sum()-change)/4
                    row[q+'_vs_'+comp]=change.mean()
                    row[q+'_wins_'+comp]=int((change>0).sum())
                    row[q+'_min_loo_'+comp]=leave.min();row[q+'_max_loo_'+comp]=leave.max()
            output.append(row)
            if not m.startswith('random_'):
                print(rendering,m,np.round(a.mean(0),5),np.round((a-table['random']).mean(0),5),
                      (a>table['random']).sum(0))
    write('summary.csv',output);write('cases.csv',bycase)
    summary=dict(peak_mib=peak(),seconds=round(time.monotonic()-t,1),frames=173,
                 full_reproduced=346,freeze_sha=digest(OUT/'freeze.json'))
    (OUT/'verified.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    print(summary['peak_mib'],summary['seconds'])


if __name__=='__main__':main()
