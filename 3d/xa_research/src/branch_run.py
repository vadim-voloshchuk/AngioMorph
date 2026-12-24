"""Local archive adapter. The reusable module and its synthetic test are separate."""
import os
for k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS','VECLIB_MAXIMUM_THREADS'):
    os.environ[k]='1'
from pathlib import Path
import csv,json,hashlib,time,gc,ctypes
from zipfile import ZipFile
import branch as b
import branch_test
import numpy as np
import cv2 as cv
cv.setNumThreads(1)
cv.ocl.setUseOpenCL(False)
ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'research'/'out'/'branch'
ARCH=Path('../work/batch/archives')
BASE=ROOT/'out'/'rot'
EXTRA=dict(case=('C%02d'%3),pair='AB',held=None)


def peak():
    if os.name=='nt':
        class Memory(ctypes.Structure):
            _fields_=[('cb',ctypes.c_ulong),('faults',ctypes.c_ulong),('peak',ctypes.c_size_t),
                      ('rest',ctypes.c_size_t*7)]
        q=Memory();q.cb=ctypes.sizeof(q)
        if ctypes.windll.psapi.GetProcessMemoryInfo(ctypes.c_void_p(-1),ctypes.byref(q),q.cb):
            return round(q.peak/2**20,2)


def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(p,r):p.write_text(json.dumps(r,ensure_ascii=False,allow_nan=False,indent=2,default=lambda v:v.tolist()),encoding='utf8')
def lock(p,r):
    if p.exists():assert read(p)==r
    else:save(p,r)
def write(file,rows):
    with open(OUT/file,'w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0]);writer.writeheader();writer.writerows(rows)
def key(q):return q['case']+'_'+q['pair']
def mask(z,c,k,i):
    data=z.read(c+'/'+k+'/masks/frame_%04d.png'%i)
    return cv.imdecode(np.frombuffer(data,np.uint8),cv.IMREAD_GRAYSCALE)>0


def inputs(q):
    c=q['case'];pair=q['pair']
    if q['held']:
        src=BASE/'pred'/key(q)
        assert sha(src/'fit.json')==read(BASE/'freeze.json')[key(q)]
        prior=read(src/'fit.json')
        assert prior['fit_views']==list(pair) and prior['held']==q['held']
        r=prior['models']['epigate']
        assert np.allclose(r['shift'],0)
        cams={k:np.asarray(p,float) for k,p in prior['cameras'].items()}
        with ZipFile(ARCH/(c+'.zip')) as z:
            masks=[mask(z,c,k,i) for k,i in zip(pair,r['frames'])]
        path=src/'epigate.npz'
        assert sha(path)==r['sha256']
    else:
        src=Path('runs/six')/c/'pair'
        cams={k:np.asarray(v['P'],float) for k,v in read(src/'cameras.json')['views'].items()}
        masks=[cv.imread(str(src/(k+'_mask.png')),cv.IMREAD_GRAYSCALE)>0 for k in pair]
        path=ROOT/'out'/'match'/'epigate'/(c+'.npz')
    with np.load(path,allow_pickle=False) as data:
        offsets=data['offsets'];x=data['xyz'];r=data['radii']
        paths=[(x[i:j],r[i:j]) for i,j in zip(offsets[:-1],offsets[1:])]
    return masks,cams,paths,sha(path)


def fit(q):
    name=key(q);target=OUT/'pred'/name
    target.mkdir(exist_ok=True,parents=True)
    file=target/'fit.json'
    if file.exists():return check(q)
    masks,cams,paths,source_sha=inputs(q)
    data=b.reconstruct(paths,masks,[cams[k] for k in q['pair']])
    if q['held']:
        data['held_matrix']=cams[q['held']]
        data['eligible']=b.projected(data,cams[q['held']],len(masks[0]))[3]
    pred=target/'hypotheses.npz'
    np.savez_compressed(pred,**data)
    record=dict(**q,input_views=list(q['pair']),n=len(masks[0]),prediction=sha(pred),source_sha=source_sha,
                protocol=sha(OUT/'protocol.json'),fragments=len(paths),proposals=len(data['source'])-len(paths),
                selected={m:int(np.sum(s&(data['source']>=0))) for m,s in zip(b.MODES,data['selected'])})
    save(file,record)
    return check(q)


def check(q):
    target=OUT/'pred'/key(q);r=read(target/'fit.json')
    assert all(r[k]==v for k,v in q.items())
    assert r['input_views']==list(q['pair']) and r['protocol']==sha(OUT/'protocol.json')
    assert sha(target/'hypotheses.npz')==r['prediction']
    return r


def score(q,old):
    name=key(q);c=q['case'];held=q['held']
    r=check(q)
    with np.load(OUT/'pred'/name/'hypotheses.npz',allow_pickle=False) as data:
        p=dict(data)
    n=r['n']
    proj=b.projected(p,p['held_matrix'],n)
    assert np.array_equal(proj[3],p['eligible'])
    scores=[];metrics=[];frames=[]
    with ZipFile(ARCH/(c+'.zip')) as z:
        prefix=c+'/'+held+'/masks/frame_'
        sizes={int(d[-8:-4]):int(mask(z,c,held,int(d[-8:-4])).sum()) for d in z.namelist() if d.startswith(prefix)}
        good={j:sz for j,sz in sizes.items() if sz*4>=3*max(sizes.values())}
        assert good==old
        for j in sorted(good):
            m=mask(z,c,held,j)
            flags,measures=b.evaluate(p,proj,b.reference(m),n)
            scores.append(flags)
            metrics.append(measures)
            frames.append(j)
    frac=np.mean(scores,axis=0)
    pass_=frac>=b.SPEC['frame_fraction']
    strict=pass_[0]&~pass_[1:].any(axis=0)
    values=np.asarray(metrics)
    med=np.nanmedian(values,axis=0)
    np.savez_compressed(OUT/'pred'/name/'evaluation.npz',frames=frames,flags=scores,
                        metrics=values,pass_rate=frac,exclusive=strict)
    result=[]
    branches=[]
    for h,(mode,chosen) in enumerate(zip(b.MODES,p['selected'])):
        links=p['source']>=0
        valid=p['eligible']&chosen
        added=valid&links
        signal=pass_[0]&valid
        random=pass_[1:,valid].sum()
        result.append(dict(**q,method=mode,frames=len(good),retained=int((chosen&~links).sum()),
            links=int((chosen&links).sum()),eligible=int(valid.sum()),supported=int(signal.sum()),
            exclusive=int((strict&valid).sum()),negative=int(random),
            eligible_links=int(added.sum()),supported_links=int((signal&added).sum()),
            exclusive_links=int((strict&added).sum()),negative_links=int(pass_[1:,added].sum()),
            precision=med[h,0],axis_f1=med[h,1],thin=med[h,2]))
        for i in np.flatnonzero(valid):
            branches.append(dict(**q,method=mode,index=int(i),bridge=bool(links[i]),frames=len(good),
                fraction=float(frac[0,i]),negative_max=float(frac[1:,i].max()),
                supported=bool(signal[i]),exclusive=bool(strict[i])))
    return result,branches


def aggregate(rows):
    out={}
    for k in ('retained','links','eligible','supported','exclusive','negative',
              'eligible_links','supported_links','exclusive_links','negative_links'):
        out[k]=sum(r[k] for r in rows)
    for k in ('precision','axis_f1','thin'):
        out[k]=float(np.mean([r[k] for r in rows]))
    for suffix in ('','_links'):
        den=out['eligible'+suffix]
        out['supported_rate'+suffix]=out['supported'+suffix]/den if den else None
        out['negative_rate'+suffix]=out['negative'+suffix]/(4*den) if den else None
    return out


def main():
    start=time.monotonic()
    OUT.mkdir(exist_ok=True,parents=True)
    folds=read(BASE/'protocol.json')['folds']
    assert len(folds)==15
    source={p.name:sha(p) for p in (Path(__file__),Path(b.__file__),Path(branch_test.__file__))}
    lock(OUT/'protocol.json',dict(spec=b.SPEC,sources=source,paired_folds=folds,extra=EXTRA,
        input='frozen epigate independent maxima, no held alignment; AB-only example prior pair cameras',
        retrospective=True,controls='all labelled frames area >=75% peak, median per fold, 3 folds per study',
        thin='at least 60% samples with projected radius <=2 at width 512 on both input detectors',
        support='central 84%, thin stations only, distance <=2 native px, oriented local PCA ratio >2',
        exclusive='supported and none of four fixed 8 px at 512 translated controls supported'))
    phantom=branch_test.phantom()
    write('phantom.csv',phantom)
    for q in folds+[EXTRA]:
        fit(q);gc.collect()
    lock(OUT/'freeze.json',{key(q):sha(OUT/'pred'/key(q)/'fit.json') for q in folds+[EXTRA]})
    with open(BASE/'frames.csv',encoding='utf-8-sig',newline='') as f:
        old=[r for r in csv.DictReader(f) if r['method']=='epigate']
    assert len(old)==173
    rows=[];branches=[]
    for q in folds:
        previous={int(r['frame']):int(r['manual_pixels']) for r in old if key(q)==key(r)}
        f,bb=score(q,previous)
        rows.extend(f);branches.extend(bb)
        gc.collect()
    cases=[];summary=[]
    for mode in b.MODES:
        group=[r for r in rows if r['method']==mode]
        assert len(group)==15 and sum(r['frames'] for r in group)==173
        for cid in sorted(set(r['case'] for r in group)):
            v=[r for r in group if r['case']==cid]
            assert len(v)==3
            cases.append(dict(method=mode,case=cid,**aggregate(v)))
        summary.append(dict(method=mode,**aggregate(group)))
    changes=[]
    for mode in b.MODES[1:]:
        for metric in ('precision','axis_f1','thin'):
            def values(name):return {r['case']:r[metric] for r in cases if r['method']==name}
            x,y=values('base'),values(mode)
            diff=np.array([y[c]-x[c] for c in sorted(x)])
            leave=[float(np.mean(np.delete(diff,i))) for i in range(len(diff))]
            changes.append(dict(method=mode,metric=metric,delta=float(np.mean(diff)),
                improved=int(np.sum(diff>1.e-9)),min_loo=min(leave),max_loo=max(leave)))
    for file,items in [('folds',rows),('cases',cases),('changes',changes),('branches',branches),('summary',summary)]:
        write(file+'.csv',items)
    save(OUT/'summary.json',dict(summary=summary,changes=changes,phantom=phantom,frames=173,
        folds=15,studies=5,peak_MiB=peak(),seconds=time.monotonic()-start,freeze_sha=sha(OUT/'freeze.json')))
    for r in summary:
        print(r['method'],*[r[k] for k in ('links','eligible','supported','negative','eligible_links','exclusive_links')],
              *[round(r[k],4) for k in ('precision','axis_f1','thin')])
    print('peak MiB',peak(),'seconds',time.monotonic()-start)

if __name__=='__main__':main()
