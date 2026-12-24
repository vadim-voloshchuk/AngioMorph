"""Aggregate controls for assisted 2-D registration on frozen static support.

No tuning. Opposite-parity temporal buffers apply both to signal statistics
and to global and local registration. Run in the original evaluation context.
"""
import os
for env in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[env]='1'
import time
import gc
import numpy as np
import cv2 as cv
import scalexa as sx
import dc6_register as reg
import dc6_regscore as sc
from collections import defaultdict
from zipfile import ZipFile
from pathlib import Path

cv.setNumThreads(1)
cv.ocl.setUseOpenCL(False)
OUTPUT=sc.R6/'assisted_base'


def frozen(q):
    key=sc.K(q)
    fp=sc.REG/(key+'.npz')
    expected=sc.read(sc.REG/'freeze.json')[key]
    assert sc.rot.sha(fp)==expected['sha'] and expected['negative']==0
    with np.load(fp,allow_pickle=False) as rec:
        params=rec['params'];disp=rec['disp']
    first=sc.read(sx.OUT/'freeze.json')
    assert first['code']==sc.rot.sha(Path(sx.__file__))
    assert first['lib']==sc.rot.sha(Path(sx.__file__).with_name('ceiling.py'))
    record=first['records'][key]
    raw=sx.OUT/(key+'.npz')
    assert sc.rot.sha(raw)==record['sha']
    assert sc.rot.sha(sx.SRC/key/'motion.npz')==record['source']
    with np.load(raw,allow_pickle=False) as rec:assert np.array_equal(params,rec['regular_near'])
    return params,disp


def controls(q,js,old):
    params,disp=frozen(q)
    x=sc.inp(q)['xyz']
    h=q['held'];case=q['case'];P=np.asarray(sc.fold(q)['cameras'][h])
    assert h not in q['pair']
    n_frames=len(params)
    vals=defaultdict(list)
    with ZipFile(sc.ARCH/(case+'.zip')) as archive:
        for parity in [0,1]:
            selected=[j for j in js if j%2==parity]
            if not selected:continue
            train=np.arange(1-parity,n_frames,2)
            assert not set(selected).intersection(train)
            with archive.open(f'{case}/{h}/cine.dcm') as fp:
                raw=[]
                for im in reg.pydicom.pixels.iter_pixels(reg._Reader(fp),indices=train.tolist()):
                    size=len(im)
                    raw.append(cv.resize(im,(reg.S,reg.S),interpolation=cv.INTER_AREA).astype('f'))
                assert len(raw)==len(train)
            static=sc.render(P,x,size)
            assert np.array_equal(static,sx.render(P,x,size)>0)
            templates=sx.templates(static)
            # Every field of this parity depends exclusively on the other
            # parity. Its temporal mean does not see the target pixels either.
            pooled=disp[parity::2].mean(0)
            for j in selected:
                # Exclude j-1 and j+1 even from temporal percentiles.
                idx=np.flatnonzero(abs(train-j)>=3)
                keep=train[idx]
                images=[raw[i] for i in idx]
                target=np.array([j])
                assert min(abs(keep-j))>=3 and (keep%2!=parity).all()
                fresh=sx.register(templates,keep,images,target,size)['regular_near'][0]
                fields={j:fresh}
                grid=reg.compute(images,fields,static.astype('u1'),keep,target,size)[0]
                # Same parity is important. Taking a field trained on the
                # opposite parity of the target would reintroduce frame j.
                k=j+6 if j+6<n_frames else j-6
                assert 0<=k<n_frames and k%2==parity and k!=j
                hypotheses={'anchor':(disp[j],params[j],0.),
                    'local':(disp[j],params[j],1.),
                    'reverse':(disp[j],params[j],-1.),
                    'spatial_flip':(np.ascontiguousarray(disp[j,::-1,::-1]),params[j],1.),
                    'offset_six':(disp[k],params[j],1.),
                    'mean_field':(pooled,params[j],1.),
                    'gap_anchor':(grid,fresh,0.),
                    'gap_local':(grid,fresh,1.)}
                ref=sc.rot.mask(archive,case,h,j)
                assert ref.shape==static.shape
                for label,(field,transform,gain) in hypotheses.items():
                    y=sc.corrected(static,field,transform,gain)
                    dice=float(2*(y&ref).sum()/(ref.sum()+y.sum()))
                    vals[label].append(dice)
                    if label in ('anchor','local'):
                        assert abs(old[sc.K(q),j,label]-dice)<1.e-10
            del raw,images
    assert all(len(v)==len(js) for v in vals.values())
    return {k:float(np.median(v)) for k,v in vals.items()}


def main():
    tic=time.monotonic()
    old={(sc.K(r),int(r['frame']),r['method']):float(r['dice']) for r in sc.rows(OUTPUT/'frames.csv')}
    plan=sc.objectives()
    assert len(plan)==173
    folds=sc.FOLDS[:-1]
    result=defaultdict(lambda:defaultdict(list))
    for i,q in enumerate(folds):
        js=[int(r['frame']) for r in plan if r['key']==sc.K(q)]
        assert js and len(set(js))==len(js)
        measured=controls(q,js,old)
        for name,value in measured.items():result[name][q['case']].append(value)
        gc.collect()
        print('finished',i+1,round(time.monotonic()-tic,1),flush=True)
    assert len(folds)==15
    for group in result.values():
        assert len(group)==5 and all(len(z)==3 for z in group.values())
    values={k:np.asarray([np.mean(group[c]) for c in sorted(group)]) for k,group in result.items()}
    for r in sc.rows(OUTPUT/'summary.csv'):
        if r['method'] in values:assert abs(values[r['method']].mean()-float(r['dice']))<1e-10
    rows=[]
    for k,y in values.items():
        row=dict(method=k,cases=5,folds=15,frames=len(plan),dice=float(y.mean()))
        for ref in ('anchor','local','gap_anchor'):
            d=y-values[ref]
            row['delta_vs_'+ref]=float(d.mean())
            row['wins_vs_'+ref]=int((d>1.e-10).sum())
            row['min_loo_vs_'+ref]=float(((d.sum()-d)/4).min())
            row['max_loo_vs_'+ref]=float(((d.sum()-d)/4).max())
        rows.append(row)
        print(k,round(y.mean(),6),round(row['delta_vs_anchor'],6),
              row['wins_vs_anchor'],row['wins_vs_local'],row['wins_vs_gap_anchor'])
    sc.rot.writecsv(OUTPUT/'control.csv',rows)
    print('seconds',round(time.monotonic()-tic,1),'peak MiB',sc.rot.peak_mb())


if __name__=='__main__':main()
