"""Locked extension with eight previously unused sampling offsets and two checks."""
from pathlib import Path
import itertools,time,gc,sys
import numpy as np
from radius7 import D, OUT, read, write, sha, sample_weights, displacement, axis_geometry, priorities
import radius7

DEST=OUT/'repeat'
SEEDS=(31,129,7,19,47,83,151,233,311,499)
METHODS=('resample','paired_thin','axis_share')
KEYS=('dice','axis_f1','thin','axis_precision','coverage')
TOL=1.e-10


def lock():
    DEST.mkdir(parents=True,exist_ok=True)
    src=D/'pairs'
    hashes=read(src/'freeze.json')
    var=read(D/'variance.json')
    protocol=dict(seeds=SEEDS,methods=METHODS,points=7000,code=sha(__file__),
                  model=sha(radius7.__file__),source=sha(src/'freeze.json'),
                  variance=sha(D/'variance.json'),check=SEEDS[:2],new=SEEDS[2:],
                  metrics=KEYS,control='173 selected by existing cycle protocol')
    p0=DEST/'protocol.json'
    if p0.exists():
        assert read(p0)==__import__('json').loads(__import__('json').dumps(protocol))
    else:
        write(p0,protocol)
    prev={s:OUT/('radius'+str(s)) for s in SEEDS[:2]}
    for r in prev.values():
        old=read(r/'protocol.json')
        assert old['code']==protocol['model'] and old['source']==protocol['source']
        assert old['variance']==protocol['variance']
    if (DEST/'freeze.json').exists():
        assert read(DEST/'freeze.json')['protocol']==sha(p0)
        return
    rec={}
    start=time.monotonic()
    for key,h in hashes.items():
        p=src/(key+'.npz')
        assert sha(p)==h
        with np.load(p,allow_pickle=False) as d:
            v={k:d[k] for k in ('x','masks','P')}
            xyz=d['xyz'][d['ismain']].astype(float)
        assert len(v['masks'])==len(v['P'])==2
        offset=displacement(v,var[key])
        x=v['x'].astype(float)
        pair=[axis_geometry(m,p,xyz) for m,p in zip(v['masks'],v['P'])]
        _,a,b=priorities(pair)
        del pair,_
        weights=(np.ones(len(xyz)),a,b)
        assert all(np.isfinite(w).all() and w.min()>0 for w in weights)
        ids=np.arange(len(xyz))
        samples=np.empty((len(SEEDS),len(METHODS),7000),dtype='i')
        for i,s in enumerate(SEEDS):
            for j,w in enumerate(weights):
                samples[i,j]=sample_weights(ids,w,s)
        fields=(xyz[samples]+offset-x).astype('f')
        assert np.isfinite(fields).all()
        for i,(seed,folder) in enumerate(prev.items()):
            old=folder/(key+'.npz')
            assert sha(old)==read(folder/'freeze.json')[key]['sha']
            with np.load(old,allow_pickle=False) as d:
                for j,mode in enumerate(METHODS):
                    assert np.all(d[mode]==fields[i,j])
        target=DEST/(key+'.npz')
        np.savez(target,uniform=weights[0],paired=a,share=b,indices=samples,delta=fields,
                 translation=offset,x=v['x'])
        rec[key]=dict(sha=sha(target),input=h)
        del v,weights,fields,samples,a,b,xyz,ids,w
        print('frozen pair',len(rec),round(time.monotonic()-start,1),flush=True)
    assert len(rec)==16
    write(DEST/'freeze.json',dict(protocol=sha(p0),pairs=rec))
    print('all weights and samples frozen; original 96 static fields reproduced exactly',flush=True)


def evaluate():
    freeze=read(DEST/'freeze.json')
    assert freeze['protocol']==sha(DEST/'protocol.json') and len(freeze['pairs'])==16
    for key,r in freeze['pairs'].items():
        assert sha(DEST/(key+'.npz'))==r['sha']
    # Import the held-view evaluation helper only after every pair is locked.
    import cal6_visibility as ev
    assert ev.KEYS[:5]==KEYS
    selections=[(r['key'],int(r['frame'])) for r in ev.table(ev.CYCLE/'frames.csv')
                if r['cut']=='largest' and r['offset']=='0']
    assert len(selections)==len(set(selections))==173
    known={}
    for s in SEEDS[:2]:
        for row in ev.table(OUT/('radius'+str(s))/'frames.csv'):
            if row['method'] in METHODS:
                k=s,row['case']+'_'+row['pair'],int(row['frame']),row['method']
                assert k not in known
                known[k]=np.array([float(row[m]) for m in KEYS])
    assert len(known)==173*2*3
    results=[]
    studies=[]
    worst=0.
    started=time.monotonic()
    for k in sorted(set(k for k,_ in selections)):
        meta=ev.BASE/k/'fit.json'
        assert sha(meta)==read(ev.BASE.parent/'freeze.json')[k]
        info=read(meta)
        c,h=info['case'],info['held']
        assert h and h not in info['pair']
        P=np.asarray(info['cameras'][h],float)
        with np.load(DEST/(k+'.npz'),allow_pickle=False) as d:
            x=d['x']
            pos=x+d['delta']
        frames=sorted(i for key,i in selections if key==k)
        scores=np.empty((len(frames),len(SEEDS),len(METHODS),len(KEYS)))
        with ev.ZipFile(ev.ARCH/(c+'.zip')) as z:
            full=ev.manifest(z,c,h)
            peak=max(v[2] for v in full.values())
            assert set(frames)=={j for j,r in full.items() if 4*r[2]>=3*peak}
            pred=None
            for t,frame in enumerate(frames):
                m=ev.verified(z,c,full[frame])
                if pred is None:
                    pred=[[ev.describe(ev.render(P,q,len(m))) for q in batch] for batch in pos]
                target=ev.describe(m)
                dist=ev.cv.distanceTransform(m,ev.cv.DIST_L2,ev.cv.DIST_MASK_PRECISE)
                thin=(target[1]&((dist-.5)*512./len(m)<=2.)).astype('u1')
                for i,s in enumerate(SEEDS):
                    for j,method in enumerate(METHODS):
                        v=ev.metric(target,thin,pred[i][j],full[frame][2]/peak)[:5]
                        scores[t,i,j]=v
                        if i<2:
                            ref=known.pop((s,k,frame,method))
                            assert np.allclose(v,ref,atol=TOL,rtol=0.,equal_nan=True)
                            worst=max(worst,float(np.nanmax(abs(v-ref))))
        studies.append(c)
        results.append(np.nanmedian(scores,axis=0))
        del pred,dist,thin,target,scores
        gc.collect()
        print('scored',len(results),ev.peak(),round(time.monotonic()-started,1),flush=True)
    assert len(results)==15 and len(set(studies))==5 and not known
    assert all(studies.count(c)==3 for c in set(studies))
    cases=np.stack([np.mean([z for z,name in zip(results,studies) if name==c],0) for c in sorted(set(studies))])
    assert cases.shape==(5,10,3,5) and np.isfinite(cases).all()
    score=cases.mean(0)
    byseed=[]
    for i,s in enumerate(SEEDS):
        for j,method in enumerate(METHODS):
            row=dict(seed=s,method=method)
            for m,name in enumerate(KEYS):
                row[name]=score[i,j,m]
                row['delta_'+name]=score[i,j,m]-score[i,0,m]
            byseed.append(row)
    summary=[]
    signs=np.array(list(itertools.product((-1,1),repeat=5)))
    for group,idx in [('new8',slice(2,None)),('original2',slice(0,2)),('all10',slice(None))]:
        for j,method in enumerate(METHODS):
            byperson=cases[:,idx,j]-cases[:,idx,0]
            effects=byperson.mean(1)
            seeds=byperson.mean(0)
            nseeds=len(seeds)
            global_gain=seeds.mean(0)
            both=(seeds[:,0]>TOL)&(seeds[:,2]>TOL)&(seeds[:,3]>=-TOL)
            for m,name in enumerate(KEYS):
                d=effects[:,m]
                leave=(d.sum()-d)/4
                a=seeds[:,m]
                summary.append(dict(group=group,method=method,metric=name,
                    value=float(score[idx,j,m].mean()),delta=global_gain[m],
                    paired_seed_sd=a.std(ddof=1),sampling_se=a.std(ddof=1)/np.sqrt(nseeds),
                    seed_min=a.min(),seed_max=a.max(),positive_seeds=int(sum(a>TOL)),
                    positive_studies=int(sum(d>TOL)),leave_min=leave.min(),leave_max=leave.max(),
                    sign_flip_2sided=float(np.mean(abs(signs@d)>=abs(d.sum())-TOL)),
                    joint_dice_thin_precision_seeds=int(both.sum())))
            print(group,method,*np.round(score[idx,j].mean(0),7),*np.round(global_gain,7),int(both.sum()),flush=True)
    ev.csvout(DEST/'summary.csv',summary)
    ev.csvout(DEST/'seeds.csv',byseed)
    write(DEST/'check.json',dict(frames=173,folds=15,studies=5,original_fields=96,
          compared_values=173*2*3*5,max_error=worst,peak_mib=ev.peak(),freeze=sha(DEST/'freeze.json')))
    print('replay max error',worst,flush=True)


if __name__=='__main__':
    lock()
    if '--lock-only' not in sys.argv:
        evaluate()
