"""Paired source-only amplitude control, frozen before seeing the target clock.

python -B source8_motion.py --freeze
python -B source8_motion.py --evaluate

All fitting inputs are already frozen derivatives of the two source views.
The no-clock score marginalizes 12 equally weighted phases per target mask,
before any temporal alignment. The synchronized score uses the held cine
only through the independently computed clock from seven_motion. Target
masks are used solely for retrospective scoring and reporting by visibility.
"""
import os
for k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[k]='1'
from pathlib import Path
from itertools import product
import sys,time,gc,hashlib,json
import numpy as np
import cv2 as cv
cv.setNumThreads(1)
cv.ocl.setUseOpenCL(False)
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'out/eight/source_motion'
SIX=ROOT/'out/six'
INPUT=ROOT/'out/dualclock'
RUNS=('body','body817')
MODES=('pair','full','stable','source','uniform','misweighted')
METRICS=('dice','axis_f1','thin','axis_precision','coverage')
SUBSETS=(('all',457),('selected',173),('excluded',284))
SCHEDULES=('no_clock','cine_clock','opposite')
TOL=1.e-9


def read(p):return json.loads(p.read_bytes())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()


def lock(p,rec):
    if p.exists():
        if read(p)!=rec:raise RuntimeError('Locked experiment differs from current specification')
    else:
        p.write_text(json.dumps(rec,indent=2,allow_nan=False),encoding='ascii')


def protocol():
    return dict(code=sha(Path(__file__)),modes=list(MODES),runs=list(RUNS),
                selection='No tuning. Primary source vs pair and full, all 457 frames. Secondary high 173, low 284.',
                criterion='In aligned all-frame analysis, require positive average Dice and >=4/5 study wins against each baseline, nonnegative average thin change, nonnegative average Dice in both visibility subsets.',
                primary='source',randomization='One common phase shift across 3 views and both seeds within each study; exact 12^5 complement with ties included. Descriptive only.',
                source='Two source masks and masked darkness at observed phases (already retained area >=30%), source camera matrices and slow drift; two independently seeded frozen displacement fields.',
                gate='Consensus power / (power + half-difference power + .25 cyclic second-difference power + 1e-8). Local support = .8 soft mask + .2 masked darkness at projected paired consensus, times area / peak area, Gaussian folded with sigma 1/12 cycle. Multiply stability by .25+.75*geometric_mean(support_A,support_B). Remove temporal mean.',
                controls='Uniform and shuffled weights matched on displacement RMS per seed and pair. Shuffle seed 4287, roll weights by six phases. Static, full and stability-only controls.',
                camera_only='No clock: average the 12 phase scores per mask. Held P and shape for rendering, no target clock.',
                auxiliary='Cine clock: after freezing, use held cine motion and pulse summaries as in seven_motion. Never modulate amplitude with target visibility. Opposite uses phase + 6.',
                reporting='Median per view, average three views per study, then equal study and seed weights.',
                frozen_sources={k:sha(SIX/k/'freeze.json') for k in RUNS},
                inputs=sha(INPUT/'inputs.json'))


def center(x):
    return x-x.mean(0,keepdims=True)


def quality(fields):
    # Different seeds are correlated estimates, not independent observations.
    consensus=center(.5*(fields[0]+fields[1]))
    residual=center(.5*(fields[0]-fields[1]))
    acc=np.roll(consensus,1,0)+np.roll(consensus,-1,0)-2*consensus
    def energy(x):return (x*x).sum(2).mean(0)
    power=energy(consensus)
    q=power/(power+energy(residual)+.25*energy(acc)+1.e-8)
    return consensus,q


def supported(x,mean,P,u,m,dark,drift):
    q=np.asarray(u,dtype=float)%1.
    bins=np.arange(12)[:,None]/12
    dist=((bins-q[None,:]+.5)%1.-.5)*12
    k=np.exp(-.5*dist**2)
    k/=k.sum(1,keepdims=True)
    area=m.sum((1,2),dtype=float)
    area/=area.max()
    values=[]
    for j,t in enumerate(q*12):
        i=int(t)%12
        pos=x+mean[i]*(1.-t%1)+mean[(i+1)%12]*(t%1)
        p=pos@P[:,:3].T+P[:,3]
        assert p[:,2].min()>0
        coord=(p[:,:2]/p[:,2:]+drift[j]).astype('f')
        im=(.8*m[j]+.2*dark[j]).astype('f')
        s=cv.remap(im,coord[:,None,:],None,cv.INTER_LINEAR).reshape(len(x))
        values.append(area[j]*s)
    return np.clip(k@np.asarray(values),0.,1.)


def rms(x):return np.sqrt(np.mean(np.square(x,dtype=float)))


def variants(x,pair,fulls,stability,gate):
    shuffle=np.random.default_rng(4287).permutation(len(x))
    shuffled=np.roll(gate[:,shuffle],6,axis=0)
    for f in fulls:
        ac=center(f-pair)
        src=center(ac*gate[...,None])
        fake=center(ac*shuffled[...,None])
        ratio=rms(src)/max(1.e-12,rms(ac))
        control=fake*(rms(src)/max(1.e-12,rms(fake)))
        assert np.isclose(rms(control),rms(src),atol=1.e-6)
        result=dict(pair=x+pair,full=x+f)
        for tag,d in [('stable',ac*stability[None,:,None]),('source',src),
                      ('uniform',ac*ratio),('misweighted',control)]:
            assert np.max(abs(d.mean(0)))<2.e-5
            result[tag]=x+pair+d.astype('f')
        yield result,float(ratio)


def fingerprint(sets):
    f=hashlib.sha256()
    for fields,_ in sets:
        for name in MODES:
            a=fields[name]
            assert a.shape==(12,7000,3) and np.isfinite(a).all()
            f.update(np.ascontiguousarray(a).tobytes())
    return f.hexdigest()


def make(key,h):
    src=INPUT/(key+'-train.npz')
    assert sha(src)==h
    paths=[]
    with np.load(src,allow_pickle=False) as data:
        x=data['xyz']
        fulls=[]
        for run in RUNS:
            p=SIX/run/(key+'.npz')
            digest=sha(p)
            assert digest==read(p.parent/'freeze.json')[key]['sha']
            paths.append(digest)
            with np.load(p,allow_pickle=False) as z:
                if not fulls:pair=z['pair']
                else:assert np.array_equal(pair,z['pair'])
                assert np.all(pair==pair[:1])
                fulls.append(z['full'])
        mean,stability=quality([f-pair for f in fulls])
        support=[supported(x,mean,*[data[k+tag] for k in ('P','u','mask','dark','drift')])
                 for tag in ('0','1')]
    fill=np.sqrt(support[0]*support[1])
    gate=stability[None,:]*(.25+.75*fill)
    assert np.isfinite(gate).all() and gate.min()>=0 and gate.max()<=1
    sets=list(variants(x,pair,fulls,stability,gate))
    record=dict(source=h,bodies=paths,hash=fingerprint(sets),
                rms_ratio=[v for _,v in sets],support=float(fill.mean()),
                stability=float(stability.mean()))
    return record,sets


def test():
    u=np.arange(12,dtype=float)/12
    d=np.sin(2*np.pi*u)[:,None,None]*np.ones((1,4,3))
    mean,stable=quality([d,d])
    assert np.allclose(mean,d) and stable.min()>.9
    assert np.all(quality([d,-d])[1]==0)
    x=np.array([[4.,4.,1.],[16.,16.,1.]])
    P=np.column_stack([np.eye(3),np.zeros(3)])
    m=np.zeros((12,20,20),'f');m[:,:10,:10]=1
    q=supported(x,np.zeros((12,2,3)),P,u,m,m,np.zeros((12,2)))
    assert np.allclose(q[:,0],1) and np.allclose(q[:,1],0)
    # Under a uniform unknown clock, phase rotation is immaterial.
    assert np.allclose(d.mean(0),np.roll(d,5,0).mean(0))


def freeze():
    test()
    OUT.mkdir(exist_ok=True,parents=True)
    lock(OUT/'protocol.json',protocol())
    rec={}
    for key,h in read(INPUT/'inputs.json').items():
        rec[key]=make(key,h)[0]
    assert len(rec)==16
    lock(OUT/'freeze.json',rec)
    print('locked',len(rec),'mean RMS ratio',round(np.mean([v['rms_ratio'] for v in rec.values()]),5),flush=True)

def reference(m,describe):
    mask,axis,tolerance,_=describe(m)
    thin=axis.astype(bool)&((cv.distanceTransform(m,cv.DIST_L2,cv.DIST_MASK_PRECISE)-.5)*512./len(m)<=2.)
    return (np.flatnonzero(mask).astype('i'),np.flatnonzero(axis).astype('i'),
            np.packbits(tolerance,bitorder='little'),np.flatnonzero(thin).astype('i'))


def scores(pred,refs):
    b,ax,tol,_=pred
    ids=np.flatnonzero(ax)
    i,j=ids//8,ids%8
    mask=b.ravel()
    t=tol.ravel()
    count=cv.countNonZero(b)
    rows=[]
    for cells,centers,packed,narrow in refs:
        dice=2.*mask[cells].sum()/(len(cells)+count)
        pr=float(((packed[i]>>j)&1).sum())/max(1,len(ids))
        rec=float(t[centers].sum())/max(1,len(centers))
        f=2*pr*rec/max(pr+rec,1.e-12)
        thin=float(t[narrow].mean()) if len(narrow) else np.nan
        rows.append((dice,f,thin,pr,rec))
    return np.array(rows)


def no_clock(key,record):
    # The target camera is read only after all 16 source-only predictions
    # are frozen. No target signal or phase estimates are needed here.
    from cal6_visibility import BASE,SRC,ARCH,ZipFile,manifest,verified,describe,render
    meta=read(BASE/key/'fit.json')
    assert sha(BASE/key/'fit.json')==read(BASE.parent/'freeze.json')[key]
    c,h=meta['case'],meta['held']
    if not h:return None
    assert h not in meta['pair']
    P=np.asarray(meta['cameras'][h])
    rec,sets=make(key,record['source'])
    assert rec==record
    src=SRC/key/'motion.npz'
    with np.load(src,allow_pickle=False) as a,np.load(INPUT/(key+'-train.npz'),allow_pickle=False) as b:
        assert np.array_equal(a['xyz'],b['xyz'])
    refs=[];idx=[];ratio=[]
    with ZipFile(ARCH/(c+'.zip')) as z:
        records=manifest(z,c,h)
        maximum=max(r[2] for r in records.values())
        for j,r in sorted(records.items()):
            m=verified(z,c,r)
            idx.append(j)
            ratio.append(r[2]/maximum)
            refs.append(reference(m,describe))
    matrix=np.empty((len(refs),2,len(MODES),12,len(METRICS)))
    for s,(fields,_) in enumerate(sets):
        for k,name in enumerate(MODES):
            if k==0 and s:
                matrix[:,s,0]=matrix[:,0,0]
                continue
            for b,points in enumerate(fields[name]):
                if k==0 and b:
                    matrix[:,s,k,b]=matrix[:,s,k,0]
                else:
                    matrix[:,s,k,b]=scores(describe(render(P,points,len(m))),refs)
    return c,meta['pair'][0],h,np.array(idx),np.array(ratio),matrix


def summarize(dataset,aligned):
    result=[]
    for category,expected in SUBSETS:
        groups={};counter=0
        for c,first,h,idx,ratio,scores_all in dataset:
            if aligned is None:
                # The expectation over a latent phase is NOT the score
                # of a time-averaged image or an inferred frame sequence.
                a=scores_all.mean(axis=3,keepdims=True)
            else:
                bins=aligned[c,first,h]
                shifts=(bins[:,None]+np.arange(12))%12
                a=np.take_along_axis(scores_all,shifts[:,None,None,:,None],axis=3)
            keep={'all':ratio>0,'selected':ratio>=.75,'excluded':ratio<.75}[category]
            counter+=int(keep.sum())
            groups.setdefault(c,[]).append(np.nanmedian(a[keep],axis=0))
        assert counter==expected and len(groups)==5 and all(len(v)==3 for v in groups.values())
        studies=np.stack([np.mean(groups[c],axis=0) for c in sorted(groups)])
        for seed,run in enumerate((*RUNS,'mean')):
            obs=studies[:,seed] if seed<2 else studies.mean(axis=1)
            for name,j in ([('no_clock',0)] if aligned is None else [('cine_clock',0),('opposite',6)]):
                for i,method in enumerate(MODES):
                    q=obs[:,i,j]
                    row=dict(group=category,frames=counter,run=run,timing=name,method=method,
                             **dict(zip(METRICS,q.mean(0))))
                    for ref in ('pair','full','uniform','misweighted'):
                        d=q-obs[:,MODES.index(ref),j]
                        diff=d[:,0]
                        row['delta_'+ref]=float(diff.mean())
                        row['wins_'+ref]=int(sum(diff>TOL))
                        row['drop_min_'+ref]=(diff.sum()-diff.max())/4
                        row['drop_max_'+ref]=(diff.sum()-diff.min())/4
                        for z,metric in enumerate(METRICS[1:3],1):
                            row[metric+'_delta_'+ref]=d[:,z].mean()
                            row[metric+'_wins_'+ref]=int(sum(d[:,z]>TOL))
                    row.update(phase_gain='',phase_wins='',phase_tail='')
                    if name=='cine_clock':
                        v=obs[:,i,:,0]
                        diff=v[:,0]-v[:,1:].mean(1)
                        row['phase_gain']=float(diff.mean())
                        row['phase_wins']=int(sum(diff>TOL))
                        null=np.zeros(1)
                        for x in v:null=(null[:,None]+x).ravel()
                        assert len(null)==12**5
                        row['phase_tail']=float((null>=v[:,0].sum()-TOL).mean())
                    result.append(row)
    return result


def evaluate():
    assert read(OUT/'protocol.json')==protocol()
    rec=read(OUT/'freeze.json')
    assert len(rec)==16 and set(rec)==set(read(INPUT/'inputs.json'))
    from cal6_visibility import csvout,peak,table
    t=time.monotonic()
    data=[]
    for key,record in rec.items():
        one=no_clock(key,record)
        if one is not None:data.append(one)
        print('scored views',len(data),'elapsed',round(time.monotonic()-t,1),'peak MiB',peak(),flush=True)
        gc.collect()
    assert len(data)==15
    unknown=summarize(data,None)
    csvout(OUT/'no_clock.csv',unknown)
    digest=sha(OUT/'no_clock.csv')
    lock(OUT/'no_clock_lock.json',dict(sha=digest,fields=sha(OUT/'freeze.json')))
    # Only now open derived motion and pulse data from the target cine.
    from seven_motion import clock
    aligned={}
    for c,first,h,idx,_,_ in data:
        bins=np.rint(clock(c,first,h)*12).astype('i')%12
        aligned[c,first,h]=bins[idx]
    matched=summarize(data,aligned)
    prior=table(ROOT/'out/seven/visibility_gate/summary.csv')
    worst=0.
    for row in matched:
        if row['method'] in ('pair','full') and row['timing']=='cine_clock':
            ref=next(r for r in prior if all(r[a]==row[a] for a in ('run','method','group')))
            err=max(abs(row[k]-float(ref[k])) for k in METRICS)
            worst=max(worst,err)
            assert err<1.e-8
    rows=unknown+matched
    assert sha(OUT/'no_clock.csv')==digest
    csvout(OUT/'summary.csv',rows)
    for r in rows:
        if r['run']=='mean' and (r['timing']=='cine_clock' or r['group']=='all'):
            print(r['timing'],r['group'],r['method'],*[round(r[k],6) for k in
                ('dice','axis_f1','thin','delta_pair','wins_pair','delta_full','wins_full')],flush=True)
    print('baseline error',worst,'seconds',round(time.monotonic()-t,1),'peak MiB',peak(),flush=True)


if __name__=='__main__':
    args=sys.argv[1:]
    if args==['--test']:test()
    elif args==['--freeze']:freeze()
    elif args==['--evaluate']:evaluate()
    elif not args:
        freeze()
        evaluate()
    else:raise ValueError('Expected --test, --freeze, --evaluate or no options')

