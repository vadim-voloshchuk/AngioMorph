"""Mask-free use of the target cine to gate a frozen 4D trajectory.
NOT blind to third-view pixels. Freeze all actions before reading any manual
control mask. The same integer phase assignment is shared by every method.
"""
import os
for k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[k]='1'
from pathlib import Path
import numpy as np
import cv2 as cv
import sys,time,gc
from itertools import product
from dc6_select import D,read,sha
import source8_motion as sm
import motion8_local as ml
from seven_motion import CYCLE,G,clock,wrap,phase
cv.setNumThreads(1)
cv.ocl.setUseOpenCL(False)
OUT=D.parent/'nine/phase_quality'
MODES=('pair','full','legacy','visibility','confidence','joint','permuted')
METRICS=sm.METRICS
PROFILE_WEIGHTS=np.array([.40,.15,.19,.19,.07])
BAND=.10
TOL=1.e-9


def plan():
    return dict(code=sha(Path(__file__)),clock=sha(Path(__file__).with_name('seven_motion.py')),
        cube=sha(ml.OUT/'freeze.json'),motion_code=sha(ml.__file__),
        source='cube16_uniform static and full, two layouts and two motion seeds',
        methods=list(MODES),access='Requires target cine motion/pulse features. No target label, position or area in gating.',
        quality='Geometric mean of channel-deletion lag agreement, current beat deletion lag agreement, local clock agreement, and relative temporal tracking quality.',
        lag='Same weighted five channels as seven_motion. Gaussian agreement sigma .10 cycles; mean of five channel exclusions. Hold out the beat floor(u) on the target clock.',
        local='Motion minus pulse cycle, after removing mean offset. Relative tracking quality clipped to [0,1] vs own upper quartile. Zero trust for unsupported refold.',
        rule='Amplitude 0 below .50, .5 below .75 and 1 otherwise. Joint uses minimum of confidence and cine visibility. Legacy hard gate at visibility .75. Permuted rotates confidence by half the number of frames within each visibility category.',
        negative='Opposite phase with identical gate. Exact 12^5 simultaneous phase shifts grouped by study.',
        primary='Joint on all 457: strictly positive changes in Dice, axis F1, thin recall and axis precision versus both pair and full, and Dice wins in at least 4/5 studies against each. Also require gain vs visibility-only to attribute efficacy to confidence.',
        aggregation='Median within each view then equal study and seed weighting; high vs low manual-area groups evaluated only after freezing.')


def corr(a,b):
    return np.stack([(a*np.roll(b,i,axis=1)).mean(1) for i in range(len(G))]).T


def safe_agreement(x):
    return np.exp(-.5*(wrap(x)/BAND)**2)


def level(x):
    return (x>=.50).astype('i')+(x>=.75).astype('i')


def rules(v,q):
    assert q.shape==v.shape and np.isfinite(q).all() and q.min()>=0 and q.max()<=1
    shuffle=q.copy()
    for k in range(3):
        ii=np.flatnonzero(level(v)==k)
        shuffle[ii]=np.roll(q[ii],len(ii)//2)
    a=np.stack([np.zeros_like(v),2*np.ones_like(v),2*(v>=.75),level(v),level(q),
                level(np.minimum(v,q)),level(np.minimum(v,shuffle))],axis=1).astype('u1')
    assert np.array_equal(np.sort(a[:,5]),np.sort(a[:,6]))
    return a


def features(name):
    u,wave=phase(name)
    paths=[CYCLE.parent/k/(name+'.npz') for k in ('motion','pulse')]
    with np.load(paths[0],allow_pickle=False) as m,np.load(paths[1],allow_pickle=False) as p:
        delta=np.unwrap((m['phase']-m['peak_phase'])*(2*np.pi))/(2*np.pi)-p['u']
        local=safe_agreement(delta-np.mean(delta))
        q=m['frame_quality'].astype(float)
        tracking=np.clip(q/max(.05,np.quantile(q,.75)),0.,1.)
        v=p['visibility'].astype(float)
        w=np.sqrt(p['visibility']*np.maximum(.05,m['frame_quality']))
        flow=p['flow']
        fields=[(u,w,[m['energy']]),
                (.5*(u[1:]+u[:-1]),np.sqrt(w[:-1]*w[1:]),[*flow[:,:3].T,np.linalg.norm(flow[:,3:5],axis=1)])]
    return u,wave,fields,v,local,tracking,[sha(p) for p in paths]


def refold(fields,omit):
    signals=[]
    for t,w,ys in fields:
        active=w*(np.floor(t)!=omit)
        if np.count_nonzero(active)<4:return None
        K=np.exp(-.5*(wrap(t[:,None]-G)/.055)**2)*active[:,None]
        for y in ys:
            x=(K.T@y)/(1.e-5+K.sum(0))
            signals.append((x-x.mean())/(np.std(x)+1.e-6))
    return np.stack(signals)


def quality(c,first,h):
    a=c+'_'+first;b=c+'_'+h
    _,reference,*rest=features(a)
    u,wave,fields,v,local,tracking,digests=features(b)
    assert np.allclose(refold(fields,np.inf),wave,atol=1.e-5)
    C=corr(reference,wave)
    lag=G[np.argmax(PROFILE_WEIGHTS@C)]
    phase_id=np.rint(((u+wrap(lag))%1.)*12).astype('i')%12
    assert np.array_equal(phase_id,np.rint(clock(c,first,h)*12).astype('i')%12)
    sublags=G[np.argmax((PROFILE_WEIGHTS[None,:]*(1-np.eye(5)))@C,axis=1)]
    channels=float(np.mean(safe_agreement(sublags-lag)))
    cycle=np.zeros_like(u)
    for k in np.unique(np.floor(u)):
        sub=refold(fields,k)
        if sub is not None:
            est=G[np.argmax(PROFILE_WEIGHTS@corr(reference,sub))]
            cycle[np.floor(u)==k]=safe_agreement(est-lag)
    trust=(channels*cycle*local*tracking)**.25
    return dict(phase=phase_id,levels=rules(v,trust),visibility=v,confidence=trust,
                channel=np.array(channels),beat=cycle,local=local,tracking=tracking),rest[-1]+digests


def test():
    v=np.array([0.,.49,.50,.70,.75,1.])
    q=np.array([.7,.1,.76,.01,.4,.9])
    z=rules(v,q)
    assert list(z[:,3])==[0,0,1,1,2,2]
    assert list(z[:,5])==[0,0,1,0,0,2]
    assert np.array_equal(z[:,2],2*(v>=.75))
    x=np.stack([np.sin(2*np.pi*G+i) for i in range(5)])
    assert np.argmax(PROFILE_WEIGHTS@corr(x,np.roll(x,-17,axis=1)))==17
    assert np.isclose(safe_agreement(.99),safe_agreement(-.01))


def freeze():
    test()
    OUT.mkdir(exist_ok=True,parents=True)
    sm.lock(OUT/'protocol.json',plan())
    source=read(ml.OUT/'freeze.json')
    assert len(source)==16
    if (OUT/'freeze.json').exists():
        assert len(read(OUT/'freeze.json'))==15
        return
    rec={}
    for k in source:
        c,pair=k.split('_')
        if sum(s.split('_')[0]==c for s in source)==1:continue
        h,=set('ABC')-set(pair)
        d,digests=quality(c,pair[0],h)
        p=OUT/(k+'.npz')
        np.savez_compressed(p,**d)
        rec[k]=dict(sha=sha(p),summaries=digests)
    assert len(rec)==15
    sm.lock(OUT/'freeze.json',rec)
    print('locked all target cine schedules',len(rec),flush=True)

def one(key,record,cloud):
    from cal6_visibility import BASE,manifest,verified,describe,render,ARCH,ZipFile
    p=OUT/(key+'.npz')
    assert sha(p)==record['sha']
    with np.load(p,allow_pickle=False) as d:
        phase_id=d['phase'];steps=d['levels'];vis=d['visibility'];conf=d['confidence']
        assert np.array_equal(steps,rules(vis,conf))
    p=BASE/key/'fit.json'
    assert sha(p)==read(BASE.parent/'freeze.json')[key]
    meta=read(p)
    c,h=meta['case'],meta['held']
    assert h and h not in meta['pair']
    P=np.asarray(meta['cameras'][h])
    idx=[];ratio=[];refs=[]
    with ZipFile(ARCH/(c+'.zip')) as z:
        records=manifest(z,c,h)
        maximum=max(r0[2] for r0 in records.values())
        for j,r0 in sorted(records.items()):
            mask=verified(z,c,r0)
            refs.append(sm.reference(mask,describe))
            idx.append(j)
            ratio.append(r0[2]/maximum)
    idx=np.array(idx)
    phase=phase_id[idx]
    amp=steps[idx].astype('i')
    bank=np.empty((len(idx),2,2,25,len(METRICS)))
    for i,(seed,tag) in enumerate([(37,''),(61,'61')]):
        p=ml.artifact(key,seed)
        assert sha(p)==cloud['sha'+tag]
        with np.load(p,allow_pickle=False) as data:
            x=data['xyz']
            bank[:,i,:,0]=sm.scores(describe(render(P,x,len(mask))),refs)[:,None]
            for j,suffix in enumerate(('','817')):
                f=data['full'+suffix]
                for b,d in enumerate(f):
                    for mode in (0,1):
                        pos=x+d if mode else x+.5*d
                        bank[:,i,j,1+12*mode+b]=sm.scores(describe(render(P,pos,len(mask))),refs)
    rolled=(phase[:,None,None]+np.arange(12))%12
    lookup=np.where(amp[:,:,None]==0,0,(amp[:,:,None]-1)*12+rolled+1)
    selected=np.take_along_axis(bank,lookup.reshape(len(idx),1,1,-1,1),axis=3)
    values=selected.reshape(len(idx),2,2,len(MODES),12,len(METRICS))
    result=[]
    for keep in (np.ones(len(idx),bool),np.asarray(ratio)>=.75,np.asarray(ratio)<.75):
        v=np.nanmedian(values[keep],axis=0)
        use=idx[keep]
        q=np.stack([amp[keep].mean(0)/2.,(amp[keep]>0).mean(0),(amp[keep]==2).mean(0)])
        result.append((v,q,int(keep.sum()),float(vis[use].mean()),float(conf[use].mean())))
    return c,result


def summarize(records):
    rows=[]
    for h,(group,total) in enumerate(zip(('all457','selected173','other284'),(457,173,284))):
        assert sum(data[h][2] for c,data in records)==total
        cases={}
        for c,data in records:cases.setdefault(c,[]).append(data[h])
        assert len(cases)==5 and all(len(v)==3 for v in cases.values())
        studies=np.stack([np.mean([z[0] for z in cases[k]],axis=0) for k in sorted(cases)])
        q=np.mean([z[h][1] for c,z in records],axis=0)
        visible=np.mean([z[h][3] for c,z in records])
        trust=np.mean([z[h][4] for c,z in records])
        for layout,i in [('cube37',0),('cube61',1),(ml.MODEL,2)]:
            s=studies[:,i] if i<2 else studies.mean(1)
            for run,j in [('body',0),('body817',1),('mean',2)]:
                z=s[:,j] if j<2 else s.mean(1)
                for k,mode in enumerate(MODES):
                    v=z[:,k,0]
                    item=dict(group=group,frames=total,layout=layout,run=run,method=mode,
                         visibility=visible,confidence=trust,amplitude=q[0,k],active=q[1,k],full_rate=q[2,k],
                         **dict(zip(METRICS,v.mean(0))))
                    for ref in ('pair','full','legacy','visibility','permuted'):
                        diff=v-z[:,MODES.index(ref),0]
                        for index,key in enumerate(METRICS):
                            prefix=key+'_vs_'+ref
                            d=diff[:,index]
                            item['delta_'+prefix]=d.mean()
                            item['wins_'+prefix]=int((d>TOL).sum())
                            if key=='dice':
                                item['drop_min_'+prefix]=(d.sum()-d.max())/4
                                item['drop_max_'+prefix]=(d.sum()-d.min())/4
                        item['joint_wins_vs_'+ref]=int(np.all(diff[:,:4]>TOL,axis=1).sum())
                    phase=z[:,k,:,0]
                    item['opposite']=phase[:,6].mean()
                    item['phase_gain']=float(np.mean(phase[:,0]-phase[:,1:].mean(1)))
                    item['phase_tail']=''
                    if i==2 and j==2:
                        null=np.zeros(1)
                        for seq in phase:null=(null[:,None]+seq).ravel()
                        assert len(null)==12**5
                        item['phase_tail']=float((null>=phase[:,0].sum()-TOL).mean())
                        print(group,mode,*[round(item[a],6) for a in ('amplitude','dice','axis_f1','thin',
                            'axis_precision','delta_dice_vs_pair','wins_dice_vs_pair','delta_dice_vs_full',
                            'wins_dice_vs_full','phase_tail')],flush=True)
                    rows.append(item)
    return rows


def evaluate():
    from cal6_visibility import table,csvout,peak
    assert read(OUT/'protocol.json')==plan()
    frozen=read(OUT/'freeze.json')
    assert len(frozen)==15
    cloud=read(ml.OUT/'freeze.json')
    records=[]
    t=time.monotonic()
    for key,entry in frozen.items():
        records.append(one(key,entry,cloud[key]))
        gc.collect()
        print('views',len(records),'seconds',round(time.monotonic()-t,1),'peak MiB',peak(),flush=True)
    rows=summarize(records)
    prior=table(ml.OUT/'summary.csv')
    errors=[]
    for row in rows:
        if row['method'] not in ('pair','full'):continue
        ref=next(r for r in prior if r['timing']=='cine_clock' and
                 all(r[k]==row[k] for k in ('group','layout','run','method')))
        errors.extend(abs(row[k]-float(ref[k])) for k in METRICS)
        errors.append(abs(row['opposite']-next(float(r['dice']) for r in prior if r['timing']=='opposite'
                and all(r[k]==row[k] for k in ('group','layout','run','method')))))
    assert len(errors)==324 and max(errors)<1.e-8
    print('replay',len(errors),'max error',max(errors),flush=True)
    csvout(OUT/'summary.csv',rows)


if __name__=='__main__':
    args=sys.argv[1:]
    if args==['--test']:test()
    elif args==['--freeze']:freeze()
    elif args==['--evaluate']:evaluate()
    elif not args:
        freeze()
        evaluate()
    else:raise ValueError('Use --test, --freeze, --evaluate or no arguments')

