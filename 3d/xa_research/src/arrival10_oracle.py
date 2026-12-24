"""Diagnostic phase ceilings for the frozen 12-bin cube16 ensemble. Never exports a phase or updates a model."""
from arrival10 import (np,cv,BASE,ARCH,ml,sm,clock,D,read,sha,verified,manifest,describe,
                       render,peak,csvout,CYCLE,time,gc,ZipFile,matching,pooled,add,METRICS,
                       Path,sys,replay)

OUT=D.parent/'ten/arrival_oracle'
ORDER=np.array([0,1,11,2,10,3,9,4,8,5,7,6])
GROUPS=('all','high','weak','weak_pre','weak_post','matched_pre','matched_post','first','second')
METHODS=('pair','full','opposite','study_all','view_all','study','view','frame','frame_draw','transfer','transfer_gap')


def plan():
    return dict(code=sha(Path(__file__)),arrival=sha(Path(__file__).with_name('arrival10.py')),
       cube=sha(ml.OUT/'freeze.json'),scoring=sha(sm.__file__),clock=sha(Path(__file__).with_name('seven_motion.py')),
       groups=list(GROUPS),methods=list(METHODS),ties=ORDER.tolist(),
       target='Maximize Dice only. Mean over 2x2 draws then frames then views then studies. Report axis metrics at that choice. Median-by-view legacy check separately.',
       oracle='All 12 offsets relative to the cine clock. Group-specific study, view, frame and draw-within-frame oracle. study_all/view_all fit once across all 457 frames. No changes to geometry or timing models.',
       transfer='Opposite chronological half in each view (floor n/2 first). Fit all available labels there only. Repeat excluding training labels within one cardiac period of test half. Zero shift without training observations.',
       cohorts='Manual area >=75% of peak, below 75%, weak pre/post peak, disjoint weak pairs at <=5 percentage points, temporal halves. Retrospective diagnostics only.',
       loss='Fraction of mean 1-Dice eliminated relative to full. Also reduction of mean positive part (pair-full) over draws and frames before group pooling.')


def choose(v):
    return ORDER[np.argmax(v[...,ORDER],axis=-1)]


def select(s,q):
    j=np.broadcast_to(q,(len(s),))[:,None] if np.ndim(q)<2 else q
    return np.take_along_axis(s,j[:,:,None,None],axis=2)[:,:,0]


def transfer(v,t,period,gap):
    assert np.all(np.diff(t)>0) and period>0
    first=np.arange(len(t))<len(t)//2
    choices=np.zeros(len(t),'i')
    missing=np.zeros(len(t),bool)
    for test in (first,~first):
        train=~test
        if gap:
            train=train&(np.min(abs(t[:,None]-t[test]),axis=1)>=period)
        assert not np.any(test&train)
        if train.any():choices[test]=choose(v[train].mean(0))
        else:missing[test]=True
    return choices,missing


def test():
    s=np.zeros((8,4,12,5))
    s[:4,:,11,0]=1
    s[4:,:,2,0]=1
    shifts=choose(s[...,0].mean(1))
    assert np.all(select(s,shifts)[:,:,0]==1)
    assert np.all(select(s,choose(s[...,0]))[:,:,0]==1)
    assert choose(np.ones(12))==0
    for gap in (False,True):
        q,missing=transfer(s[...,0].mean(1),np.arange(8),2,gap)
        assert np.all(q==np.r_[np.full(4,2),np.full(4,11)]) and not missing.any()
    assert transfer(s[...,0].mean(1),np.arange(8),6,True)[1].all()


def one(key,rec):
    path=BASE/key/'fit.json'
    assert sha(path)==read(BASE.parent/'freeze.json')[key]
    meta=read(path)
    c,h=meta['case'],meta['held']
    if not h:return None
    assert h not in meta['pair']
    P=np.asarray(meta['cameras'][h])
    phases=np.rint(clock(c,meta['pair'][0],h)*12).astype('i')%12
    with np.load(CYCLE.parent/'pulse'/(c+'_'+h+'.npz'),allow_pickle=False) as p:
        times=p['t']
        period=float(p['period'])
    refs=[];frames=[];pixels=[]
    with ZipFile(ARCH/(c+'.zip')) as archive:
        for i,r in sorted(manifest(archive,c,h).items()):
            im=verified(archive,c,r)
            frames.append(i)
            pixels.append(r[2])
            refs.append(sm.reference(im,describe))
    n=len(refs)
    bins=phases[frames]
    t=times[frames]
    rel=np.asarray(pixels)/max(pixels)
    side=np.sign(t-t[np.argmax(rel)])
    side[rel==1]=0
    first=np.arange(n)<n//2
    groups=dict(all=np.ones(n,bool),high=rel>=.75,weak=rel<.75,weak_pre=(rel<.75)&(side<0),
        weak_post=(rel<.75)&(side>0),first=first,second=~first)
    a,b=matching(rel,side,bins,0,.75,.05,6).T
    groups.update(matched_pre=np.isin(np.arange(n),a),matched_post=np.isin(np.arange(n),b))
    static=np.empty((n,4,5))
    s=np.empty((n,4,12,5))
    def score(x):return sm.scores(describe(render(P,x,len(im))),refs)
    for i,(seed,tag) in enumerate([(37,''),(61,'61')]):
        p=ml.artifact(key,seed)
        assert sha(p)==rec['sha'+tag]
        with np.load(p,allow_pickle=False) as z:
            anchor=z['xyz']
            static[:,2*i:2*i+2]=score(anchor)[:,None]
            for j,suffix in enumerate(('','817')):
                assert z['full'+suffix].shape[0]==12
                for b,d in enumerate(z['full'+suffix]):
                    s[:,2*i+j,b]=score(anchor+d)
    s=np.take_along_axis(s,((bins[:,None]+np.arange(12))%12)[:,None,:,None],axis=2)
    assert np.isfinite(s[...,0]).all()
    v=s[...,0].mean(1)
    q,_=transfer(v,t,period,False)
    r,missing=transfer(v,t,period,True)
    return dict(c=c,groups=groups,s=s,static=static,v=v,q=q,r=r,missing=missing)


def evaluate(data,group):
    active=[(d,d['groups'][group]) for d in data if d['groups'][group].any()]
    means=[];meds=[];loss=[];n=fallback=0
    for d,idx in active:
        c=d['c']
        v=d['v'][idx]
        s=d['s'][idx]
        n+=int(idx.sum())
        fallback+=int(d['missing'][idx].sum())
        def avg(items):return choose(np.mean(items,axis=0))
        q0=avg([o['v'].mean(0) for o in data if o['c']==c])
        q1=avg([o['v'][ii].mean(0) for o,ii in active if o['c']==c])
        shifts=[0,6,q0,choose(d['v'].mean(0)),q1,choose(v.mean(0)),choose(v),
             choose(s[...,0]),d['q'][idx],d['r'][idx]]
        a=np.stack([d['static'][idx]]+[select(s,q) for q in shifts],axis=2)
        assert a.shape==(idx.sum(),4,len(METHODS),5)
        means.append((c,np.nanmean(a,axis=(0,1))))
        meds.append((c,np.nanmedian(a,axis=0).mean(0)))
        loss.append((c,np.maximum(a[:,:,0:1,0]-a[:,:,:,0],0).mean((0,1))))
    z=pooled(means)
    med=pooled(meds)
    shortfall=pooled(loss).mean(0)
    assert np.min(np.diff(z[:,[1,5,6,7,8],0],axis=1))>=-1.e-10
    out=[]
    for i,method in enumerate(METHODS):
        row=dict(group=group,method=method,frames=n,studies=len(z),views=len(active),gap_fallback_frames=fallback)
        for j,k in enumerate(METRICS):
            row[k]=float(np.nanmean(z[:,i,j]))
            row['median_'+k]=float(np.nanmean(med[:,i,j]))
            row['delta_full_'+k]=float(np.nanmean(z[:,i,j]-z[:,1,j]))
            row['delta_pair_'+k]=float(np.nanmean(z[:,i,j]-z[:,0,j]))
        add(row,'vs_full',z[:,i,0]-z[:,1,0])
        add(row,'vs_pair',z[:,i,0]-z[:,0,0])
        row['loss_recovered']=row['delta_full_dice']/(1-z[:,1,0].mean())
        row['shortfall']=shortfall[i]
        row['shortfall_recovered']=1-shortfall[i]/shortfall[1] if shortfall[1]>0 else ''
        out.append(row)
    return out


def main():
    test()
    cv.setNumThreads(1)
    cv.ocl.setUseOpenCL(False)
    OUT.mkdir(exist_ok=True,parents=True)
    sm.lock(OUT/'protocol.json',plan())
    data=[];start=time.monotonic()
    frozen=read(ml.OUT/'freeze.json')
    assert len(frozen)==16
    for key,rec in frozen.items():
        d=one(key,rec)
        if d is not None:data.append(d)
        gc.collect()
        print('views',len(data),'seconds',round(time.monotonic()-start,1),'peak MiB',peak(),flush=True)
    assert len(data)==15
    rows=[r for g in GROUPS for r in evaluate(data,g)]
    assert [r['frames'] for r in rows if r['method']=='full'][:7]==[457,173,284,210,74,56,56]
    replay([dict(group=r['group'],stage='all',method=r['method'],**{k:r['median_'+k] for k in METRICS}) for r in rows])
    csvout(OUT/'summary.csv',rows)
    for r in rows:
        if r['group'] in ('all','high','weak'):
            print(r['group'],r['method'],*[round(r[k],6) for k in ('dice','axis_f1','axis_precision','loss_recovered','shortfall_recovered')])


if __name__=='__main__':
    if '--test' in sys.argv:test()
    else:main()

