"""Input-only variance estimation with entire studies excluded. No target labels in training."""
from cal6_run import (np,OUT,BASE,SRC,score,baseline,posterior,project,shift_world,ARCH,ZipFile,
                      gc,sha,csvout,time,hashlib,peak,header,input_moments,resection)
from cal6_repeat import sample,offset


def moments(PQ,uv):
    _,gap=resection(*PQ,uv[:1],uv[1:])
    # Two independent zero-centred, isotropic offsets along the common
    # epipolar normal have expected squared separation twice their variance.
    tau2=float(gap[0]**2/2.)
    coords=[]
    for P,y in zip(PQ,uv):
        n=P[2,:3]
        principal=P[:2,:3]@n
        f=np.linalg.norm(P[:2,:3]-principal[:,None]*n,axis=1)
        coords.extend((y-principal)*P[2,3]/f)
    return np.array([tau2,np.mean(np.square(coords))])


def ratio(features):
    noise,total=np.mean(features,axis=0)
    # Isotropic weak-perspective approximation. Cap unresolvable variances.
    variance=max(total-noise,1.e-6)
    return float(np.clip(noise/variance,0.,2.))


def donors(k,features):
    case,pair=k.split('_')
    return [v for j,(h,v) in features.items() if h and j.split('_')[0]!=case and j.split('_')[1]==pair]


def test_cv():
    from cal6 import Sensor
    rng=np.random.default_rng(16)
    Ps=[
        Sensor(ab,11630.,7350.,(.31,.38),(468,628)).matrix() for ab in [(35.,-22.),(-12.,32.)]]
    center=rng.normal(size=(2048,3))*16.
    u=np.stack([project(P,center+rng.normal(size=center.shape)*8.) for P in Ps])
    lam=ratio([moments(Ps,uv) for uv in u.transpose(1,0,2)])
    assert abs(lam-.25)<.06
    objects={'first_AB':('C',1),'first_BC':('A',2),'second_BC':('A',3),
             'second_AB':('C',4),'third_AB':(None,5)}
    assert donors('first_AB',objects)==[4]
    return lam


def case_inputs(key):
    a,meta,x,ids=baseline(key)
    c,pair=key.split('_')
    with ZipFile(ARCH/(c+'.zip')) as z:
        cams=[header(z,c,k)[0] for k in pair]
        _,uv=input_moments(z,c,pair,a['frames'],ids,cams[0].size)
    PQ=[s.matrix() for s in cams]
    return a['held'],moments(PQ,uv)


def main():
    start=time.monotonic()
    print('synthetic ratio',test_cv(),flush=True)
    keys=sorted(p.parent.name for p in SRC.glob('*/motion.npz'))
    features={k:case_inputs(k) for k in keys}
    items={}
    stats=[]
    digest=hashlib.sha256()
    lam_values=[]
    for key in keys:
        a,meta,x,ids=baseline(key)
        c,pair=key.split('_')
        h=a['held']
        PQ=[np.asarray(meta['cameras'][k],float) for k in pair]
        assert not h or h not in pair
        cohort=donors(key,features)
        assert len(cohort)==(4 if h else 5)
        lam=ratio(cohort)
        own=ratio([features[key][1]])
        lam_values.append([lam,own])
        d=BASE/key
        assert sha(d/'guarded_rle.npz')==meta['grid']['guarded']['sha256']
        with np.load(d/'guarded_rle.npz',allow_pickle=False) as g:
            x2=sample(g['start'][g['keep']],g['stop'][g['keep']],int(g['side']),float(g['pitch']),g['center'])
        rec={}
        pred={}
        if h:
            H=np.asarray(meta['cameras'][h],float)
            with np.load(d/'guarded_largest.npz',allow_pickle=False) as v:
                n=len(v['pred'])
        for suffix,xyz in [('',x),('_again',x2)]:
            center=xyz.mean(0)
            for model,strength in [('nominal',0.),('fixed',.25),('excluded',lam),('pair_only',own)]:
                delta=offset(PQ,center,strength) if strength>0 else np.zeros(3)
                move=xyz+delta
                err=np.stack([np.linalg.norm(project(shift_world(P,delta),move)-project(P,xyz),axis=1) for P in PQ])
                assert err.max()<1.e-8
                name=model+suffix
                rec[name]=[err.mean(),np.percentile(err,95),0.,np.linalg.norm(delta)]
                if h:
                    y=project(H,move)
                    y.setflags(write=False)
                    pred[name]=y
                    digest.update(y.tobytes())
        if h:
            items[key]=(h,n,pred)
        stats.append(rec)
        gc.collect()
    assert len(items)==15 and len(stats)==16
    print('frozen',digest.hexdigest(),'peak',peak(),flush=True)
    rows=score(items,stats,references={k:'nominal_again' for k in stats[0] if k.endswith('_again')})
    for r in rows:
        mode=r['method'].split('_again')[0]
        weights={'nominal':np.array([0.]),'fixed':np.array([.25]),'excluded':np.array(lam_values)[:,0],
                 'pair_only':np.array(lam_values)[:,1]}[mode]
        r.update(lambda_med_16=float(np.median(weights)),lambda_min_16=float(min(weights)),
                 lambda_max_16=float(max(weights)))
    csvout(OUT/'cv.csv',rows)
    print('done',peak(),round(time.monotonic()-start,1),flush=True)


if __name__=='__main__':
    main()

