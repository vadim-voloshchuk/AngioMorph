"""Frozen depth prior in a paired 7000-point compact renderer.

Exploratory follow-up to the inspector audit on the same held projections.
Both voxels and renderings are fixed before any scoring in this run. The two
references replay the earlier files exactly. This is not a new test cohort.
"""
from ray10_clinical import (c,SEEDS,rr,D,sp,st,np,Path,sha,read,write,K,digest,cKDTree,
                            tempfile,gc,time,ROOT,PRED,normal,sample_weights)
from ceiling import csvout
import sys,csv
DST=ROOT.parent/'depth'
BALANCE=ROOT/'balance'
METHODS=('cube16_uniform','balanced','depth_only','combined','combined_shuffle')
SCALE=60.
PERMUTE=1287
METRICS=('dice','axis_f1','thin','axis_precision')
TOL=1.e-10

def plan():
    return dict(code=sha(__file__),network=sha(ROOT/'models/freeze.json'),selection=sha(st.__file__),
        samplers=list(METHODS),seeds=list(SEEDS),points=K,groups=list(c.SETS),
        pairs=sha(D/'pairs/freeze.json'),prior=sha(PRED/'freeze.json'),baseline=sha(BALANCE/'freeze.json'),
        clinical_eval=sha(c.__file__),spread=sha(sp.__file__),renders=list(c.RENDERS),
        depth='maximum of the two optical z spans over all main-component voxels at each rounded native pixel',
        signals=['1','mean occupancy','exp(-depth/60)','product of occupancy and exp(-depth/60)',
                 'product after permutation of depth only with fixed seed 1287'],
        shuffle_seed=PERMUTE,scale=SCALE,allocation='cube16 uniform vs one common block 512, .18+.82 * w/mean(w), fit alpha=.65',
        aggregation='frame median per view per seed, then equal weight per view, study and seed',
        primary='all457, report each of the three variants, no selection',
        contrasts='against both cube16_uniform and balanced, plus shuffle as a specificity check',
        metrics=list(METRICS),tolerance=TOL,success='all 4 means strictly higher vs each reference on each raster, 16/16, delta > tolerance',
        context='exploratory follow-up on previously reviewed controls after depth audit, not a held-out cohort')

def fit(edges,raw,alpha):
    # Reproduce the 12 simultaneous updates of ray10_balance.fit.
    def mass(k,w=None):
        return np.bincount(k,weights=w,minlength=192*192)
    targets=[]
    for k in edges:
        t=mass(k).astype(float)**alpha
        targets.append(t*(len(k)/t.sum()))
    w=raw.copy()
    for _ in range(12):
        a,b=[(t/np.maximum(mass(k,w),1.e-12))[k] for k,t in zip(edges,targets)]
        w=normal(np.clip(w*np.sqrt(a*b),.055,5.))
    err=np.mean([abs(mass(k,w)-t).sum()/len(k)/2 for k,t in zip(edges,targets)])
    return w,err

def edge_span(xyz,P,n):
    assert len(P)==2
    edges=[]
    depth=np.zeros(len(xyz))
    for p in P:
        raw=xyz@p[:,:3].T+p[:,3]
        assert np.min(raw[:,2])>0.
        uv=raw[:,:2]/raw[:,2:]
        x,y=np.floor((uv+.5)*(192/n)).astype('i').clip(0,191).T
        edges.append(y*192+x)
        ij=np.floor(uv+.5).astype('i4')
        assert np.all((ij>=0)&(ij<n))
        k=ij[:,1]*n+ij[:,0]
        z=raw[:,2]/np.linalg.norm(p[2,:3])
        low=np.full(n*n,np.inf)
        high=np.full(n*n,-np.inf)
        np.minimum.at(low,k,z)
        np.maximum.at(high,k,z)
        depth=np.maximum(depth,high[k]-low[k])
    assert np.isfinite(depth).all()
    return edges,depth

def choose(xyz,lattice,P,n,score):
    rank=st.morton(lattice);order=np.argsort(rank,kind='stable')
    assert np.all(np.diff(rank[order].astype('i8'))>0)
    edges,depth=edge_span(xyz,P,n)
    assert score.shape==(len(xyz),2) and score.min()>=0 and score.max()<=1
    net=score.mean(1).astype(float)
    g=np.exp(-depth/SCALE)
    priors=(net,g,net*g,net*np.random.default_rng(PERMUTE).permutation(g))
    maps=[];errs=[]
    for v in priors:
        w,e=fit(edges,.18+.82*normal(v),.65)
        maps.append(w);errs.append(e)
    center=st.stratify(order,rank,16,[np.ones(len(xyz))],seeds=SEEDS,k=K)[0]
    other,diag=st.stratify(order,rank,512,maps,seeds=SEEDS,k=K)
    assert diag['cells']==1
    ids=np.concatenate([center,other],1)
    assert ids.shape==(len(SEEDS),len(METHODS),K)
    assert np.min(np.diff(np.sort(ids,axis=-1),axis=-1))>0
    return ids,errs

def synthetic():
    # Two coaxial cameras at different magnification: the narrower projected
    # channels split a three-point ray. Scaling P cannot alter measured length.
    p=np.array([[1.,0,0,0],[0,1.,0,0],[0,0,1.,0]])
    q=p.copy();q[0,0]=4.
    x=np.array([[0,0,1.],[0,0,4.],[1,0,8.],[3.,0,1.]])
    e,d=edge_span(x,[p,q],32)
    assert np.array_equal(d,[7.,7.,7.,0.])
    assert np.array_equal(d,edge_span(x,[q*2,p*3],32)[1])
    v=np.ones(len(x))
    a=fit(e,v,.65)[0]
    b=fit(e[::-1],v,.65)[0]
    assert np.allclose(a,b) and np.isclose(a.mean(),1.) and np.all(a>0)
    print('Depth scaling, maximum, camera exchange and balancing passed',flush=True)

def freeze():
    src=read(D/'pairs/freeze.json');marks=read(PRED/'freeze.json')
    prev=read(c.OUT/'freeze.json')
    frozen=read(BALANCE/'freeze.json')
    baseline=read(BALANCE/'protocol.json')['samplers']
    assert len(marks)==16 and set(marks)==set(src)==set(frozen['pos'])
    data={};diag=[];tv=[]
    files={};hashes={};pps_hash={}
    for i,(key,h) in enumerate(sorted(src.items())):
        p=D/'pairs'/(key+'.npz');net=PRED/p.name;old=rr.ROOT/'repeat'/p.name
        assert h==sha(p)==marks[key]['source'] and sha(net)==marks[key]['sha']
        assert sha(old)==read(rr.FREEZE)['pairs'][key]['repeat']
        with np.load(old,allow_pickle=False) as g:off=g['translation']
        with np.load(net,allow_pickle=False) as g:score=g['score']
        with np.load(p,allow_pickle=False) as z:
            xyz=z['xyz'][z['ismain']].astype(float)
            loc=(xyz-z['center'])*(400./float(z['size']))+199.5
            lattice=np.rint(loc).astype('i')
            assert np.max(abs(lattice-loc))<1.e-3 and lattice.min()>=0 and lattice.max()<400
            x=z['x'];n=z['masks'].shape[-1]
            ids,err=choose(xyz,lattice,z['P'],n,score)
            tv.append(err)
        pos=np.empty(ids.shape+(3,),dtype=np.result_type(x.dtype,np.float32))
        pps=np.empty((len(SEEDS),K,3),pos.dtype)
        spacing=[]
        for j,s in enumerate(SEEDS):
            pos[j]=x+(xyz[ids[j]]+off-x.astype(float)).astype('f')
            a=sample_weights(xyz,np.ones(len(xyz)),s)
            pps[j]=x+(a+off-x.astype(float)).astype('f')
            nn=[cKDTree(y).query(y,k=2,workers=1)[0][:,1] for y in pos[j]]
            spacing.append(np.percentile(nn,[10,50],axis=1).T)
        ref=BALANCE/p.name
        assert sha(ref)==frozen['files'][key] and digest(pps)==prev['pps'][key]==frozen['pps'][key]
        with np.load(ref,allow_pickle=False) as z:
            orig=z['pos']
            assert digest(orig)==frozen['pos'][key]
            assert digest(orig[:,[baseline.index(m) for m in METHODS[:2]]])==digest(pos[:,:2])
        dest=DST/p.name
        np.savez_compressed(dest,pos=pos)
        files[key]=sha(dest)
        hashes[key]=digest(pos)
        pps_hash[key]=digest(pps)
        data[key]=(n,pps)
        diag.append(spacing)
        print('frozen pair',i+1,rr.peak(),flush=True)
        del xyz,pos,ids,score,orig
        gc.collect()
    lock=DST/'freeze.json'
    result=dict(files=files,pos=hashes,pps=pps_hash,source=sha(PRED/'freeze.json'),protocol=sha(DST/'protocol.json'))
    if lock.exists():assert read(lock)==result
    else:write(lock,result)
    csvout(DST/'clinical_tv.csv',[dict(method=m,tv_mean=np.mean(a),tv_max=np.max(a))
        for m,a in zip(METHODS[1:],np.array(tv).T)])
    return data,np.stack(diag)

def replay():
    def table(path):
        with path.open(encoding='utf-8-sig') as f:
            return {(r['subset'],r['method'],r['render'],r['seed']):np.array([float(r[k]) for k in c.METRICS])
                    for r in csv.DictReader(f) if r['method'] in METHODS[:2]}
    here=table(DST/'seeds.csv')
    old=table(BALANCE/'seeds.csv')
    assert set(here)==set(old) and len(old)==96
    delta=max(float(np.max(abs(here[k]-old[k]))) for k in old)
    assert delta<TOL
    return delta

def contrasts(by_study):
    assert tuple(c.METRICS[:4])==METRICS and by_study.shape[:5]==(5,3,8,5,2)
    rows=[];gates=[]
    for g,subset in enumerate(c.SETS):
        values=by_study[:,g,:,:,:,:4]
        for j,m in enumerate(METHODS[2:],2):
            diff=values[:,:,j,None]-values[:,:,:2]
            assert diff.shape==(5,8,2,2,4)
            mean=diff.mean((0,1))
            gates.append(dict(subset=subset,method=m,primary=int(g==0),
                passed=int((mean>TOL).all()),improved=int((mean>TOL).sum()),required=16,
                worst_delta=mean.min(),joint_seeds=int((diff.mean(0)>TOL).all((1,2,3)).sum()),
                joint_studies=int((diff.mean(1)>TOL).all((1,2,3)).sum())))
            for k in ([0,1,4] if j!=4 else [0,1]):
                for b,regime in enumerate(c.RENDERS):
                    a=values[:,:,j,b]-values[:,:,k,b]
                    ds=a.mean(0);dp=a.mean(1)
                    loo=(dp.sum(0)-dp)/4
                    row=dict(subset=subset,method=m,reference=METHODS[k],render=regime,
                             joint_means=int((dp.mean(0)>TOL).all()),
                             joint_studies=int((dp>TOL).all(1).sum()),joint_seeds=int((ds>TOL).all(1).sum()))
                    for t,v in enumerate(METRICS):
                        row['delta_'+v]=dp[:,t].mean()
                        row['study_wins_'+v]=int((dp[:,t]>TOL).sum())
                        row['seed_wins_'+v]=int((ds[:,t]>TOL).sum())
                        row['loo_min_'+v]=loo[:,t].min()
                        row['loo_max_'+v]=loo[:,t].max()
                    rows.append(row)
    csvout(DST/'contrasts.csv',rows)
    csvout(DST/'gate.csv',gates)
    return gates

def main():
    if not __debug__:raise RuntimeError('Run without -O')
    synthetic()
    if '--test' in sys.argv:return
    DST.mkdir(parents=True,exist_ok=True)
    file=DST/'protocol.json'
    if file.exists():assert plan()==read(file)
    else:write(file,plan())
    if '--plan' in sys.argv:return
    if '--replay' in sys.argv:
        write(DST/'replay.json',dict(seed_replay_max_error=replay()))
        return
    data,spacing=freeze()
    # Use the original compact renderer and scorer, including exact PPS area.
    # Record the pooled array in this process only to compute paired contrasts.
    old=c.OUT,c.METHODS,c.summarize
    capture=[]
    def observe(ev,by_study,*args):
        capture.append(by_study.copy())
        return old[2](ev,by_study,*args)
    try:
        c.OUT,c.METHODS,c.summarize=DST,METHODS,observe
        with tempfile.TemporaryDirectory(dir=DST,prefix='render_') as stage_dir:
            stage=Path(stage_dir)
            records,area=c.render_all(stage,data)
            del data
            gc.collect()
            c.score(stage,records,area,spacing)
    finally:c.OUT,c.METHODS,c.summarize=old
    assert len(capture)==1
    gates=contrasts(capture[0])
    if (BALANCE/'seeds.csv').exists():
        write(DST/'replay.json',dict(seed_replay_max_error=replay()))
    for r in gates[:3]:
        print(r['method'],r['improved'],'of',r['required'],'strict mean gains',flush=True)

if __name__=='__main__':main()

