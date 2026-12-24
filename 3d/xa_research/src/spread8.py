"""Static point spread and exact projected-area controls with fresh offsets.

Predefine schedules before projection. Store only aggregate results and
content digests; binary projections exist only in the temporary local stage.
"""
import os
for v in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[v]='1'
from pathlib import Path
import tempfile,time,itertools,hashlib,json,gc,sys,csv
import numpy as np
from scipy.spatial import cKDTree
import cv2 as cv
import strata8 as st
cv.setNumThreads(1)
cv.ocl.setUseOpenCL(False)

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'out/eight/spread'
SEEDS=(37,61,101,173,257,347,433,571)
METHODS=('uniform_pps','morton','cube16_uniform','cube16_axis','best4')
METRICS=('dice','axis_f1','thin','axis_precision','coverage')
SETS=('all457','selected173','other284')
RENDERS=('native','fixed_area')
TOL=1.e-10
K=7000


def digest(a):
    return hashlib.sha256(memoryview(np.ascontiguousarray(a))).hexdigest()


def choose4(xyz,order,rank,initial,seed):
    """Fixed cube quotas. Voronoi split of the local Morton rank sequence.

    One fixed anchor plus three distinct candidate ranks if feasible per
    interval. Eight batched updates choose the best nearest-neighbour spacing
    among these candidates; each update ignores its own old anchor.
    """
    rng=np.random.default_rng([int(seed),401])
    keys=rank[order]>>12
    start=np.r_[0,np.flatnonzero(keys[1:]!=keys[:-1])+1]
    stop=np.r_[start[1:],len(keys)]
    at=np.searchsorted(rank[order],rank[initial])
    assert np.array_equal(order[at],initial) and np.all(np.diff(at)>0)
    cell=np.searchsorted(start,at,side='right')-1
    bounds=(at[1:]+at[:-1])//2+1
    lo=np.where(np.r_[True,np.diff(cell)!=0],start[cell],np.r_[0,bounds])
    hi=np.where(np.r_[np.diff(cell)!=0,True],stop[cell],np.r_[bounds,len(keys)])
    assert np.all((lo<=at)&(at<hi))
    count=hi-lo-1
    offset=((np.arange(3)[None,:]+rng.random((len(at),1)))*count[:,None]/3).astype(int)
    candidate=lo[:,None]+offset
    candidate+=candidate>=at[:,None]
    candidate[count==0]=at[count==0,None]
    cand=order[np.column_stack((at,candidate))]
    assert np.all(keys[at,None]==rank[cand]>>12)
    out=initial.copy()
    for block in np.array_split(rng.permutation(len(initial)),8):
        if not len(block):continue
        proposed=cand[block]
        tree=cKDTree(xyz[out])
        d,idx=tree.query(xyz[proposed],k=2,workers=1)
        nearest=np.where(idx[:,:,0]==block[:,None],d[:,:,1],d[:,:,0])
        out[block]=proposed[np.arange(len(block)),nearest.argmax(1)]
    assert len(np.unique(out))==len(initial)
    assert np.array_equal(rank[initial]>>12,rank[out]>>12)
    return out


def fixed_mask(points,n,k):
    """Exactly k detector pixels. Input is continuous 2-D projected positions only.

    d=3*dx^2+4*dy^2 from rounded centres, d<=16 reproduces OpenCV's
    MORPH_ELLIPSE 5x5. Ties use unrounded distances then raster index.
    Expand the search until the first excluded offset cannot affect rank k.
    """
    anchors=np.floor(points+.5).astype('i')
    allowed=((anchors>=0)&(anchors<n)).all(1)
    dx,dy=(points[allowed]-anchors[allowed]).T
    x,y=anchors[allowed].T
    assert len(x)>0 and 0<k<=n*n
    r=2
    while True:
        stride=n+2*r
        flat=np.full(stride**2,np.inf)
        ids=(y+r)*stride+x+r
        limit=3*(r+1)**2
        for a,b in itertools.product(range(-r,r+1),repeat=2):
            price=3*a*a+4*b*b
            if price>=limit:continue
            # Strictly monotone secondary distance in [0,1).
            d2=(dx-a)**2+(dy-b)**2
            np.minimum.at(flat,ids+a+stride*b,price+d2/(1.+d2))
        cost=flat.reshape(stride,stride)[r:r+n,r:r+n].ravel()
        fin=np.flatnonzero(np.isfinite(cost))
        if len(fin)>=k:break
        r+=1
        assert r<=n
    vals=cost[fin]
    cutoff=np.partition(vals,k-1)[k-1]
    native=(cost<17.).astype('u1').reshape(n,n)
    out=(cost<cutoff).astype('u1')
    missing=k-int(out.sum())
    out[fin[vals==cutoff][:missing]]=1
    assert out.sum()==k
    matched=out.reshape(n,n)
    if native.sum()>=k:
        assert np.all(matched<=native)
    else:
        assert np.all(native<=matched)
    return native,matched


def test():
    assert not set(SEEDS)&set(st.SEEDS)
    ijk=np.indices((22,20,19)).reshape(3,-1).T
    rank=st.morton(ijk)
    order=np.argsort(rank)
    orig,_=st.stratify(order,rank,16,[np.ones(len(ijk))],SEEDS,k=512)
    chosen=choose4(ijk,order,rank,orig[0,0],SEEDS[0])
    assert np.array_equal(chosen,choose4(ijk,order,rank,orig[0,0],SEEDS[0]))
    anchors=np.array([[-.1,.2],[3.1,2.7],[3.1,2.7],[9.2,7.2],[11.,11.],[-2.,7.]])
    n=12
    base=np.zeros((n,n),'u1')
    base[[0,3,7,11],[0,3,9,11]]=1
    base=cv.dilate(base,cv.getStructuringElement(cv.MORPH_ELLIPSE,(5,5)))
    xy=np.indices((n,n))[::-1].reshape(2,-1).T
    uv=anchors[:-1]
    diff=xy[:,None]-np.floor(uv+.5)
    score=np.sum(diff*diff*[3,4],axis=-1)
    second=np.sum((xy[:,None]-uv)**2,axis=-1)
    labels=np.min(score+second/(1+second),axis=1)
    for k in (3,int(base.sum()),80,140):
        native,equal=fixed_mask(anchors,n,k)
        assert np.array_equal(native,base)
        ref=np.zeros(n*n,'u1')
        ref[np.argsort(labels,kind='stable')[:k]]=1
        assert np.array_equal(equal.ravel(),ref)
        if k==base.sum():assert np.array_equal(base,equal)
    print('synthetic quota and area tests passed',flush=True)


def select(key,h,old):
    import radius7_keys as r
    from dc6_select import D,sample_weights
    p=D/'pairs'/(key+'.npz')
    prev=r.ROOT/'repeat'/p.name
    assert h==r.file_digest(p)==old['source'] and r.file_digest(prev)==old['repeat']
    with np.load(p,allow_pickle=False) as z:
        xyz=z['xyz'][z['ismain']].astype(float)
        n=z['masks'].shape[-1]
        x=z['x']
        loc=(xyz-z['center'])*(400./float(z['size']))+199.5
    with np.load(prev,allow_pickle=False) as z:
        a,b=z['paired'],z['share']
        offset=z['translation']
        assert np.array_equal(x,z['x'])
    assert [r.digest(a),r.digest(b)]==old['weights'][1:3]
    uniform=np.ones(len(xyz))
    axis=.5*(a/a.mean()+b/b.mean())
    del a,b
    lattice=np.rint(loc).astype('i')
    assert np.max(abs(lattice-loc))<1.e-3
    rank=st.morton(lattice)
    order=np.argsort(rank,kind='stable')
    ids=np.arange(len(xyz))
    del loc,lattice
    strat,diag=st.stratify(order,rank,16,[uniform,axis],seeds=SEEDS,k=K)
    assert diag['capped_cell_maps']==0
    pos=np.empty((len(SEEDS),len(METHODS),K,3),dtype=np.result_type(x.dtype,np.float32))
    spacing=[]
    for j,s in enumerate(SEEDS):
        systematic=sample_weights(ids,uniform,s)
        morton=order[systematic]
        best=choose4(xyz,order,rank,strat[j,0],s)
        selected=np.stack((systematic,morton,strat[j,0],strat[j,1],best))
        assert np.all(np.diff(np.sort(selected,axis=1),axis=1)>0)
        pos[j]=x+(xyz[selected]+offset-x.astype(float)).astype('f')
        nn=[cKDTree(xyz[q]).query(xyz[q],k=2,workers=1)[0][:,1] for q in selected]
        spacing.append(np.percentile(nn,[10,50],axis=1).T)
    return pos,n,np.array(spacing)


def all_sources():
    import radius7_keys as r
    from dc6_select import D,read,sha,write
    OUT.mkdir(exist_ok=True,parents=True)
    spec=dict(samplers=list(METHODS),seeds=list(SEEDS),cube_width=16,methods=list(RENDERS),
              score=list(METRICS),groups=list(SETS),code=sha(__file__),helper=sha(st.__file__),
              source=sha(D/'pairs/freeze.json'),prior=sha(r.FREEZE),samples=K,
              area='PPS mask pixel count; ellipse kernel distance then subpixel distance then raster',
              primary='all457',accept='increase in thin recall with no Dice or axis precision decrease')
    path=OUT/'protocol.json'
    if path.exists():assert read(path)==spec
    else:write(path,spec)
    old=read(r.FREEZE)['pairs']
    data={}
    diag=[]
    start=time.monotonic()
    for key,h in sorted(read(D/'pairs/freeze.json').items()):
        v,n,spacing=select(key,h,old[key])
        data[key]=(v,n)
        diag.append(spacing)
        gc.collect()
        print('input',len(data),r.peak(),round(time.monotonic()-start,1),flush=True)
    assert len(data)==16
    write(OUT/'sources.json',dict(protocol=sha(path),content=[digest(p) for p,_ in data.values()]))
    return data,np.stack(diag)


def render_all(stage,data):
    # This phase has access to camera matrices only. All detector widths above
    # were derived from the two input arrays. No control labels or sizes enter.
    import radius7_keys as rr
    from dc6_select import read,sha,write
    from ceiling import render
    camera_root=ROOT.parent/'sync/out/check3d/pred'
    frozen=read(camera_root.parent/'freeze.json')
    marks=read(OUT/'sources.json')
    records=[]
    areas=[]
    start=time.monotonic()
    for i,(key,(pos,n)) in enumerate(data.items()):
        assert digest(pos)==marks['content'][i]
        m=camera_root/key/'fit.json'
        assert sha(m)==frozen[key]
        meta=read(m)
        h=meta['held']
        if not h:continue
        assert h not in meta['pair']
        P=np.asarray(meta['cameras'][h],float)
        area=np.empty((len(SEEDS),len(METHODS)),int)
        assert n%8==0
        packed=np.empty((len(SEEDS),len(METHODS),2,n,n//8),'u1')
        for s,batch in enumerate(pos):
            k=int(render(P,batch[0],n).sum())
            for j,p in enumerate(batch):
                uv=p@P[:,:3].T+P[:,3]
                assert np.all(uv[:,2]>0.)
                native,equal=fixed_mask(uv[:,:2]/uv[:,2:],n,k)
                assert np.array_equal(native,render(P,p,n))
                if j==0:assert np.array_equal(native,equal)
                area[s,j]=int(native.sum())
                assert equal.sum()==k
                packed[s,j,0]=np.packbits(native,axis=1)
                packed[s,j,1]=np.packbits(equal,axis=1)
        path=stage/('%02d.npy'%i)
        np.save(path,packed,allow_pickle=False)
        records.append((i,key,meta['case'],h,rr.file_digest(path)))
        areas.append(area/area[:,:1])
        print('camera',len(records),rr.peak(),round(time.monotonic()-start,1),flush=True)
    assert len(records)==15
    write(OUT/'renders.json',dict(source=sha(OUT/'sources.json'),content=[r[-1] for r in records]))
    return records,np.stack(areas)


def evaluate_one(ev,file,c,h,selected):
    refs=[]
    chosen=[]
    bank=np.load(file,allow_pickle=False,mmap_mode='r')
    with ev.ZipFile(ev.ARCH/(c+'.zip')) as z:
        full=ev.manifest(z,c,h)
        maximum=max(r[2] for r in full.values())
        assert {j for j,v in full.items() if v[2]*4>=maximum*3}==selected
        for j,r in sorted(full.items()):
            m=ev.verified(z,c,r)
            assert m.shape==(bank.shape[-2],bank.shape[-1]*8)
            truth=ev.describe(m)
            d=cv.distanceTransform(m,cv.DIST_L2,cv.DIST_MASK_PRECISE)
            thin=(truth[1]&((d-.5)*512./len(m)<=2.)).astype('u1')
            refs.append((truth,thin,r[2]/maximum))
            chosen.append(j in selected)
    keep=np.asarray(chosen)
    frames=np.empty((len(refs),len(SEEDS),len(METHODS),len(RENDERS),len(METRICS)))
    for s,j,b in np.ndindex(bank.shape[:3]):
        if j==0 and b==1:
            frames[:,s,j,b]=frames[:,s,j,0]
            continue
        a=np.unpackbits(bank[s,j,b],axis=1)
        pred=ev.describe(a)
        frames[:,s,j,b]=[ev.metric(t,w,pred,r)[:5] for t,w,r in refs]
    groups=(np.ones(len(keep),bool),keep,~keep)
    scores=np.stack([np.nanmedian(frames[g],axis=0) for g in groups])
    assert np.isfinite(scores).all()
    return scores,np.array([v.sum() for v in groups])


def summarize(ev,by_study,nframes,area,spacing):
    signs=np.array(list(itertools.product((-1.,1.),repeat=len(by_study))))
    rows=[]
    seeds=[]
    mechanism=[]
    for group,tag in enumerate(SETS):
        z=by_study[:,group]
        assert np.array_equal(z[:,:,0,0],z[:,:,0,1])
        for j,method in enumerate(METHODS):
            for b,regime in enumerate(RENDERS):
                x=z[:,:,j,b]
                for i,s in enumerate(SEEDS):
                    seeds.append(dict(subset=tag,method=method,render=regime,seed=s,
                                 **dict(zip(METRICS,x[:,i].mean(0)))))
                for ref_idx in (0,2):
                    changes=x-z[:,:,ref_idx,b]
                    ds=changes.mean(0)
                    dp=changes.mean(1)
                    both=lambda v:(v[:,2]>TOL)&(v[:,0]>=-TOL)&(v[:,3]>=-TOL)
                    row=dict(subset=tag,frames=int(nframes[group]),method=method,
                             render=regime,reference=METHODS[ref_idx],studies=len(x),seeds=len(SEEDS),
                             area_ratio_to_pps=float(area[:,:,j].mean()) if b==0 else 1.,
                             joint_studies=int(both(dp).sum()),joint_seeds=int(both(ds).sum()))
                    for t,k in enumerate(METRICS):
                        d=dp[:,t]
                        loo=(d.sum()-d)/(len(d)-1)
                        row[k]=x[:,:,t].mean()
                        row['delta_'+k]=d.mean()
                        row['study_wins_'+k]=int((d>TOL).sum())
                        row['seed_wins_'+k]=int((ds[:,t]>TOL).sum())
                        row['seed_sd_'+k]=ds[:,t].std(ddof=1)
                        row['loo_min_'+k]=loo.min()
                        row['loo_max_'+k]=loo.max()
                        row['sign_p_'+k]=np.mean(abs(signs@d)>=abs(d.sum())-TOL)
                    rows.append(row)
                    if ref_idx==0:
                        print(tag,method,regime,round(row['area_ratio_to_pps'],4),
                              *np.round(x.mean((0,1)),6),row['study_wins_thin'],row['joint_studies'],flush=True)
            if j:
                for t,k in enumerate(METRICS):
                    v=z[:,:,j,:,t]-z[:,:,0,:,t]
                    raw,matched=v.mean((0,1))
                    lost=raw-matched
                    denom=v.mean(1)
                    attenuation=denom[:,0]-denom[:,1]
                    loo=(attenuation.sum()-attenuation)/(len(attenuation)-1)
                    mechanism.append(dict(subset=tag,method=method,metric=k,native_delta=raw,
                        equal_area_delta=matched,change_removed=lost,
                        fraction_removed=(lost/raw if raw>1.e-6 else ''),
                        leave_min_removed=loo.min(),leave_max_removed=loo.max()))
    spatial=[]
    for j,m in enumerate(METHODS):
        spatial.append(dict(method=m,nn10_u=spacing[:,:,j,0].mean(),nn_median_u=spacing[:,:,j,1].mean(),
            native_area_ratio=area[:,:,j].mean(),area_min=area[:,:,j].min(),area_max=area[:,:,j].max()))
    for name,data in [('seeds',seeds),('summary',rows),('area',mechanism),('spacing',spatial)]:
        ev.csvout(OUT/(name+'.csv'),data)


def score(stage,records,area,spacing):
    from dc6_select import read,write,sha
    import radius7_keys as r
    manifest=read(OUT/'renders.json')
    assert manifest['source']==sha(OUT/'sources.json')
    assert manifest['content']==[r.file_digest(stage/('%02d.npy'%i)) for i,*_ in records]
    # No held-view mask or frame selection was available to the render phase.
    import cal6_visibility as ev
    assert ev.KEYS[:5]==METRICS
    selected=[(a['key'],int(a['frame'])) for a in ev.table(ev.CYCLE/'frames.csv')
              if a['cut']=='largest' and a['offset']=='0']
    assert len(selected)==len(set(selected))==173
    t=time.monotonic()
    count=np.zeros(3,int)
    cases={}
    for i,k,c,h,check in records:
        selected_here={j for name,j in selected if name==k}
        path=stage/('%02d.npy'%i)
        assert r.file_digest(path)==check
        values,sizes=evaluate_one(ev,path,c,h,selected_here)
        count+=sizes
        cases.setdefault(c,[]).append(values)
        gc.collect()
        print('reviewed',int(count[0]),ev.peak(),round(time.monotonic()-t,1),flush=True)
    assert tuple(count)==(457,173,284) and len(cases)==5
    assert all(len(v)==3 for v in cases.values())
    by_study=np.stack([np.mean(cases[c],axis=0) for c in sorted(cases)])
    summarize(ev,by_study,count,area,spacing)
    write(OUT/'checks.json',dict(control_masks=count.tolist(),source_pairs=16,
        held_views=len(records),seed_count=len(SEEDS),trials_per_render=len(records)*len(METHODS)*len(SEEDS),
        original_footprint_mismatches=0,baseline_matched_mismatches=0,
        matched_pixel_budget_mismatches=0,render_sha=sha(OUT/'renders.json'),peak_mib=ev.peak()))
    print('done',ev.peak(),flush=True)


def main():
    test()
    if '--test' in sys.argv:return
    data,spacing=all_sources()
    with tempfile.TemporaryDirectory(dir=OUT,prefix='render_') as stage_dir:
        stage=Path(stage_dir)
        records,area=render_all(stage,data)
        del data
        gc.collect()
        score(stage,records,area,spacing)


if __name__=='__main__':
    main()
