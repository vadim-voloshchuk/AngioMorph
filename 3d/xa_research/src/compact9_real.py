"""Transfer of four pre-specified synthetic samplers to two-view masks.

The paired branch positions and the two held renders are separately frozen
before the first use of any control labels or control frame selection.
"""
import os
for v in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[v]='1'
from pathlib import Path
import tempfile,time,itertools,gc,sys
import numpy as np
from scipy.spatial import cKDTree
import cv2 as cv
import compact9 as cp
import spread8 as sp
from spread8 import st,SEEDS,SETS,RENDERS,TOL,K,digest,fixed_mask
from dc6_select import D,read,sha,write,sample_weights,displacement
import radius7_keys as rr
cv.setNumThreads(1)
cv.ocl.setUseOpenCL(False)

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'out/nine/compact_real'
METHODS=cp.METHODS
METRICS=sp.METRICS+('precision','recall','false_area_relative')


def positions(key,h,old,variance):
    p=D/'pairs'/(key+'.npz')
    prev=rr.ROOT/'repeat'/p.name
    assert h==rr.file_digest(p)==old['source'] and rr.file_digest(prev)==old['repeat']
    with np.load(p,allow_pickle=False) as z:
        xyz=z['xyz'][z['ismain']].astype(float)
        masks,P,x=z['masks'],z['P'],z['x']
        assert len(P)==len(masks)==2
        n=masks.shape[-1]
        loc=(xyz-z['center'])*(400./float(z['size']))+199.5
    with np.load(prev,allow_pickle=False) as z:
        offset=z['translation']
        assert np.array_equal(x,z['x'])
        assert np.allclose(displacement(dict(x=x,P=P),variance),offset,rtol=0,atol=1.e-7)
    lattice=np.rint(loc).astype('i')
    assert np.max(abs(lattice-loc))<1.e-3 and lattice.min()>=0 and lattice.max()<400
    rank=st.morton(lattice)
    order=np.argsort(rank,kind='stable')
    assert np.all(np.diff(rank[order].astype('i8'))>0)
    del loc,lattice
    uniform=np.ones(len(xyz))
    strat,diag=st.stratify(order,rank,16,[uniform],seeds=SEEDS,k=K)
    assert diag['capped_cell_maps']==0
    score=cp.support(xyz,masks,P)
    pos=np.empty((len(SEEDS),len(METHODS),K,3),dtype=np.result_type(x.dtype,np.float32))
    pps=np.empty((len(SEEDS),K,3),dtype=pos.dtype)
    spacing=[]
    ids=np.arange(len(xyz))
    for j,s in enumerate(SEEDS):
        systematic=sample_weights(ids,uniform,s)
        pps[j]=x+(xyz[systematic]+offset-x.astype(float)).astype('f')
        selected=cp.select(xyz,order,rank,strat[j,0],score)
        pos[j]=x+(xyz[selected]+offset-x.astype(float)).astype('f')
        nn=[cKDTree(xyz[q]).query(xyz[q],k=2,workers=1)[0][:,1] for q in selected]
        spacing.append(np.percentile(nn,[10,50],axis=1).T)
    assert np.isfinite(pos).all()
    return pos,n,np.array(spacing),pps


def freeze():
    OUT.mkdir(exist_ok=True,parents=True)
    spec=dict(samplers=list(METHODS),seeds=list(SEEDS),cube_width=16,methods=list(RENDERS),
              score=list(METRICS),groups=list(SETS),code=sha(__file__),sampler=sha(cp.__file__),
              synthetic=sha(cp.OUT/'freeze.json'),helper=sha(st.__file__),spread=sha(sp.__file__),
              source=sha(D/'pairs/freeze.json'),variance=sha(D/'variance.json'),prior=sha(rr.FREEZE),
              samples=K,area='same PPS area as spread8 at each seed, camera',
              primary='all457',accept='increase in thin recall with no Dice or axis precision decrease in each raster')
    path=OUT/'protocol.json'
    if path.exists():assert read(path)==spec
    else:write(path,spec)
    assert read(cp.OUT/'protocol.json')['source_sha256']['compact9.py']==sha(cp.__file__)
    old=read(rr.FREEZE)['pairs']
    variance=read(D/'variance.json')
    data={}
    diag=[]
    files={}
    hashes={}
    pps_hash={}
    start=time.monotonic()
    for key,h in sorted(read(D/'pairs/freeze.json').items()):
        v,n,spacing,pps=positions(key,h,old[key],variance[key])
        target=OUT/(key+'.npz')
        if not target.exists():
            np.savez(target,pos=v)
        with np.load(target,allow_pickle=False) as z:
            assert np.array_equal(z['pos'],v)
        files[key]=rr.file_digest(target)
        hashes[key]=digest(v)
        pps_hash[key]=digest(pps)
        data[key]=(n,pps)
        diag.append(spacing)
        del v
        gc.collect()
        print('input',len(data),rr.peak(),round(time.monotonic()-start,1),flush=True)
    assert len(data)==16
    manifest=dict(methods=list(METHODS),seeds=list(SEEDS),protocol=sha(path),files=files,pos=hashes,pps=pps_hash)
    if (OUT/'freeze.json').exists():assert read(OUT/'freeze.json')==manifest
    else:write(OUT/'freeze.json',manifest)
    return data,np.stack(diag)


def render_all(stage,data):
    from ceiling import render
    camera_root=ROOT.parent/'sync/out/check3d/pred'
    frozen=read(camera_root.parent/'freeze.json')
    marks=read(OUT/'freeze.json')
    records=[]
    areas=[]
    start=time.monotonic()
    for i,(key,(n,pps)) in enumerate(data.items()):
        f=OUT/(key+'.npz')
        assert rr.file_digest(f)==marks['files'][key]
        with np.load(f,allow_pickle=False) as z:
            pos=z['pos']
        assert digest(pos)==marks['pos'][key] and digest(pps)==marks['pps'][key]
        m=camera_root/key/'fit.json'
        assert sha(m)==frozen[key]
        meta=read(m)
        h=meta['held']
        if not h:continue
        assert h not in meta['pair']
        P=np.asarray(meta['cameras'][h],float)
        area=np.empty((len(SEEDS),len(METHODS)),float)
        assert n%8==0
        packed=np.empty((len(SEEDS),len(METHODS),2,n,n//8),'u1')
        for s,batch in enumerate(pos):
            k=int(render(P,pps[s],n).sum())
            for j,p in enumerate(batch):
                uv=p@P[:,:3].T+P[:,3]
                assert np.all(uv[:,2]>0.)
                native,equal=fixed_mask(uv[:,:2]/uv[:,2:],n,k)
                assert np.array_equal(native,render(P,p,n))
                area[s,j]=int(native.sum())/k
                assert equal.sum()==k
                packed[s,j,0]=np.packbits(native,axis=1)
                packed[s,j,1]=np.packbits(equal,axis=1)
        path=stage/('%02d.npy'%i)
        np.save(path,packed,allow_pickle=False)
        records.append((i,key,meta['case'],h,rr.file_digest(path)))
        areas.append(area)
        print('camera',len(records),rr.peak(),round(time.monotonic()-start,1),flush=True)
    assert len(records)==15
    write(OUT/'renders.json',dict(source=sha(OUT/'freeze.json'),content=[r[-1] for r in records]))
    return records,np.stack(areas)


def metric(ev,ref,thin,p,relative):
    v=ev.metric(ref,thin,p,relative)
    false=(cv.countNonZero(p[0])-cv.countNonZero(cv.bitwise_and(ref[0],p[0])))/cv.countNonZero(ref[0])
    return np.array([*v[:5],v[6],v[7],false])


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
        a=np.unpackbits(bank[s,j,b],axis=1)
        pred=ev.describe(a)
        frames[:,s,j,b]=[metric(ev,t,w,pred,r) for t,w,r in refs]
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

        for j,method in enumerate(METHODS):
            for b,regime in enumerate(RENDERS):
                x=z[:,:,j,b]
                for i,s in enumerate(SEEDS):
                    seeds.append(dict(subset=tag,method=method,render=regime,seed=s,
                                 **dict(zip(METRICS,x[:,i].mean(0)))))
                for ref_idx in (0,):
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
                        direction=-1 if k=='false_area_relative' else 1
                        row['study_wins_'+k]=int((direction*d>TOL).sum())
                        row['seed_wins_'+k]=int((direction*ds[:,t]>TOL).sum())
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
    # Reproduction check of the full 3 x 2 x 8 x 5 cube16 control from spread8.
    old={(r['subset'],r['render'],int(r['seed'])):np.array([float(r[k]) for k in sp.METRICS])
         for r in ev.table(sp.OUT/'seeds.csv') if r['method']==METHODS[0]}
    assert len(old)==48
    error=max(float(np.max(abs(old[r['subset'],r['render'],r['seed']]-[r[k] for k in sp.METRICS])))
              for r in seeds if r['method']==METHODS[0])
    assert error<TOL
    spatial=[]
    for j,m in enumerate(METHODS):
        spatial.append(dict(method=m,nn10_u=spacing[:,:,j,0].mean(),nn_median_u=spacing[:,:,j,1].mean(),
            native_area_ratio=area[:,:,j].mean(),area_min=area[:,:,j].min(),area_max=area[:,:,j].max()))
    for name,data in [('seeds',seeds),('summary',rows),('area',mechanism),('spacing',spatial)]:
        ev.csvout(OUT/(name+'.csv'),data)
    return error


def score(stage,records,area,spacing):
    from dc6_select import read,write,sha
    import radius7_keys as r
    manifest=read(OUT/'renders.json')
    assert manifest['source']==sha(OUT/'freeze.json')
    assert manifest['content']==[r.file_digest(stage/('%02d.npy'%i)) for i,*_ in records]
    # No held-view mask or frame selection was available to the render phase.
    import cal6_visibility as ev
    assert ev.KEYS[:5]+ev.KEYS[6:8]==METRICS[:7]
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
    error=summarize(ev,by_study,count,area,spacing)
    write(OUT/'checks.json',dict(control_masks=count.tolist(),source_pairs=16,
        held_views=len(records),seed_count=len(SEEDS),trials_per_render=len(records)*len(METHODS)*len(SEEDS),
        original_footprint_mismatches=0,cube16_replay_error=error,
        matched_pixel_budget_mismatches=0,render_sha=sha(OUT/'renders.json'),peak_mib=ev.peak()))
    print('done',ev.peak(),flush=True)


def main():
    cp.test()
    sp.test()
    if '--test' in sys.argv:return
    data,spacing=freeze()
    with tempfile.TemporaryDirectory(dir=OUT,prefix='render_') as stage_dir:
        stage=Path(stage_dir)
        records,area=render_all(stage,data)
        del data
        gc.collect()
        score(stage,records,area,spacing)


if __name__=='__main__':
    main()
