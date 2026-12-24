"""Approximate iterative proportional fitting of learned occupancy on two detectors.
All controls use the same cube lattice, Morton ordering and 7000 samples.
"""
from ray10_clinical import (c,SEEDS,rr,D,sp,st,np,Path,sha,read,write,K,digest,cKDTree,
                            tempfile,gc,time,ROOT,PRED,normal,sample_weights)
from ray10_data import ph,COUNT,VALID,SYN,random_tree
from ray10_patch import projections
from ceiling import csvout
import sys
DST=ROOT/'balance'
METHODS=('cube16_uniform','likelihood','preserve','flatten','balanced','scramble')
def fit(edges,raw,alpha):
    # Simultaneous updates for exchange symmetry. 12 iterations only, no
    # assumption that a non-uniform pair of marginal targets is feasible.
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
def choose(xyz,lattice,P,n,score):
    rank=st.morton(lattice);order=np.argsort(rank,kind='stable')
    assert np.all(np.diff(rank[order].astype('i8'))>0)
    edges=[]
    for p in P:
        x,y=np.floor((projections(p,xyz)[0]+.5)*(192/n)).astype('i').clip(0,191).T
        edges.append(y*192+x)
    one=np.ones(len(xyz))
    prior=.18+.82*normal(score.mean(1).astype(float))
    preserve,e1=fit(edges,prior,1.)
    flat,e2=fit(edges,one,.65)
    joint,e3=fit(edges,prior,.65)
    shuffle,e4=fit(edges,np.random.default_rng(1287).permutation(prior),.65)
    center=st.stratify(order,rank,16,[one],seeds=SEEDS,k=K)[0]
    other=st.stratify(order,rank,512,[prior,preserve,flat,joint,shuffle],seeds=SEEDS,k=K)[0]
    ids=np.concatenate([center,other],1)
    assert ids.shape==(len(SEEDS),len(METHODS),K)
    assert np.min(np.diff(np.sort(ids,axis=-1),axis=-1))>0
    return ids,[e1,e2,e3,e4]
def plan():
    return dict(code=sha(__file__),network=sha(ROOT/'models/freeze.json'),selection=sha(st.__file__),
        geometry=sha(ph.__file__),samplers=list(METHODS),seeds=list(SEEDS),
        pairs=sha(D/'pairs/freeze.json'),prior=sha(PRED/'freeze.json'),source=sha(SYN/'freeze.json'),
        clinical_eval=sha(c.__file__),main='balanced vs cube16_uniform and flatten, preserve as second',
        aim='higher phantom 3D Dice and thin inside own radius, then clinical all457 Dice F1 thin and precision in both raster regimes',
        exploratory='second pass after per-voxel validation, fixed before balanced prediction')
def simulate():
    from ray10_predict import T,load,MODEL,predict,device
    T.set_num_threads(1)
    dev=device()
    rec=read(MODEL/'freeze.json')
    net=[]
    for k in ('pair','repeat'):
        p=MODEL/(k+'.npz')
        assert sha(p)==rec[k]
        net.append(load(p,k,dev))
    files=read(SYN/'freeze.json')
    rows=[];diag=[]
    for i in range(COUNT,COUNT+VALID):
        path=SYN/f'tree_{i:03d}.npz'
        assert sha(path)==files[path.name]
        with np.load(path,allow_pickle=False) as z:
            p,m,x=z['P'],z['masks'],z['xyz'].astype(float)
            lattice=np.rint(x/ph.STEP+(ph.N-1)/2).astype('i')
            assert np.max(abs(ph.GRID[lattice]-x))<1.e-4
            out=predict(net,p,m,x.astype('f'),dev)
            ids,err=choose(x,lattice,p,m.shape[-1],out)
            diag.append(err)
            points,r,_=random_tree(np.random.default_rng([810102,i,1,int(z['attempt'])]),True)
            thin=z['fine']
            assert np.array_equal(points.astype('f'),z['centerline']) and np.array_equal(r.astype('f'),z['radius'])
            vol=ph.truth(points,r)
            assert int(vol.sum())==int(z['true_count'])
        full=vol.ravel();true_ids=np.flatnonzero(full)
        ref=(full,np.pad(vol,2).ravel(),cKDTree(ph.GRID[ph.lattice(true_ids)]),len(true_ids),points,r,thin)
        indices=np.ravel_multi_index(lattice[:,::-1].T,vol.shape)
        results=np.array([[ph.metrics(ref,indices[t]) for t in s] for s in ids])
        assert np.isfinite(results).all()
        rows.append(results.mean(0))
        print('held transport',len(rows),flush=True)
        del x,m,vol,full,ref,indices,ids,lattice
        gc.collect()
    table=[]
    for level,g in enumerate(('exact','shift','partial','blur','all')):
        a=np.array([v for j,v in enumerate(rows) if level==4 or j%4==level])
        for j,k in enumerate(METHODS):
            v=dict(group=g,method=k,trees=len(a),seeds=len(SEEDS))
            v.update(zip(ph.NAMES,a[:,j].mean(0)))
            d=a[:,j]-a[:,0]
            v.update(wins_dice=int((d[:,3]>0).sum()),wins_fine=int((d[:,9]>0).sum()),
                     wins_joint=int(((d[:,3]>0)&(d[:,9]>0)).sum()))
            table.append(v)
    csvout(DST/'synthetic.csv',table)
    save_tv('synthetic',diag)
def save_tv(name,diag):
    csvout(DST/(name+'_tv.csv'),[dict(method=m,tv_mean=np.mean(a),tv_max=np.max(a))
        for m,a in zip(METHODS[2:],np.array(diag).T)])
def freeze():
    src=read(D/'pairs/freeze.json');marks=read(PRED/'freeze.json')
    prev=read(c.OUT/'freeze.json')
    assert len(marks)==16 and set(marks)==set(src)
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
        ref=c.OUT/p.name
        assert sha(ref)==prev['files'][key] and digest(pps)==prev['pps'][key]
        with np.load(ref,allow_pickle=False) as z:assert np.array_equal(z['pos'][:,0],pos[:,0])
        dest=DST/p.name
        np.savez_compressed(dest,pos=pos)
        files[key]=sha(dest)
        hashes[key]=digest(pos)
        pps_hash[key]=digest(pps)
        data[key]=(n,pps)
        diag.append(spacing)
        print('balanced pair',i+1,flush=True)
        del xyz,pos,ids,score
        gc.collect()
    write(DST/'freeze.json',dict(files=files,pos=hashes,pps=pps_hash,source=sha(PRED/'freeze.json')))
    save_tv('clinical',tv)
    return data,np.stack(diag)
def main():
    DST.mkdir(parents=True,exist_ok=True)
    file=DST/'protocol.json'
    if file.exists():assert plan()==read(file)
    else:write(file,plan())
    if '--simulate' in sys.argv:return simulate()
    data,spacing=freeze()
    # Reuse the exact paired renderer and evaluator from compact9_real.
    old=c.OUT,c.METHODS
    try:
        c.OUT,c.METHODS=DST,METHODS
        with tempfile.TemporaryDirectory(dir=DST,prefix='render_') as stage_dir:
            stage=Path(stage_dir)
            records,area=c.render_all(stage,data)
            del data
            gc.collect()
            c.score(stage,records,area,spacing)
    finally:c.OUT,c.METHODS=old

if __name__=='__main__':main()
