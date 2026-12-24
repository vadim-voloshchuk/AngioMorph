"""Frozen 2-input learned priorities with matched spatial sampling controls."""
import compact9_real as c
from compact9_real import (SEEDS,rr,D,sp,st,np,Path,sha,read,write,K,digest,sample_weights,
                           cKDTree,tempfile,gc,time)
ROOT=D.parent/'ten/occupancy'
DST=ROOT/'clinical'
PRED=ROOT/'pred'
METHODS=('cube16_uniform','local','permuted','mass','half','agree')
def normal(w):
    return w/max(float(w.mean()),1.e-6)
def interior(rank,order,weights):
    ids,_=st.stratify(order,rank,16,weights,seeds=SEEDS,k=K)
    return ids

def draw(v,score):
    xyz=v['xyz'][v['ismain']].astype(float)
    loc=(xyz-v['center'])*(400./float(v['size']))+199.5
    lattice=np.rint(loc).astype('i')
    assert np.max(abs(lattice-loc))<1.e-3 and lattice.min()>=0 and lattice.max()<400
    rank=st.morton(lattice)
    order=np.argsort(rank,kind='stable')
    assert len(xyz)==len(score)
    raw=score.mean(1).astype(float)
    one=np.ones(len(xyz))
    soft=.30+.70*normal(raw)
    swapped=np.random.default_rng(3307).permutation(soft)
    agree=.30+.70*normal(score.min(1).astype(float))
    fixed=interior(rank,order,[one,soft,swapped,agree])
    use=raw>=np.median(raw)
    assert use.sum()>K
    half=order[use[order]]
    screened=interior(rank,half,[one])
    # Allocation by estimated mass across cubes as well as within each cube.
    # Keep weights bounded to avoid repeat selection of individual voxels.
    extra=np.empty((len(SEEDS),len(METHODS),K),'i')
    for s,seed in enumerate(SEEDS):
        mass=order[sample_weights(np.arange(len(xyz)),soft[order],seed)]
        extra[s]=np.stack([fixed[s,0],fixed[s,1],fixed[s,2],mass,screened[s,0],fixed[s,3]])
    assert np.all(np.diff(np.sort(extra,axis=-1),axis=-1)>0)
    return xyz,extra
def plan():
    return dict(code=sha(__file__),evaluator=sha(c.__file__),selection=sha(st.__file__),
                seeds=list(SEEDS),modes=list(METHODS),pairs=sha(D/'pairs/freeze.json'),
                weights=sha(ROOT/'models/freeze.json'),network=sha(ROOT/'models/protocol.json'),
                primary='local vs cube16_uniform, 457 native, Dice F1 thin and precision all higher; inspect fixed area',
                control='random permutation of the network priority, same voxel set, same quota',
                allocation='Preserve cube budget for local and agree. Redistribute total mass for mass and half.')
def freeze():
    src=read(D/'pairs/freeze.json')
    marks=read(PRED/'freeze.json')
    prev=read(c.OUT/'freeze.json')
    assert len(marks)==16 and set(marks)==set(src)
    data={};diag=[];quality=[]
    files={};hashes={};pps_hash={}
    for i,(key,h) in enumerate(sorted(src.items())):
        p=D/'pairs'/(key+'.npz');net=PRED/p.name;old=rr.ROOT/'repeat'/p.name
        assert h==sha(p)==marks[key]['source'] and sha(net)==marks[key]['sha']
        assert sha(old)==read(rr.FREEZE)['pairs'][key]['repeat']
        with np.load(old,allow_pickle=False) as g:off=g['translation']
        with np.load(net,allow_pickle=False) as g:score=g['score']
        with np.load(p,allow_pickle=False) as z:
            xyz,ids=draw(z,score)
            x=z['x'];n=z['masks'].shape[-1]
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
        np.savez_compressed(dest,pos=pos,score=score[ids[0]],ids=ids[0])
        files[key]=sha(dest)
        hashes[key]=digest(pos)
        pps_hash[key]=digest(pps)
        data[key]=(n,pps)
        diag.append(spacing)
        quality.append(np.array([score.mean(),abs(score[:,0]-score[:,1]).mean(),
            np.mean(score.min(1)>=.20),np.mean(score.mean(1)>=.35)]))
        print('frozen pair',i+1,flush=True)
        del xyz,pos,ids,score
        gc.collect()
    write(DST/'freeze.json',dict(files=files,pos=hashes,pps=pps_hash,source=sha(PRED/'freeze.json')))
    from ceiling import csvout
    csvout(DST/'profile.csv',[dict(pairs=len(data),**dict(zip(('mean_score','run_mae','fraction_agree','fraction_threshold'),np.mean(quality,0))))])
    return data,np.stack(diag)
def main():
    import sys
    DST.mkdir(parents=True,exist_ok=True)
    file=DST/'protocol.json'
    if file.exists():assert plan()==read(file)
    else:write(file,plan())
    if '--plan' in sys.argv:return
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
