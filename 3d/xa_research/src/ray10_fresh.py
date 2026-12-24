"""Independent, frozen extension to unseen synthetic trees 88 through 103.

No clinical input path is opened. Reuse the unchanged two trained copies and
the existing transport rule. Metrics are paired on tree means over eight draws.
"""
import os
for v in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[v]='1'
from pathlib import Path
import tempfile,hashlib,time,csv,json,sys,gc
from scipy.spatial import cKDTree
import ray10_data as data
import ray10_balance as transport
from ray10_predict import T,load,MODEL,predict,device
from ray10_data import np,ph,read,sha

OUT=data.OUT/'fresh'
INDEX=tuple(range(88,104))
METHODS=('cube16_uniform','balanced','flatten','scramble')
LEVELS=('exact','shift','partial','blur','all')
METRICS=('volume_dice','thin_inside_own_radius','point_inside','volume_recall','volume_precision')
SEEDS=transport.SEEDS


def lock(name,record):
    p=OUT/name
    if p.exists():
        assert read(p)==record,'Immutable synthetic test lock mismatch'
    else:
        p.write_text(json.dumps(record,indent=2,allow_nan=False),encoding='utf-8')
    return sha(p)


def protocol(dev):
    assert INDEX[0]==data.COUNT+data.VALID and len(INDEX)==16 and len(SEEDS)==8
    models={k:sha(MODEL/(k+'.npz')) for k in ('pair','repeat')}
    if (MODEL/'freeze.json').exists():
        for k,v in models.items():
            assert read(MODEL/'freeze.json')[k]==v
    files=('ray10_fresh.py','ray10_data.py','ray10_patch.py','ray10_predict.py','ray10_train.py',
           'ray10_balance.py','ray10_clinical.py','strata8.py','spread8_phantom.py','compact9.py')
    code={n:sha(Path(__file__).with_name(n)) for n in files}
    rec=dict(indices=list(INDEX),generator_seed=810102,held_distribution=True,
             levels=list(LEVELS[:-1]),models=models,methods=list(METHODS),seeds=list(SEEDS),
             voxels_per_cloud=7000,pitch=ph.STEP,dilation=ph.TOL,metrics=list(METRICS),
             code=code,torch=str(T.__version__),device=dev,
             rule='balanced minus each comparator, average draws within each tree first, strict gains >0',
             primary='all 16, volume_dice and thin_inside_own_radius',joint='both differences strictly positive')
    return lock('protocol.json',rec),models


def frozen_predictions(folder,dev,weights,protocol_hash):
    tic=time.monotonic()
    net=[load(MODEL/(k+'.npz'),k,dev) for k in ('pair','repeat')]
    cloud=np.empty((len(INDEX),len(SEEDS),len(METHODS),7000),dtype='<i4')
    columns=[transport.METHODS.index(m) for m in METHODS]
    generated=[]
    old=data.SYN
    try:
        data.SYN=folder
        for row,i in enumerate(INDEX):
            name,h,_,attempt=data.draw(i)
            f=folder/name
            assert sha(f)==h
            generated.append((name,h,attempt))
            with np.load(f,allow_pickle=False) as z:
                p,m,x=z['P'],z['masks'],z['xyz']
            score=predict(net,p,m,x,dev)
            xyz=x.astype(float)
            lattice=np.rint(xyz/ph.STEP+(ph.N-1)/2).astype('i')
            assert np.max(abs(ph.GRID[lattice]-xyz))<1.e-4
            selected,_=transport.choose(xyz,lattice,p,m.shape[-1],score)
            ids=selected[:,columns]
            assert ids.shape==cloud.shape[1:]
            flat=np.ravel_multi_index(lattice[:,::-1].T,(ph.N,)*3)
            cloud[row]=flat[ids]
            assert np.all(np.diff(np.sort(cloud[row],axis=-1),axis=-1)>0)
            del score,xyz,x,m,flat,lattice,selected,ids
            gc.collect()
            print('locked inputs',row+1,'/16',round(time.monotonic()-tic,1),'s',flush=True)
    finally:
        data.SYN=old
    for k,h in weights.items():
        assert sha(MODEL/(k+'.npz'))==h
    cloud.flags.writeable=False
    token=hashlib.sha256(memoryview(cloud)).hexdigest()
    lock('freeze.json',dict(protocol_sha256=protocol_hash,cloud_sha256=token,
         input_hashes=[v[1] for v in generated],attempts=[v[2] for v in generated],
         shape=list(cloud.shape),dtype=cloud.dtype.str))
    if dev=='cuda':T.cuda.empty_cache()
    return generated,cloud,token


def calculate(ref,selected):
    full,padded,total,x,r,thin=ref
    loc=ph.lattice(selected)
    centres=(loc+2)@[1,ph.N+4,(ph.N+4)**2]
    region=np.unique((centres[:,None]+ph.OFF).ravel())
    overlap=int(padded[region].sum())
    distances=cKDTree(ph.GRID[loc]).query(x[thin],workers=1)[0]
    return np.array([2*overlap/(total+len(region)),(distances<=r[thin]+1.e-10).mean(),
        full[selected].mean(),overlap/total,overlap/len(region)])


def evaluate(folder,generated,cloud):
    tic=time.monotonic()
    results=np.empty(cloud.shape[:-1]+(len(METRICS),))
    for j,(i,(name,h,trial)) in enumerate(zip(INDEX,generated)):
        assert sha(folder/name)==h
        x,r,level=data.random_tree(np.random.default_rng([810102,i,1,trial]),True)
        vol=ph.truth(x,r)
        with np.load(folder/name,allow_pickle=False) as z:
            assert int(z['attempt'])==trial and int(z['level'])==i%4
            assert np.array_equal(x.astype('f'),z['centerline'])
            assert np.array_equal(r.astype('f'),z['radius'])
            assert int(vol.sum())==int(z['true_count'])
            thin=z['fine']
            assert thin.any() and np.array_equal(thin,(level==2)&(r<=.9))
        ref=(vol.ravel(),np.pad(vol,2).ravel(),int(vol.sum()),x,r,thin)
        for q,m in np.ndindex(len(SEEDS),len(METHODS)):
            val=calculate(ref,cloud[j,q,m])
            if q==0 and m==0:
                tree=cKDTree(ph.GRID[ph.lattice(np.flatnonzero(vol))])
                original=ph.metrics((*ref[:2],tree,*ref[2:]),cloud[j,q,m])
                assert np.array_equal(val,original[[3,9,0,2,1]])
                del tree
            results[j,q,m]=val
        del ref,vol
        gc.collect()
        print('checked trees',j+1,'/16',round(time.monotonic()-tic,1),'s',flush=True)
    assert np.isfinite(results).all()
    return results.mean(axis=1)


def summarize(tree_means):
    rows=[]
    for g,group in enumerate(LEVELS):
        a=tree_means if g==4 else tree_means[g::4]
        assert len(a)==(16 if g==4 else 4)
        for m,name in enumerate(METHODS):
            if name=='balanced':continue
            ours,other=a[:,METHODS.index('balanced')],a[:,m]
            d=ours-other
            row=dict(group=group,method='balanced',reference=name,trees=len(a),seeds=len(SEEDS),
                wins_dice=int((d[:,0]>0).sum()),wins_fine=int((d[:,1]>0).sum()),
                wins_joint=int(((d[:,0]>0)&(d[:,1]>0)).sum()),
                losses_joint=int(((d[:,0]<0)&(d[:,1]<0)).sum()))
            for k,metric in enumerate(METRICS):
                row[metric]=ours[:,k].mean()
                row['reference_'+metric]=other[:,k].mean()
                row['delta_'+metric]=d[:,k].mean()
                loo=(d[:,k].sum()-d[:,k])/(len(d)-1)
                row['loo_min_'+metric]=loo.min()
                row['loo_max_'+metric]=loo.max()
            rows.append(row)
            if group=='all':
                print(name,*np.round(ours.mean(0)[:2],6),*np.round(other.mean(0)[:2],6),
                      row['wins_dice'],row['wins_fine'],row['wins_joint'],flush=True)
    with (OUT/'summary.csv').open('w',encoding='utf-8',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def main():
    T.set_num_threads(1)
    T.set_num_interop_threads(1)
    T.use_deterministic_algorithms(True)
    OUT.mkdir(exist_ok=True,parents=True)
    dev=device()
    assert dev=='cpu' or T.cuda.is_available()
    marker,weights=protocol(dev)
    print('Locked new trees, models and settings',dev,flush=True)
    if '--plan' in sys.argv:return
    with tempfile.TemporaryDirectory(dir=OUT,prefix='draw_') as folder:
        generated,cloud,token=frozen_predictions(Path(folder),dev,weights,marker)
        means=evaluate(Path(folder),generated,cloud)
        assert hashlib.sha256(memoryview(cloud)).hexdigest()==token
        summarize(means)
    if dev=='cuda':
        print('peak GPU MiB',round(T.cuda.max_memory_allocated()/2**20,2),flush=True)


if __name__=='__main__':
    main()
