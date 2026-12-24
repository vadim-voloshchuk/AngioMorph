"""Second initialization with identical training and testing phantoms."""
from pathlib import Path
import sys,time,csv,json
import gcn5_render as R
from gcn5_render import np,sha,read,save
BASE=R.OUT
DST=BASE/'seed2'
SEED=8129
def nn_run(action):
    import gcn5 as G,gcn5_infer as I
    G.OUT=I.OUT=DST
    DST.mkdir(exist_ok=True,parents=True)
    spec=dict(code=sha(Path(__file__)),seed=SEED,first=sha(BASE/'protocol.json'),
              same_training_data=True,same_test_data=True,model='gcn',sensitivity='safe')
    if action=='train':
        G.T.manual_seed(SEED)
        save(DST/'seed.json',spec)
        G.train()
        return
    assert spec==read(DST/'seed.json')
    I.MODE=['mesh','gcn']
    def apply(net,image,U):
        pack=G.fields(image,U,I.M)
        base=pack[-1].numpy().copy();base[:,:,2]=0
        return dict(mesh=base,gcn=base+net(pack,True).numpy())
    I.offsets=apply
    I.main()
def draw():
    R.OUT=DST
    R.main()
def score():
    import rot
    from zipfile import ZipFile
    start=time.monotonic()
    qlist=R.paired_folds()
    names=[q['case']+'_'+q['pair'] for q in qlist]
    a=read(DST/'freeze.json');b=read(DST/'render_freeze.json')
    assert set(a)==set(b)==set(names)
    assert sha(DST/'faces.npy')==sha(BASE/'faces.npy')
    assert read(DST/'training.json')['weights']!=read(BASE/'training.json')['weights']
    factors=[];flipped=0;distance=0.;vertices=0
    for name in names:
        d=DST/'pred'/name
        assert sha(d/'frozen.json')==a[name] and sha(d/'render.json')==b[name]
        r=read(d/'render.json')
        assert r['sha']==sha(d/'projections.npz') and r['source']==a[name]
        assert r['safe_sha']==sha(d/'safe.npy')
        factors+=r['factors'];flipped+=r['audit']['gcn']['flip']
        assert read(d/'frozen.json')['mesh']==read(BASE/'pred'/name/'frozen.json')['mesh']
        x=np.load(d/'gcn.npy',allow_pickle=False,mmap_mode='r')
        y=np.load(BASE/'pred'/name/'gcn.npy',allow_pickle=False,mmap_mode='r')
        for p,q in zip(x,y):
            vertices+=len(p);distance+=float(np.linalg.norm(p-q,axis=-1).sum())
    folds=[];nf=0
    for i,(q,name) in enumerate(zip(qlist,names)):
        with np.load(DST/'pred'/name/'projections.npz',allow_pickle=False) as g:pred={k:g[k] for k in g.files}
        with np.load(BASE/'pred'/name/'projections.npz',allow_pickle=False) as g:
            assert np.array_equal(pred['mesh'],g['mesh'])
            for k in ['gcn','safe']:pred[k+'_first']=g[k]
        axes={k:rot.axis(v) for k,v in pred.items()}
        c=q['case'];h=q['held']
        rows={k:[] for k in pred}
        with ZipFile(R.ARCH/(c+'.zip')) as z:
            eligible=R.area_test(z,c,h)
            nf+=len(eligible)
            for j in eligible:
                t=rot.reference(rot.mask(z,c,h,j))
                for k,v in pred.items():rows[k].append(rot.compare(t,v,axes[k]))
        for k,r in rows.items():folds.append(dict(case=c,mode=k,**rot.aggregate(r,np.median)))
    assert nf==173 and len(factors)==907
    cases=sorted(set(r['case'] for r in folds))
    def mean(k,m,c):return np.mean([r[m] for r in folds if r['mode']==k and r['case']==c])
    summary=[]
    for k in ['mesh','gcn_first','gcn','safe_first','safe']:
        g=dict(model=k,seed=('-' if k=='mesh' else (614 if k.endswith('_first') else SEED)),**rot.aggregate([r for r in folds if r['mode']==k]))
        for m in ['dice','axis_f1','thin']:
            g['better_mesh_'+m]=sum(mean(k,m,c)>mean('mesh',m,c) for c in cases)
        summary.append(g)
    with (BASE/'summary.csv').open(encoding='utf-8-sig') as f:ref={r['method']:r for r in csv.DictReader(f)}
    for g in summary:
        if g['seed']!=SEED:
            assert abs(float(ref[g['model'].replace('_first','')]['dice'])-g['dice'])<1.e-12
    with (DST/'summary.csv').open('w',encoding='utf-8-sig',newline='') as f:
        wr=csv.DictWriter(f,fieldnames=summary[0]);wr.writeheader();wr.writerows(summary)
    for r in summary:print(r['model'],r['seed'],*[round(r[k],6) for k in ['dice','axis_f1','precision','thin']])
    save(DST/'compare.json',dict(mean_between_seeds_u=distance/vertices,total_faces=vertices*2-4*len(factors),
        gcn_flipped=flipped,full=factors.count(1.),rejected=factors.count(0.),frames=nf,peak=R.peak(),time=time.monotonic()-start))
if __name__=='__main__':
    phase=sys.argv[1]
    if phase in ('train','infer'):nn_run(phase)
    elif phase=='draw':draw()
    elif phase=='score':score()
    else:raise ValueError(phase)

