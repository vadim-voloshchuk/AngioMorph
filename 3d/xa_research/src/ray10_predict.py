"""Voxel-wise likelihood and support checks in the held phantoms and real pairs.

Predictions are invariant to exchanging the two input projection matrices.
The real input matrices and visual hull alone determine the clinical scores.
"""
from ray10_train import OUT,MODEL,TRAIN,T,np,ensemble,load,read,sha,write,table,device,time,stats
from ray10_patch import inputs,patches,SYN,COUNT,VALID
from dc6_select import D
from scipy.spatial import cKDTree
import sys,gc
DST=OUT/'pred'
def predict(net,P,m,xyz,dev):
    features=inputs(P,m,xyz)
    scores=[]
    with T.inference_mode():
        for q in patches(P,features,xyz):
            buf=T.as_tensor(q,device=dev)
            p=T.stack([ensemble(a,buf) for a in net],1)
            scores.append(p.cpu().numpy())
    out=np.concatenate(scores)
    assert out.shape==(len(xyz),2) and np.isfinite(out).all()
    return out
def metrics(x,active,y,true_count,p,r,thin):
    assert len(active)==len(y) and active.dtype==bool
    tp=int(y[active].sum())
    count=int(active.sum())
    if count:
        d=cKDTree(x[active]).query(p,workers=1)[0]
    else:d=np.full(len(p),1.e6)
    return dict(precision=tp/max(count,1),recall=tp/true_count,dice=2*tp/(count+true_count),
                false_ratio=(count-tp)/true_count,empty=float(count==0),retention=count/len(y),
                axis_inside=(d<=r).mean(),fine_inside=(d[thin]<=r[thin]).mean())
def held(net,dev):
    records=[]
    files=read(SYN/'freeze.json')
    for i in range(COUNT,COUNT+VALID):
        path=SYN/f'tree_{i:03d}.npz'
        assert sha(path)==files[path.name]
        with np.load(path,allow_pickle=False) as z:
            p,m,x=z['P'],z['masks'],z['xyz']
            out=predict(net,p,m,x,dev)
            y=z['y'];total=int(z['true_count']);points=z['centerline'];r=z['radius'];fine=z['fine']
        mean=out.mean(1)
        assert np.isfinite(mean).all() and len(mean)==len(y) and fine.any()
        for name,keep in [('hull',np.ones(len(y),bool)),('half',mean>=np.median(mean)),
                          ('threshold',mean>=.35),('both',out.min(1)>=.20)]:
            v=metrics(x,keep,y,total,points,r,fine)
            records.append((i%4,name,v))
        print('held full volume',i+1-COUNT,flush=True)
    results=[]
    for group,g in enumerate(('exact','shift','partial','blur','all')):
        for name in ('hull','half','threshold','both'):
            items=[v for j,k,v in records if k==name and (group==4 or j==group)]
            baseline=[v for j,k,v in records if k=='hull' and (group==4 or j==group)]
            assert len(items)==len(baseline)==(16 if group==4 else 4)
            w=dict(group=g,method=name,trees=len(items))
            for k in items[0]:
                a=np.array([v[k] for v in items])
                b=np.array([v[k] for v in baseline])
                w[k]=float(a.mean())
                if k in ('dice','fine_inside'):w['higher_'+k]=int((a>b+1.e-10).sum())
            results.append(w)
    table(OUT/'volume.csv',results)
def run():
    T.set_num_threads(1)
    dev=device()
    rec=read(MODEL/'freeze.json')
    freeze=read(D/'pairs/freeze.json')
    assert len(freeze)==16
    DST.mkdir(parents=True,exist_ok=True)
    protocol=dict(code=sha(__file__),weights=sha(MODEL/'freeze.json'),source=sha(D/'pairs/freeze.json'),
                  patches=sha(__import__('ray10_patch').__file__),models=sha(__import__('ray10_train').__file__),
                  device=dev,keep=['all','median','mean_ge_0.35','both_ge_0.2'])
    path=DST/'protocol.json'
    if path.exists():assert read(path)==protocol
    else:write(path,protocol)
    net=[]
    for k in ('pair','repeat'):
        p=MODEL/(k+'.npz')
        assert sha(p)==rec[k]
        net.append(load(p,k,dev))
    if not (OUT/'volume.csv').exists():held(net,dev)
    work=DST/'completed.json'
    outputs=read(work) if work.exists() else {}
    for key,h in sorted(freeze.items()):
        p=D/'pairs'/(key+'.npz'); dest=DST/p.name
        assert sha(p)==h
        if key in outputs:
            assert sha(dest)==outputs[key]['sha'];continue
        with np.load(p,allow_pickle=False) as z:
            x=z['xyz'][z['ismain']]
            out=predict(net,z['P'],z['masks'],x,dev)
        np.savez_compressed(dest,score=out)
        outputs[key]=dict(sha=sha(dest),source=h)
        write(work,outputs)
        print('input pair',len(outputs),flush=True)
        gc.collect()
    assert len(outputs)==16
    write(DST/'freeze.json',outputs)
    if dev=='cuda':print('peak_cuda_MiB',round(T.cuda.max_memory_allocated()/2**20),flush=True)
if __name__=='__main__':run()
