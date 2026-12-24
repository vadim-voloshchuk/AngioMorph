"""Fixed samples on a static projected skeleton, propagated to avoid skeleton thinning artefacts."""
from challenger import *
from pathlib import Path
DST=ROOT/'out/axis_null'
def metric(pts,ref):
    _,r,tree,thin=ref
    a=tree.query(pts)[0]
    b=cKDTree(pts).query(r)[0]
    prec=(a<=2).mean();rec=(b<=2).mean()
    return float(2*prec*rec/max(prec+rec,1e-10)),float((b[thin]<=2).mean()),float(prec)
def interpolate(q,x,trajectory):
    d,j=cKDTree(x).query(q,k=12)
    w=1/(d*d+1e-3);w/=w.sum(axis=1,keepdims=True)
    return np.array([q+np.einsum('ij,ijk->ik',w,(u-x)[j]) for u in trajectory])
def main():
    DST.mkdir(parents=True,exist_ok=True)
    rng=np.random.default_rng(140)
    x=rng.random((50,2));y=rng.random((90,2))
    assert np.max(abs(interpolate(x,y,[y+[5.,-3.]])-x-[5.,-3.]))<1e-6
    rot.lock(DST/'protocol.json',dict(sha=rot.sha(Path(__file__)),rule='same original detector skeleton coordinates, forward IDW projection, no frame-based pruning'))
    groups=[];sel=objectives()
    for q in FOLDS[:-1]:
        name=K(q);h=q['held'];f=fold(q);x=inp(q)
        orig=load(OLD/'pred'/name/'guarded_largest.npz')
        baseline=orig['pred'].astype(bool);P=np.array(f['cameras'][h])
        pts=rot.axis(baseline)[0]
        p0=de.project(P,x['xyz'])
        folder=ROOT/'out/dualclock';file=folder/(name+'.npz')
        assert rot.sha(file)==read(folder/'freeze.json')[name]['sha']
        with np.load(file,allow_pickle=False) as y:
            modes={'static':x['static'],'cardiac':x['cardiac'],'dual':y['dual'],'ac':y['dual_motion'],
               'ac_half':.5*y['dual_motion'],'ac_quarter':.25*y['dual_motion']}
        targets=[z for z in sel if z['key']==name]
        with ZipFile(ARCH/(q['case']+'.zip')) as z:
            ref=[rot.reference(rot.mask(z,q['case'],h,int(g['frame']))) for g in targets]
        for label,dx in modes.items():
            dest=[de.project(P,x['xyz']+d) for d in dx]
            seq=interpolate(pts[:,::-1],p0,dest)[:,:,::-1]
            for off in ([0] if label=='static' else [0,6]):
                v=[metric(seq[(int(g['bin'])+off)%12],r) for g,r in zip(targets,ref)]
                a,b,c=np.median(v,axis=0)
                groups.append(dict(**q,method=label,offset=off,axis_f1=a,thin=b,axis_precision=c))
        del ref
        gc.collect()
        print(len(groups),rot.peak_mb(),flush=True)
    rot.writecsv(DST/'folds.csv',groups)
    data=[]
    for label in modes:
        def avg(k,off=0):return np.array([r[k] for r in groups if r['method']==label and r['offset']==off])
        f=avg('axis_f1')
        if label=='static':
            base=f
            assert abs(f.mean()-float(rows(ROOT/'out/dense_inverse/summary.csv')[0]['axis_f1']))<1e-8
        delta=(f-base).reshape(5,3).mean(1)
        data.append(dict(method=label,axis_f1=f.mean(),thin=avg('thin').mean(),axis_precision=avg('axis_precision').mean(),
             opposite=avg('axis_f1',0 if label=='static' else 6).mean(),thin_wrong=avg('thin',0 if label=='static' else 6).mean(),
             wins=int((delta>0).sum()),loo_min=float((delta.sum()-delta.max())/4),loo_max=float((delta.sum()-delta.min())/4)))
        print(label,f.mean(),avg('thin').mean())
    rot.writecsv(DST/'summary.csv',data)
if __name__=='__main__':main()
