"""Post-fit, exploratory displacement constraints for the Dyna prior.
No amplitude or selector is fitted on any third view.
"""
from five_fusion import *
from scipy.spatial import cKDTree
def test_fields(ac0,xyz,prior):
    # Frozen controls and a single half-amplitude check. For the physical
    # constraint remove rigid motion by Procrustes, then project local
    # linearized strains onto a regularized graph-incidence system.
    def rigid_remove(x,dx):
        x=x-x.mean(0)
        U,_,V=np.linalg.svd(x.T@(x+dx))
        R=U@V
        assert np.min(np.linalg.det(R))>0.
        return (x+local(dx))@R.transpose(0,2,1)-x
    def soft_arap(x,d):
        dist,j=cKDTree(x).query(x,k=7)
        w=np.exp(-.5*(dist/3)**2)
        w[:,0]=0
        w/=np.maximum(1e-8,w.sum(1,keepdims=True))
        axis=x[:,None,:]-x[j]
        axis/=np.maximum(dist[...,None],1e-8)
        f=d
        for _ in range(10):
            delta=((f[:,:,None]-f[:,j])*axis).sum(-1)
            strain=(axis*(delta*w)[...,None]).sum(2)
            f=f-.5*(.25*(f-d)+strain)
        return ac(f)
    fixed=rigid_remove(xyz,ac0)
    strained=soft_arap(xyz,fixed)
    # Agreement of the two optical-flow based estimators.
    q=local(ac(prior))
    dot=(strained*q).sum((0,2))
    E=(strained**2+q**2).sum((0,2))
    confidence=np.clip(2*dot/np.maximum(E,1e-6),0.,1.)
    return dict(half=ac0*.5,no_bulk=local(ac0),no_rigid=ac(fixed),strain=strained,
                cautious=strained*confidence[None,:,None])
def run(suffix=''):
    dst=base/('strain'+suffix)
    dst.mkdir(parents=True,exist_ok=True)
    records={}
    for name,h in read(OUT/'dualclock/inputs.json').items():
        p=OUT/'dualclock'/(name+'-train.npz')
        assert digest(p)==h
        with np.load(p,allow_pickle=False) as data:
            xyz=data['xyz'].astype(float);prior=data['cardiac'].astype(float)
        fields=test_fields(ac(load(base/('dyna'+suffix),name,'dyna_prior')),xyz,prior)
        for v in fields.values():assert np.max(abs(v.mean(0)))<1e-5
        target=dst/(name+'.npz')
        np.savez_compressed(target,**{k:x.astype('f') for k,x in fields.items()})
        records[name]=dict(sha=digest(target),methods=list(fields))
    assert len(records)==16
    (dst/'freeze.json').write_text(json.dumps(records),encoding='utf8')
if __name__=='__main__':run(sys.argv[1] if len(sys.argv)>1 else '')
