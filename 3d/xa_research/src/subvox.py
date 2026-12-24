"""Conservative octree screening and exact 2x2x2 centre sampling."""
import itertools
import numpy as np
OFF=np.array(list(itertools.product([-.25,.25],repeat=3)))
def displacement_bound(P,center,extent,step):
    """Bound each projected coordinate change on moving a parent centre to a child.
    The box has positive depths. A linear fractional coordinate has its extrema at corners.
    """
    corners=np.array(list(itertools.product([-extent/2,extent/2],repeat=3)))+center
    y=corners@P[:,:3].T+P[:,3]
    assert y[:,2].min()>0
    q=y[:,:2]/y[:,2,None]
    return np.max(np.sum(abs(P[:2,:3]-q[:,:,None]*P[2,:3]),axis=-1),axis=0)*(.25*step)/y[:,2].min()
def centers(flat,n,step,o):
    return np.stack([flat//s%n for s in (1,n,n*n)],axis=1)*step+(.5-n*.5)*step+o
def inside(y,m):
    x=np.floor(y[:,:2]/y[:,2,None]+.5).astype('i4')
    valid=(y[:,2]>0)&(x[:,0]>=0)&(x[:,0]<m.shape[1])&(x[:,1]>=0)&(x[:,1]<m.shape[0])
    valid[valid]=m[x[valid,1],x[valid,0]]
    return valid
def children(ids,n,o,step,cameras,masks,chunk=32000):
    """One byte per candidate, eight bits in lexicographic xyz order."""
    out=np.zeros(len(ids),'u1')
    for start in range(0,len(ids),chunk):
        batch=ids[start:start+chunk]
        x=centers(batch,n,step,o)
        bits=np.ones((len(batch),8),bool)
        for P,m in zip(cameras,masks):
            y=x@P[:,:3].T+P[:,3];diff=(OFF*step)@P[:,:3].T
            for b,d in enumerate(diff):bits[:,b]&=inside(y+d,m)
        out[start:start+chunk]=np.packbits(bits,axis=1,bitorder='little')[:,0]
    return out
def metrics(ids,packed,parent):
    n=np.unpackbits(np.arange(256,dtype='u1')[:,None],axis=1).sum(axis=1).astype('i4')[packed]
    j=np.searchsorted(ids,parent)
    assert np.array_equal(ids[j],parent)
    total=int(n.sum())
    overlap=int(n[j].sum())
    def dice(shared,size):return 2.*shared/max(1,total+8*size)
    major=n>=4
    return dict(child_count=total,screened=len(ids),volume_ratio=total/(len(parent)*8),
       dice_hard=dice(overlap,len(parent)),dice_half=dice(n[major].sum(),int(major.sum())),
       dice_any=dice(total,int((n>0).sum())),lost_fraction=1-overlap/max(total,1),
       ambiguous=int(((n>0)&(n<8)).sum()))
def test():
    n=21;o=np.zeros(3);s=.18
    Ps=[np.array([[83.,0.,18.,360.],[0,83.,16.,320.],[0.,0.,1.,20.]]),
        np.array([[0.,0.,83.,350.],[0,81.,16.,320.],[1.,0.,0.,20.]])]
    masks=[np.random.default_rng(i).random((36,36))>.57 for i in [3,5]]
    ids=np.arange(n**3)
    bits=children(ids,n,o,s,Ps,masks,51)
    for k,d in enumerate(OFF):
        i=(np.stack([ids//(n**j)%n for j in range(3)],axis=1)*2+(d>0))
        v=(i+.5-n)*s/2
        ok=np.ones(len(v),bool)
        for P,m in zip(Ps,masks):
            y=np.c_[v,np.ones(len(v))]@P.T
            ok&=inside(y,m)
            x=centers(ids,n,s,o)@P[:,:3].T+P[:,3]
            assert np.all(abs(x[:,:2]/x[:,2,None]-y[:,:2]/y[:,2,None])<=displacement_bound(P,o,n*s,s)+1.e-9)
        assert np.array_equal(ok,(bits>>k)&1)
    return 8*len(ids)
if __name__=='__main__':print('checked',test())
