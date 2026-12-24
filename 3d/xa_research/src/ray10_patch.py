"""Local metric patches in the epipolar basis, plus a ray crowding channel."""
from ray10_data import OUT,SYN,R,COUNT,VALID,STEP,np,cv,time,read,sha,write,Path
import sys,gc
TRAIN=OUT/'features'
SIDE=9
SIZE=3072
def unit(a):
    s=np.linalg.norm(a,axis=-1,keepdims=True)
    assert np.min(s)>1.e-10
    return a/s

def projections(P,xyz):
    a=xyz@P[:,:3].T+P[:,3]
    assert np.min(a[:,2])>0.
    return a[:,:2]/a[:,2:],a[:,2]

def maps(P,m,xyz):
    """Estimated path length from the projected mass of all visual hull cells.

    For unit source focal length the Jacobian of the angular change of
    variables is 1/r^2. The pinhole camera multiplies by |det(M)|/cos^3.
    Divide deposited volume by per-pixel area in the plane normal to the ray.
    """
    t=(len(m)-1)/2.
    scale=np.linalg.norm(np.cross(P[0,:3],P[2,:3]))
    assert np.isclose(np.linalg.norm(P[2,:3]),1.)
    focus=-np.linalg.solve(P[:,:3],P[:,3])
    acc=np.zeros(m.shape,'f')
    for start in range(0,len(xyz),60000):
        x=xyz[start:start+60000]
        uv,z=projections(P,x)
        w=STEP**3*abs(np.linalg.det(P[:,:3]))*np.linalg.norm(x-focus,axis=1)/z**3
        i,j=np.floor(uv+.5).astype('i').T
        assert np.min(i)>=0 and np.min(j)>=0 and np.max(i)<len(m) and np.max(j)<len(m)
        np.add.at(acc,(j,i),w)
    # Low-pass integrated length, in one model unit around each ray.
    sig=np.clip(.54*scale/np.mean((xyz[::250]@P[2,:3]+P[2,3])),1.,6.)
    thickness=cv.GaussianBlur(acc,(0,0),sig,borderType=cv.BORDER_CONSTANT)
    return (m.astype('u1')*255,np.rint(np.clip(np.log1p(thickness)/np.log(31.),0.,1.)*255).astype('u1'))

def grid(P,x,u,v):
    # Derivative at the candidate. Both bases have identical physical scale.
    uv,z=projections(P,x)
    def derivative(w):
        q=w@P[:,:3].T
        return (q[:,:2]-uv*q[:,2:])/z[:,None]
    return np.stack((uv,derivative(u),derivative(v)),axis=1).astype('f')

U,V=np.meshgrid(np.arange(-4,5,dtype='f'),np.arange(-4,5,dtype='f'))
def extract(P,M,x,centers):
    a,b=[unit(x-c) for c in centers]
    v=unit(np.cross(a,b))
    # Opposite pointing source-to-source baselines. When exchanging the two
    # cameras the plane normal flips. Include both reflections in training.
    batch=np.empty((len(x),2,3,SIDE,SIDE),'u1')
    for k,d in enumerate((a,b)):
        u=unit(np.cross(v,d))
        base=grid(P[k],x,u,v)
        uv=base[:,0,None,None,:]
        delta=base[:,1,None,None,:]*U[...,None]+base[:,2,None,None,:]*V[...,None]
        for j,(scale,channel) in enumerate(((.70,0),(1.85,0),(.70,1))):
            points=(uv+scale*delta).reshape(-1,SIDE,2)
            result=cv.remap(M[k][channel],points,None,cv.INTER_LINEAR,borderMode=cv.BORDER_CONSTANT)
            batch[:,k,j]=result.reshape(len(x),SIDE,SIDE)
    return batch

def inputs(P,m,xyz):
    assert P.shape==(2,3,4) and len(m)==2 and len(xyz)>7000
    M=[maps(p,b,xyz) for p,b in zip(P,m)]
    centers=np.array([-np.linalg.solve(p[:,:3],p[:,3]) for p in P])
    return M,centers
def patches(P,features,xyz):
    M,centers=features
    for i in range(0,len(xyz),3072):
        yield extract(P,M,xyz[i:i+3072],centers)

def tests():
    from compact9 import matrix
    P=np.stack([matrix(q) for q in ((-38,13),(17,-9))])
    rng=np.random.default_rng(1284)
    x=rng.uniform(-7.,7.,(8000,3))
    m=rng.random((2,384,384))>.6
    M,c=inputs(P,m,x)
    a=extract(P,M,x[:38],c)
    rev=extract(P[::-1],M[::-1],x[:38],c[::-1])
    assert np.array_equal(a[:,::-1,:,::-1,::-1],rev)
    # Independent first-order check of a projected tangent.
    v=unit(np.cross(x-c[0],x-c[1]))
    for p,o in zip(P,c):
        f=grid(p,x,unit(np.cross(v,x-o)),v)
        a=projections(p,x+v*.001)[0]
        b=projections(p,x-v*.001)[0]
        assert np.max(abs(f[:,2]-(a-b)/.002))<1e-5

def one(i,h):
    p=SYN/f'tree_{i:03d}.npz'
    assert sha(p)==h
    with np.load(p,allow_pickle=False) as z:
        x=z['xyz'];P=z['P'];m=z['masks'];y=z['y']
    ids=np.random.default_rng([40117,i]).choice(len(x),SIZE,replace=False)
    features=inputs(P,m,x)
    X=np.concatenate(list(patches(P,features,x[ids])))
    assert X.shape==(SIZE,2,3,9,9)
    target=TRAIN/p.name
    np.savez_compressed(target,X=X,y=y[ids])
    return sha(target)
def main():
    tests()
    print('Exchange and derivative checks passed',flush=True)
    if '--test' in sys.argv:return
    TRAIN.mkdir(exist_ok=True,parents=True)
    protocol=dict(code=sha(__file__),source=sha(SYN/'freeze.json'),samples=SIZE)
    dest=TRAIN/'protocol.json'
    if dest.exists():assert read(dest)==protocol
    else:write(dest,protocol)
    entries=read(SYN/'freeze.json')
    assert len(entries)==COUNT+VALID
    done=TRAIN/'completed.json'
    rec=read(done) if done.exists() else {}
    for i,(name,h) in enumerate(sorted(entries.items())):
        if name in rec:
            assert sha(TRAIN/name)==rec[name]
            continue
        rec[name]=one(i,h)
        write(done,rec)
        if i%4==3:print('inputs',len(rec),flush=True)
    write(TRAIN/'freeze.json',rec)
if __name__=='__main__':main()
