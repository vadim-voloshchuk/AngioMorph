"""Frozen source-only pairs. No held image or held camera in the inputs."""
from challenger import *
from clock_data import _Reader,iter_pixels
D6=ROOT/'out/six'
dst=D6/'pairs'
def loadmask(q,f):
    pair=q['pair'];c=q['case'];fr=f['frames']['guarded']
    assert set(pair)==set(fr)
    masks=[];raw=[]
    with ZipFile(ARCH/(c+'.zip')) as z:
        for k in pair:
            masks.append(rot.mask(z,c,k,fr[k]))
            with z.open(f'{c}/{k}/cine.dcm') as stream:
                im=next(iter_pixels(_Reader(stream),indices=[int(fr[k])]))
            assert im.shape==masks[-1].shape
            raw.append(cv.resize(im.astype(np.float32),(256,256),interpolation=cv.INTER_AREA))
    return np.stack(masks),np.stack(raw)
def make(q):
    key=K(q);f=fold(q);x=inp(q)['xyz']
    path=OLD/'pred'/key/'guarded_rle.npz'
    assert rot.sha(path)==f['grid']['guarded']['sha256']
    with np.load(path,allow_pickle=False) as d:
        lo=d['start'];hi=d['stop'];keep=d['keep'];n=int(d['side']);step=float(d['pitch']);o=d['center']
        assert np.allclose(f['center'],o)
        count=hi-lo+1
        ids=np.repeat(lo-np.cumsum(count)+count,count)+np.arange(count.sum())
        ismain=np.repeat(keep,count)
    r=np.stack([(ids//(n**k))%n for k in range(3)],axis=1)
    xyz=((r+.5-n*.5)*step+o).astype('f')
    edges=np.arange(7001,dtype=np.int64)*ismain.sum()//7000
    ranks=edges[:-1]+np.random.default_rng(20261218).integers(np.diff(edges))
    assert np.allclose(xyz[ismain][ranks],x,atol=1.e-5)
    masks,frames=loadmask(q,f)
    P=np.stack([f['cameras'][k] for k in q['pair']])
    for p,m in zip(P,masks):
        y=xyz@p[:,:3].T+p[:,3]
        uv=(y[:,:2]/y[:,2:]+.5).astype(int)
        assert np.mean(m[uv[:,1],uv[:,0]])>.999
    out=dst/(key+'.npz')
    np.savez_compressed(out,xyz=xyz,ismain=ismain,P=P,masks=masks,frames=frames,center=o,size=n*step,x=x)
    return rot.sha(out)
if __name__=='__main__':
    dst.mkdir(parents=True,exist_ok=True)
    records={}
    for i,q in enumerate(FOLDS):
        records[K(q)]=make(q)
        print('built',i+1,rot.peak_mb(),flush=True)
    assert len(records)==16
    rot.lock(dst/'freeze.json',records)
