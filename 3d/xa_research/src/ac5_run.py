"""Pipeline for the two-view protocol. Only cohort aggregates leave memory."""
from ceiling import (np,cv,Path,ZipFile,read,sha,SRC,SYNC,
                     ARCH,time,gc,describe,compare,render,csvout,csv,peak)
from ac5 import Graph, upstream, sample_curves, identity_h, test
import hashlib
import os

if os.environ.get('ANGIOMORPH_HOME'):
    home=Path(os.environ['ANGIOMORPH_HOME'])
    SRC=home/'research/out/four'
    SYNC=home/'sync/out'
ARCH=Path(os.environ.get('ANGIOMORPH_ARCHIVES',ARCH))

OUT=SRC.parent/'five/autocar'
BASE=SYNC/'check3d/pred'
CYCLE=SYNC/'cycle'
FIELDS=('flow_graph','matched_graph')


def mask(z,c,v,i):
    data=z.read(f'{c}/{v}/masks/frame_{int(i):04d}.png')
    return (cv.imdecode(np.frombuffer(data,'u1'),0)>0).astype('u1')


def fit(key,api):
    src=SRC/key
    layer=read(src/'fit.json')
    assert sha(src/'motion.npz')==layer['sha']
    c,pair=key.split('_')
    assert not layer['held'] or layer['held'] not in pair
    with np.load(src/'motion.npz',allow_pickle=False) as d:
        ids=d['ids']
    with np.load(SRC.parent/'joint'/(key+'.npz'),allow_pickle=False) as d:
        x,paths=sample_curves(d['initial'],d['initial_offsets'])
    camera=read(BASE/key/'fit.json')['cameras']
    G=Graph(x,paths,[np.asarray(camera[v],float) for v in pair])
    transforms=[]
    quality=[]
    with ZipFile(ARCH/(c+'.zip')) as z:
        base=[mask(z,c,v,layer['frames'][v]) for v in pair]
        bins=read(CYCLE/key/'fit.json')['bins']
        assert len(bins)==len(ids)==12
        for g,idx in zip(bins,ids):
            assert [g['i'],g['j']]==list(idx)
            obs=[mask(z,c,v,i) for v,i in zip(pair,idx)]
            with np.load(CYCLE/key/g['file'],allow_pickle=False) as d:
                ref=d['xyz'].astype(float)
            t,q=G.fit(api,base,obs,ref)
            transforms.append(t)
            quality.append(q)
    return G,np.array(transforms),np.array(quality)


def expand(G,transforms,x):
    w=G.weights(x)
    h=identity_h(x)
    A0=G.matrices(G.zero)[0]
    def delta(p):
        # scipy Rotation.from_rotvec on older releases requires a writable buffer.
        return G.apply(w,G.matrices(p.copy())[0]-A0,h).astype('f')
    return {name:np.stack([delta(p[i]) for p in transforms]) for i,name in enumerate(FIELDS)}


def main():
    from ac5_score import score
    start=time.monotonic()
    api=upstream(os.environ.get('AUTOCAR_ZIP',OUT/'public/upstream.zip'))
    err,ratio=test(api)
    print('synthetic',err,ratio,flush=True)
    records={}
    lock=hashlib.sha256()
    for path in sorted(SRC.glob('*/motion.npz')):
        key=path.parent.name
        G,transforms,q=fit(key,api)
        records[key]=(G,transforms)
        for obj in [G.x,G.g,transforms]:
            obj.setflags(write=False)
            lock.update(obj.tobytes())
        print('completed',len(records),'nodes',len(G.g),'curves',len(G.paths),
              'support',q.mean((0,1)).round(2),'peak MiB',peak(),
              'seconds',round(time.monotonic()-start,1),flush=True)
        gc.collect()
    print('frozen',len(records),'aggregate',lock.hexdigest(),flush=True)
    if len(records)!=16:
        raise ValueError('The complete set must be frozen before evaluation')
    rows=score(records)
    csvout(OUT/'summary.csv',rows)
    print('done',len(rows),'peak MiB',peak(),'seconds',round(time.monotonic()-start,1),flush=True)


if __name__=='__main__':
    main()

