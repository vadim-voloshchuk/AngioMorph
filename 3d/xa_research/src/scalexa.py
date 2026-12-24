"""Fit static-view registration using opposite-parity image pixels only."""
from ceiling import (np,cv,Path,ZipFile,read,save,peak,sha,render,SRC,SYNC,
                     ARCH,time,gc,SCALES)
import pydicom

OUT=SRC.parent/'scalexa'
S=224
L=70
Y,X=np.mgrid[-L:L+1,-L:L+1].astype('f')
PRIOR=.036*((X/L)**2+(Y/L)**2)
METHODS=('raw','unit','scale','regular','unit_near','regular_near')


def blur(x,s):
    return cv.GaussianBlur(x,(0,0),s,borderType=cv.BORDER_CONSTANT)


def signal(frames):
    # All temporal statistics are computed within one parity.
    b=np.stack([.52*blur(x,3.8)+.48*blur(x,7.)-blur(x,.72) for x in frames])
    f=np.maximum(0,b-.85*np.percentile(b,25,axis=0).astype('f'))
    f[:,:12]=f[:,-12:]=f[:,:,:12]=f[:,:,-12:]=0
    f*=np.clip((b-.75)/4.,0.,1.)
    level=np.percentile(f,99.2,axis=(1,2))
    low,high=np.percentile(level,[12,85])
    amp=np.clip((level-.75*low)/max(1.,high-.75*low),.03,1.)
    denom=np.maximum(np.maximum(level,.45*np.median(level)),1.).astype('f')
    return np.clip((f/denom[:,None,None]-.13)/.84,0,1),amp


def bands(x):
    for sigma in (1.3,4.0):
        y=blur(x,sigma)
        y-=.60*blur(y,11.)
        yield y/max(np.linalg.norm(y),1.e-7)


def surface(a,b):
    return sum(w*cv.matchTemplate(np.pad(y,L),x,cv.TM_CCORR)
               for w,x,y in zip((.6,.4),a,b))


def pick(score):
    _,v,_,(x,y)=cv.minMaxLoc(score)
    return v,x-L,y-L


def templates(m):
    small=cv.resize(m.astype('f'),(S,S),interpolation=cv.INTER_AREA)
    result=[]
    for z in SCALES:
        tr=(S-1)*.5*(1.-z)
        template=cv.warpAffine(small,np.array([[z,0.,tr],[0.,z,tr]]),(S,S))
        result.append(list(bands(template)))
    return result


def register(template,train,obs,test,n):
    assert not np.intersect1d(train,test).size
    maps,w=signal(obs)
    w=w*w
    mean=np.average(maps,axis=0,weights=w).astype('f')
    h=list(bands(mean))
    grids=np.array([surface(a,h) for a in template])
    maxima=np.array([pick(g-PRIOR) for g in grids])
    idx={'unit':int(np.argmin(abs(SCALES-1))),
         'scale':int(np.argmax(maxima[:,0])),
         'regular':int(np.argmax(maxima[:,0]-.022*((SCALES-1)/.15)**2))}
    result={k:np.tile([1.,0.,0.],(len(test),1)) for k in METHODS}
    for k,i in idx.items():
        _,x,y=maxima[i]
        result[k][:]=[SCALES[i],x*n/S,y*n/S]
    for j,t in enumerate(test):
        a=w*np.exp(-.5*((train-t)/1.7)**2)
        nearest=np.average(maps,axis=0,weights=a).astype('f')
        target=list(bands(nearest))
        for k in ('unit','regular'):
            i=idx[k]
            _,x,y=maxima[i]
            fit=.72*surface(template[i],target)+.28*grids[i]
            _,dx,dy=pick(fit-.034*((X-x)**2+(Y-y)**2)/100.-.25*PRIOR)
            result[k+'_near'][j]=[SCALES[i],dx*n/S,dy*n/S]
    return result


def train(key):
    info=read(SRC/key/'fit.json')
    assert sha(SRC/key/'motion.npz')==info['sha']
    c=info['case'];h=info['held']
    assert h and h not in info['pair']
    probe=SYNC/'check3d/pred'/key/'fit.json'
    assert sha(probe)==read(SYNC/'check3d/freeze.json')[key]
    P=np.asarray(read(probe)['cameras'][h])
    with np.load(SRC/key/'motion.npz',allow_pickle=False) as d:
        x=d['xyz']
    with ZipFile(ARCH/(c+'.zip')) as z:
        fname=f'{c}/{h}/cine.dcm'
        with z.open(fname) as fp:
            ds=pydicom.dcmread(fp,stop_before_pixels=True,specific_tags=['Rows','Columns','NumberOfFrames'])
            n=int(ds.Rows)
            assert n==int(ds.Columns)
            count=int(ds.NumberOfFrames)
        base=templates(render(P,x,n))
        ids=np.arange(count)
        result={k:np.full((count,3),np.nan) for k in METHODS}
        for parity in [0,1]:
            a,b=ids[ids%2!=parity],ids[ids%2==parity]
            with z.open(fname) as fp:
                # Only training indices enter resizing, response estimation or scoring.
                seq=[cv.resize(im,(S,S),interpolation=cv.INTER_AREA).astype('f')
                     for im in pydicom.pixels.iter_pixels(fp,indices=a.tolist())]
            assert len(seq)==len(a)
            for k,values in register(base,a,seq,b,n).items():
                result[k][b]=values
            del seq
    assert all(np.isfinite(v).all() for v in result.values())
    target=OUT/(key+'.npz')
    np.savez_compressed(target,**result)
    return dict(sha=sha(target),count=count,source=info['sha'])


def test():
    m=np.zeros((S,S),'u1')
    for p in ((65,56),(118,54),(160,67),(159,155),(78,168)):
        cv.line(m,(106,110),p,1,6)
    z=1.15
    t=(S-1)*.5*(1-z)
    obs=cv.warpAffine(m.astype('f'),np.array([[z,0,t+18],[0,z,t-13]]),(S,S))
    data=[np.full_like(obs,177.)-(72*obs if i>=4 else 0.) for i in range(12)]
    pred=register(templates(m),np.arange(12)*2,data,np.arange(12)*2+1,S)
    v=pred['scale'][0]
    assert abs(v[0]-z)<.051 and np.linalg.norm(v[1:]-[18,-13])<=2.
    assert (pred['unit'][:,0]==1).all()
    return dict(expected=[z,18,-13],found=v.tolist(),regular=pred['regular'][0].tolist())


def main():
    start=time.monotonic()
    OUT.mkdir(exist_ok=True,parents=True)
    sample=test()
    print('synthetic',sample,flush=True)
    locked=read(SRC/'freeze.json')
    records={}
    for key,hash_value in sorted(locked.items()):
        assert sha(SRC/key/'fit.json')==hash_value
        if not read(SRC/key/'fit.json')['held']:continue
        records[key]=train(key)
        gc.collect()
        print('registered',len(records),peak(),flush=True)
    assert len(records)==15
    save(OUT/'freeze.json',dict(records=records,methods=METHODS,synthetic=sample,
        code=sha(Path(__file__)),lib=sha(Path(__file__).with_name('ceiling.py')),
        peak=peak(),seconds=time.monotonic()-start))


if __name__=='__main__':
    main()
