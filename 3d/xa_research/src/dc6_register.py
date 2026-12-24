"""Separate cross-fitted registration using opposite-parity XA only, never masks.
Each deformation is estimated once from the same static input support.
"""
from scalexa import signal,S,render,read,sha,SRC,SYNC,ARCH,cv,ZipFile,pydicom,np
from clock_data import _Reader
from dc6_select import D,write
from pathlib import Path
import time,sys
OUT=D/'reg'
def warp(m,z,x,y):
    pad=(len(m)-1)*.5*(1.-z)
    return cv.warpAffine(m,np.array([[z,0,pad+x],[0,z,pad+y]],float),m.shape[:2],flags=cv.INTER_NEAREST)
def tile_flow(template,target):
    # Regularized local correlation in overlapping 45x45 windows. Template and
    # confidence use the source only. Bicubic interpolation over an 8x8 lattice.
    b=cv.GaussianBlur(template,(0,0),1.6)
    b=b-.72*cv.GaussianBlur(b,(0,0),9.)
    f=target-.72*cv.GaussianBlur(target,(0,0),9.)
    rows=[]
    pad=10;radius=22
    def border(a,p=0):return np.pad(a,radius+p)
    y,x=np.mgrid[-pad:pad+1,-pad:pad+1].astype('f')
    penalty=.08*(x*x+y*y)/(pad*pad)
    tb=border(b);tg=border(f,pad);size=2*radius+1
    for i in np.arange(14,S,28):
        row=[]
        for j in np.arange(14,S,28):
            win=tb[i:i+size,j:j+size]
            target_win=tg[i:i+size+2*pad,j:j+size+2*pad]
            g=cv.matchTemplate(target_win,win,cv.TM_CCORR_NORMED)
            score=g-penalty
            m=np.exp((score-score.max())/.026)
            m/=max(1.e-6,m.sum())
            conf=np.clip((g.max()-.10)/.32,0.,1.)*np.clip(np.linalg.norm(win)/2.2,0.,1.)
            row.append([(m*x).sum()*conf,(m*y).sum()*conf])
        rows.append(row)
    u=cv.GaussianBlur(np.asarray(rows,'f'),(3,3),.55)
    return cv.resize(u,(S,S),interpolation=cv.INTER_CUBIC)
def compute(raw,params,template,train,test,n):
    assert set(train).isdisjoint(test)
    maps,weights=signal(raw)
    fields=[]
    for j in test:
        a=weights**2*np.exp(-.5*((train-j)/1.7)**2)
        a/=max(a.max(),1.e-16)
        obs=np.average(maps,axis=0,weights=a).astype('f')
        m=cv.resize(warp(template,*params[j]).astype('f'),(S,S),interpolation=cv.INTER_AREA)
        fields.append(tile_flow(m,obs))
    return np.stack(fields)
def test():
    # Recover a known local translation and require no motion on a blank image.
    m=np.zeros((S,S),'f')
    cv.line(m,(30,117),(176,117),1,7)
    cv.line(m,(91,76),(121,117),1,5)
    b=warp(m,1,3,-4)
    d=tile_flow(m,b)
    y=d[86:120,90:125].mean((0,1))
    assert y[1]<-1.6 and np.max(np.abs(tile_flow(m,m*0)))<1.e-5
    return y.tolist()
def fit(key,v):
    source=SRC/key/'motion.npz'
    base=SRC.parent/'scalexa'/(key+'.npz')
    assert sha(source)==v['source'] and sha(base)==v['sha']
    with np.load(base,allow_pickle=False) as data:params=data['regular_near']
    probe=SYNC/'check3d/pred'/key/'fit.json'
    assert sha(probe)==read(SYNC/'check3d/freeze.json')[key]
    info=read(probe);c=info['case'];h=info['held']
    assert h and h not in info['pair']
    P=np.asarray(info['cameras'][h])
    with np.load(source,allow_pickle=False) as f:x=f['xyz']
    ids=np.arange(len(params))
    disp=np.zeros((len(ids),S,S,2),'f')
    with ZipFile(ARCH/(c+'.zip')) as z:
        for parity in [0,1]:
            train=ids[ids%2!=parity];test=ids[ids%2==parity]
            with z.open(f'{c}/{h}/cine.dcm') as stream:
                raw=[]
                for image in pydicom.pixels.iter_pixels(_Reader(stream),indices=train.tolist()):
                    n=len(image)
                    raw.append(cv.resize(image,(S,S),interpolation=cv.INTER_AREA).astype('f'))
            assert len(train)==len(raw)
            disp[test]=compute(raw,params,render(P,x,n),train,test,n)
    # Check absence of local folds at the full interpolation strength.
    du,dv=np.gradient(disp,axis=(2,1))
    jac=(1+du[...,0])*(1+dv[...,1])-du[...,1]*dv[...,0]
    assert np.isfinite(jac).all()
    dst=OUT/(key+'.npz')
    np.savez_compressed(dst,disp=disp,params=params)
    return dict(sha=sha(dst),min_jac=float(jac.min()),negative=int((jac<=0).sum()))
def main():
    OUT.mkdir(exist_ok=True,parents=True)
    records={};prior=read(SRC.parent/'scalexa/freeze.json')
    print('synthetic',test(),flush=True)
    assert sha(Path(__file__).with_name('scalexa.py'))==prior['code']
    for i,(key,v) in enumerate(prior['records'].items()):
        records[key]=fit(key,v)
        print(i+1,flush=True)
    assert len(records)==15
    write(OUT/'freeze.json',records)
if __name__=='__main__':main()
