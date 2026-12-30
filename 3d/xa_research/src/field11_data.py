"""Only the two source series contribute to an individual fit.
Inputs contain masked relative darkness, no radiograph or held frame.
"""
import os
for v in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[v]='1'
import sys,time,gc
from scipy.ndimage import gaussian_filter1d
from dc6_select import D,sha,read,write,np,Path,displacement
from cal6_visibility import (BASE,ARCH,ZipFile,manifest,verified,cv,CYCLE)
from cal6 import shift_world
import motion8_local as ml,source8_motion as sm
from seven_motion import phase
cv.setNumThreads(1)
cv.ocl.setUseOpenCL(False)
ELEVEN=D.parent/'eleven'
HOME=ELEVEN/'field'
DATA=HOME/'inputs'
SID=176
def lock(p,m):
    if p.exists():assert read(p)==m
    else:write(p,m)
def clock_landmarks(t,visible):
    """Estimate 50% wash-in/out from an unmasked, per-film proxy. Seconds."""
    t=np.asarray(t,float)
    signal=np.asarray(visible,float)
    if (t.ndim!=1 or t.size<2 or signal.shape!=t.shape or not np.isfinite(t).all()
        or not np.isfinite(signal).all() or not np.all(np.diff(t)>0)):
        raise ValueError('Expected finite, aligned samples with increasing time')
    y=gaussian_filter1d(signal,.12/np.median(np.diff(t)),mode='nearest')
    floor,top=np.percentile(y,[10,95])
    scale=max(.04,top-floor)
    v=np.clip((y-floor)/scale,0.,1.)
    # No measured half-height crossing. Retain the acquisition window
    # with censored ends, exactly as for a missing rise or fall.
    if v.max()<.5:
        pad=max(.18,(.45-(t[-1]-t[0]))*.5)
        return np.array([t[0]-pad,t[-1]+pad]),v
    pivot=int(np.argmax(v))
    lo=np.flatnonzero((v<.5)&(np.arange(len(v))<pivot))
    hi=np.flatnonzero((v<.5)&(np.arange(len(v))>pivot))
    def crossing(i):
        return float(t[i]+(.5-v[i])/(v[i+1]-v[i])*(t[i+1]-t[i]))
    begin=crossing(lo[-1]) if len(lo) else t[0]-.18
    end=crossing(hi[0]-1) if len(hi) else t[-1]+.18
    margin=max(.0,.45-(end-begin))*.5
    return np.array([begin-margin,end+margin]),v
def source(key):
    path=BASE/key/'fit.json'
    assert sha(path)==read(BASE.parent/'freeze.json')[key]
    m=read(path);pair=m['pair'];c=m['case']
    assert len(pair)==2 and (not m['held'] or m['held'] not in pair)
    p=D/'pairs'/(key+'.npz')
    assert sha(p)==read(D/'pairs/freeze.json')[key]
    with np.load(p,allow_pickle=False) as z:
        P=z['P'];n=len(z['masks'][0])
        delta=displacement({'P':P,'x':z['x']},read(D/'variance.json')[key])
    ratio=SID/n
    H=np.array([[ratio,0.,.5*ratio-.5],[0.,ratio,.5*ratio-.5],[0.,0.,1.]])
    saved=read(ml.OUT/'freeze.json')[key]
    points=[];motion=[]
    for seed,tag in [(37,''),(61,'817')]:
        p=ml.artifact(key,seed)
        assert sha(p)==saved['sha'+('61' if tag else '')]
        with np.load(p,allow_pickle=False) as f:
            points.append(f['xyz']);motion.append(f['full'+tag])
    fields=dict(points=np.stack(points),motion=np.stack(motion),n=n)
    st=sm.INPUT/(key+'-train.npz')
    assert sha(st)==read(sm.INPUT/'inputs.json')[key]
    audit=[];records=[]
    with np.load(st,allow_pickle=False) as dual,ZipFile(ARCH/(c+'.zip')) as z:
        for i,k in enumerate(pair):
            tag=str(i);name=c+'_'+k
            assert np.max(abs(H@P[i]-dual['P'+tag]))<1.e-6
            ref=manifest(z,c,k);idx=np.array(sorted(ref),int)
            assert len(idx)>4
            slow_path=sm.INPUT.parent/'separate'/(name+'.npz')
            with np.load(slow_path,allow_pickle=False) as a:
                drift=a['joint_slow']
            pulse=CYCLE.parent/'pulse'/(name+'.npz')
            with np.load(pulse,allow_pickle=False) as z0:
                times=z0['t'];visible=z0['visibility']
            assert len(drift)==len(visible)==len(times)
            b,v=clock_landmarks(times,visible)
            ix=np.argmin(abs(dual['t'+tag][:,None]-times),axis=1)
            assert np.max(abs(dual['t'+tag]-times[ix]))<1.e-5 and set(ix)<=set(idx)
            u=phase(name)[0]
            lag=dual['u'+tag]-u[ix]
            assert np.std(lag)<1.e-5
            old=int(m['frames']['guarded'][k])
            drift=(drift-drift[old])*ratio
            assert np.max(abs(drift[ix]-dual['drift'+tag]))<1.e-4
            masks=np.stack([cv.resize(verified(z,c,ref[j]).astype('f'),(SID,SID),interpolation=cv.INTER_AREA) for j in idx])
            assert np.max(abs(masks[np.searchsorted(idx,ix)]-dual['mask'+tag]))<1.e-4
            values=dict(P=shift_world(H@P[i],delta),mask=np.rint(masks*255).astype('u1'),idx=idx,
                        t=times[idx],u=(u[idx]+lag.mean())%1.,drift=drift[idx],envelope=b,signal=v[idx])
            fields.update({a+tag:y for a,y in values.items()})
            records.append(dict(pulse=sha(pulse),slow=sha(slow_path),frames=len(idx),selected=len(ix)))
            audit.append([len(idx),len(ix),len(times),b[1]-b[0],np.std(visible)])
    return fields,dict(views=records,anchor=sha(st),geometry=saved['sha'],repeat=saved['sha61']),audit
def test():
    t=np.arange(100)/15.
    v=np.minimum(np.clip((t-1)*3,0,1),np.clip((3-t)*3,0,1))
    mark,_=clock_landmarks(t,v)
    assert np.allclose(mark,[1+1/6,3-1/6],atol=.02)
    with np.errstate(divide='raise',invalid='raise'):
        for signal in (np.ones_like(t),np.linspace(0,.01,len(t))):
            bounds,values=clock_landmarks(t,signal)
            assert np.isfinite(bounds).all() and np.isfinite(values).all()
            assert bounds[0]<t[0] and bounds[1]>t[-1]
    for times,values in (([0],[1]),([0,0],[1,1]),([0,1],[1,np.nan]),([0,1],[1])):
        try:clock_landmarks(times,values)
        except ValueError:pass
        else:raise AssertionError('Malformed signal accepted')
    print('landmarks ok')
def main():
    test()
    if '--test' in sys.argv:return
    DATA.mkdir(parents=True,exist_ok=True)
    spec=dict(code=sha(__file__),anchor=sha(sm.INPUT/'inputs.json'),ref=sha(ml.OUT/'freeze.json'),
              source=sha(D/'pairs/freeze.json'),side=SID,design='two source manual time series per pair, no held labels')
    lock(DATA/'protocol_v2.json',spec)
    done={};profile=[]
    for k in sorted(read(ml.OUT/'freeze.json')):
        x,r,a=source(k)
        p=DATA/(k+'.npz')
        if not p.exists():np.savez_compressed(p,**x)
        with np.load(p,allow_pickle=False) as z:
            assert all(np.array_equal(z[t],q) for t,q in x.items())
        done[k]=dict(sha=sha(p),**r)
        profile.extend(a)
        print('input',len(done),flush=True)
    assert len(done)==16
    lock(DATA/'freeze.json',done)
    print('aggregate inputs',np.round(np.mean(profile,0),4))
if __name__=='__main__':main()
