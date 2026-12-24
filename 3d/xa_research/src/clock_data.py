"""Local-only mask and relative darkening targets, evaluated at measured image timestamps."""
from challenger import *
class _Reader:
    def __init__(self,f):
        self.f=f;self.read=f.read;self.tell=f.tell
    def seek(self,offset,whence=0):
        if whence==2:return self.f.seek(offset,whence)
        end=offset if whence==0 else self.tell()+offset
        if end<self.tell():return self.f.seek(end)
        while self.tell()<end:
            if not self.read(min(262144,end-self.tell())):break
        return self.tell()
from pydicom.pixels import iter_pixels
def series(z,c,k):
    src=c+'_'+k+'.npz'
    m=load(OLD.parent/'motion'/src);p=load(OLD.parent/'pulse'/src)
    t=m['t'];assert np.max(np.abs(t-p['t']))<1e-5
    um=np.unwrap(2*np.pi*(m['phase']-m['peak_phase']))/(2*np.pi)
    up=p['u']
    u=um+.45*(up+np.mean(um-up)-um)
    area=np.zeros(len(t))
    for j in rot.frames(z,c,k):area[j]=rot.mask(z,c,k,j).sum()
    assert area.max()>0
    return dict(u=u,t=t,area=area/area.max())
dst=ROOT/'out/dualclock'; side=176
def signals(q,archive,key,v):
    a=series(archive,q['case'],key)
    idx=np.flatnonzero(a['area']>=.30)
    assert len(idx)>0
    masks=[];signal=[]
    with archive.open(q['case']+'/'+key+'/cine.dcm') as stream:
        frames=iter_pixels(_Reader(stream),indices=idx.tolist())
        for i,fr in zip(idx,frames,strict=True):
            m=rot.mask(archive,q['case'],key,int(i));n=len(m)
            assert m.shape==fr.shape==(n,n)
            def down(y):return cv.resize(y.astype('f'),(side,side),interpolation=cv.INTER_AREA)
            masks.append(down(m))
            x=np.log(np.maximum(2.,down(fr)))
            pseudo=cv.GaussianBlur(x,(0,0),5.)-x
            signal.append(masks[-1]*np.clip(pseudo,0.,.9))
    dark=np.stack(signal)
    scale=max(.015,np.percentile(dark[np.stack(masks)>.25],90))
    dark=np.clip(dark/scale,0.,1.)
    return dict(mask=masks,dark=dark,idx=idx,t=a['t'][idx],u=a['u'][idx],n=n)
def main():
    dst.mkdir(parents=True,exist_ok=True)
    records={}
    for q in FOLDS:
        a=inp(q);c=q['case'];fr=fold(q);cameras=fr['cameras'];old=fr['frames']['guarded']
        phase=read(SOURCE/K(q)/'fit.json')
        fields={k:a[k] for k in ['xyz','cardiac','quality']}
        with ZipFile(ARCH/(c+'.zip')) as z:
            for v,key in enumerate(q['pair']):
                path=dst/(c+'_'+key+'-input.npz')
                if not path.exists():np.savez_compressed(path,**signals(q,z,key,v))
                rec=load(path)
                i=rec['idx']
                P=np.array(cameras[key]);n=int(rec['n'])
                delta=side/n
                H=np.array([[delta,0.,.5*delta-.5],[0.,delta,.5*delta-.5],[0.,0.,1.]])
                offset=0 if v==0 else phase['lag']
                drift=load(ROOT/'out/separate'/(c+'_'+key+'.npz'))['joint_slow']
                dt=drift[i]-drift[old[key]]
                u=rec['u']+offset
                selected=np.searchsorted(i,a['ids'][:,v])
                assert np.array_equal(i[selected],a['ids'][:,v])
                for k,arr in dict(P=H@P,u=u,t=rec['t'],dark=rec['dark'],mask=rec['mask'],drift=dt*delta,sel=selected).items():fields[k+str(v)]=arr
        path=dst/(K(q)+'-train.npz')
        np.savez_compressed(path,**fields)
        records[K(q)]=rot.sha(path)
        print(len(records),rot.peak_mb(),flush=True)
    rot.lock(dst/'inputs.json',records)
if __name__=='__main__':main()
