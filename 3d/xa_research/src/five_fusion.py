"""Reference-preserving ensemble. No use of third projection or of validation scores."""
from pathlib import Path
import numpy as np,json,hashlib,sys
OUT=Path(__file__).resolve().parents[1]/'out'
base=OUT/'five'
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_bytes())
def load(d,name,label):
    p=d/(name+'.npz')
    assert read(d/'freeze.json')[name]['sha']==digest(p)
    with np.load(p,allow_pickle=False) as data:return data[label].astype(float)
def ac(x):return x-x.mean(0)
def local(x):return x-x.mean(1,keepdims=True)
def mix(a,b,c):
    # Three families with equal voting rights. Remove non-periodic correction.
    fields=np.stack([ac(a),ac(b),ac(c)])
    motion=fields.mean(0)
    # Wiener shrinkage in the cardiac Fourier basis via between-family dispersion.
    # Shared agreement per vertex and frequency, bounded leverage of translations.
    def shrink(z):
        f=np.fft.rfft(z,axis=1)
        mu=f.mean(0)
        E=np.sum(abs(mu)**2,axis=-1,keepdims=True)
        V=np.sum(abs(f-mu)**2,axis=-1,keepdims=True).mean(0)
        q=E/(E+V+1e-8)
        q[0]=0
        return np.fft.irfft(q*mu,n=12,axis=0)
    nonrigid=local(motion)
    rigid=fields.mean(2,keepdims=True)
    sm=shrink(fields-rigid)
    out=dict(vote=motion,nonrigid=nonrigid,agree=sm,agree_bulk=sm+shrink(rigid))
    for x in out.values():assert np.max(abs(x.mean(0)))<1e-5
    return out
def run(suffix=''):
    dst=base/('vote'+suffix)
    dst.mkdir(parents=True,exist_ok=True)
    inputs=read(OUT/'dualclock/inputs.json')
    rec={}
    for name in inputs:
        a=load(base/('dyna'+suffix),name,'dyna')
        b=load(base/('card'+suffix),name,'cardio')
        c=load(OUT/'dualclock',name,'dual')
        variants=mix(a,b,c)
        p=dst/(name+'.npz')
        np.savez_compressed(p,**{k:x.astype('f') for k,x in variants.items()})
        rec[name]=dict(sha=digest(p),methods=list(variants))
    assert len(rec)==16
    (dst/'freeze.json').write_text(json.dumps(rec),encoding='utf8')
if __name__=='__main__':run(sys.argv[1] if len(sys.argv)>1 else '')
