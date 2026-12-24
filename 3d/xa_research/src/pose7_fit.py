"""Input-only study-level cross-fit for a nuisance translation.

The already-frozen pair-specific scalar ratios come from two input series.
Learns the shape of the 3-D prior and its mean from other studies with the
same pair designation, using a fixed kernel on the two viewing directions.
No frame, third camera, test label, or supervised loss enters the fit.
"""
import os
for k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','OMP_NUM_THREADS'):
    os.environ[k]='1'
from pathlib import Path
import numpy as np
from cal6 import posterior,project,shift_world
import json,hashlib
ROOT=Path(__file__).resolve().parents[1]
SOURCE=ROOT/'out/six'
OUT=ROOT/'out/seven/pose'
I=np.eye(3)


def read(p):return json.loads(p.read_bytes())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()


def group(key):return key.split('_')[0]


def donors(key,keys):
    c,p=key.split('_')
    return [s for s in keys if group(s)!=c and s.split('_')[1]==p]


def feature(c,P,lam):
    axes=P[:,2,:3]
    assert np.allclose(np.linalg.norm(axes,axis=1),1)
    origins=np.stack([np.linalg.solve(p[:,:3],-p[:,3]) for p in P])
    r=c-origins
    r/=np.linalg.norm(r,axis=1,keepdims=True)
    H=2*I-r.T@r
    # In the isotropic reference model, these are the posterior mean
    # and covariance. The latter is in units of the prior variance.
    U=np.linalg.inv(H+lam*I)
    z=U@H@c
    ref=posterior(P,[project(p,c)[0] for p in P],lam)
    assert np.max(np.abs(z-ref))<1.e-6
    return axes,H,lam,c,z,lam*U


def model(target,train):
    # Unit weights for coincident directions, Gaussian kernel on chord
    # distance with bandwidth equivalent to 30 degrees on each sphere.
    # A study counts once. Four pseudo-observations shrink towards
    # zero mean and a spherical prior, even without an angle match.
    a,H,lam,c,z,_=target
    weights=[];centers=[];uncertainty=[]
    for b,_,_,_,m,C in train:
        d2=np.sum((a-b)**2)/2.
        weights.append(np.exp(-.5*d2/(2-2*np.cos(np.deg2rad(30.)))))
        centers.append(m)
        uncertainty.append(C)
    w=np.asarray(weights)
    m=np.asarray(centers)
    U=np.asarray(uncertainty)
    # Approximate missing second moment via posterior covariance.
    # Posterior E[xx'] = mm' + s^2 U. A shared scale is used only
    # to recover the dimensionless shape, not the pair variance ratio.
    s2=max(1.e-6,np.sum(w[:,None]*m**2)/max(1.e-8,w@(3-np.trace(U,axis1=1,axis2=2))))
    denom=4.+w.sum()
    mu=(w@m)/denom
    A=(4.*I+(m.T*w)@m/s2+np.einsum('n,nij->ij',w,U))/denom
    def predict(center):
        S=A-np.outer(center,center)/s2
        S*=3./np.trace(S)
        assert np.linalg.eigvalsh(S)[0]>0
        precision=lam*np.linalg.inv(S)
        return np.linalg.solve(H+precision,H@c+precision@center)-c
    out=dict(pair=z-c,zero=-c,loo_cov=predict(np.zeros(3)),loo_angle=predict(mu))
    return out


def test():
    # Entire case excluded, role matched, sensitivity to donor geometry.
    keys=['one_AB','one_AC','two_AB','two_AC','three_AB']
    assert donors(keys[0],keys)==['two_AB','three_AB']
    q=np.array([[1.,0,0],[0,1.,0]])
    H=np.diag([1.,1.,2.])
    c=np.array([17.,10.,4.])
    lam=.25
    z=np.linalg.solve(H+lam*I,H@c)
    a=q,H,lam,c,z,lam*np.linalg.inv(H+lam*I)
    x=model(a,[a]*4)
    assert np.allclose(c+x['zero'],0)
    assert np.allclose(x['pair'],z-c)
    assert np.linalg.norm(x['loo_angle'])<np.linalg.norm(x['pair'])
    exact=model((q,H,0.,c,c,np.zeros_like(I)),[a]*4)
    for k in ('pair','loo_cov','loo_angle'):assert np.allclose(exact[k],0)


def main():
    test()
    OUT.mkdir(exist_ok=True,parents=True)
    if (OUT/'freeze.json').exists():raise RuntimeError('Already frozen')
    keys=read(SOURCE/'pairs/freeze.json')
    ratios=read(SOURCE/'variance.json')
    assert set(keys)==set(ratios) and len(keys)==16
    rec={}
    # Read each feature only from its own two-camera file. Keep the
    # predictors blind to every other pair inside the tested study.
    def local(key):
        src=SOURCE/'pairs'/(key+'.npz')
        assert sha(src)==keys[key]
        with np.load(src,allow_pickle=False) as d:
            x=d['x'].astype(float);P=d['P'].astype(float)
        assert P.shape==(2,3,4) and x.shape==(7000,3)
        return x,P,feature(x.mean(0),P,float(ratios[key]))
    cache={}
    for key in keys:
        x,P,t=local(key)
        subset=donors(key,keys)
        assert 4<=len(subset)<=5
        assert group(key) not in set(map(group,subset))
        assert len(set(map(group,subset)))==len(subset)
        for k in subset:
            if k not in cache:cache[k]=local(k)[2]
        result=model(t,[cache[k] for k in subset])
        states={}
        for tag,d in result.items():
            for p in P:
                assert np.max(abs(project(shift_world(p,d),x+d)-project(p,x)))<1.e-6
            states[tag]=np.broadcast_to(d.astype('f'),(12,7000,3))
        dst=OUT/(key+'.npz')
        np.savez_compressed(dst,**states)
        rec[key]=dict(sha=sha(dst),input_sha=keys[key],methods=list(states),donors=subset)
        print('frozen pair',len(rec),flush=True)
    assert len(rec)==16
    lock=dict(code=sha(Path(__file__)),pairs=sha(SOURCE/'pairs/freeze.json'),
              ratio=sha(SOURCE/'variance.json'))
    (OUT/'protocol.json').write_text(json.dumps(lock),encoding='ascii')
    (OUT/'freeze.json').write_text(json.dumps(rec),encoding='ascii')
    print('all predictions frozen',flush=True)


if __name__=='__main__':main()

