"""Two-view sample selection. Freeze full fields before opening any test labels."""
from pathlib import Path
import numpy as np
from scipy import ndimage as ndi
from scipy.spatial import cKDTree
import json,sys,hashlib,time
from cal6 import posterior,project,shift_world
U=Path(__file__).resolve().parents[1]
OUT=U/'out'
D=OUT/'six'
def read(p):return json.loads(Path(p).read_bytes())
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def write(p,x):p.write_text(json.dumps(x,allow_nan=False),encoding='utf8')
def displacement(v,lam=.25):
    c=v['x'].astype(float).mean(0)
    P=v['P']
    d=posterior(P,[project(p,c)[0] for p in P],lam)-c if lam else np.zeros(3)
    for p in P:
        x=v['x'].astype(float)
        assert np.max(abs(project(shift_world(p,d),x+d)-project(p,x)))<1.e-7
    return d
def sample_weights(xyz,weights,seed):
    # Systematic PPS with a common random offset. Adjacent cumulative
    # quantiles are separated by more than the weight of any voxel.
    k=7000
    assert len(xyz)==len(weights) and len(weights)>k and weights.min()>=0
    w=weights/weights.mean()
    w=np.clip(w,.05,6)
    edges=np.cumsum(w,dtype=float)
    assert edges[-1]/k>w.max()
    ranks=(np.arange(k)+np.random.default_rng(seed).random())*(edges[-1]/k)
    ids=np.searchsorted(edges,ranks)
    assert ids.max()<len(xyz) and len(np.unique(ids))==k
    return xyz[ids]
def rayweight(xyz,P,n,centered=True):
    # Voxel is less informative if many others already occupy its native ray.
    a=[]
    for p in P:
        xy=project(p,xyz)
        i,j=np.floor((xy+(.5 if centered else 0))*(256/n)).astype(int).clip(0,255).T
        z=j*256+i
        m=ndi.gaussian_filter(np.bincount(z,minlength=256**2).reshape(256,256).astype(float),1.)
        a.append(m[j,i])
    r=1./np.sqrt((1+a[0])*(1+a[1]))
    return np.clip(r/np.median(r),.15,5.)
def interpolate(x,base,ac):
    d,j=cKDTree(base).query(x,k=8)
    w=1/(d*d+.5);w/=w.sum(1,keepdims=True)
    w*=np.exp(-.5*(d[:,:1]/8)**2)
    return (ac[:,j]*w[None,:,:,None]).sum(2)
def frozen_field(folder,key,mode):
    d=OUT/'five'/folder
    p=d/(key+'.npz')
    assert sha(p)==read(d/'freeze.json')[key]['sha']
    with np.load(p,allow_pickle=False) as z:return z[mode]
def select(v,key,seed,scores):
    x=v['x'].astype(float)
    xyz=v['xyz'][v['ismain']].astype(float)
    delta=displacement(v,read(D/'variance.json')[key] if scores is not None else .25)
    r=rayweight(xyz,v['P'],v['masks'].shape[-1],scores is not None)
    suffix='' if seed==31 else '817'
    ac=frozen_field('strain'+suffix,key,'cautious')
    vote=frozen_field('vote'+suffix,key,'agree')
    out=dict(central=x+delta,central4=x+delta+ac,central_agree=x+delta+vote)
    def draw(w):return sample_weights(xyz,w,seed)+delta
    out['resample']=draw(np.ones(len(xyz)))
    out['rays']=draw(r)
    out['whole']=sample_weights(v['xyz'],np.ones(len(v['xyz'])),seed)+delta
    if scores is not None:
        grid=(((xyz-v['center'])/float(v['size'])+.5)*128-.5).T[::-1]
        weights={}
        for tag in ('prior','dc','guided','deep'):
            vol=scores[tag+'_'+str(seed)].astype('f')
            density=ndi.map_coordinates(vol,grid,order=1,mode='grid-constant',cval=0.)
            # Probability contrasts attenuated with a floor. Fixed, no validation labels.
            w=.14+.86*np.minimum(4,density/max(.0001,float(density.mean())))
            weights[tag]=w
            out[tag]=draw(w)
        mix=np.sqrt(weights['guided']*weights['deep'])*np.sqrt(r)
        out['mix']=draw(mix)
        out['mix4']=out['mix']+interpolate(out['mix']-delta,x,ac)
        out['mix_raw']=out['mix']-delta
    result={}
    for tag,a in out.items():
        field=(a-x).astype('f')
        result[tag]=np.broadcast_to(field,(12,len(x),3))
    return result,delta
def main():
    early='--early' in sys.argv
    base=D/'pairs';src=read(base/'freeze.json')
    frozen=read(D/'diff/freeze.json') if not early else None
    for seed in (31,129):
        dst=D/(('early' if early else 'fields')+str(seed))
        dst.mkdir(parents=True,exist_ok=True)
        rec={}
        for key,h in src.items():
            p=base/(key+'.npz')
            assert sha(p)==h
            with np.load(p,allow_pickle=False) as f:v=dict(f)
            scores=None
            if frozen is not None:
                z=D/'diff'/(key+'.npz')
                assert sha(z)==frozen[key]['sha'] and h==frozen[key]['input']
                scores=np.load(z,allow_pickle=False)
            fields,delta=select(v,key,seed,scores)
            if scores is not None:scores.close()
            target=dst/(key+'.npz')
            np.savez_compressed(target,**fields)
            rec[key]=dict(sha=sha(target),methods=list(fields),d=delta.tolist())
        assert len(rec)==16
        write(dst/'freeze.json',rec)
        print('frozen',seed,len(rec),len(fields),flush=True)
if __name__=='__main__':main()
