"""Normal-component calibration on two input views only.

A surrogate for epipolar consistency. Segmentation, calibre and locally
normalised darkness are not quantitative line integrals. Do not recover
a tangent from the estimated normal, even on a synthetic test.
"""
from cal6_offset import np,cv,geometry,rows,estimate,move,branches,gaussian_filter1d
from dc6_select import D,sha,read,write,displacement
from pathlib import Path
import csv,time,sys,hashlib
from scipy import sparse
from scipy.sparse.csgraph import connected_components
OUT=D.parent/'eight/epipolar'
LAGS=np.arange(-80,81)
SEEDS=(20261218,817,129)
METHODS=('pair','edge','gradient','bounded','reverse','contrast')
N=400

def emit(name,data):
    with (OUT/name).open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(data[0]))
        w.writeheader();w.writerows(data)

def profiles(P,m,frames=None):
    """Epipolar plane bins. Cap high derivative leverage at multiple scales."""
    H,n=geometry(P,m[1].shape)
    scale=len(m[1])/512.
    vals=[rows(h,a) for h,a in zip(H,m)]
    lo=min(t.min() for t,w in vals)
    length=int(np.ceil((max(t.max() for t,w in vals)-lo)/scale))+128
    assert 129<=length<10000
    features=[]
    for i,((t,w),a) in enumerate(zip(vals,m)):
        t=(t-lo)/scale+63
        k=t.astype(int)
        a=a.astype(bool)
        dist=cv.distanceTransform(a.astype('u1'),cv.DIST_L2,cv.DIST_MASK_PRECISE)
        signals=[w,w*np.sqrt(np.maximum(.5,dist[a]-.5))]
        if frames is not None:
            raw=frames[i].astype('f')
            residual=(cv.GaussianBlur(raw,(0,0),6.)-raw)/(32+cv.GaussianBlur(raw,(0,0),6.))
            dark=cv.resize(residual,(len(a),len(a)),interpolation=cv.INTER_LINEAR)[a]
            signals.append(w*(.10+np.clip(dark,0,.7)))
        streams=[]
        for signal in signals:
            h=np.bincount(k,signal*(1+k-t),length)+np.bincount(k+1,signal*(t-k),length)
            bank=[]
            for sigma in (1.7,3.8,7.2):
                g=gaussian_filter1d(h,sigma,order=1)
                # Bounded influence of edge peaks. Keep zeros at zero.
                g=np.tanh(g/max(1e-8,np.percentile(abs(g[abs(g)>1e-9]),70)))
                bank.append(g/(np.linalg.norm(g)+1e-9))
            streams.append(bank)
        features.append(np.asarray(streams))
    score=np.stack([np.correlate(b,a,'full')[length-1+LAGS] for A,B in zip(*features)
                    for a,b in zip(A,B)]).reshape(len(features[0]),3,-1)
    return score,n,scale

def peak(s):
    k=int(s.argmax())
    sub=0.
    if 0<k<len(s)-1:
        a,b,c=s[k-1:k+2]
        sub=.5*(c-a)/max(1e-10,2*b-a-c)
    return float(LAGS[k]+sub)

def solve(P,m,frames=None):
    s,n,scale=profiles(P,m,frames)
    edge=estimate(P,m)[0]
    curve=s[:2].mean((0,1))
    # Retain resolution for broad peaks, penalise a large displacement.
    def bounded(a):
        return peak(a-.1*(LAGS/25)**2)
    result={'pair':0.,'edge':edge,'gradient':scale*peak(curve),
            'bounded':scale*bounded(curve)}
    result['reverse']=-result['bounded']
    if frames is not None:result['contrast']=scale*bounded(.5*(curve+s[2].mean(0)))
    return result,n

def simulation(seed,count):
    rng=np.random.default_rng(seed)
    for k in range(count):
        P,m,partial=branches(rng)
        delta=rng.integers(-20,21,2)
        cuts=m.copy();cuts[k%2]=partial[k%2]
        H,n=geometry(P,m[1].shape)
        a=[rows(h,t)[0] for h,t in zip(H,m)]
        clipped=[t.copy() for t in m]
        clipped[k%2][m[k%2]]=a[k%2]>np.quantile(a[k%2],.18)
        trunc=[t.copy() for t in m]
        trunc[0][m[0]]=a[0]>np.quantile(a[0],.25)
        trunc[1][m[1]]=a[1]<np.quantile(a[1],.75)
        for tag,v in [('full',m),('branches',cuts),('one_end',clipped),('opposed',trunc)]:
            x,b=solve(P,[v[0],move(v[1],delta)])
            assert np.allclose(n,b)
            yield tag,x,delta@n

def aggregate(batch):
    d={}
    for tag,x,target in batch:
        for mode,delta in x.items():
            d.setdefault((tag,mode),[]).append((target,delta))
    records=[]
    for (tag,mode),events in d.items():
        t,y=np.asarray(events).T
        err=abs(t-y)
        records.append(dict(test=tag,method=mode,n=len(t),mae=err.mean(),p90=np.quantile(err,.9),
                         within2=(err<=2).mean(),worse=(err>abs(t)+1).mean(),
                         target_abs=abs(t).mean(),estimated_abs=abs(y).mean()))
    return records

def phantom():
    OUT.mkdir(parents=True,exist_ok=True)
    rec=[]
    for seed,count,prefix in [(69279,96,'replay'),(886131,192,'repeat')]:
        data=aggregate(simulation(seed,count))
        if prefix=='replay':
            with (D/'calibration/offset.csv').open() as f:
                old=[float(r['normal_mae']) for r in csv.DictReader(f) if r['group'].startswith('random_')]
            assert len(old)==4 and np.allclose(old,[v['mae'] for v in data if v['method']=='edge'],atol=1.e-9,rtol=0.)
        for r in data:r['split']=prefix
        rec.extend(data)
        print(prefix,'MAE',np.round([r['mae'] for r in data if r['method']!='reverse'],2),flush=True)
    emit('phantom.csv',rec)
