"""A deforming 3D support plus shared local arrival delays and independent bolus clocks.
Input-only fitting. Evaluator opens other data after the global freeze.
"""
import os
for v in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[v]='1'
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
import sys,time,gc,hashlib,json
import torch as T
import torch.nn.functional as F
T.set_num_threads(1)
T.backends.cudnn.enabled=False
T.backends.cuda.matmul.allow_tf32=False
R=Path(__file__).resolve().parents[1]
OUT=R/'out/eleven/field'
DATA=OUT/'inputs'
DST=OUT/'models'
DEV='cpu' if '--cpu' in sys.argv else 'cuda'
MODES=('steady','bolus')
IT=118
COUNT=336
def put(x):return T.as_tensor(x,device=DEV,dtype=T.float32)
def load(p):return json.loads(Path(p).read_bytes())
def sha(p):
    with open(p,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def write(p,obj):p.write_text(json.dumps(obj,allow_nan=False),encoding='utf-8')
def lock(p,obj):
    if p.exists():assert load(p)==obj
    else:write(p,obj)
def field(x):
    # Farthest point basis. 5 terms per row, smooth over adjacent centres.
    dist=np.ones(len(x))*1.e12
    j=np.linalg.norm(x-x.mean(0),axis=1).argmin()
    ix=[]
    for _ in range(COUNT):
        ix.append(j)
        np.minimum(dist,np.square(x-x[j]).sum(1),out=dist)
        j=dist.argmax()
    ctrl=x[ix]
    d,idx=cKDTree(ctrl).query(x,k=5,workers=1)
    w=np.exp(-.5*(d/(d[:,-1,None]*.48+.65))**2)
    S=np.zeros((len(x),COUNT),'f')
    np.put_along_axis(S,idx,w/w.sum(1,keepdims=True),axis=1)
    assert np.max(abs(S.sum(1)-1))<2.e-6
    edges=cKDTree(ctrl).query(ctrl,k=5,workers=1)[1][:,1:]
    return put(S),T.as_tensor(edges,dtype=T.long,device=DEV)
def splat(x,P,drift,weight,n):
    h=x@P[:,:,:3].transpose(1,2)+P[:,None,:,3]
    xy=h[...,:2]/h[...,2:]+drift[:,None]
    ij=xy.detach().floor()
    u,v=(xy-ij).unbind(-1)
    a,b=ij.long().unbind(-1)
    ok=(a>=0)&(a<n-1)&(b>=0)&(b<n-1)
    addr=(b*n+a).clamp(0,n*n-n-2)
    A=T.zeros((len(x),n*n),device=x.device)
    for i,w in [(0,(1-u)*(1-v)),(1,u*(1-v)),(n,(1-u)*v),(n+1,u*v)]:
        A.scatter_add_(1,addr+i,w*weight*ok)
    # A two-pass triangular point spread function, no wrapping at the detector.
    y=A.reshape(-1,1,n,n)
    for _ in range(2):y=F.avg_pool2d(y,3,1,1)
    return 1-(-y[:,0]).exp()
def curves(t,limits,shift,stretch,lag,width):
    # Relative visibility in [0,1]. Lag has the same sign on both flanks.
    left=limits[:,0]+shift[:,0]
    duration=(limits[:,1]-limits[:,0])*stretch
    a=t-left
    d=a[:,None]-lag[None,:]
    return (d/width).sigmoid()*((duration[:,None]-d)/(width*1.35)).sigmoid()
def inputs(z,r,aux=None):
    raw=z['points'][r]
    center=raw.mean(0)
    x=put(raw-center)
    S,adj=field(raw)
    def cat(k):return put(np.concatenate([z[k+str(i)] for i in [0,1]]))
    target=cat('mask')/255.
    signal=None if aux is None else put(aux)/255.
    phase=cat('u')*12
    j=phase.floor().long()
    b=phase-j
    motion=put(z['motion'][r])
    dx=motion[j%12]*(1-b[:,None,None])+motion[(j+1)%12]*b[:,None,None]
    views=np.repeat(np.arange(2),[len(z[k]) for k in ('t0','t1')])
    cams=np.stack([z['P0'],z['P1']]).astype(float)
    cams[:,:,3]+=cams[:,:,:3]@center
    period=put(np.stack([z['envelope0'],z['envelope1']]))
    V=T.as_tensor(views,dtype=T.long,device=DEV)
    return x,S,adj,dx,V,put(cams),cat('drift'),cat('t'),period,target,signal,views
def solve(args,r,mode,iterations=IT):
    x,S,adj,dx,V,cams,drift,t,period,target,signal,views=args
    n=target.shape[-1]
    assert n==target.shape[1]
    kinetic=mode!='steady'
    rng=np.random.default_rng(92173+r*111)
    node=T.zeros((COUNT,7),device=DEV,requires_grad=True)
    offsets=T.zeros((2,2),device=DEV,requires_grad=True)
    params=[node,offsets]
    opt=T.optim.Adam(params,lr=.071,foreach=False)
    def latent():
        a=S@node
        delta=2.7*T.tanh(a[:,:3]*.48)
        scale=1.+.65*T.tanh(a[:,3]*.55)
        strength=2.8*T.sigmoid(a[:,4])
        lag=.54*T.tanh(a[:,5])
        width=.045+.215*T.sigmoid(a[:,6])
        return delta,scale,strength,lag,width
    def loss(q):
        dt,scale,A,lag,width=latent()
        v=V[q]
        xyz=x+dt+dx[q]*scale[:,None]
        if kinetic:
            offset=.75*T.tanh(offsets[v,:1])
            stretch=T.exp(.46*T.tanh(offsets[v,1]))
            weight=A*curves(t[q],period[v],offset,stretch,lag,width)
        else:weight=A[None,:].expand(len(q),-1)
        pred=splat(xyz,cams[v],drift[q],weight,n)
        def dice(y):
            return ((2*(pred*y).sum((1,2))+1.)/((pred.square()+y.square()).sum((1,2))+1.)).mean()
        reward=dice(target[q])
        primary=1-reward
        penalty=.0026*(node[:,None]-node[adj]).square().mean()+.002*dt.square().mean()
        penalty=penalty+.003*(scale-1).square().mean()+.0015*(A-1.4).square().mean()
        if kinetic:
            penalty=penalty+.002*offsets.square().mean()+.009*lag.square().mean()
        if signal is not None:penalty=penalty+.18*(1-dice(signal[q]))
        return primary+penalty,reward
    fixed=T.as_tensor(np.arange(len(t)),device=DEV)
    with T.no_grad():before=loss(fixed)[1].item()
    plan=np.stack([rng.choice(np.flatnonzero(views==i),size=(iterations,6),replace=True) for i in (0,1)],axis=1)
    selection=T.as_tensor(plan.reshape(iterations,-1),device=DEV)
    for j in range(iterations):
        opt.param_groups[0]['lr']=.071*(1-.82*j/iterations)
        opt.zero_grad(set_to_none=True)
        objective,_=loss(selection[j])
        objective.backward()
        opt.step()
    with T.no_grad():
        after=loss(fixed)[1].item()
        items=latent()+(.75*T.tanh(offsets[:,:1]),T.exp(.46*T.tanh(offsets[:,1])))
        output={k:y.detach().cpu().numpy() for k,y in zip(('delta','scale','strength','lag','width','zero','stretch'),items)}
        output['fit']=np.array([before,after])
    assert all(np.isfinite(y).all() for y in output.values())
    return output
def test():
    # Projector and gradient signs including the t-delay convention.
    x=put([[[11.1,14.4,1.],[16.4,14.5,1.]]]).requires_grad_()
    P=put(np.eye(3,4)[None])
    v=splat(x,P,put([[0.,0.]]),put([[1.,2.]]),32)
    assert abs(float((-T.log(1.-v)).sum().detach())-3.)<.0001
    v[0,14,12].backward()
    assert x.grad[0,0,0].item()>0 and T.isfinite(x.grad).all()
    g=put(np.arange(111)/100)
    C=curves(g,put(np.tile([.3,.75],(len(g),1))),put(np.zeros((len(g),1))),
             put(np.ones(len(g))),put([0.,.20]),put([.05,.05]))
    assert T.max(abs(C[:-20,0]-C[20:,1])).item()<1.e-5
    print('gradient and timing passed',DEV,T.__version__,flush=True)
def spec():
    return dict(code=sha(__file__),source=sha(DATA/'freeze.json'),device=DEV,torch=T.__version__,
        steps=IT,nodes=COUNT,modes=list(MODES),layouts=[37,61],fields=['full','full817'],
        model='fixed motion interpolation, smooth residual xyz, amplitude and attenuation. bolus adds shared delay, local width, source-specific clock shift and duration.',
        controls='steady refit, original static and motion, geometry of bolus without visibility, common motion without local delays, permuted delays, reversed arrival, opposite phase, equal-area projections',
        primary='457 median per view, both layouts, higher Dice axis F1 thin and precision than static and full motion; all and matched area. Require at least 4/5 study Dice improvements versus both.')
def main():
    test()
    if '--test' in sys.argv:return
    DST.mkdir(parents=True,exist_ok=True)
    lock(DST/'protocol.json',spec())
    if '--plan' in sys.argv:return
    source=load(DATA/'freeze.json')
    assert len(source)==16
    rec={};start=time.monotonic()
    memo=DST/'completed.json'
    if memo.exists():rec=load(memo)
    for key,ref in sorted(source.items()):
        p=DATA/(key+'.npz');dest=DST/p.name
        assert sha(p)==ref['sha']
        if key in rec:
            assert sha(dest)==rec[key];continue
        with np.load(p,allow_pickle=False) as f:z=dict(f)
        bundle={}
        for r in range(2):
            data=inputs(z,r)
            for mode in MODES:
                one=solve(data,r,mode)
                for k,v in one.items():bundle[mode+str(r)+'_'+k]=v
        np.savez_compressed(dest,**bundle)
        rec[key]=sha(dest)
        write(memo,rec)
        print('fitted',len(rec),'seconds',round(time.monotonic()-start,1),flush=True)
        del z,data,bundle
        gc.collect()
    lock(DST/'freeze.json',rec)
    if DEV=='cuda':print('GPU MiB',round(T.cuda.max_memory_allocated()/2**20),flush=True)
if __name__=='__main__':main()
