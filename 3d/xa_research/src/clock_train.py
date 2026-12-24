"""Two-view adaptation of dual time conditioning, sparse graph and Gaussian splatting.
No held camera, image, timestamp or label is read. Cache created by clock_data.py.
This is our implementation, not the CardioGS training code.
"""
from pathlib import Path
import numpy as np
import os,json,time,sys,hashlib
from scipy.spatial import cKDTree
import torch as T
import torch.nn.functional as F
T.set_num_threads(1)
T.backends.cudnn.enabled=False
T.manual_seed(701)
gpu='cuda' if T.cuda.is_available() else 'cpu'
def put(y):return T.as_tensor(y,device=gpu,dtype=T.float32)
root=Path(__file__).resolve().parents[1]/'out/dualclock'
def hashfile(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def dump(p,a):p.write_text(json.dumps(a,allow_nan=False),encoding='utf8')
def read(p):return json.loads(Path(p).read_text(encoding='utf8'))
def basis(u):
    v=u[:,None]*put([1,2,3])*(2*np.pi)
    return T.cat([v.sin(),v.cos()],1)
def warp(u,b):
    # Derivative >= 1 - 2*pi*(.042+.017) > 0. No phase reversal.
    t=u*2*np.pi
    return u+.042*b[:,0].tanh()*t.sin()+.017*b[:,1].tanh()*(2*t).sin()+.065*b[:,2].tanh()
def grid(x,n=145):
    sel=[np.linalg.norm(x-x.mean(0),axis=1).argmin()]
    distance=np.full(len(x),1e20)
    for _ in range(n-1):
        distance=np.minimum(distance,np.sum((x-x[sel[-1]])**2,axis=1));sel.append(distance.argmax())
    g=x[sel];dist,ids=cKDTree(g).query(x,k=5)
    w=np.exp(-.5*((dist/(.5+dist[:,-1,None]*.50))**2))
    w/=w.sum(axis=1,keepdims=True)
    S=np.zeros((len(x),n),'f');np.put_along_axis(S,ids,w,axis=1)
    return put(S),sel,T.tensor(cKDTree(g).query(g,k=5)[1][:,1:],device=gpu,dtype=T.long)
def splat(pos,p,offset,alpha,side):
    y=pos@p[:,:,:3].transpose(1,2)+p[:,None,:,3]
    xy=y[:,:,:2]/y[:,:,2:]+offset[:,None]
    left=xy.detach().floor();d=xy-left
    k=left.long()
    i,j=k.unbind(-1);dx,dy=d.unbind(-1)
    valid=(i>=0)&(i<side-1)&(j>=0)&(j<side-1)
    index=(j*side+i).clamp(0,side*side-side-2)
    a=alpha*valid
    out=T.zeros((len(pos),side*side),device=gpu)
    for off,w in [(0,(1-dx)*(1-dy)),(1,dx*(1-dy)),(side,(1-dx)*dy),(side+1,dx*dy)]:
        out.scatter_add_(1,index+off,a*w)
    # Isotropic screen-space kernel, truncated at three pixels.
    G=T.exp(-.5*(T.arange(-3,4,device=gpu)/1.07)**2)
    G=G/G.sum()
    z=out.reshape(-1,side,side)
    for axis in (1,2):
        z=G[3]*z+sum(G[3+i]*(T.roll(z,i,axis)+T.roll(z,-i,axis)) for i in [1,2,3])
        # Do not let periodic convolution on the canvas create opposite-edge mass.
        if axis==1:z=T.cat([z[:,:3]*0,z[:,3:-3],z[:,-3:]*0],1)
        else:z=T.cat([z[:,:,:3]*0,z[:,:,3:-3],z[:,:,-3:]*0],2)
    return 1-(-z).exp()
def synth():
    g=T.linspace(-2,4,2000,device=gpu)
    b=T.ones((len(g),3),device=gpu)*10
    assert (warp(g,b).diff()>0).all()
    x=put([[[10.1,10.7,1.]]]).requires_grad_()
    p=put([[[1,0,0,0],[0,1,0,0],[0,0,1,0]]])
    a=splat(x,p,put([[0,0]]),put([[1.]]),32)
    y=(a*T.arange(32,device=gpu)).sum()
    y.backward()
    assert 0<float(a.detach().sum())<1 and x.grad[0,0,0]>.4
    return dict(min_diff=float(warp(g,b).diff().min()),splat_gradient=float(x.grad[0,0,0]))
def fit(v,mode,steps):
    dynamic=mode!='fixed';dual=mode=='dual'
    rng=np.random.default_rng(42)
    x=put(v['xyz']);S,ids,adj=grid(v['xyz'])
    n=S.shape[1]
    obs=lambda k:put(np.concatenate([v[k+str(i)] for i in range(2)]))
    ms=obs('mask');dark=obs('dark');side=ms.shape[-1]
    u=obs('u');drift=obs('drift')
    vi=T.cat([T.full((len(v['t'+str(i)]),),i,device=gpu,dtype=T.long) for i in range(2)])
    P=put(np.stack([v['P0'],v['P1']]))
    time=obs('t')
    tau=T.cat([(t-t.min())/(t.max()-t.min()+1e-6) for t in (time[vi==0],time[vi==1])])
    e=T.linspace(0,1,5,device=gpu)
    W=T.softmax(-18*(tau[:,None]-e)**2,dim=1)
    t0=T.arange(12,device=gpu)/12
    init=put(v['cardiac'][:,ids])
    B=basis(t0)
    co=(B.T@init.reshape(12,-1)/6).reshape(6,n,3)*.65
    dc=init.mean(0)*.35 if dynamic else T.zeros_like(init[0])
    learn=[(dc,.09)]
    if dynamic:learn.append((co,.084))
    opacity=put(np.zeros((2,5,n)));clock=put(np.zeros((2,3)))
    if dual:learn+=[(opacity,.060),(clock,.024)]
    params=[p.requires_grad_() for p,_ in learn]
    adam=[[T.zeros_like(p),T.zeros_like(p)] for p in params]
    def field(ph):
        if not dynamic:return dc[None].expand(len(ph),-1,-1)
        ac=(basis(ph)@co.flatten(1)).reshape(-1,n,3)
        return dc[None]+ac
    def loss(index):
        cam=vi[index];ph=u[index]
        if dual:ph=warp(ph,clock[cam])
        f=field(ph)
        xyz=x[None]+S@f
        alpha=1.5
        if dual:
            op=(opacity[cam]*W[index,:,None]).sum(1)
            alpha=alpha*(1+.84*((op@S.T).tanh()))
        a=splat(xyz,P[cam],drift[index],alpha,side)
        target=ms[index]
        def overlap(a,b):
            return 1-((2*(a*b).sum((1,2))+1)/((a*a+b*b).sum((1,2))+1)).mean()
        lmask=overlap(a,target)
        darkcost=overlap(a,dark[index])
        cost=lmask+.17*darkcost
        cost=cost+.0018*(f[:,adj]-f[:,:,None]).square().mean()+.001*dc.square().mean()
        if dynamic:cost=cost+.0012*co.square().mean()+.004*co[[2,5]].square().mean()
        if dual:cost=cost+.003*opacity.square().mean()+.001*clock.square().mean()+.002*(opacity[:,1:]-opacity[:,:-1]).square().mean()
        return cost,lmask,darkcost
    batch=8
    test_index=T.tensor(np.linspace(0,len(u)-1,12).astype(int),device=gpu)
    with T.no_grad():first=[float(a) for a in loss(test_index)]
    for i in range(steps):
        if i%10==0:seq=np.stack([rng.choice(np.flatnonzero(vi.cpu().numpy()==k),size=10*batch//2) for k in range(2)]).T.reshape(10,batch)
        index=T.tensor(seq[i%10],device=gpu)
        objective,_,_=loss(index)
        objective.backward()
        with T.no_grad():
            for (p,rate),(m,z) in zip(learn,adam):
                m.mul_(.9).add_(p.grad,alpha=.1);z.mul_(.99).addcmul_(p.grad,p.grad,value=.01)
                step=rate*np.sqrt(1-.99**(i+1))/(1-.9**(i+1))*(1-i/steps*.72)
                p.addcdiv_(m,z.sqrt().add_(1e-7),value=-step);p.grad=None
            dc.clamp_(-3.,3.)
    with T.no_grad():
        final=[float(a) for a in loss(test_index)]
        ph=warp(t0,clock[0].expand(12,-1)) if dual else t0
        pred=(S@field(ph)).cpu().numpy()
        mu=pred.mean(0,keepdims=True)
        a={mode:pred}
        if dynamic:
            a[mode+'_still']=np.broadcast_to(mu,pred.shape)
            a[mode+'_motion']=pred-mu
        if dual:a['dual_unwarped']=(S@field(t0)).cpu().numpy()
    assert np.isfinite(pred).all()
    return a,dict(before=first,after=final,frames=len(ms),clock_bend=float((ph-t0).abs().mean()))
def main():
    steps=115
    check=synth()
    print('device',gpu,check,flush=True)
    src=read(root/'inputs.json')
    protocol=dict(seed=42,steps=steps,source=hashfile(__file__),inputs=hashfile(root/'inputs.json'),device=gpu)
    if (root/'protocol.json').exists():assert read(root/'protocol.json')==protocol
    else:dump(root/'protocol.json',protocol)
    meta={}
    for i,(name,sha) in enumerate(src.items()):
        p=root/(name+'-train.npz')
        out=root/(name+'.npz');fitpath=root/(name+'-fit.json')
        assert hashfile(p)==sha
        if fitpath.exists():
            rec=read(fitpath);assert rec['sha']==hashfile(out)
            meta[name]=rec;continue
        start=time.monotonic()
        with np.load(p,allow_pickle=False) as d:v=dict(d)
        fields={};scores={}
        for mode in ('fixed','single','dual'):
            a,b=fit(v,mode,steps)
            fields.update(a);scores[mode]=b
        np.savez_compressed(out,**fields)
        rec=dict(methods=list(fields),sha=hashfile(out),extra=scores)
        dump(fitpath,rec);meta[name]=rec
        print(i+1,round(time.monotonic()-start,1),T.cuda.max_memory_allocated()//2**20 if gpu=='cuda' else '-',flush=True)
    dump(root/'freeze.json',meta)
if __name__=='__main__':main()
