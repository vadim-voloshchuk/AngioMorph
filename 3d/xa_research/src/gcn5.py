"""Trainable mesh SR inspired by Bransby et al. 2023. Synthetic supervision only."""
import os
for k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='1'
from pathlib import Path
import numpy as np, math,time,json,ctypes,hashlib,csv
import torch as T
from torch import nn
import torch.nn.functional as F
T.set_num_threads(1);T.set_num_interop_threads(1)
T.backends.mkldnn.enabled=False
T.manual_seed(614)
ROOT=Path(__file__).resolve().parents[2]
OUT=Path(__file__).resolve().parents[1]/'out'/'five'/'gcn'
W=48
AX=(np.arange(W,dtype='f')+.5)*4./W-2
def peak():
    if os.name=='nt':
        x=(ctypes.c_size_t*10)();x[0]=ctypes.sizeof(x)
        ctypes.windll.psapi.GetProcessMemoryInfo(ctypes.c_void_p(-1),ctypes.byref(x),ctypes.sizeof(x))
        return round(x[1]/2**20,2)
def out(name,record):
    (OUT/name).write_text(json.dumps(record,indent=2,allow_nan=False),encoding='utf-8')
def ring(n):
    a=np.arange(n)*np.pi*2/n
    return np.c_[np.cos(a),np.sin(a)].astype('f')
def sample(seed,h,m,stress=False):
    rng=np.random.default_rng(seed)
    q=np.linspace(-1,1,h)
    def wave(s):return s*(rng.uniform(-1.,1.)+.55*np.sin(q*rng.uniform(1.,4.)+rng.uniform(0,6.28)))
    theta=wave(.16)+rng.uniform(-np.pi,np.pi)
    phi=theta+rng.uniform(.55,2.52)
    ang=np.stack([theta,phi])
    U=np.stack([np.cos(ang),np.sin(ang)],axis=-1)
    cen=np.c_[wave(.16),wave(.16)]
    r=np.clip(1+wave(.16)-rng.uniform(0,.27)*np.exp(-.5*((q-rng.uniform(-.7,.7))/.19)**2),.55,1.32)
    ell=wave(.05)
    axes=np.c_[r+ell,r-ell]
    a=np.sum(U*cen,axis=-1)
    b=np.linalg.norm(U*axes,axis=-1)
    truth=cen[:,None,:]+axes[:,None,:]*ring(m)
    truth=np.concatenate([truth,np.zeros((h,m,1))],axis=2)
    clean=1/(1+np.exp(np.clip((abs(AX-a[...,None])-b[...,None])*22,-50,50)))
    x=clean.copy()
    for k in range(2):
        noise=wave(.08 if stress else .035)+rng.normal(0,.04 if stress else .02,h)
        x[k]=1/(1+np.exp(np.clip((abs(AX-(a[k]+noise)[:,None])-b[k,:,None])*rng.uniform(7,22),-50,50)))
        if stress or rng.random()<.38:
            pos=rng.uniform(-1.5,1.5)
            artifact=(abs(q-rng.uniform(-.9,.9))[:,None]<rng.uniform(.06,.3))&(abs(AX-pos)<rng.uniform(.22,.58))
            x[k]=np.maximum(x[k],artifact)
    return x.astype('f'),U.astype('f'),truth.astype('f'),clean.astype('f')
def fields(x,u,m):
    """Two rectified mask strips. Angular radial lines are projected into each normal plane."""
    h=x.shape[1];r=ring(m)
    wt=np.clip((x-.3)/.4,0,1)
    width=wt.sum(-1)*(2/W)
    a=np.clip((wt*AX).sum(-1)/np.maximum(1,wt.sum(-1)),-.36,.36)
    U=u.transpose(1,0,2)
    A=U.transpose(0,2,1)@U+np.eye(2)*.08
    c=np.linalg.solve(A,(U.transpose(0,2,1)@a.T[...,None]))[:,:,0]
    c=np.clip(c,-.38,.38)
    dr=np.clip(width.mean(axis=0)-1,-.38,.38)
    cue=c[:,None]+dr[:,None,None]*r
    grid=np.empty((2,h,m,2),'f')
    grid[...,0]=(u@r.T)/2
    grid[...,1]=((np.arange(h)+.5)*2/h-1)[None,:,None]
    xyz=np.empty((h,m,3),'f')
    xyz[:,:,:2]=r
    xyz[:,:,2]=np.linspace(-1,1,h)[:,None]
    template=np.broadcast_to((abs(AX)<1.).astype('f'),x.shape)
    image=np.stack([x,template,x-template],axis=1).astype('f')
    # Preserve geometry cues in 12 of the 480 pooled channels.
    extras=np.concatenate([cue,c[:,None,:].repeat(m,1),np.broadcast_to(dr[:,None,None],(h,m,1)),
                       np.broadcast_to(np.column_stack([a.T,width.T-1,U[:,0,:]])[:,None],(h,m,6)),
                       np.broadcast_to(np.linalg.det(U)[:,None,None],(h,m,1))],axis=-1).astype('f')
    return tuple(T.from_numpy(np.ascontiguousarray(v)) for v in (image,grid,extras,xyz))
def diffuse(x):
    """Exact D^(-1/2)(A+I)D^(-1/2) for the open regular quadrilateral cylinder."""
    w=x.new_full((len(x),1,1),5**-.5)
    w[0]=w[-1]=.5
    y=x*w
    return w*(y+T.roll(y,1,1)+T.roll(y,-1,1)+F.pad(y[:-1],(0,0,0,0,1,0))+F.pad(y[1:],(0,0,0,0,0,1)))
class MeshNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder=nn.ModuleList()
        c=3
        for n,k in [(16,2),(32,2),(64,3),(128,3)]:
            seq=[]
            for _ in range(k):
                seq+=[nn.Conv2d(c,n,3,padding=1),nn.ReLU()]
                c=n
            self.encoder.append(nn.Sequential(*seq))
        self.gcn=nn.ModuleList([nn.Linear(483,128)]+[nn.Linear(128,128) for _ in range(6)]+[nn.Linear(128,3)])
    def forward(self,pack,graph=True,vision=True):
        image,grid,extra,xyz=pack
        maps=[]
        for i,block in enumerate(self.encoder):
            image=block(image if i==0 else F.max_pool2d(image,2))
            f=F.grid_sample(image,grid,mode='bilinear',padding_mode='border',align_corners=False)
            maps.append(f.flatten(0,1).permute(1,2,0))
        v=T.cat(maps,-1)
        if not vision:v=v*0
        y=T.cat([v[...,12:],extra,xyz],-1)
        for i,layer in enumerate(self.gcn):
            z=F.linear(y,layer.weight)
            if graph:z=diffuse(z)
            z=z+layer.bias
            if i==7:return T.tanh(z)*z.new_tensor([.48,.48,.06])
            y=F.relu(z) if i==0 else y+.5*F.relu(z)
def lap(x):
    v=x*4-T.roll(x,1,1)-T.roll(x,-1,1)-T.cat((x[:1],x[:-1]))-T.cat((x[1:],x[-1:]))
    return .25*v
def surface_loss(delta,base,truth,U,target,render):
    b=base.clone();b[...,2]*=6.
    t=truth+b[...,2:3]*b.new_tensor([0,0,1])
    y=b+delta
    def normal(v):
        return F.normalize(T.linalg.cross(T.roll(v[:-1],-1,1)-T.roll(v[:-1],1,1),v[1:]-v[:-1]),dim=-1)
    mse=(y-t).square().mean()
    normal_err=(1-(normal(y)*normal(t)).sum(-1)).mean()
    edge=((delta[1:]-delta[:-1]).square().mean()+(T.roll(delta,1,1)-delta).square().mean())/2
    smooth=lap(y-t).square().mean()
    loss=mse+.01*normal_err+2.5*edge+100*smooth
    if render:
        p=(y[None,...,:2]*U[:,:,None,:]).sum(-1)
        # differentiable silhouette from soft radial extrema on each ring
        hi=(F.softmax(p*36,-1)*p).sum(-1,keepdim=True)
        lo=(F.softmax(-p*36,-1)*p).sum(-1,keepdim=True)
        g=T.from_numpy(AX)
        prob=T.sigmoid((g-lo)*22)*T.sigmoid((hi-g)*22)
        seg=F.binary_cross_entropy(prob,target)+1-2*(prob*target).sum()/(prob.sum()+target.sum())
        loss=loss+.0002*seg
    return loss
def check_graph():
    n,m=4,6
    x=T.randn(n,m,3)
    A=T.zeros((n*m,n*m))
    for j in range(n*m):
        i,k=divmod(j,m)
        for a,b in [(i,k),(i,k-1),(i,k+1),(i-1,k),(i+1,k)]:
            if 0<=a<n:A[j,a*m+b%m]=1
    norm=A.sum(1).rsqrt()
    assert T.allclose(diffuse(x).flatten(0,1),(norm[:,None]*A*norm)@x.flatten(0,1),atol=2e-6)
def train(steps=280):
    OUT.mkdir(exist_ok=True,parents=True)
    start=time.monotonic();check_graph()
    net=MeshNet()
    par=list(net.parameters())
    init=[v.detach().clone() for v in par]
    adam=[(T.zeros_like(v),T.zeros_like(v)) for v in par]
    trace=[]
    for i in range(1,steps+1):
        h,m=(40,24) if i<=steps-20 else (100,60)
        x,u,y,t=sample(8010+i,h,m)
        pack=fields(x,u,m)
        delta=net(pack)
        loss=surface_loss(delta,pack[-1],T.from_numpy(y),T.from_numpy(u),T.from_numpy(t),True)
        loss.backward()
        lr=.001*(.99**(i/4))
        with T.no_grad():
            for p,(a,b) in zip(par,adam):
                g=p.grad.clamp_(-.5,.5)
                a.mul_(.9).add_(g,alpha=.1);b.mul_(.999).addcmul_(g,g,value=.001)
                p.addcdiv_(a,b.sqrt().add_(1e-8),value=-lr*(1-.999**i)**.5/(1-.9**i))
                p.grad=None
        trace.append(float(loss.detach()))
        del delta,loss
        if i%40==0 or i in [1,steps]:print(i,np.mean(trace[-20:]),peak(),round(time.monotonic()-start,1),flush=True)
        if peak() and peak()>435:raise MemoryError('budget')
    assert all(T.isfinite(p).all() for p in par)
    drift=[float((p.detach()-v).norm()) for p,v in zip(par,init)]
    assert min(drift)>0
    np.savez(OUT/'trained.npz',**{k:v.detach().numpy() for k,v in net.state_dict().items()})
    out('training.json',dict(steps=steps,initial=np.mean(trace[:20]),late=np.mean(trace[-20:]),
        weights=sha(OUT/'trained.npz'),parameters=sum(p.numel() for p in par),drift_norm_min=min(drift),peak=peak(),seconds=round(time.monotonic()-start,2)))
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def load():
    assert sha(OUT/'trained.npz')==json.loads((OUT/'training.json').read_text())['weights']
    net=MeshNet()
    with np.load(OUT/'trained.npz',allow_pickle=False) as d:net.load_state_dict({k:T.from_numpy(d[k]) for k in d.files})
    return net.eval()

@T.inference_mode()
def synthetic_check():
    check_graph()
    image,u,truth,clean=sample(6001,100,60,True)
    pack=fields(image,u,60)
    model=MeshNet().eval()
    delta=model(pack)
    assert tuple(delta.shape)==(100,60,3)
    assert T.isfinite(delta).all() and (delta-model(pack,False)).abs().max()>0
    loss=surface_loss(delta,pack[-1],T.from_numpy(truth),T.from_numpy(u),T.from_numpy(clean),True)
    assert T.isfinite(loss)
    print('Synthetic graph and 6000-vertex forward pass passed, untrained weights, no data files.')

if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--test',action='store_true',help='Only run the file-free synthetic graph test.')
    if parser.parse_args().test:synthetic_check()
    else:train()


