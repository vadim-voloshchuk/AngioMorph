"""Local-only runner for the two XA motion adaptations. No evaluation imports."""
from clock_train import np,T,F,root,put,read,dump,hashfile,grid,gpu
from pathlib import Path
import time,sys
OUT=root.parent/'five'
nn=T.nn

def project(x,P,shift,mass,axes,side,r=3):
    # First-order push-forward of 3D covariances. Integral optical thickness,
    # including foreshortening. Axes have scaled principal vectors in columns.
    A=P[:,:,:3]
    h=x@A.transpose(1,2)+P[:,None,:,3]
    den=h[...,2:]
    y=h[...,:2]/den
    J=(A[:,None,:2]-y[...,None]*A[:,None,2:])/den[...,None]
    Y=J@axes if axes.ndim==4 else J*axes[...,None,:]
    cov=Y@Y.transpose(-1,-2)
    a=cov[...,0,0]+.43
    c=cov[...,1,1]+.43
    b=cov[...,0,1]
    det=(a*c-b*b).clamp_min(.01)
    y=y+shift[:,None]
    ky,kx=T.meshgrid(*([T.arange(-r,r+1,device=gpu)]*2),indexing='ij')
    i,j=y.detach().round().long().unbind(-1)
    i=i[...,None]+kx.flatten()
    j=j[...,None]+ky.flatten()
    ok=(i>=0)&(i<side)&(j>=0)&(j<side)
    dx=y[...,0,None]-i.float()
    dy=y[...,1,None]-j.float()
    z=(c[...,None]*dx*dx+a[...,None]*dy*dy-2*b[...,None]*dx*dy)/det[...,None]
    w=ok*(-.5*z).exp()*(mass/(2*np.pi*det.sqrt()))[...,None]
    acc=T.zeros((len(x),side**2),device=gpu)
    acc.scatter_add_(1,(j*side+i).flatten(1).clamp_(0,side**2-1),w.flatten(1))
    return -T.expm1(-acc.view(-1,side,side))

def sanity():
    P=put([[[1,0,0,0],[0,1,0,0],[0,0,1,0]]])
    x=put([[[12.23,9.41,1]]]).requires_grad_()
    def f(x):return project(x,P,put([[0.,0.]]),.8,put([[[.7,.85,.001]]]),24,5)
    im=f(x);gridx=T.arange(24,device=gpu)
    obj=lambda q:(f(q)*gridx).sum()
    obj(x).backward()
    grad=float(x.grad[0,0,0])
    d=put([[[.005,0,0]]])
    numeric=float(((obj(x+d)-obj(x-d))/.01).detach())
    diff=abs(grad-numeric)
    assert diff<.003 and .6<grad<.9
    assert abs(float((-T.log1p(-im.detach())).sum())-.8)<.001
    assert not f(x.detach()+100*d*100).any()
    return dict(gradient_error=diff)

class Observations:
    def __init__(self,v,n):
        self.v=v
        self.x=put(v['xyz'])
        self.S,self.ids,self.adj=grid(v['xyz'],n)
        self.n=n
        self.z=self.x[self.ids]
        self.init=put(v['cardiac'][:,self.ids])
        self.vi=T.cat([T.full((len(v['t'+str(i)]),),i,device=gpu,dtype=T.long) for i in range(2)])
        self.P=put(np.stack([v['P0'],v['P1']]))
        for field in ('mask','dark','drift','u','t'):
            setattr(self,field,put(np.concatenate([v[field+str(i)] for i in range(2)])))
        self.side=self.mask.shape[-1]
        self.t0=T.arange(12,device=gpu)/12
    def cost(self,idx,dx,axes,alpha):
        a=project(self.x[None]+dx,self.P[self.vi[idx]],self.drift[idx],alpha,axes,self.side)
        def ds(b):
            return 1-((2*(a*b).sum((1,2))+1)/((a*a+b*b).sum((1,2))+1)).mean()
        return ds(self.mask[idx])+.17*ds(self.dark[idx])
    def smooth(self,f):
        return (f[:,self.adj]-f[:,:,None]).square().mean()

def run_one(model,seed,steps,batch):
    data=model.obs
    groups=model.groups()
    opt=[([p for p in ps if p.requires_grad],rate) for ps,rate in groups]
    mom=[([T.zeros_like(p) for p in ps],[T.zeros_like(p) for p in ps]) for ps,_ in opt]
    rng=np.random.default_rng(seed)
    v=data.vi.cpu().numpy()
    seq=np.stack([rng.choice(np.flatnonzero(v==k),size=steps*batch//2) for k in (0,1)]).T.reshape(steps,batch)
    seq=T.as_tensor(seq,device=gpu)
    probe=T.as_tensor(np.linspace(0,len(v)-1,batch).astype(int),device=gpu)
    with T.no_grad():first=float(model.loss(probe,1.)[1])
    hist=[]
    for i in range(steps):
        l,dc=model.loss(seq[i],i/steps)
        hist.append(dc.detach())
        l.backward()
        with T.no_grad():
            for (ps,rate),(m,z) in zip(opt,mom):
                grad=[p.grad for p in ps]
                assert all(g is not None for g in grad)
                T._foreach_mul_(m,.9);T._foreach_add_(m,grad,alpha=.1)
                T._foreach_mul_(z,.99);T._foreach_addcmul_(z,grad,grad,value=.01)
                step=rate*np.sqrt(1-.99**(i+1))/(1-.9**(i+1))*(1-i/steps*.8)
                denom=T._foreach_sqrt(z)
                T._foreach_add_(denom,1e-8)
                T._foreach_addcdiv_(ps,m,denom,value=-step)
                for p in ps:p.grad=None
    with T.no_grad():
        last=float(model.loss(probe,1.)[1])
        fields,stats=model.export()
        hist=T.stack(hist)
        stats.update(before=first,after=last,train_first=float(hist[:20].mean()),train_last=float(hist[-20:].mean()))
    return fields,stats

def controls(name,pred):
    mu=pred.mean(0,keepdims=True)
    return {name:pred,name+'_still':mu.expand_as(pred),name+'_ac':pred-mu}

def pipeline(folder,factory,variants,checks,n=256,steps=160,batch=4,seed=701):
    dst=OUT/folder
    dst.mkdir(parents=True,exist_ok=True)
    check=dict(**sanity(),**checks())
    print('device',gpu,check,flush=True)
    src=read(root/'inputs.json')
    protocol=dict(seed=seed,n=n,steps=steps,batch=batch,source=hashfile(__file__),entry=hashfile(sys.argv[0]),
        inputs=hashfile(root/'inputs.json'),device=gpu,variants=list(variants))
    if (dst/'protocol.json').exists():assert read(dst/'protocol.json')==protocol
    else:dump(dst/'protocol.json',protocol)
    dump(dst/'synthetic.json',check)
    meta={}
    for i,(name,sha) in enumerate(src.items()):
        p=root/(name+'-train.npz')
        out=dst/(name+'.npz');fitpath=dst/(name+'-fit.json')
        assert hashfile(p)==sha
        if fitpath.exists():
            rec=read(fitpath);assert rec['sha']==hashfile(out)
            meta[name]=rec;continue
        start=time.monotonic()
        with np.load(p,allow_pickle=False) as d:v=dict(d)
        fields={};scores={}
        obs=Observations(v,n)
        for tag in variants:
            T.manual_seed(seed)
            m=factory(obs,tag)
            a,b=run_one(m,seed,steps,batch)
            for k,dx in a.items():
                assert dx.shape==(12,7000,3) and T.isfinite(dx).all()
                fields[k]=dx.cpu().numpy()
            weights=dst/(name+'-'+tag+'-weights.npz')
            np.savez_compressed(weights,**{k:x.detach().cpu().numpy() for k,x in m.state_dict().items()})
            b['weights']=hashfile(weights)
            scores[tag]=b
            del m,a
        np.savez_compressed(out,**fields)
        rec=dict(methods=list(fields),sha=hashfile(out),extra=scores)
        dump(fitpath,rec);meta[name]=rec
        print(i+1,round(time.monotonic()-start,1),[round(a['train_first']-a['train_last'],5) for a in scores.values()],flush=True)
        del obs,v,fields
    assert len(meta)==16
    dump(dst/'freeze.json',meta)
