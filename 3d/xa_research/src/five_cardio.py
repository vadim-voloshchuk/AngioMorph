"""Independent implementation of CardioGS equations 1–13 adapted to paired XA.
One shared unwrapped phase axis, two independent exposure histories.
"""
from five_xa import *
import itertools

class Clock(nn.Module):
    def __init__(self):
        super().__init__()
        x,w=np.polynomial.legendre.leggauss(16)
        self.x=put((1+x)*.5)
        self.w=put(w*.5)
        self.freq=put([1,2,4])*np.pi
        self.mlp=nn.Sequential(nn.Linear(8,24),nn.Tanh(),nn.Linear(24,16),nn.Tanh(),nn.Linear(16,1)).to(gpu)
        nn.init.zeros_(self.mlp[-1].weight);nn.init.zeros_(self.mlp[-1].bias)
    def rate(self,t,v):
        z=t[...,None]*self.freq
        a=T.cat([z.sin(),z.cos(),t[...,None],v[...,None]],-1)
        return .6+.8*self.mlp(a).squeeze(-1).sigmoid()
    def forward(self,t,v):
        s=t[:,None]*self.x
        return t*(self.rate(s,v[:,None].expand_as(s))*self.w).sum(-1)

class Hash(nn.Module):
    # Direct 3D/4D multilinear hash tables. The last coordinate stays differentiable.
    def __init__(self,d,res,width=4,size=4096):
        super().__init__()
        self.res=put(res)[None,None,:,None]
        self.bits=put(list(itertools.product([0,1],repeat=d)))[None,None,None]
        self.mix=T.tensor([1,2654435761,805459861,3674653429][:d],device=gpu,dtype=T.long)
        self.offset=T.arange(len(res),device=gpu)[None,None,:,None]*size
        self.table=nn.Parameter(.025*T.randn(len(res)*size,width,device=gpu))
        self.size=size
    def forward(self,xyz):
        r=xyz[:,:,None,:]*self.res
        lo=r.detach().floor()
        d=(r-lo).unsqueeze(-2)
        w=(1-self.bits+(2*self.bits-1)*d).prod(-1)
        key=(lo.unsqueeze(-2)+self.bits).long()*self.mix
        h=key[...,0]
        for j in range(1,key.shape[-1]):h=h^key[...,j]
        e=self.table[h.remainder(self.size)+self.offset]
        return (w[...,None]*e).sum(-2).flatten(-2)

def mlp(width,out):
    net=nn.Sequential(nn.Linear(width,48),nn.SiLU(),nn.Linear(48,32),nn.SiLU(),nn.Linear(32,out)).to(gpu)
    nn.init.zeros_(net[-1].bias);nn.init.normal_(net[-1].weight,std=.016)
    return net

class Cardio(nn.Module):
    def __init__(self,d,tag):
        super().__init__()
        self.obs,self.mode=d,tag
        self.clock=Clock() if tag!='card_linear' else None
        self.spatial=Hash(3,[4,12,24])
        self.moves=Hash(4,[4,10,20,36])
        self.decoder=mlp(16+4,6)
        self.photo=tag!='card_plain'
        if self.photo:
            self.appearance=Hash(4,[4,10,18])
            self.alpha=mlp(12+12+2,1)
        else:
            self.spatial.requires_grad_(False)
        self.freq=put([1.,2.])*2*np.pi
        self.grid=T.linspace(0,1,65,device=gpu)
        self.views=put([0,1])
        self.vgrid=self.views[:,None].expand(2,len(self.grid)).flatten()
        self.tgrid=self.grid.repeat(2)
        self.z=.5+.92*(d.z-(d.z.amax(0)+d.z.amin(0))/2)/(d.z.amax(0)-d.z.amin(0)).max()
        self.radii=put([.87,1.,1.16])
        dist,idx=T.cdist(d.x,d.z).topk(4,largest=False)
        self.idx=idx
        self.dist=dist.detach()
        self.radius=nn.Parameter(d.z.new_full((d.n,),np.log(8.)))
        masks=[d.vi==i for i in range(2)]
        starts=T.stack([d.u[m][0] for m in masks])
        self.start=starts%1
        self.known=d.u-starts.floor()[d.vi]
        self.span=T.stack([d.u[m][-1]-d.u[m][0] for m in masks])
        self.tau=T.cat([(d.t[m]-d.t[m].min())/(d.t[m].max()-d.t[m].min()) for m in masks])
        assert (self.span>0).all() and (self.tau.diff()[d.vi.diff()==0]>0).all()
        self.fixed=(self.start+1.4*self.span).max().detach()
    def groups(self):
        grids=[self.moves.table,self.radius]
        nets=list(self.decoder.parameters())
        if self.photo:
            grids.extend([self.appearance.table,self.spatial.table])
            nets+=list(self.alpha.parameters())
        return [(nets,.005),(grids,.024)]+([] if self.clock is None else [(list(self.clock.parameters()),.004)])
    def spatial_weights(self):
        w=(-.5*(self.dist/self.radius[self.idx].exp())**2).softmax(-1)
        return w.new_zeros(len(w),self.obs.n).scatter(1,self.idx,w)
    def xt(self,t):
        return T.cat([self.z[None].expand(len(t),-1,-1),t[:,None,None].expand(-1,len(self.z),1)],-1)
    def deformations(self,phase):
        # Shared non-modular clock supplied to the hash grid. Fourier features
        # supplement it in the anchored variant only.
        a=self.moves(self.xt(phase/self.fixed))
        q=phase[:,None]*self.freq
        f=T.cat([q.sin(),q.cos()],-1)
        if self.mode!='card_anchor':f=f*0
        g=self.decoder(T.cat([a,f[:,None].expand(-1,len(self.z),-1)],-1))
        return T.cat([7*g[...,:3].tanh(),(.69314718*g[...,3:].tanh()).exp()],-1)
    def phase(self,tau,cam,beta):
        if self.clock is None:
            return self.start[cam]+self.span[cam]*tau,self.span
        raw=self.clock(tau,cam.float())
        end=self.clock(T.ones_like(self.views),self.views)
        cycles=self.span*end
        u=raw/end[cam]
        return self.start[cam]+self.span[cam]*T.lerp(tau,u*end[cam],beta),cycles
    def loss(self,idx,stage):
        d=self.obs
        cam=d.vi[idx]
        t=self.tau[idx]
        S=self.spatial_weights()
        ph,cycles=self.phase(t,cam,min(1.,stage/.65))
        alt=T.where(ph+1<=self.start[cam]+cycles[cam],ph+1,ph-1)
        valid=(alt>=self.start[cam])&(alt<=self.start[cam]+cycles[cam])
        f,g=self.deformations(T.cat([ph,T.where(valid,alt,ph)])).chunk(2)
        dz=S@f
        mass=1.45
        if self.photo:
            k=self.spatial(self.z[None]).expand(len(t),-1,-1)
            h=self.appearance(self.xt(t))
            view=T.stack([t,cam.float()],-1)[:,None].expand(-1,d.n,-1)
            op=self.alpha(T.cat([k,h,view],-1)).squeeze(-1)
            mass=1.45*(1+.92*(op@S.T).tanh())
        c=d.cost(idx,dz[...,:3],dz[...,3:]*self.radii,mass)
        l=c+.002*d.smooth(f[...,:3])+.0008*f[...,:3].square().mean()+.006*(f[...,3:]-1).square().mean()
        if self.photo:l=l+.001*op.square().mean()
        if self.mode!='card_nocycle':l=l+.009*(f-g).abs().mean()
        if self.clock is not None:
            rates=self.clock.rate(self.tgrid,self.vgrid).view(2,-1)
            l=l+.0015*rates.diff().abs().sum(1).mean()+.012*(cycles-self.span).square().mean()
        if self.mode=='card_anchor':
            l=l+.03*(ph-self.known[idx]).square().mean()
            a=(self.known[idx]%1)*12
            j=a.long()%12
            prior=T.lerp(d.init[j],d.init[(j+1)%12],(a-a.floor())[:,None,None])
            l=l+(.005+.025*max(0.,1-3*stage))*F.smooth_l1_loss(f[...,:3],prior)
        return l,c
    def export(self):
        d=self.obs
        ph,C=self.phase(self.tau,d.vi,1.)
        clock,_=self.phase(self.tgrid,self.vgrid.long(),1.)
        step=clock.view(2,-1).diff().min()
        assert step>0
        # Predict at all complete occurrences of a phase, integrating over
        # available cycles. For missing occurrences use nearest observed state.
        cycles=T.arange(8,device=gpu)
        q=d.t0[:,None]+cycles[None]
        valid=((q[...,None]>=self.start)&(q[...,None]<=self.start+C)).any(-1)
        i,j=T.where(valid)
        out=[]
        for a,b in zip(i.split(12),j.split(12)):
            out.append(self.deformations(q[a,b])[...,:3])
        f=T.cat(out)
        s=d.x.new_zeros(12,d.n,3).index_add_(0,i,f)/valid.sum(1).clamp_min(1)[:,None,None]
        if (~valid.any(1)).any():
            idx=(.5-((ph[None]-d.t0[:,None]+.5)%1)).abs().argmin(1)
            s=T.where(valid.any(1)[:,None,None],s,self.deformations(ph[idx])[...,:3])
        pred=self.spatial_weights()@s
        extra=dict(bend=float((ph-(self.start[d.vi]+self.span[d.vi]*self.tau)).abs().mean()),
            step=float(step),uncovered=int((~valid.any(1)).sum()),ac=float(pred.std(0).mean()))
        return controls(self.mode,pred),extra

def check():
    T.manual_seed(19)
    t=T.linspace(0,1,512,device=gpu);v=T.zeros_like(t)
    c=Clock()
    err=float((c(t,v)-t).detach().abs().max())
    assert err<1e-6
    with T.no_grad():c.mlp[-1].weight.normal_(0,.25)
    y=c(t,v)
    assert (y.diff()>0).all()
    y.mean().backward()
    assert c.mlp[-1].weight.grad.abs().max()>0
    z=Hash(4,[3,10])
    x=put([[[.32,.37,.45,.53]]]).requires_grad_()
    z(x).sum().backward()
    assert x.grad[...,3].abs().min()>0
    return dict(unit_clock_error=err,clock_min_step=float(y.detach().diff().min()),hash_t_grad=float(x.grad[...,3]))
if __name__=='__main__':
    seed=int(sys.argv[1]) if len(sys.argv)>1 else 701
    variants=('card_linear','cardio','card_nocycle','card_plain','card_anchor') if seed==701 else ('cardio','card_anchor')
    pipeline('card' if seed==701 else 'card'+str(seed),Cardio,variants,check,n=192,steps=145,seed=seed)
