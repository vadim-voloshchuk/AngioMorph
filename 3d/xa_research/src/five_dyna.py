"""Dyna3DGR control-node network with a two-view XA observation model."""
from five_xa import *
import ast,types
def knn(x,y,*args,K=3,**kw):
    d,j=T.topk(T.cdist(x,y).square(),K,dim=-1,largest=False)
    return d,j,None

def upstream():
    path=OUT/'vendor/Dyna3DGR/utils/time_utils.py'
    assert hashfile(path)=='87fe9096659b4d5d020bed28c2a6b856293386059308b0111de42e96a92b1f12'
    ns=dict(torch=T,nn=nn,F=F,np=np,pytorch3d=types.SimpleNamespace(ops=types.SimpleNamespace(knn_points=knn)))
    src=ast.parse(path.read_bytes())
    allow='get_embedder Embedder DeformNetwork ControlNodeWarp landmark_interpolate quaternion_to_matrix'.split()
    src.body=[s for s in src.body if getattr(s,'name',None) in allow]
    for s in src.body:
        if s.name=='ControlNodeWarp':
            take='__init__ node_radius node_weight node_num cal_nn_weight expand_time query_network node_deform forward'.split()
            s.body=[m for m in s.body if getattr(m,'name',None) in take]
    exec(compile(src,str(path),'exec'),ns)
    return ns['ControlNodeWarp'],ns['quaternion_to_matrix']

Warp,rotation=upstream()
def init(x,ids):
    w=Warp(node_num=len(ids),K=3,hyper_dim=0,local_frame=False,with_arap_loss=False).cuda()
    w.nodes.requires_grad_(False)
    with T.no_grad():
        w.nodes.copy_(x[ids]);w._node_radius.fill_(float(np.log(.09)))
    return w
def blend(net,x,t):
    weights,_,idx=net.cal_nn_weight(x=x,feature=None)
    W=x.new_zeros(len(x),net.node_num).scatter(1,idx,weights)
    f=net.node_deform(t=t[None,:,None].expand(net.node_num,-1,1))
    a=T.cat([f[k].transpose(0,1) for k in ('d_xyz','d_scaling','d_rotation')],-1)
    return W@a,a
def check():
    assert gpu=='cuda'
    x=T.randn(276,3,device=gpu)*.14
    w=init(x,list(range(128)))
    t=put([.017,.381,.99])
    with T.no_grad():
        w.network.gaussian_warp.weight.normal_(0,.01)
        pred=blend(w,x,t)[0]
        exact=[]
        for ti in t:
            out=w(x=x,t=ti.expand(128,1),feature=None,motion_mask=T.ones_like(x[:,:1]),is_training=False)
            exact.append(T.cat([out[k] for k in ('d_xyz','d_scaling','d_rotation')],1))
        err=float((pred-T.stack(exact)).abs().max())
        assert err<1e-5
    return dict(author_forward_maxerr=err)

class Model(nn.Module):
    def __init__(self,obs,mode):
        super().__init__()
        self.mode,self.obs=mode,obs
        self.x=(obs.x-obs.x.mean(0))/100
        self.net=init(self.x,obs.ids)
        self.radii=put([.78,1.,1.24])
        self.origin=put([1,0,0,0])
    def groups(self):
        return [(self.net.network.parameters(),.00074),([self.net._node_weight,self.net._node_radius],.009)]
    def loss(self,idx,stage):
        d=self.obs
        t=d.u[idx]%1
        g,b=blend(self.net,self.x,t)
        dx=7*g[...,:3].tanh()
        s=g[...,3:6].clamp(.45,1.8)
        R=rotation(g[...,6:]+self.origin)
        c=d.cost(idx,dx,R*(s*self.radii)[...,None,:],1.45)
        f=7*b[...,:3].tanh()
        l=c+.002*d.smooth(f)+.00085*f.square().mean()+.006*((s-1).square().mean()+b[...,6:].square().mean())
        if self.mode!='dyna':
            a=t*12
            j=a.long()%12
            prior=T.lerp(d.init[j],d.init[(j+1)%12],(a-a.floor())[:,None,None])
            l=l+(.007+.035*max(0,1-3*stage))*F.smooth_l1_loss(f,prior)
            # Penalize wrap discontinuities and high-frequency jitter.
            z=self.net.node_deform(t=d.t0[None,:,None].expand(d.n,-1,1))['d_xyz'].tanh()*7
            l=l+.0016*(z.roll(-1,1)+z.roll(1,1)-2*z).square().mean()
        return l,c
    def export(self):
        g,b=blend(self.net,self.x,self.obs.t0)
        f=7*g[...,:3].tanh()
        return controls(self.mode,f),dict(rms=float(f.square().mean().sqrt()),ac=float(f.std(0).mean()),
            scale=float((g[...,3:6]-1).abs().mean()),rotation=float(g[...,6:].abs().mean()))
if __name__=='__main__':
    seed=int(sys.argv[1]) if len(sys.argv)>1 else 701
    pipeline('dyna' if seed==701 else 'dyna'+str(seed),Model,('dyna','dyna_prior'),check,n=256,steps=168,seed=seed)
