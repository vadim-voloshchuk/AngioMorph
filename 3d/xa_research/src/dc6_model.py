"""Pinned DiffCond models, author DDPM and projection consistency with XA ray integration."""
from pathlib import Path
import numpy as np
import ast,types,hashlib,time,json
import torch as T
import torch.nn.functional as F
T.set_num_threads(1)
D=Path(__file__).resolve().parents[1]/'out/six'
V=D/'upstream/diffcond'
SHA={'diffusion_model.py':'8c7e287f90a2b149ac25c1b40572243699f05c49786b7b7007fa1ac5d653d69a',
'diffusion_model.pt':'00282f8aa105231c533563f719cdd126b42a35e369da01f96e73ad43ce285674',
'segmentation_model.py':'8891b795a4fb7920e91aefa3d6bb33fd78a3cf60c2121a2a8eac5afde7622873',
'segmentation_model.pt':'41dc32c8bea3dd7922e9046d15673856197b78410cbda6f5d3da455b202c4b92',
'pipeline_full128_prior_direct128_test50_disjoint.py':'e5ea9d29faf600dd7321d44d27de8af97cf8bbc8f653098c0b68a387a2913e04'}
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def load_author():
    for k,h in SHA.items():
        if sha(V/k)!=h:raise RuntimeError('Source or weight checksum mismatch: '+k)
    ns=dict(torch=T,nn=T.nn,F=F,math=__import__('math'),np=np)
    allow={'diffusion_model.py':set('timestep_embedding ResBlock3D Down3D Up3D UNet3DDiffusion DiffusionConfig GaussianDiffusion'.split()),
           'segmentation_model.py':set('normalize_image_01 DoubleConv2D Down2D Up2D UNet2DSoftSeg load_soft_seg_model predict_soft_masks_from_xrays'.split()),
           'pipeline_full128_prior_direct128_test50_disjoint.py':set('ddpm_predict_x0_from_eps ddpm_sample_step_from_x0 compute_measurement_gradient_from_x0hat_zyx'.split())}
    for path,take in allow.items():
        mod=ast.parse((V/path).read_bytes())
        mod.body=[s for s in mod.body if isinstance(s,(ast.FunctionDef,ast.ClassDef)) and s.name in take]
        assert set(s.name for s in mod.body)==take
        exec(compile(mod,path,'exec'),ns)
    return types.SimpleNamespace(**ns)
def put(x):return T.as_tensor(x,device='cuda',dtype=T.float32)

class Rays:
    """Trilinear sampling on uniformly spaced rays. T is the exact discrete transpose."""
    def __init__(self,cameras,center,n,pitch,width):
        self.grids=[]
        self.n=n;self.pitch=pitch;self.width=width
        z,y=np.indices((width,width),dtype=float)
        xy=np.stack([y,z,np.ones_like(z)],-1)
        steps=T.arange(-int(n*.88),int(n*.88)+1,device='cuda')*pitch
        for P in cameras:
            inv=np.linalg.inv(P[:,:3])
            origin=-inv@P[:,3]
            v=xy@inv.T
            v/=np.linalg.norm(v,axis=-1,keepdims=True)
            r=origin-np.asarray(center)
            close=r-(v@r)[...,None]*v
            scale=2/(n*pitch)
            coords=put(close*scale)[None]+(steps*scale)[:,None,None,None]*put(v)[None]
            self.grids.append(coords[None])
    def __call__(self,x):
        return T.stack([F.grid_sample(x[None,None],g,align_corners=False)[0,0].sum(0)*self.pitch for g in self.grids])
    def T(self,y):
        with T.enable_grad():
            x=y.new_zeros((self.n,)*3,requires_grad=True)
            return T.autograd.grad(self(x),x,y)[0]
    def test(self):
        x=T.rand((self.n,)*3,device='cuda');z=self(x)
        y=T.rand_like(z)
        a=(z*y).sum();b=(x*self.T(y)).sum()
        err=float(abs(a-b)/a.abs().clamp_min(.01))
        assert err<2e-5
        return err

class Author:
    def __init__(self):
        a=self.a=load_author()
        ck=T.load(V/'diffusion_model.pt',map_location='cpu',weights_only=True)
        cfg=ck['cfg']
        self.n=int(cfg['volume_shape'][0])
        assert tuple(cfg['volume_shape'])==(128,)*3
        self.net=a.UNet3DDiffusion(1,int(cfg['base_ch']),int(cfg['time_dim']))
        self.net.load_state_dict(ck['model'],strict=True)
        self.net.eval().to(device='cuda',memory_format=T.channels_last_3d)
        self.dd=a.GaussianDiffusion(a.DiffusionConfig(**{k:cfg[k] for k in ('num_steps','beta_start','beta_end')})).cuda()
        self.seg,self.dev=a.load_soft_seg_model(str(V/'segmentation_model.pt'),base_ch=32)
        print('loaded',sum(p.numel() for p in self.net.parameters()),sum(p.numel() for p in self.seg.parameters()),flush=True)
    @T.no_grad()
    def infer(self,hull,ray,masks,start,seed,guidance=.03,prior=True):
        T.manual_seed(seed)
        a=self.a;D=self.dd
        x=put(.6*hull-1.)[None,None]
        x=D.q_sample(x,T.tensor([start],device='cuda'),T.randn_like(x))
        for i in reversed(range(start+1)):
            t=T.tensor([i],device='cuda')
            if prior:
                with T.autocast(device_type='cuda',dtype=T.float16):
                    eps=self.net(x,t).float()
                clean=a.ddpm_predict_x0_from_eps(D,x,eps,t)
            else:
                clean=x.clamp(-1,1)
            if guidance:
                g,_=a.compute_measurement_gradient_from_x0hat_zyx(clean,masks,ray,ray.pitch,'cuda',loss_type='bce',alpha_mode='neglog')
                clean=(clean-guidance*g/g.abs().mean().clamp_min(1.e-8)).clamp(-1,1)
            x=a.ddpm_sample_step_from_x0(D,x,clean,t).clamp(-1.5,1.5)
        v=((x[0,0]+1)*.5).clamp(0,1).cpu().numpy()
        assert np.isfinite(v).all()
        return v
    def segment(self,frames):
        return self.a.predict_soft_masks_from_xrays(self.seg,self.dev,frames)
def smoke():
    T.manual_seed(55)
    net=Author()
    P=np.array([[74,0,31.5,31.5*100],[0,74,31.5,31.5*100],[0,0,1,100]],float)
    ray=Rays([P],np.zeros(3),64,1.,64)
    print('adjoint',ray.test(),flush=True)
    del ray
    a=np.zeros((128,)*3,np.float32)
    a[61:68,24:104,61:68]=1
    t=time.perf_counter()
    x=net.infer(a,None,None,2,22,0)
    print('smoke',x.mean(),time.perf_counter()-t,'sec',T.cuda.max_memory_allocated()//2**20,flush=True)
    assert x[a>0].mean()>x.mean()
if __name__=='__main__':smoke()
