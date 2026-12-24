"""Memory-bounded adapter for the conditional 3-D XRA-Diff network.
Use verified, inert tensors. The optional dry run exercises zero parameters only.
"""
import os
for k in ('HF_HUB_OFFLINE','HF_HUB_DISABLE_TELEMETRY','DO_NOT_TRACK'):os.environ[k]='1'
import sys,json,time,hashlib
from pathlib import Path
import torch as T
import torch.nn as nn
import torch.nn.functional as F
T.set_num_threads(1)
ROOT=Path(__file__).resolve().parents[1]/'out/seven/upstream/xra_diff'
if (ROOT/'deps').exists():sys.path.insert(0,str(ROOT/'deps'))
import diffusers
from diffusers import UNet3DConditionModel,DDIMScheduler
from safetensors import safe_open
assert diffusers.__version__=='0.35.1'

class Feature(nn.Module):
    def __init__(self,volume):
        super().__init__()
        conv=nn.Conv3d if volume else nn.Conv2d
        self.conv1=conv(1,64,3,padding=1)
        self.conv2=conv(64,64,3,padding=1)
        self.conv3=conv(64,64,3,padding=1)
        self.norm1=nn.BatchNorm3d(64) if volume else nn.Identity()
        self.norm2=nn.BatchNorm3d(64) if volume else nn.Identity()
        self.fc=nn.Linear(64,1024)
        self.volume=volume
    def forward(self,a):
        y=F.gelu(self.norm1(self.conv1(a)))
        y=F.gelu(self.norm2(self.conv2(y)))
        y=self.conv3(y)
        if not self.volume:y=F.gelu(y)
        return self.fc(y.flatten(2).mean(-1))[:,None,:]

def sliced(mod,x,nframes,limit):
    # Group normalization has to see the complete tensor. After normalization
    # every spatial trajectory is a separate batch entry of temporal attention.
    nt,c,h,w=x.shape
    assert nt%nframes==0
    batch=nt//nframes
    u=mod.norm(x.reshape(batch,nframes,c,h,w).transpose(1,2))
    seq=u.permute(0,3,4,2,1).reshape(batch*h*w,nframes,c)
    acc=[]
    for tile in seq.split(limit,dim=0):
        z=mod.proj_in(tile)
        for block in mod.transformer_blocks:z=block(z)
        acc.append(mod.proj_out(z))
    v=T.cat(acc).reshape(batch,h,w,nframes,c)
    return v.permute(0,3,4,1,2).reshape_as(x)+x

def patch(net):
    front=net.model.transformer_in
    # Check the actual implementation against unmodified diffusers on
    # a smaller raster containing several independent temporal groups.
    p=front.proj_in.weight
    test=T.randn((60,32,12,12),device=p.device,dtype=p.dtype)
    ideal=front(test,num_frames=60,return_dict=False)[0]
    value=sliced(front,test,60,37)
    assert T.isfinite(value).all()
    diff=(value-ideal).abs().max().item()
    assert T.allclose(ideal,value,rtol=.01,atol=.005),diff
    print('sliced max error',diff,flush=True)
    def forward(x,num_frames,cross_attention_kwargs=None,return_dict=False):
        if cross_attention_kwargs or return_dict:raise ValueError('Unsupported temporal options')
        return (sliced(front,x,num_frames,144),)
    front.forward=forward

class Conditional(nn.Module):
    def __init__(self):
        super().__init__()
        down=['DownBlock3D']*6
        down[4]='CrossAttnDownBlock3D'
        self.model=UNet3DConditionModel(sample_size=60,in_channels=2,out_channels=1,
            layers_per_block=5,block_out_channels=(32,64,128,256,512,1024),
            down_block_types=tuple(down),up_block_types=tuple(s.replace('Down','Up') for s in down[::-1]))
        self.bp_encoder=Feature(True)
        self.p0_encoder=Feature(False)
        self.p1_encoder=Feature(False)
    def features(self,b,u,v):
        return self.bp_encoder(b)+self.p0_encoder(u)+self.p1_encoder(v)
    def forward(self,b,u,v,seed=31,steps=10,scale=7.5):
        scheduler=DDIMScheduler(num_train_timesteps=1000,beta_start=.0001,beta_end=.02,beta_schedule='linear',clip_sample=False)
        scheduler.set_timesteps(steps)
        dtype=self.model.conv_in.weight.dtype
        assert b.shape==(1,1,60,60,60)
        z=T.randn(b.shape,generator=T.Generator(device=b.device).manual_seed(seed),device=b.device,dtype=T.float32)
        blank=T.zeros_like(b)
        cond=self.features(b,u,v).to(dtype)
        if scale!=1:
            uncond=self.features(blank,T.zeros_like(u),T.zeros_like(v)).to(dtype)
        for j,t in enumerate(scheduler.timesteps):
            tick=t.to(device=b.device,dtype=T.long).reshape(1)
            def predict(y,feat):
                x=T.cat([z,y],1).to(dtype)
                return self.model(x,tick,feat,return_dict=False)[0].float()
            eps=predict(b,cond)
            if scale!=1:
                raw=predict(blank,uncond)
                eps=raw+scale*(eps-raw)
            z=scheduler.step(eps,t,z).prev_sample
            if not T.isfinite(z).all():raise ValueError('Nonfinite DDIM update')
        return z

def load(device='cuda',dry=False):
    with T.device('meta'):
        net=Conditional()
    shape=net.state_dict()
    count=sum(p.numel() for p in net.parameters())
    print('layout',len(shape),count,flush=True)
    assert len(shape)==2564 and count==811602657
    if dry:
        if device=='meta':return net
        tensors={k:T.zeros(r.shape,device=device,dtype=(T.float16 if k.startswith('model.') else r.dtype)) for k,r in shape.items()}
        for k,r in tensors.items():
            if k.endswith('running_var'):r.fill_(1)
    else:
        verified=json.loads((ROOT/'verified.json').read_bytes())
        meta=json.loads((ROOT/'export.json').read_bytes())
        assert verified['size']==9737926891 and verified['sha256']==meta['source']
        p=ROOT/'diffusion-both.fp32.safetensors'
        assert meta['name']==p.name and p.stat().st_size==meta['bytes']
        with p.open('rb') as f:assert hashlib.file_digest(f,'sha256').hexdigest()==meta['sha256']
        tensors={}
        with safe_open(str(p),framework='pt',device='cpu') as src:
            assert set(src.keys())==set(shape)
            for k in src.keys():
                t=src.get_tensor(k)
                assert t.shape==shape[k].shape and t.dtype==shape[k].dtype,k
                tensors[k]=t.to(device=device,dtype=T.float16 if k.startswith('model.') else t.dtype)
    net.load_state_dict(tensors,strict=True,assign=True)
    net.requires_grad_(False).eval()
    with T.inference_mode():patch(net)
    return net

def runprobe():
    T.manual_seed(47)
    device='meta' if '--meta' in sys.argv else 'cuda'
    dry='--real' not in sys.argv
    net=load(device,dry)
    if device=='meta':return
    with T.inference_mode():
        b=T.zeros((1,1,60,60,60),device=device)
        b[:,:,22:25,10:38,30:32]=1
        u=F.interpolate(b.amax(3),size=(512,512))
        v=F.interpolate(b.amax(2),size=(512,512))
        tic=time.perf_counter()
        z=net(b,u,v,steps=1 if dry else 10,scale=1. if dry else 7.5)
        T.cuda.synchronize()
        print('dry' if dry else 'tested',z.shape,round(float(z.std()),6),round(time.perf_counter()-tic,2),round(T.cuda.max_memory_allocated()/2**20),flush=True)
if __name__=='__main__':runprobe()
