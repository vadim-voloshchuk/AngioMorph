"""Reduced-width GIMM using pinned original network definitions on CPU.

The public upstream checkpoint is not bundled. All learnable components are
initialized locally. Training data are mathematical phantoms only.
"""
import os
for v in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[v]='1'
os.environ['TORCHDYNAMO_DISABLE']='1'
os.environ['CUDA_VISIBLE_DEVICES']='-1'
import ctypes, json,time,math,hashlib,gc
from pathlib import Path
import numpy as np
import torch as T
import torch.nn as nn
import torch.nn.functional as F
import cv2 as cv
from einops import rearrange,repeat
import gimm5_bridge as original
T.set_num_threads(1);T.set_num_interop_threads(1)
cv.setNumThreads(1);cv.ocl.setUseOpenCL(False)
ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'research/out/five/gimm'
N=128
SEED=580921
PATCH=5


def memory():
    if os.name=='nt':
        class Memory(ctypes.Structure):
            _fields_=[('cb',ctypes.c_ulong),('faults',ctypes.c_ulong),('peak',ctypes.c_size_t),
                      ('rest',ctypes.c_size_t*7)]
        q=Memory();q.cb=ctypes.sizeof(q)
        if ctypes.windll.psapi.GetProcessMemoryInfo(ctypes.c_void_p(-1),ctypes.byref(q),q.cb):
            return round(q.peak/2**20,2)
    return 0.
def read(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def write(p,d):p.write_text(json.dumps(d,allow_nan=False,indent=2),encoding='utf-8')
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def build():
    global epi
    T.manual_seed(SEED)
    # Use the same reviewed AST whitelist, verified blob hashes and CPU
    # gather operators as in P5. Do not execute arbitrary repository scripts.
    original.torch=T;original.cv2=cv
    context=dict(vars(original),torch=T,nn=nn,F=F,cv2=cv,rearrange=rearrange,repeat=repeat,
        DropPath=nn.Identity,trunc_normal_=nn.init.trunc_normal_,Module=nn.Module,Dropout=nn.Dropout)
    for path,tree in original.definitions():exec(compile(tree,path,'exec'),context)
    epi=context['symmetric_epipolar_distance_F_pairs']
    cfg=dict(backbone_type='ResNetFPN',resolution=(8,2),fine_window_size=PATCH,
          fine_concat_coarse_feat=True,view_embed_dim=16,use_view_film=True,
          resnetfpn=dict(input_channel=1,initial_dim=16,block_dims=[16,24,32]),
          coarse=dict(d_model=32,d_ffn=32,nhead=4,attention='linear',
                      layer_names=['self','cross']*2,temp_bug_fix=True,
                      block_type='quadtree',attn_type='B',topks=[8,4,4]),
          match_coarse=dict(thr=.2,border_rm=2,train_coarse_percent=.3,
                      train_pad_num_gt_min=24,match_type='dual_softmax',
                      dsmax_temperature=.1,sparse_spvs=False,matching_region_crop=False,
                      matching_region_crop_size=128,use_epipolar_gating=False),
          fine=dict(d_model=16,d_ffn=16,nhead=4,attention='linear',block_type='loftr',
                     layer_names=['self','cross'],use_epipolar_gating=True,
                     epipolar_gating_mode='hard',epipolar_tau=2.,epipolar_thr=2.,
                     epipolar_pseudo_min_matches=32,epipolar_pseudo_max_samples=256))
    return context['LoFTR'](cfg)


def tensor(a):return T.as_tensor(np.asarray(a),dtype=T.float32)


def fundamental(P,Q):
    e=Q[:,3]-Q[:,:3]@np.linalg.solve(P[:,:3],P[:,3])
    G=np.array([[0.,-e[2],e[1]],[e[2],0.,-e[0]],[-e[1],e[0],0.]])@Q[:,:3]@np.linalg.inv(P[:,:3])
    return G/np.linalg.norm(G[:2,:])


def view_id(P):
    # Nine geometric camera sectors, no disease or artery labels.
    a=P[2,:3]/np.linalg.norm(P[2,:3])
    return 1+int(np.digitize(a[0],[-.26,.26]))+3*int(np.digitize(a[1],[-.19,.19]))


def phantom(seed):
    rng=np.random.default_rng(seed)
    t=np.linspace(0,1,65)
    trunk=np.stack([20*np.sin(4*t+rng.uniform(-2,1)), -43+86*t,
                    16*np.cos(5*t+rng.uniform(-2,1))],1)
    lines=[(trunk,2.4-1.25*t)]
    for j in range(7,61,8):
        s=np.linspace(0,1,25)
        step=rng.uniform(-1.3,1.3)
        d=np.array([(-1)**j*30*np.cos(step),rng.uniform(7,26),30*np.sin(step)])
        d[0]*=(-1)**(j//8)
        p=trunk[j]+s[:,None]*d+np.sin(np.pi*s[:,None])*rng.normal(0,4,(1,3))
        lines.append((p,1.55-.91*s))
    xyz=np.concatenate([a for a,r in lines])
    phi=rng.uniform(-1.25,.25)
    angles=[phi,phi+rng.uniform(.55,1.35)]
    if rng.random()<.5:angles.reverse()
    images=[];points=[];cams=[]
    for a in angles:
        b=rng.uniform(-.6,.6)
        sa,ca,sb,cb=np.sin(a),np.cos(a),np.sin(b),np.cos(b)
        R=np.array([[ca,0,-sa],[-sb*sa,cb,-sb*ca],[cb*sa,sb,cb*ca]])
        shift=N/2+rng.uniform(-7,7,2)
        zoom=rng.uniform(490,570)
        K=np.array([[zoom,0,shift[0]],[0,zoom,shift[1]],[0,0,1.]])
        P=K@np.column_stack([R,[0.,0.,500.]])
        coords=xyz@P[:,:3].T+P[:,3]
        pts=coords[:,:2]/coords[:,2:]
        canvas=np.zeros((N,N),'u1')
        offset=0
        for line,r in lines:
            path=np.rint(16*pts[offset:offset+len(line)]).astype('i')
            for u,v,rad in zip(path[:-1],path[1:],r):
                cv.line(canvas,tuple(u),tuple(v),255,max(1,int(round(2*rad))),cv.LINE_AA,4)
            offset+=len(line)
        x=cv.GaussianBlur(canvas.astype('f')/255,(0,0),rng.uniform(.4,.95))
        # Clutter is unlabelled, not a correspondence target.
        if rng.random()<.4:
            cv.line(x,tuple(rng.integers(0,N,2)),tuple(rng.integers(0,N,2)),.55,1)
        images.append(np.clip(x+rng.normal(0,.012,x.shape),0,1).astype('f'))
        points.append(pts);cams.append(P)
    valid=np.flatnonzero(np.all((np.stack(points)>4)&(np.stack(points)<N-5),axis=(0,2)))
    sub=np.sort(rng.choice(valid,min(80,len(valid)),replace=False))
    return np.stack(images),np.asarray(cams),np.stack([p[sub] for p in points])


def extract(net,images,cams,film=True):
    raw=tensor(images)[:,None]
    c,f=net.backbone(raw)
    c=net.pos_encoding(c)
    if film:
        ids=T.tensor([view_id(p) for p in cams])
        g,b=net.film_mlp(net.view_embedding(ids)).chunk(2,dim=1)
        c=c*(1+g[:,:,None,None])+b[:,:,None,None]
    a,b=net.loftr_coarse(c[:1],c[1:])
    return (a,b),f


def descriptors(features,coords):
    (a,b),f=features
    out=[]
    for j,z in enumerate([a,b]):
        grid=(coords[j]+.5)[None,None]*(2/N)-1
        def sample(t):return F.normalize(F.grid_sample(t,grid,align_corners=False)[0,:,0].T)
        low=sample(z.transpose(1,2).reshape(1,-1,N//8,N//8))
        high=sample(f[j:j+1])
        out.append(T.cat([low,high],1))
    return out


def cell(q):
    i=(q/8).long().clamp(0,15)
    return i[:,0]+16*i[:,1]


def patch(net,features,p,q):
    (a,b),f=features
    meta=dict(hw0_f=(64,64),hw0_c=(16,16),dataset_name='AngioCIP',
              b_ids=T.zeros(len(p),dtype=T.long),i_ids=cell(p),j_ids=cell(q))
    left,right=net.fine_preprocess(f[:1],f[1:],a,b,meta)
    left,right=net.loftr_fine(left,right)
    return F.normalize(left,dim=2),F.normalize(right,dim=2)


def point_index(q):
    i=((q%8)/2).round().long().clamp(0,4)
    return i[:,0]+5*i[:,1]


def pair_dist(x,y,G):
    t=x[:,None,:].expand(-1,len(y),-1).reshape(-1,2)
    u=y[None,:,:].expand(len(x),-1,-1).reshape(-1,2)
    return epi(t,u,G.expand(len(t),3,3)).view(len(x),len(y))


def loss(net,batch):
    images,cams,points=batch
    p,q=tensor(points)
    G=tensor(fundamental(*cams))
    bank=extract(net,images,cams)
    a,b=bank[0]
    # Bidirectional coarse supervision and a geometry-aware sparse fine loss.
    coarse=F.normalize(a[0])@F.normalize(b[0]).T*12
    i,j=cell(p),cell(q)
    low=.5*(F.cross_entropy(coarse[i],j)+F.cross_entropy(coarse.T[j],i))
    x,y=descriptors(bank,(p,q))
    score=x@y.T*8
    distance=pair_dist(p,q,G)
    assert distance.diagonal().max()<1.e-4
    gated=score-.20*distance.clamp(max=80.)
    ids=T.arange(len(p))
    criterion=lambda u:.5*(F.cross_entropy(u,ids)+F.cross_entropy(u.T,ids))
    mid=.45*criterion(score)+.55*criterion(gated)
    # Original 5x5 window fusion and fine transformer; ground-truth windows
    # are used only during training, as teacher-forced correspondence labels.
    p,q=p[::2],q[::2]
    a,b=patch(net,bank,p,q)
    i,j=point_index(p),point_index(q)
    S=(a@b.transpose(1,2))*12
    rows=T.arange(len(i))
    fine=.5*(F.cross_entropy(S[rows,i],j)+F.cross_entropy(S.transpose(1,2)[rows,j],i))
    return .35*low+mid+.36*fine


def update(net,states,it,rate):
    with T.no_grad():
        scale=min(1.,5/max(1e-8,math.sqrt(sum(float((p.grad*p.grad).sum()) for p in net.parameters()
                                                if p.grad is not None))))
        for n,p in net.named_parameters():
            if p.grad is None:continue
            if n not in states:states[n]=[T.zeros_like(p),T.zeros_like(p)]
            m,v=states[n]
            grad=p.grad.mul_(scale)
            m.lerp_(grad,.1);v.mul_(.99).addcmul_(grad,grad,value=.01)
            p.mul_(1.-rate*1e-4)
            p.addcdiv_(m,(v/(1.-.99**it)).sqrt().add_(1e-8),value=-rate/(1.-.9**it))
            p.grad=None


@T.no_grad()
def smoke(net):
    net.eval()
    im,cam,pts=phantom(SEED-1)
    d=dict(crop_region=False,dataset_name='AngioCIP')
    for j in range(2):
        d[f'image{j}']=tensor(im[j])[None,None]
        d[f'view{j}_cls']=T.tensor([view_id(cam[j])])
    net(d)
    return int(len(d['mkpts0_f']))


def train(steps=480):
    OUT.mkdir(exist_ok=True,parents=True)
    start=time.monotonic();net=build();original.test_ops('cpu')
    print('parameters',sum(p.numel() for p in net.parameters()),'matches before',smoke(net),'memory',memory(),flush=True)
    net.train();states={};hist=[]
    for it in range(1,steps+1):
        value=loss(net,phantom(SEED+it));value.backward()
        if it==1:
            active={n:sum(float(p.grad.abs().sum()) for p in chunk.parameters() if p.grad is not None)
                   for n,chunk in net.named_children()}
            assert all(active[n]>0 for n in ('backbone','view_embedding','film_mlp','loftr_coarse','fine_preprocess','loftr_fine'))
        update(net,states,it,.00125*(.19+.81*.5*(1+np.cos(np.pi*it/steps))))
        if it==1 or it%40==0 or it==steps:
            result=float(value.detach());assert np.isfinite(result)
            hist.append([it,result]);print(it,round(result,4),round(time.monotonic()-start,1),memory(),flush=True)
    info=dict(seed=SEED,steps=steps,trace=hist,active=active,official_weights=False,
              parameters=sum(p.numel() for p in net.parameters()),smoke_after=smoke(net),
              seconds=time.monotonic()-start,memory_mib=memory(),source=sha(Path(__file__)))
    np.savez_compressed(OUT/'trained.npz',**{k:v.detach().numpy() for k,v in net.state_dict().items()})
    info['sha']=sha(OUT/'trained.npz')
    write(OUT/'training.json',info)


if __name__=='__main__':train()
