"""Two-view controlled tests for the XRA-Diff supervised U-Net baseline.

All scenes are constructed here. Estimate one scalar using calibration only,
then evaluate on held-out randomly branched trees. None of the test trees,
angles, rotations, or fill modes selects the calibration parameters.
World array (x, y down, z depth); nominal detector has u=x and v=y.
The author convention is (horizontal, depth, up), hence (x,z,-y) here.
This coordinate choice is specific to these synthetic cameras.
"""
import csv
from pathlib import Path
import numpy as np
import torch as T
import torch.nn.functional as F

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'out/seven/scale'
D='cuda'
N=128
W=102.4
PITCH=W/N
K=60
MODES=('binary','line')
AXES=('x_z_neg_y','x_neg_y_z')
CALIBRATION_ANGLE=42
PRIOR_RATIO=.95/.8


def save(name,rows):
    OUT.mkdir(exist_ok=True,parents=True)
    with (OUT/name).open('w',encoding='ascii',newline='') as h:
        f=csv.DictWriter(h,fieldnames=rows[0].keys())
        f.writeheader()
        f.writerows(rows)


def cube(curves):
    # Sparse sphere sweep with real-valued radii on the original lattice.
    f=np.zeros((N,)*3,np.float32)
    for x,r in curves:
        q=x/PITCH+63.5
        a=int(np.ceil(np.max(r)/PITCH))
        delta=np.indices((2*a+1,)*3).reshape(3,-1).T-a
        u=np.rint(q).astype(int)[:,None,:]+delta
        p=u[((u-q[:,None,:])**2).sum(-1)<=(np.asarray(r)[:,None]/PITCH)**2]
        if len(p)==0 or not ((p>=0)&(p<N)).all():raise ValueError('Bad synthetic geometry')
        f[tuple(p.T)]=1
    return T.as_tensor(f,device=D)


def sample_tree(seed,pose,scale):
    rng=np.random.default_rng(seed)
    t=np.linspace(0,1,190)
    main=np.column_stack([5*np.sin(t*5+rng.uniform(-1,1)),63*t-31,7*np.cos(5*t)])
    curves=[(main,2.7-.85*t)]
    for j in range(6):
        base=main[18+j*22]
        side=(-1)**j
        vec=np.array([side*rng.uniform(17,26),rng.uniform(10,18),rng.uniform(-14,14)])
        path=base+t[:,None]*vec+np.sin(5*t)[:,None]*rng.uniform(-4,4,3)
        curves.append((path,1.76-.60*t))
        twig=path[92]+np.column_stack([side*8*t,10*t,4*np.sin(4*t)])
        curves.append((twig,1.16-.37*t))
    # Proper oblique rotation shared by all shapes in the rotated group.
    R=np.array([[.6,-.8,0],[.64,.48,-.6],[.48,.36,.8]]) if pose else np.eye(3)
    assert np.allclose(R.T@R,np.eye(3))
    return [(scale*(p@R.T),scale*r) for p,r in curves]


def tube_data():
    # Symmetric positions, two radii from origin and three orthogonal axes.
    t=np.linspace(-1,1,100)
    for j in range(3):
        for radius in (13.,29.):
            for sign in (-1,1):
                center=sign*radius*np.eye(3)[j]
                direction=np.eye(3)[(j+1+int(radius==29))%3]
                yield j,radius,sign,center,[(center+10*t[:,None]*direction,np.full_like(t,2.45))]


def make_xyz(n):
    v=(T.arange(n,dtype=T.float32,device=D)+.5-n/2)*(W/n)
    return T.stack(T.meshgrid(v,v,v,indexing='ij'),-1)


def shrink(x):
    return F.interpolate(x[None,None],size=K,mode='trilinear',align_corners=False)[0,0]


def fields(truth,angle):
    """Trilinear cone-ray integral and its binary support, same rays and grid."""
    width=256
    f=655.
    sod=412.
    v=T.arange(width,device=D,dtype=T.float32)+.5-width/2
    dy,dx=T.meshgrid(v/f,v/f,indexing='ij')
    vec=T.stack([dx,dy,T.ones_like(dx)],-1)
    x=make_xyz(N)
    res=None
    for degree in (-angle/2,angle/2):
        a=np.deg2rad(degree)
        c,s=float(np.cos(a)),float(np.sin(a))
        R=T.tensor([[c,0,s],[0,1.,0],[-s,0,c]],device=D)
        # Camera-z quadrature with arc length factor. The bounding cube
        # reaches at most sqrt(2)*W/2 along the depth axis for these views.
        integral=T.zeros((width,width),device=D)
        zz=(T.arange(-96,96,device=D)+.5)*PITCH
        for z in zz.split(16):
            p=(z[:,None,None,None]+sod)*vec
            p[...,2]-=sod
            g=((p@R)*(2./W)).flip(-1)
            integral+=F.grid_sample(truth[None,None],g[None],align_corners=False)[0,0].sum(0)
        integral*=PITCH*T.linalg.norm(vec,dim=-1)
        images=T.stack([(integral>.5).float(),integral])
        proj=x@R.T
        depth=proj[...,2]+sod
        grid=proj[...,:2]*(2*f/width)/depth[...,None]
        samples=F.grid_sample(images[None],grid.reshape(1,N*N,N,2),align_corners=False)
        bt=samples.reshape(2,N,N,N)*(sod/depth)**2
        res=bt if res is None else T.minimum(res,bt)
    return {key:shrink((a-a.min())/(a.max()-a.min()+1.e-8)) for key,a in zip(MODES,res)}


def orient(x,axes,inverse=False):
    if axes==AXES[1]:return x.flip(1)
    if axes!=AXES[0]:raise ValueError(axes)
    return x.transpose(1,2).flip(1) if inverse else x.flip(1).transpose(1,2)


def predict(net,bp,axes):
    x=orient(bp,axes).contiguous()
    p=net(x[None,None])[0,0]
    return orient(p,axes,True).contiguous()


def center128(v,xyz):
    # Fixed high-response budget commensurate with the calibration tube size.
    idx=T.topk(v.flatten(),128).indices
    return xyz.reshape(-1,3)[idx].mean(0).cpu().numpy().astype(float)


def calibration(net):
    xyz=make_xyz(K)
    for o in AXES:assert T.equal(orient(orient(xyz,o),o,True),xyz)
    rows=[]
    for j,r,sign,c,tube in tube_data():
        vol=cube(tube)
        inputs={'direct':shrink(vol),**fields(vol,CALIBRATION_ANGLE)}
        for mode,bp in inputs.items():
            ctr=center128(bp,xyz)
            for a in AXES:
                pred=center128(predict(net,bp,a),xyz)
                row=dict(axis='xyz'[j],radius=r,sign=sign,mode=mode,axes=a)
                for key,point in [('true',c),('bp',ctr),('net',pred)]:
                    row.update({key+'_'+d:x for d,x in zip('xyz',point)})
                rows.append(row)
    def points(rows,src):
        return np.array([[r[src+'_'+d] for d in 'xyz'] for r in rows])
    def fit(sub):
        # Regression forced through origin; signed mean residual is a
        # separate diagnostic, not used to select the scale.
        x=points(sub,'net');y=points(sub,'true')
        scale=np.sum(x*y)/np.sum(x*x)
        return scale,np.mean(y-scale*x,axis=0)
    # Primary scalar fixed on all two-view tube responses, both axes.
    scale,bias=fit([r for r in rows if r['mode'] in MODES])
    assert np.isfinite(scale) and scale>0
    for r in rows:
        local,off=fit([s for s in rows if r['mode']==s['mode'] and r['axes']==s['axes']])
        r.update(local_scale=local,common_scale=scale)
        for j,d in enumerate('xyz'):
            r['local_bias_'+d]=off[j]
            r['common_bias_'+d]=bias[j]
    save('calibration.csv',rows)
    print('frozen tube scale and offset',scale,bias,flush=True)
    return scale,bias

def resample(field,xyz,scale,bias):
    # Evaluate each common physical x at (x-bias)/scale in the prediction.
    grid=((xyz-T.as_tensor(bias,dtype=T.float32,device=D))*(2./W/scale)).flip(-1)
    return F.grid_sample(field[None,None],grid[None],align_corners=False)[0,0]


def rank_auc(y,p):
    y=y.cpu().numpy().astype(bool)
    _,i,n=np.unique(p.cpu().numpy(),return_inverse=True,return_counts=True)
    positives=y.sum()
    if not 0<positives<len(y):raise ValueError('Degenerate labels')
    midrank=np.cumsum(n)-.5*(n-1)
    return (midrank[i[y]].sum()-positives*(positives+1)/2)/(positives*(len(y)-positives))


def measures(field,truth,curves,bp,target):
    # Common physical lattice and thresholding policy for every method.
    occupied=(field>T.quantile(field,.99)).float()[None,None]
    votes=F.avg_pool3d(occupied,kernel_size=3,stride=1,padding=1)*27
    occupied=occupied*((votes-occupied)>=9.5)
    v=F.interpolate(occupied,size=N,mode='nearest-exact')[0,0]
    h=v.sum()
    t=truth.sum()
    match=(v*truth).sum()
    points=T.tensor(np.stack([p for p,r in curves]),dtype=T.float32,device=D)
    hits=F.grid_sample(occupied,(points*(2./W)).flip(-1)[None,None],mode='nearest',align_corners=False)[0,0,0]
    m=bp>.03
    return dict(dice=float(2*match/(h+t)),precision=float(match/h.clamp_min(1)),
                recall=float(match/t),main_axis=float(hits[0].mean()),
                side_axes=float(hits[1::2].mean()),fine_axes=float(hits[2::2].mean()),
                bins=int(occupied.sum()),auc_support=rank_auc(target[m],field[m]))


def held(net,scale,bias):
    rows=[]
    xyz=make_xyz(K)
    for seed in range(3):
        for pose in (0,1):
            for size in (.8,1.1):
                curves=sample_tree(80721+seed,pose,size)
                truth=cube(curves)
                target=shrink(truth)>.25
                for ang in (28,55):
                    for mode,bp in fields(truth,ang).items():
                        group=dict(tree=seed,rotated=pose,size=size,angle=ang,mode=mode)
                        def add(axis,method,value):
                            rows.append(dict(**group,axes=axis,method=method,
                                             **measures(value,truth,curves,bp,target)))
                        add('world','input',bp)
                        for a in AXES:
                            y=predict(net,bp,a)
                            add(a,'network',y)
                            add(a,'prior_scale',resample(y,xyz,PRIOR_RATIO,0.))
                            add(a,'tube_scale',resample(y,xyz,scale,0.))
                            add(a,'tube_scale_bias',resample(y,xyz,scale,bias))
        print('held-out tree',seed,'rows',len(rows),'peak MiB',T.cuda.max_memory_reserved()//2**20,flush=True)
    assert len(rows)==3*2*2*2*2*9
    save('phantom.csv',rows)
    for a,m in sorted({(r['axes'],r['method']) for r in rows}):
        rr=[r for r in rows if r['axes']==a and r['method']==m]
        print(a,m,*[round(np.mean([r[k] for r in rr]),4) for k in ('dice','fine_axes','auc_support')],flush=True)


def main(net=None):
    T.set_num_threads(1)
    T.backends.cudnn.benchmark=False
    T.backends.cudnn.deterministic=True
    T.backends.cudnn.allow_tf32=False
    T.backends.cuda.matmul.allow_tf32=False
    if net is None:
        import xra6_model
        net=xra6_model.load('cuda')
    with T.inference_mode():
        scale,bias=calibration(net)
        held(net,scale,bias)
    del net
    T.cuda.empty_cache()


if __name__=='__main__':main()

