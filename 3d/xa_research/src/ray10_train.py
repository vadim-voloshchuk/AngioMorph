"""Train only on 72 synthetic objects and evaluate on 16 disjoint objects.

Each training draw chooses the same number of uniform hull voxels per object.
No weight tuning on evaluation or clinical masks. Repeated seeds for full model.
"""
import os
for v in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[v]='1'
os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
from pathlib import Path
import math,csv,hashlib,time,sys,json
import numpy as np
import torch as T
from torch import nn
R=Path(__file__).resolve().parents[1]
OUT=R/'out/ten/occupancy'
TRAIN=OUT/'features'
MODEL=OUT/'models'
SEEDS=(281,739)
MODES=('pair','repeat','masks','one')
EPOCH=12
BLOCK=1536
def sha(p):
    with open(p,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def read(p):return json.loads(Path(p).read_bytes())
def write(p,x):p.write_text(json.dumps(x,allow_nan=False),encoding='utf8')
def table(p,rows):
    with p.open('w',encoding='utf-8',newline='') as h:
        w=csv.DictWriter(h,fieldnames=rows[0]);w.writeheader();w.writerows(rows)

class Net(nn.Module):
    def __init__(self,mode):
        super().__init__()
        self.mode=mode
        self.encode=nn.Sequential(nn.Linear(243,96),nn.SiLU(),nn.Linear(96,48),nn.SiLU())
        self.predict=nn.Sequential(nn.Linear(96,64),nn.SiLU(),nn.Linear(64,24),nn.SiLU(),nn.Linear(24,1))
    def forward(self,x):
        if self.mode in ('masks','one'):
            x=x.clone()
            x[:,:,2]=0
        if self.mode=='one':x=x[:,0:1].expand(-1,2,-1,-1,-1)
        a,b=self.encode((x.flatten(2).float()/255.)).unbind(1)
        return self.predict(T.cat([.5*(a+b),abs(a-b)],1)).squeeze(1)
def ensemble(model,x):
    return sum(T.sigmoid(model(x.flip(dims))) for dims in [(),(3,),(4,),(3,4)])*.25

def device():
    return 'cpu' if '--cpu' in sys.argv else 'cuda'
def test(dev):
    model=Net('pair').eval().to(dev)
    x=T.randint(0,256,(32,2,3,9,9),dtype=T.uint8,device=dev)
    with T.inference_mode():
        a=ensemble(model,x)
        b=ensemble(model,x.flip((1,3,4)))
        assert T.allclose(a,b,rtol=0.,atol=2.e-6)
def loss(X,y):
    # Bernoulli log likelihood. Preserve class proportions in every tree.
    return nn.functional.binary_cross_entropy_with_logits(X,y)

def save(model,p):
    np.savez(p,**{n:x.detach().cpu().numpy() for n,x in model.state_dict().items()})
def load(p,mode,dev):
    m=Net(mode)
    with np.load(p,allow_pickle=False) as z:
        m.load_state_dict({k:T.from_numpy(z[k]) for k in z.files},strict=True)
    return m.to(dev).eval().requires_grad_(False)
def samples(files,dev):
    n=len(files)*3072
    x=T.empty((n,2,3,9,9),dtype=T.uint8,device=dev)
    y=T.empty(n,dtype=T.float32,device=dev)
    for i,(name,h) in enumerate(files):
        path=TRAIN/name
        assert sha(path)==h
        sl=slice(3072*i,3072*(i+1))
        with np.load(path,allow_pickle=False) as f:
            x[sl]=T.from_numpy(f['X'])
            y[sl]=T.from_numpy(f['y'])
    return x,y

def train(mode,dev,x,y):
    seed=SEEDS[int(mode=='repeat')]
    T.manual_seed(seed)
    t=time.monotonic()
    model=Net(mode).to(dev)
    opt=T.optim.AdamW(model.parameters(),lr=.002,weight_decay=.002)
    schedule=T.optim.lr_scheduler.CosineAnnealingLR(opt,EPOCH,eta_min=.00012)
    logs=[]
    for epoch in range(EPOCH):
        model.train()
        order=T.randperm(len(x),device=dev)
        avg=T.tensor(0.,device=dev)
        for j,ix in enumerate(order.split(BLOCK)):
            patch=x[ix]
            axes=((),(3,),(4,),(3,4))[j%4]
            out=model(patch.flip(axes))
            err=loss(out,y[ix])
            opt.zero_grad(set_to_none=True);err.backward();opt.step()
            avg+=err.detach()*len(ix)
        schedule.step()
        avg=float(avg/len(x))
        assert np.isfinite(avg)
        logs.append(dict(model=mode,seed=seed,epoch=epoch+1,train_bce=avg))
        if epoch in (0,5,EPOCH-1):print(mode,epoch+1,round(avg,6),round(time.monotonic()-t,1),flush=True)
    p=MODEL/(mode+'.npz')
    save(model,p)
    with T.inference_mode():
        twin=load(p,mode,dev)
        assert T.allclose(ensemble(twin,x[:64]),ensemble(model.eval(),x[:64]),rtol=0,atol=1.e-6)
    return logs,sha(p)

def auc(y,v):
    # Exact half-credit for ties.
    positive=v[y];negative=np.sort(v[~y])
    a=np.searchsorted(negative,positive)
    b=np.searchsorted(negative,positive,side='right')
    return float((a+b).mean()/(2*len(negative)))
def stats(y,p):
    q=np.clip(p,1.e-6,1-1.e-6)
    bins=np.minimum((p*10).astype('i'),9)
    cal=sum(abs((p-y)[bins==i].sum()) for i in range(10))/len(y)
    return np.array([auc(y,p),np.mean((p-y)**2),-np.mean(np.where(y,np.log(q),np.log(1.-q))),cal,np.mean(y),p.mean(),y[p>=np.quantile(p,.8)].mean()])
def validate(frozen,files,dev,prior):
    x,y=samples(files,dev)
    results={}
    with T.inference_mode():
        for k,h in frozen.items():
            f=MODEL/(k+'.npz')
            assert sha(f)==h
            model=load(f,k,dev)
            results[k]=T.cat([ensemble(model,q) for q in x.split(BLOCK)]).cpu().numpy()
    results['both']=.5*(results['pair']+results['repeat'])
    results['constant']=np.full(len(y),prior)
    y=y.cpu().numpy().astype(bool)
    assert abs(auc(y,results['constant'])-.5)<1.e-10
    rows=[]
    for k,p in results.items():
        by=np.stack([stats(a,b) for a,b in zip(np.split(y,16),np.split(p,16))])
        assert np.isfinite(by).all()
        for g in range(5):
            data=by if g==4 else by[g::4]
            rows.append(dict(model=k,condition=['exact','shift','partial','blur','all'][g],trees=len(data),
                       **dict(zip(('auc','brier','bce','ece','prevalence','prediction','top20_precision'),data.mean(0)))))
        print('held',k,np.round(by.mean(0),4),flush=True)
    table(MODEL/'held.csv',rows)
def run():
    T.set_num_threads(1)
    T.use_deterministic_algorithms(True)
    dev=device()
    test(dev)
    print(dev,T.__version__,'symmetric',flush=True)
    if '--test' in sys.argv:return
    MODEL.mkdir(parents=True,exist_ok=True)
    files=sorted(read(TRAIN/'freeze.json').items())
    assert len(files)==88
    plan=dict(code=sha(__file__),features=sha(TRAIN/'freeze.json'),train_trees=72,holdout_trees=16,
        seeds=list(SEEDS),modes=list(MODES),epochs=EPOCH,block=BLOCK,device=dev,torch=T.__version__)
    p=MODEL/'protocol.json'
    if p.exists():assert plan==read(p)
    else:write(p,plan)
    x,y=samples(files[:72],dev)
    print('training',len(x),round(float(y.mean()),5),flush=True)
    rec={};logs=[]
    for k in MODES:
        f=MODEL/(k+'.json')
        if f.exists():
            r=read(f)
            assert sha(MODEL/(k+'.npz'))==r['sha']
        else:
            rows,digest=train(k,dev,x,y)
            r=dict(sha=digest,curve=rows)
            write(f,r)
        rec[k]=r['sha'];logs.extend(r['curve'])
    gain=float(y.mean());del x,y
    table(MODEL/'curves.csv',logs)
    write(MODEL/'freeze.json',rec)
    validate(rec,files[72:],dev,gain)
    if dev=='cuda':print('peak_cuda_MiB',round(T.cuda.max_memory_allocated()/2**20),flush=True)
    print('finished',flush=True)
if __name__=='__main__':run()
