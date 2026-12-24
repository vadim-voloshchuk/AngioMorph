"""Unseen-camera experiment. Frozen two-view data, never loads held labels."""
from dc6_model import *
import cv2 as cv
from scipy import ndimage as ndi
from scipy.spatial import cKDTree
import sys
cv.setNumThreads(1)
def read(p):return json.loads(Path(p).read_bytes())
def write(p,x):p.write_text(json.dumps(x,allow_nan=False),encoding='utf8')
def uv(P,x):
    y=x@P[:,:3].T+P[:,3]
    assert np.min(y[:,2])>0
    return y[:,:2]/y[:,2:]
def coords(ids,side,pitch,o):
    return (np.stack([ids//(side**k)%side for k in range(3)],-1)+.5-.5*side)*pitch+o
def visual(P,masks,o,n,pitch):
    mask=np.empty(n**3,bool)
    for start in range(0,n**3,128**2*4):
        ids=np.arange(start,min(start+128**2*4,n**3))
        x=coords(ids,n,pitch,o)
        good=np.ones(len(ids),bool)
        for Q,m in zip(P,masks):
            q=np.floor(uv(Q,x)+.5).astype('i')
            hit=((q>=0)&(q<len(m))).all(1)
            i,j=q.clip(0,len(m)-1).T
            good&=hit&m[j,i]
        mask[start:start+len(ids)]=good
    return mask.reshape((n,)*3)
def synthetic(angle):
    # Independent analytic centre paths, fine tube projections rasterised in 2D.
    n=128
    p=np.linspace(0,1,160)
    curves=[]
    def add(x,y,z,r0,r1):
        curves.append((np.stack([x,y,z],1),r0+(r1-r0)*p))
    add(5*np.sin(2*np.pi*p),97*p-48,11*np.sin(np.pi*p),3.1,1.9)
    for j in range(5):
        c=curves[0][0][34+20*j]
        sign=(-1)**j
        x=sign*42*p+3*np.sin(6*p)
        y=p*(26-j)
        z=12*np.sin(p*(3+j))+(-1)**(j//2)*p*19
        add(c[0]+x,c[1]+y,c[2]+z,1.94,.94)
        b=curves[-1][0][72]
        add(b[0]+sign*p*13,b[1]+p*24,b[2]+6*np.sin(p*4),1.24,.82)
    masks=[];cams=[]
    for a in (-angle/2,angle/2):
        c=np.cos(np.deg2rad(a));s=np.sin(np.deg2rad(a))
        P=np.array([[1310,0,255.5],[0,1310,255.5],[0,0,1.]])@np.column_stack([np.array([[c,0,s],[0,1.,0],[-s,0,c]]),[0,0,412]])
        cams.append(P)
        m=np.zeros((512,512),'u1')
        for x,r in curves:
            pts=uv(P,x)
            radius=1310*r/(x@P[2,:3]+P[2,3])
            for point,size in zip(pts,radius):cv.circle(m,tuple(np.rint(point).astype(int)),int(round(size)),1,-1)
        masks.append(m>0)
    centers=np.vstack([x for x,r in curves]);rad=np.concatenate([r for x,r in curves])
    a=np.zeros((128,)*3,bool)
    delta=np.indices((9,)*3).reshape(3,-1).T-4
    for x,r in zip(centers,rad):
        g=np.rint(x+63.5).astype(int)+delta
        g=g[((g-63.5-x)**2).sum(1)<=r**2]
        a[tuple(g[:,::-1].T)]=1
    return dict(P=np.stack(cams),masks=np.stack(masks),center=np.zeros(3),size=n,truth=a)
def overlaps(a,b):
    return float(2*(a&b).sum()/(a.sum()+b.sum()))
def measure(x,truth):
    k=int(truth.sum())
    selected=np.zeros(x.size,bool)
    selected[np.argpartition(x.ravel(),-k)[-k:]]=1
    return dict(dice05=overlaps(x>=.05,truth),dice15=overlaps(x>=.15,truth),dice_equal_oracle=overlaps(selected.reshape(x.shape),truth),
                mass_ratio=float(x.sum()/k))
def run(model,data,seeds,specs,probe=False):
    n=model.n
    pitch=float(data['size'])/n
    size=192
    ratio=size/data['masks'].shape[-1]
    trans=np.array([[ratio,0,.5*ratio-.5],[0,ratio,.5*ratio-.5],[0,0,1]])
    P=data['P'];o=data['center']
    hull=visual(P,data['masks'],o,n,pitch)
    masks=[cv.resize(m.astype('f'),(size,size),interpolation=cv.INTER_AREA) for m in data['masks']]
    ray=Rays(trans@P,o,n,pitch,size)
    scores={};arrays={}
    if probe:
        scores['hull']=measure(hull,data['truth'])
        scores['adjoint']=ray.test()
    else:
        seg=model.segment(data['frames'])
        bg=model.segment(-data['frames'])
        for label,y in [('seg',seg),('inverse',bg)]:
            v=[cv.resize(m.astype('f'),(256,256),interpolation=cv.INTER_AREA)>=.5 for m in data['masks']]
            scores[label]=[overlaps(u>=.5,m) for u,m in zip(y,v)]
            arrays[label]=y.astype('f2')
    for seed in seeds:
        for mode,(start,weight,net) in specs.items():
            label=mode+'_'+str(seed)
            s=model.infer(hull,ray,masks,start,seed,weight,net)
            if probe:scores[label]=measure(s,data['truth'])
            else:arrays[label]=s.astype('f2')
    return arrays,scores
def main():
    core={'prior':(10,0.,True),'guided':(10,.03,True),'dc':(10,.03,False)}
    long={'deep':(20,.03,True)}
    synthetic='--phantom' in sys.argv
    seeds=[31,129]
    if '--light' in sys.argv:
        core={'guided':core['guided']};long={}
    folder=D/('diff_phantom' if synthetic else 'diff')
    folder.mkdir(exist_ok=True,parents=True)
    records={};specs={**core,**long}
    model=Author()
    pairs=read(D/'pairs/freeze.json') if not synthetic else {str(k):None for k in (28,55)}
    protocol=dict(weights=SHA,source=sha(__file__),engine=sha(Path(__file__).with_name('dc6_model.py')),seeds=seeds,spec=specs)
    f=folder/'protocol.json'
    if f.exists():assert read(f)==json.loads(json.dumps(protocol))
    else:write(f,protocol)
    for i,(k,h) in enumerate(pairs.items()):
        tic=time.perf_counter()
        target=folder/(k+'.npz')
        log=folder/(k+'.json')
        if log.exists():
            rec=read(log)
            assert rec['input']==h and (synthetic or rec['sha']==sha(target))
        else:
            if synthetic:data=synthetic_data(int(k))
            else:
                p=D/'pairs'/(k+'.npz')
                assert sha(p)==h
                with np.load(p,allow_pickle=False) as z:data={a:z[a] for a in ('P','masks','center','size','frames')}
            out,scores=run(model,data,seeds,specs,synthetic)
            if not synthetic:np.savez_compressed(target,**out)
            rec=dict(input=h,metrics=scores,sha=None if synthetic else sha(target))
            write(log,rec)
        records[k]=rec
        print('fit',i+1,round(time.perf_counter()-tic,1),'sec peak',T.cuda.max_memory_allocated()//2**20,flush=True)
    write(folder/'freeze.json',records)
synthetic_data=synthetic
if __name__=='__main__':main()
