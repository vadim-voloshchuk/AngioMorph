"""Fixed paired transfers with conditional and generative 3-D models."""
from xra6_fit import (T,cv,np,ndi,backprojection,detect,cloud,coords,world,read,sha,write,displacement,sample_weights,project,D,Path)
import time,sys,csv,os,importlib
dst=D.parent/'seven'
seeds=(31,129)
def relative_depth(v,xyz):
    a=[]
    for p,m in zip(v['P'],v['masks']):
        image=m.astype('u1')
        dt=cv.distanceTransform(image,cv.DIST_L2,cv.DIST_MASK_PRECISE)
        mx=ndi.maximum_filter(dt,size=9)
        frac=dt/np.maximum(mx,1)
        xy=project(p,xyz)
        a.append(ndi.map_coordinates(frac,xy[:,::-1].T,order=1,mode='grid-constant',prefilter=False))
    s=np.minimum(*a)
    return .25+.75*s/max(.01,s.mean())
def fieldweights(grid,score):
    p=ndi.map_coordinates(score,grid,order=1,mode='grid-constant')
    return .14+.86*np.minimum(4,p/max(1e-8,p.mean()))
def model(name):
    if name not in ('gan','diff','unet'):raise ValueError(name)
    return importlib.import_module({'gan':'xra7_gan','diff':'xra7_diff','unet':'xra6_model'}[name])
def getscore(net,name,bp,masks,seed,device):
    if name=='diff':
        images=[T.tensor(m[::-1].T.copy(),device=device,dtype=T.float32)[None,None] for m in masks]
        pred=net(bp.to(device),*images,seed=seed)
    else:
        pred=net(bp.to(device))
    assert pred.shape==(1,1,60,60,60) and T.isfinite(pred).all()
    score=pred[0,0].float().cpu().numpy()
    if name=='diff':
        score=(score-score.min())/max(1e-8,float(np.ptp(score)))
    assert score.min()>=0 and score.max()<=1
    return score
def phantom(net,name,device,root):
    from dc6_fit import synthetic
    from skimage.morphology import skeletonize
    rows=[]
    # Only the camera basis changes. Maps XA world (x,y,z) to the phantom
    # (horizontal, down, depth)=(x,-z,-y). Network input then has (x,depth,up).
    change=np.eye(4);change[:3,:3]=np.array([[1,0,0],[0,0,-1],[0,-1,0]])
    for angle in [28,55]:
        v=synthetic(angle)
        v['P']=v['P']@change
        ref=v['truth'].transpose(2,1,0).copy()
        target=skeletonize(ref).astype(bool)
        points=(np.indices((128,)*3).reshape(3,-1).T-63.5)@change[:3,:3]
        grid=coords(points,60,np.zeros(3),128.).T
        a=backprojection(v,np.zeros(3),128.)
        for seed in seeds if name=='diff' else seeds[:1]:
            y=getscore(net,name,a,v['masks'],seed,device)
            for tag,sc in [('control',a[0,0].numpy()),(name,y)]:
                for q,k in [(.995,5),(.99,10)]:
                    m=detect(sc,q,k)
                    h=ndi.map_coordinates(m.astype('u1'),grid,order=0,mode='grid-constant').reshape(ref.shape)>0
                    rows.append(dict(angle=angle,seed=seed,model=tag,quantile=q,neighbors=k,bins=int(m.sum()),
                         dice=2.*(ref&h).sum()/(ref.sum()+h.sum()),axis_recall=h[target].mean()))
            print('phantom',angle,seed,round(rows[-2]['dice'],6),flush=True)
    with (root/'phantom.csv').open('w',encoding='utf8',newline='') as h:
        w=csv.DictWriter(h,fieldnames=rows[0]);w.writeheader();w.writerows(rows)

def make(v,d,seed,y):
    x=v['x'].astype(float);xyz=v['xyz'][v['ismain']].astype(float)
    o=v['center'];size=float(v['size'])
    grid=coords(xyz,60,o,size).T
    w=fieldweights(grid,y)
    r=relative_depth(v,xyz)
    def add(a):
        return np.broadcast_to((a+d-x).astype('f'),(12,7000,3))
    def direct(q,n):
        m=detect(y,q,n)
        if not m.any():raise RuntimeError('No occupied voxels, use an explicit empty render')
        return add(cloud(m,o,size,seed))
    def draw(weight):return add(sample_weights(xyz,weight,seed))
    return dict(central=add(x),resample=draw(np.ones_like(w)),direct=direct(.995,5),wide=direct(.99,10),
        weighted=draw(w),radius=draw(r),soft=draw(np.sqrt(w*r)),mild=draw(.75+.25*w))
def main(name):
    root=dst/name
    root.mkdir(exist_ok=True,parents=True)
    folders={s:dst/(name+str(s)) for s in seeds}
    for path in folders.values():path.mkdir(exist_ok=True,parents=True)
    mod=model(name)
    pairs=read(D/'pairs/freeze.json');lams=read(D/'variance.json')
    config=dict(implementation=sha(__file__),network=sha(mod.__file__),pair_sha=sha(D/'pairs/freeze.json'),
        geometry=sha(Path(__file__).with_name('xra6_fit.py')),variance=sha(D/'variance.json'),seeds=list(seeds),name=name)
    cfg=root/'protocol.json'
    if cfg.exists():assert config==read(cfg)
    else:write(cfg,config)
    device='cpu' if '--cpu' in sys.argv else 'cuda'
    net=mod.load(device=device)
    rec={s:{} for s in seeds}
    with T.inference_mode():
        phantom(net,name,device,root)
        if '--phantom' in sys.argv:return
        for num,(key,h) in enumerate(pairs.items()):
            start=time.monotonic()
            record=root/(key+'.json')
            if record.exists():
                for s in seeds:
                    item=read(record)[str(s)]
                    assert sha(folders[s]/(key+'.npz'))==item['sha']
                    rec[s][key]=item
                continue
            p=D/'pairs'/(key+'.npz');assert sha(p)==h
            with np.load(p,allow_pickle=False) as z:v=dict(z)
            d=displacement(v,lams[key])
            bp=backprojection(v,v['center'],float(v['size']))
            scores={};agreement={}
            for s in seeds:
                if name=='diff' or s==seeds[0]:y=getscore(net,name,bp,v['masks'],s,device)
                if name=='unet':
                    repeat=getscore(net,name,bp,v['masks'],s,device)
                    assert np.allclose(y,repeat,atol=2e-6,rtol=1.e-5)
                agreement[s]={}
                scores[str(s)]=y
                fields=make(v,d,s,y)
                with np.load(D/('xra'+str(s))/(key+'.npz'),allow_pickle=False) as z:
                    for m in ('central','resample'):assert np.array_equal(fields[m],z[m])
                    if name=='unet':
                        for j,k in [('direct','fit'),('wide','wide'),('weighted','unet_prior')]:
                            # Separate quantile support changes from sensitivity of systematic
                            # PPS to small score perturbations across two different GPU runs.
                            old=z[k][0];now=fields[j][0]
                            exact=np.all(old==now,axis=1).mean()
                            from scipy.spatial import cKDTree
                            near=float((cKDTree(old+v['x'].astype(float)).query(now+v['x'].astype(float))[0]<=.01).mean())
                            agreement[s][j]=[float(exact),near]
                            print('repeat',j,round(float(exact),6),round(near,6),flush=True)
                out=folders[s]/(key+'.npz')
                np.savez_compressed(out,**fields)
                rec[s][key]=dict(sha=sha(out),methods=list(fields),d=d.tolist(),agreement=agreement[s])
            np.savez_compressed(root/(key+'.npz'),**scores)
            write(record,{str(s):rec[s][key] for s in seeds})
            print(name,num+1,round(time.monotonic()-start,1),round(T.cuda.max_memory_allocated()/2**20),flush=True)
    for s,path in folders.items():
        assert len(rec[s])==16
        write(path/'freeze.json',rec[s])
if __name__=='__main__':main(sys.argv[1])
