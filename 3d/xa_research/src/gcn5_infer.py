"""Case-independent mesh generation, no control labels. Normalized tubular charts."""
from gcn5 import *
from zipfile import ZipFile
import cv2 as cv
cv.setNumThreads(1);cv.ocl.setUseOpenCL(False)
from gcn5_render import ROT,ARCH as ARC,paired_folds
H,M=100,60
MODE=['mesh','geometric','no_graph','gcn']
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def unit(x):return x/np.maximum(np.linalg.norm(x,axis=-1,keepdims=True),1e-10)
def faces():
    count=M
    n=(H+10)*M
    i=np.arange(n-count)
    j=i+1-(i%count==count-1)*count
    k=np.arange(count);h=(k+1)%count
    a=np.vstack([np.c_[i,j,j+count],np.c_[i,j+count,i+count],
                  np.c_[h,k,k*0+n],np.c_[n-count+k,n-count+h,k*0+n+1]]).astype('i4')
    assert a.max()==n+1 and len(a)==2*(n+2)-4
    return a
def resample(p,r):
    arc=np.r_[0,np.cumsum(np.linalg.norm(np.diff(p,axis=0),axis=-1))]
    a=np.linspace(0,arc[-1],H)
    x=np.stack([np.interp(a,arc,v) for v in p.T],axis=-1)
    rad=np.interp(a,arc,r)
    t=unit(np.gradient(x,axis=0))
    u=np.eye(3)[np.argmin(abs(t[0]))]
    axes=[]
    for d in t:
        u=u-d*(u@d)
        if np.linalg.norm(u)<1e-8:u=np.cross(d,np.eye(3)[np.argmin(abs(d))])
        u=unit(u);axes.append(u)
    axes=np.stack([axes,np.cross(t,axes),t],axis=1)
    return x,rad,axes
def chart(c,r,basis,mask,P):
    cam=c@P[:,:3].T+P[:,3]
    assert cam[:,2].min()>0
    q=cam[:,:2]/cam[:,2:]
    jac=(P[None,:2,:3]-q[:,:,None]*P[None,2:3,:3])/cam[:,2:,None]
    tangent=unit(np.einsum('ijk,ik->ij',jac,basis[:,2]))
    perpendicular=np.c_[-tangent[:,1],tangent[:,0]]
    normal=unit(np.einsum('ij,ijk->ik',perpendicular,jac))
    U=np.einsum('ijk,ik->ij',basis[:,:2],normal)
    pos=c[:,None]+(r[:,None]*AX)[:,:,None]*normal[:,None]
    v=pos@P[:,:3].T+P[:,3]
    xy=(v[:,:,:2]/v[:,:,2:]).astype('f')
    img=cv.remap(mask,xy,None,cv.INTER_LINEAR,borderMode=cv.BORDER_CONSTANT).astype('f')/255.
    return img,U.astype('f')
def padded(surface,basis):
    # Continuous rounded caps for projection only. No links between fragments.
    rings=[]
    poles=[]
    for k,sign in [(0,-1),(-1,1)]:
        c=surface[k].mean(0)
        vec=surface[k]-c
        pole=sign*np.mean(np.linalg.norm(vec,axis=-1))*basis[k,2]
        theta=np.arange(1,6)*np.pi/12
        end=np.array([c+np.sin(a)*pole+np.cos(a)*vec for a in theta])
        rings.append(end[::-1] if sign<0 else end)
        poles.append(c+pole)
    return np.vstack([v.reshape(-1,3) for v in [rings[0],surface,rings[1]]]+[poles]).astype('f')
def physical(x,r,basis,pred):
    return x[:,None]+r[:,None,None]*(pred@basis)
def offsets(net,image,U):
    pack=fields(image,U,M)
    base=pack[-1].numpy().copy();base[:,:,2]=0
    geo=base.copy();geo[:,:,:2]+=pack[2][:,:,:2].numpy()
    return {'mesh':base,'geometric':geo,
            'no_graph':base+net(pack,False).numpy(),'gcn':base+net(pack,True).numpy()}
def synthetic(net):
    results=[]
    for stress in (False,True):
        acc={}
        for seed in range(6001,6025):
            image,u,truth,clean=sample(seed,H,M,stress)
            for k,v in offsets(net,image,u).items():
                error=np.linalg.norm(v-truth,axis=-1)
                ring_err=np.linalg.norm(v.mean(1)-truth.mean(1),axis=-1)
                z=(v[None,...,:2]*u[:,:,None,:]).sum(-1)
                sil=(z.min(-1,keepdims=True)<AX)&(z.max(-1,keepdims=True)>AX)
                truth2=clean>=.5
                d=2*(sil&truth2).sum()/(sil.sum()+truth2.sum())
                acc.setdefault(k,[]).append([error.mean(),np.percentile(error,95),ring_err.mean(),d])
        for k,a in acc.items():
            vals=np.mean(a,axis=0)
            results.append(dict(stress=stress,method=k,n=len(a),mae=vals[0],p95=vals[1],center=vals[2],dice=vals[3],
                wins=int(sum(v[0]<w[0] for v,w in zip(a,acc['mesh'])))))
    out('synthetic.json',results)
    for r in results:print(r['stress'],r['method'],round(r['mae'],4),r['wins'],flush=True)
def predict(net,q):
    name=q['case']+'_'+q['pair'];src=ROT/'pred'/name
    assert sha(src/'fit.json')==read(ROT/'freeze.json')[name]
    fit=read(src/'fit.json');r=fit['models']['epigate']
    assert fit['fit_views']==list(q['pair']) and q['held'] not in q['pair']
    assert sha(src/'epigate.npz')==r['sha256']
    with np.load(src/'epigate.npz',allow_pickle=False) as d:
        x=d['xyz'];radii=d['radii'];indices=d['offsets']
    cams=[];ms=[]
    with ZipFile(ARC/(q['case']+'.zip')) as z:
        for k,i in zip(q['pair'],r['frames']):
            assert k!=q['held']
            ms.append(cv.imdecode(np.frombuffer(z.read(q['case']+'/'+k+'/masks/frame_%04d.png'%i),'u1'),0))
            assert ms[-1].max()==255
            cams.append(np.asarray(fit['cameras'][k]))
    dst=OUT/'pred'/name;dst.mkdir(parents=True,exist_ok=True)
    file=dst/'frozen.json'
    if file.exists():
        rec=read(file)
        for k in MODE:assert sha(dst/(k+'.npy'))==rec[k]
        return sha(file)
    stores={k:np.lib.format.open_memmap(dst/(k+'.npy'),mode='w+',dtype='f',shape=(len(indices)-1,(H+10)*M+2,3)) for k in MODE}
    stats=[]
    for idx,(i,j) in enumerate(zip(indices,indices[1:])):
        p=x[i:j];a=radii[i:j]
        c,rad,basis=resample(p,a)
        profiles=[chart(c,rad,basis,m,P) for m,P in zip(ms,cams)]
        image,U=map(np.stack,zip(*profiles))
        res=offsets(net,image,U)
        for k,v in res.items():
            body=physical(c,rad,basis,v)
            mesh=padded(body,basis)
            assert np.isfinite(mesh).all()
            stores[k][idx]=mesh
        stats.append(float(np.mean(np.linalg.norm((res['gcn']-res['mesh'])*rad[:,None,None],axis=-1))))
    for item in stores.values():item.flush()
    del item,stores
    rec={k:sha(dst/(k+'.npy')) for k in MODE}
    rec.update(source=r['sha256'],protocol=sha(OUT/'protocol.json'),fragments=len(stats),mean_motion=float(np.mean(stats)))
    file.write_text(json.dumps(rec,indent=2),encoding='utf-8')
    return sha(file)
@T.inference_mode()
def main():
    start=time.monotonic();net=load()
    modes=list(MODE)
    spec=dict(code=sha(Path(__file__)),net=sha(Path(__file__).with_name('gcn5.py')),weights=sha(OUT/'trained.npz'),
              base=sha(ROT/'freeze.json'),modes=modes,rings=H,angular=M,retrospective=True,
              criterion='median over previously locked 75%-area frames, average over 15 folds, 5 study clusters')
    if (OUT/'protocol.json').exists():assert spec==read(OUT/'protocol.json')
    else:out('protocol.json',spec)
    np.save(OUT/'faces.npy',faces())
    synthetic(net)
    print('synthetic',round(time.monotonic()-start,1),peak(),flush=True)
    records={}
    for i,q in enumerate(paired_folds()):
        records[q['case']+'_'+q['pair']]=predict(net,q)
        print(i+1,round(time.monotonic()-start,1),peak(),flush=True)
        if peak() and peak()>435:raise MemoryError('budget')
    assert len(records)==15
    out('freeze.json',records)
    out('runtime.json',dict(peak=peak(),seconds=round(time.monotonic()-start,2)))
if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--synthetic',action='store_true',help='Evaluate a locally trained model on phantoms only.')
    if parser.parse_args().synthetic:
        with T.inference_mode():synthetic(load())
    else:main()

