"""Two-view protection of small supported axes, before any held-view scoring."""
import time
from pathlib import Path
import numpy as np
from scipy import ndimage as ndi
from skimage.morphology import skeletonize
import cv2 as cv
from dc6_select import D,sha,read,write,sample_weights,displacement
cv.setNumThreads(1)
cv.ocl.setUseOpenCL(False)
OUT=D.parent/'seven'
SEEDS=(31,129)
MODES=('resample','paired_thin','axis_share','exchange')


def axis_geometry(m,p,xyz):
    n=len(m)
    axis=skeletonize(np.array(m,bool,order='C'))
    y,x=np.nonzero(axis)
    ridges=np.zeros_like(m,'i')
    ridges[y,x]=np.arange(len(x))
    nearest=ndi.distance_transform_edt(~axis,return_distances=False,return_indices=True)
    label=ridges[tuple(nearest)]
    r=(ndi.distance_transform_edt(m)[y,x]-.5).clip(.5)
    pts=np.column_stack([x,y])
    # Gaussian-weighted local tangent from the second moment of axis offsets.
    offsets=np.indices((17,17)).reshape(2,-1).T-8
    u=pts[:,None,:]+offsets
    ok=(u>=0).all(-1)&(u<n).all(-1)
    u=u.clip(0,n-1)
    w=(ok&axis[u[:,:,1],u[:,:,0]])*np.exp(-.5*np.square(offsets).sum(1)/(3*n/512)**2)
    a,b=offsets.T
    xx,xy,yy=(w@np.stack([a*a,a*b,b*b],axis=1)).T
    theta=.5*np.arctan2(2*xy,xx-yy)
    coh=np.hypot(xx-yy,2*xy)/(xx+yy+1.e-6)
    normal=np.stack([-np.sin(theta),np.cos(theta)],1)
    # Backproject the observed tangent line to the plane through the source.
    plane=normal@p[:2,:3]-np.sum(normal*pts,1)[:,None]*p[2,:3]
    scale=np.linalg.norm(plane,axis=1).clip(1.e-9)
    plane=(plane/scale[:,None]).astype('f')
    z=xyz@p[:,:3].T+p[:,3]
    assert z[:,2].min()>0
    q=z[:,:2]/z[:,2:]
    uv=np.floor(q+.5).astype('i').clip(0,n-1)
    i=label[uv[:,1],uv[:,0]]
    dev=np.linalg.norm(q-pts[i],axis=1)/(r[i]+.65)
    native=(r[i]*512/n).astype('f')
    # One detector pixel along the normal corresponds to depth / |plane| u.
    radius=(r[i]*z[:,2]/scale[i]).astype('f')
    def raster(v):return np.floor((v+.5)*(512/n)).astype('i').clip(0,511)
    return dict(i=i,plane=plane,q=raster(q),s=raster(pts),r=radius,native=native,
                fit=((.15+.85*coh[i])*np.exp(-1.6*dev**2)).astype('f'))


def norm(x):
    return x/max(1.e-8,float(x.mean()))


def priorities(pair):
    a,b=pair
    dot=np.einsum('ij,ij->i',a['plane'][a['i']],b['plane'][b['i']])
    conditioning=np.sqrt((1-dot*dot).clip(0,1))
    ratio=np.log(a['r']/b['r'])
    match=np.exp(-.5*(ratio/.68)**2)*(.2+.8*conditioning)
    fit=np.sqrt(a['fit']*b['fit'])*match
    r=np.sqrt(a['native']*b['native'])
    small=1/(1+(r/2.5)**2)
    fav=fit*small
    # Soft budget per distinct projected station. Geometric pooling avoids
    # giving an unlimited award for a sparse pixel in just one projection.
    share=[]
    for g in pair:
        i=g['i']
        mass=np.bincount(i,weights=.08+fit)[i]
        share.append((.08+fit)/(mass+2))
    reserve=np.sqrt(share[0]*share[1])*(.45+small)
    return fav,.88+.12*norm(fav),.88+.12*norm(reserve)


def exchange(pair,fav,base):
    # Candidate must be absent near a thin station in at least one source.
    # Donors are redundant in both sources. Cap all changes at 4 percent.
    gain=[]
    rho=[]
    for g in pair:
        x,y=g['q'][base].T
        image=np.zeros((512,512),'f')
        np.add.at(image,(y,x),1.)
        rho.append(ndi.gaussian_filter(image,1.35)[y,x])
        d=cv.distanceTransform((image==0).astype('u1'),cv.DIST_L2,cv.DIST_MASK_PRECISE)
        sx,sy=g['s'].T
        gain.append(np.clip((d[sy,sx][g['i']]-1.5)/2.,0,1))
    merit=fav*(gain[0]+gain[1])
    merit[base]=0
    cand=np.flatnonzero(merit>.015)
    cand=cand[np.argsort(-merit[cand],kind='stable')[:24000]]
    protected=np.zeros((2,512,512),bool)
    add=[]
    for j in cand:
        fresh=[]
        for k,g in enumerate(pair):
            x,y=g['q'][j]
            if gain[k][j]>0 and not protected[k,y,x]:
                fresh.append((k,x,y))
        if not fresh:continue
        add.append(j)
        for k,x,y in fresh:
            protected[k,max(0,y-2):y+3,max(0,x-2):x+3]=True
        if len(add)==280:break
    donor=np.minimum(*rho)/(1+2*fav[base])
    result=base.copy()
    result[np.argsort(-donor,kind='stable')[:len(add)]]=add
    assert len(np.unique(result))==7000
    return result,len(add)


def run():
    roots={s:OUT/('radius'+str(s)) for s in SEEDS}
    records={s:{} for s in SEEDS}
    src=D/'pairs'
    hashes=read(src/'freeze.json')
    var=read(D/'variance.json')
    protocol=dict(seeds=SEEDS,methods=MODES,code=sha(__file__),source=sha(src/'freeze.json'),
                  variance=sha(D/'variance.json'),mix=.12,max_exchange=280,points=7000)
    assert len(hashes)==16 and set(hashes)==set(var)
    for r in roots.values():
        r.mkdir(exist_ok=True,parents=True)
        assert not (r/'freeze.json').exists()
        write(r/'protocol.json',protocol)
    tic=time.perf_counter()
    for c,(key,h) in enumerate(hashes.items()):
        p=src/(key+'.npz')
        assert sha(p)==h
        with np.load(p,allow_pickle=False) as data:
            v={k:data[k] for k in ('P','masks','x')}
            xyz=data['xyz'][data['ismain']].astype(float)
        assert len(v['P'])==len(v['masks'])==2
        delta=displacement(v,var[key])
        x=v['x'].astype(float)
        pair=[axis_geometry(m,p,xyz) for m,p in zip(v['masks'],v['P'])]
        fav,w1,w2=priorities(pair)
        ids=np.arange(len(xyz))
        for seed,root in roots.items():
            base=sample_weights(ids,np.ones(len(ids)),seed)
            alt,num=exchange(pair,fav,base)
            choices=[base,sample_weights(ids,w1,seed),sample_weights(ids,w2,seed),alt]
            fields={}
            for name,idx in zip(MODES,choices):
                d=(xyz[idx]+delta-x).astype('f')
                assert np.isfinite(d).all()
                fields[name]=np.broadcast_to(d,(12,7000,3))
            target=root/(key+'.npz')
            np.savez_compressed(target,**fields)
            records[seed][key]=dict(sha=sha(target),methods=MODES,exchange=num,input=h)
        del xyz,v,pair,fav,w1,w2
        print('pairs',c+1,round(time.perf_counter()-tic,1),flush=True)
    for s,root in roots.items():
        write(root/'freeze.json',records[s])
    both={str(s):sha(r/'freeze.json') for s,r in roots.items()}
    for root in roots.values():write(root/'both.json',both)
    print('both seeds frozen',flush=True)


if __name__=='__main__':
    run()
