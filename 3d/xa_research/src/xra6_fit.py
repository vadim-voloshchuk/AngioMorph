"""Adapt the XRA-Diff repository's U-Net baseline to frozen XA cameras.
No ODL dependency. Backprojection is voxel-driven with bilinear detector samples.
"""
from dc6_select import D,read,sha,write,displacement,sample_weights,project
from pathlib import Path
import cv2 as cv
import torch as T
import numpy as np
from scipy import ndimage as ndi
import sys,time
cv.setNumThreads(1)
T.set_num_threads(1)
S=np.array([1.,-1.,1.])
def world(ijk,n,o,width):
    return o+S*((np.asarray(ijk)+.5)/n-.5)*width
def coords(x,n,o,width):
    return n*((x-o)*S/width+.5)-.5
def backprojection(v,center,width):
    side=128
    idx=np.indices((8,side,side)).reshape(3,-1).T
    out=[]
    for i in range(0,side,8):
        pts=world(idx+[i,0,0],side,center,width)
        rays=[]
        for P,m in zip(v['P'],v['masks']):
            xy=project(P,pts)
            w=pts@P[2,:3]+P[2,3]
            val=ndi.map_coordinates(m.astype('f'),xy[:,::-1].T,order=1,mode='grid-constant',prefilter=False)
            rays.append(val*(P[2,3]/w)**2)
        out.append(np.minimum(*rays))
    a=np.concatenate(out).reshape((side,)*3).astype('f')
    a=(a-a.min())/(a.max()-a.min()+1.e-8)
    ten=T.as_tensor(a)[None,None]
    return T.nn.functional.interpolate(ten,size=60,mode='trilinear',align_corners=False)
def detect(vol,q=.995,neighbors=5):
    m=vol>np.quantile(vol,q)
    votes=ndi.convolve(m.astype('u1'),np.ones((3,)*3,'u1'),mode='constant')-m
    return m&(votes>=neighbors)
def cloud(m,o,width,seed):
    a=np.argwhere(m)
    if len(a)==0:raise ValueError('No occupied voxels, direct surface undefined')
    gen=np.random.default_rng(seed)
    choose=np.floor((np.arange(7000)+gen.random())*(len(a)/7000)).astype(int)
    # A homogeneous conditional volume in each bin, with no view-specific tuning.
    return world(a[choose]+gen.uniform(-.5,.5,(7000,3)),60,o,width)
def test():
    g=np.array([[0,1,2],[5,11,30],[48,30,59]])
    o=np.array([1.,3.,5.])
    assert np.allclose(g,coords(world(g,60,o,144.),60,o,144.))
    assert world(g,60,o,144.)[1,1]>o[1]
    a=np.zeros((60,)*3,'f');a[9:15,10:22,26:33]=.9;a[0,0,0]=1.
    m=detect(a)
    assert m.sum()==504 and not m[0,0,0]
    x=cloud(m,o,144.,31)
    assert len(np.unique(x,axis=0))==7000
    assert m[tuple(np.round(coords(x,60,o,144.)).astype(int).T)].all()
def probe(net,device):
    from dc6_fit import synthetic
    from skimage.morphology import skeletonize
    import csv
    rows=[]
    for angle in [28,55]:
        v=synthetic(angle)
        ref=v['truth'].transpose(2,1,0)
        points=np.indices((128,)*3).reshape(3,-1).T-63.5
        target=skeletonize(ref.copy()).astype(bool)
        for width in (102.4,128.):
            a=backprojection(v,np.zeros(3),width)
            prob=net(a.to(device)).cpu().numpy()[0,0]
            tests=[('input',a.numpy()[0,0]),('unet',prob)]
            grid=coords(points,60,np.zeros(3),width).T
            for tag,vv in tests:
                for q,k in [(.995,5),(.99,10)]:
                    m=detect(vv,q,k)
                    h=ndi.map_coordinates(m.astype('u1'),grid,order=0,mode='grid-constant').reshape(ref.shape)>0
                    rows.append(dict(angle=angle,width=width,model=tag,quantile=q,neighbors=k,bins=int(m.sum()),
                         dice=2.*(ref&h).sum()/(ref.sum()+h.sum()),axis_recall=h[target].mean()))
    with (D/'xra/phantom.csv').open('w',encoding='utf8',newline='') as h:
        w=csv.DictWriter(h,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
def main():
    test()
    if '--test' in sys.argv:return
    import xra6_model
    device='cpu' if '--cpu' in sys.argv else 'cuda'
    net=xra6_model.load(device=device)
    pairs=read(D/'pairs/freeze.json')
    lams=read(D/'variance.json')
    roots={s:D/('xra'+str(s)) for s in (31,129)}
    for dest in [*roots.values(),D/'xra']:dest.mkdir(exist_ok=True,parents=True)
    rec={s:{} for s in roots}
    config=dict(geometry=sha(__file__),network=sha(xra6_model.__file__),pair_sha=sha(D/'pairs/freeze.json'),variance=sha(D/'variance.json'))
    cfg=D/'xra/protocol.json'
    if cfg.exists():assert config==read(cfg)
    else:write(cfg,config)
    with T.inference_mode():
        probe(net,device)
        print('phantom done',flush=True)
        for num,(key,h) in enumerate(pairs.items()):
            p=D/'pairs'/(key+'.npz');assert sha(p)==h
            with np.load(p,allow_pickle=False) as z:v=dict(z)
            d=displacement(v,lams[key]);x=v['x'].astype(float);xyz=v['xyz'][v['ismain']].astype(float)
            fields={s:{} for s in roots}
            def add(name,a):
                return np.broadcast_to((a+d-x).astype('f'),(12,7000,3))
            for s in roots:fields[s]['central']=add('central',x)
            diag={}
            for tag,o,width in [('native',np.zeros(3),102.4),('fit',v['center'],float(v['size']))]:
                a=backprojection(v,o,width)
                pred=net(a.to(device))
                assert pred.shape==a.shape and T.isfinite(pred).all()
                prob=pred.cpu().numpy()[0,0]
                assert 0<=prob.min() and prob.max()<=1
                m=detect(prob)
                diag[tag]=dict(bins=int(m.sum()),inside=float(((np.abs(x-o)<=width*.5).all(1)).mean()))
                for s in roots:fields[s][tag]=add(tag,cloud(m,o,width,s))
                if tag=='fit':
                    for label,img,q,k in [('bp',a.numpy()[0,0],.995,5),('wide',prob,.99,10)]:
                        occupied=detect(img,q,k)
                        for s in roots:fields[s][label]=add(label,cloud(occupied,o,width,s))
                    grid=coords(xyz,60,o,width).T
                    prior=ndi.map_coordinates(prob,grid,order=1,mode='grid-constant')
                    w=.14+.86*np.minimum(4,prior/max(1e-8,prior.mean()))
                    for s in roots:
                        fields[s]['resample']=add('resample',sample_weights(xyz,np.ones_like(w),s))
                        fields[s]['unet_prior']=add('unet_prior',sample_weights(xyz,w,s))
            for s,root in roots.items():
                target=root/(key+'.npz')
                np.savez_compressed(target,**fields[s])
                rec[s][key]=dict(sha=sha(target),methods=list(fields[s]),diag=diag)
            print('locked',num+1,flush=True)
    for s,root in roots.items():
        assert len(rec[s])==16
        write(root/'freeze.json',rec[s])
if __name__=='__main__':main()
