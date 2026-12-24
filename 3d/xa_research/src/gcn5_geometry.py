"""Aggregate footprint and radial change diagnostics. No clinical frames are read."""
from gcn5_render import OUT,sha,read,save,np,peak
import csv
def topology():
    faces=np.load(OUT/'faces.npy',allow_pickle=False)
    n=6602
    e=np.vstack([faces[:,[0,1]],faces[:,[1,2]],faces[:,[2,0]]])
    a,b=e.T
    assert np.array_equal(np.sort(a*n+b),np.sort(b*n+a))
    assert np.unique(a*n+b).size==len(a)
    assert n-len(a)//2+len(faces)==2
def run(path):
    render=read(path/'render_freeze.json')
    modes=read(path/'protocol.json')['modes']+['safe']
    aggregate={k:[] for k in modes}
    for name,val in render.items():
        d=path/'pred'/name
        assert sha(d/'render.json')==val
        assert sha(d/'projections.npz')==read(d/'render.json')['sha']
        with np.load(d/'projections.npz',allow_pickle=False) as g:
            projected={k:g[k].sum() for k in modes}
        for k in modes:
            verts=np.load(d/(k+'.npy'),allow_pickle=False,mmap_mode='r')
            shape=verts.shape
            assert shape[1:]==(6602,3) and np.isfinite(verts).all()
            rings=verts[:,300:6300].reshape(len(verts),100,60,3)
            center=rings.mean(axis=2)
            radius=np.linalg.norm(rings-center[:,:,None,:],axis=-1).mean(axis=-1)
            if k=='mesh':
                b_center=center;b_radius=radius
            dist=np.linalg.norm(center-b_center,axis=-1)
            aggregate[k].append(dict(mean_center_u=dist.mean(),mean_radius_u=radius.mean(),
                 radius_ratio=radius.mean()/b_radius.mean(),radius_ratio_median=np.median(radius/b_radius),
                 projected_area_ratio=projected[k]/projected['mesh']))
    out=[]
    for k,data in aggregate.items():
        out.append(dict(model=k,folds=len(data),**{m:float(np.mean([v[m] for v in data])) for m in data[0]},
                    larger_count=int(sum(v['projected_area_ratio']>1 for v in data))))
    with (path/'geometry.csv').open('w',encoding='utf-8-sig',newline='') as f:
        wr=csv.DictWriter(f,fieldnames=out[0]);wr.writeheader();wr.writerows(out)
    print('Topology passed. Aggregate radial and area ratios')
    for r in out:print(r['model'],round(r['radius_ratio'],4),round(r['projected_area_ratio'],4),round(r['mean_center_u'],4),r['larger_count'])
if __name__=='__main__':
    topology()
    run(OUT)
    if (OUT/'seed2/render_freeze.json').exists():run(OUT/'seed2')

