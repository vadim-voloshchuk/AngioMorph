from core import *
import subvox as sv
D=R.parent/'research/out/level'
def run(c):
    dest=D/(c+'.npz');log=dest.with_suffix('.json')
    if log.exists():return read(log)
    f=read(OUT/'fusion'/c/'fit.json')
    phase=f['phases'][0];cams=arraydict(phase['cameras'][f['selected']])
    field=load(OUT/('recenter' if c==('C%02d'%4) else 'extended')/c/'main.npz')
    o=field['center'];n=int(field['side']);s=float(field['pitch']);truth=field['ids']
    with ZipFile(ARCH/(c+'.zip')) as z:
        masks={k:rot.mask(z,c,k,i) for k,i in phase['frames'].items()}
    margin=max(sv.displacement_bound(P,o,n*s,s).max() for P in cams.values())
    assert margin<1.
    coarse={k:cv.dilate(m.astype('u1'),np.ones((3,3),'u1')) for k,m in masks.items()}
    ids,stat=carve2(cams,{k:coarse[k] for k in phase['pair']},o,n,s)
    h=phase['third']
    if h:
        T=np.eye(4);T[:3,:3]*=s*n/120.;T[:3,3]=o
        keep=np.empty(len(ids),bool)
        for i in range(0,len(ids),100000):
            keep[i:i+100000]=carve._cpu([cams[h]@T],[coarse[h]],ids[i:i+100000],n)
        ids=ids[keep]
    bits=sv.children(ids,n,o,s,[cams[k] for k in masks],list(masks.values()))
    scores=sv.metrics(ids,bits,truth)
    keep=bits!=0
    np.savez_compressed(dest,parents=ids[keep],bits=bits[keep],side=n,pitch=s,center=o)
    info=dict(case=c,margin=margin,original=len(truth),cpu_check=stat.get('cpu_checked_voxels',0),gpu=stat.get('gpu','CPU'),**scores)
    dump(log,info);return info
if __name__=='__main__':
    D.mkdir(parents=True,exist_ok=True)
    print('synthetic',sv.test(),flush=True)
    data=[]
    for i in range(6):
        r=run('C%02d'%(i+1));data.append(r)
        print(r['case'],r['child_count'],round(r['volume_ratio'],5),round(r['dice_hard'],4),rot.peak_mb(),flush=True)
        gc.collect()
    rot.writecsv(D/'summary.csv',data)
