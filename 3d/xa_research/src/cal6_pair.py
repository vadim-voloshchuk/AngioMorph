"""Adaptive centre prior, exact voxel silhouettes and label-free stress tests."""
from cal6_run import (np,OUT,BASE,SRC,score,baseline,project,shift_world,ARCH,ZipFile,
                      gc,sha,csvout,time,hashlib,peak,input_moments)
from cal6_repeat import offset,vox,scan
from cal6_cv import moments,ratio


def condition(PQ,uv):
    return ratio([moments(PQ,uv)])


def one(key):
    a,meta,x,ids=baseline(key)
    c,pair=key.split('_')
    h=a['held']
    PQ=[np.asarray(meta['cameras'][k],float) for k in pair]
    assert not h or h not in pair
    source=BASE/key/'guarded_rle.npz'
    assert sha(source)==meta['grid']['guarded']['sha256']
    with np.load(source,allow_pickle=False) as g:
        st=g['start'][g['keep']]
        en=g['stop'][g['keep']]
        s=int(g['side'])
        p=float(g['pitch'])
        o=g['center']
    with np.load(BASE/key/'guarded_largest.npz',allow_pickle=False) as z:
        n=len(z[pair[0]])
        assert np.array_equal(x,z['xyz'])
        if h:
            prev=z['pred'].astype('u1')
    with ZipFile(ARCH/(c+'.zip')) as z:
        def uv(q):
            return input_moments(z,c,pair,a['frames'],q,(n,n))
        frame,cycle=uv(ids)
        first=uv(ids[::2])[1]
        second=uv(ids[1::2])[1]
    strength=[condition(PQ,v) for v in (cycle,frame,first,second)]
    m=x.mean(0)
    d,df,da,db=[offset(PQ,m,k) for k in strength]
    lo=vox(st,s,p,o)-p*.5
    hi=vox(en,s,p,o)+p*.5
    center=np.average((lo+hi)*.5,axis=0,weights=en-st+1)
    dc=offset(PQ,center,strength[0])
    candidates={'nominal':np.zeros(3),'pair_only':d,'pair_volume':dc,
                'pair_frame':df,'even_bins':da,'odd_bins':db,'pair_reverse':-d}
    dense={'dense','dense_pair','dense_volume'}
    sparse_pred={}
    dense_pred={}
    rows={}
    full={}
    for code,delta in candidates.items():
        residual=np.stack([np.linalg.norm(project(shift_world(P,delta),x+delta)-project(P,x),axis=1) for P in PQ])
        assert residual.max()<1.e-8
        rows[code]=[float(residual.mean()),float(np.percentile(residual,95)),0.,float(np.linalg.norm(delta))]
        if h:
            H=np.asarray(meta['cameras'][h],float)
            sparse_pred[code]=project(H,x+delta)
        if code in ('nominal','pair_only','pair_volume'):
            tag={'nominal':'dense','pair_only':'dense_pair','pair_volume':'dense_volume'}[code]
            full[tag]=rows[code]
            if h:
                img=scan(H,n,lo+delta,hi+delta)
                if tag=='dense':
                    assert np.array_equal(prev,img)
                dense_pred[tag]=np.packbits(img)
    assert set(full)==dense
    if h:
        disp=project(H,m+d)[0]-project(H,m)[0]
        sparse_pred['pair_shift_only']=sparse_pred['nominal']+disp
        sparse_pred['pair_perspective_only']=sparse_pred['pair_only']-disp
    rows['pair_shift_only']=rows['pair_only']
    rows['pair_perspective_only']=rows['pair_only']
    return (h,n,sparse_pred),(h,n,dense_pred),rows,full


def main():
    sta=time.monotonic()
    sp,ds={},{}
    stats_sp,stats_ds=[],[]
    digest=hashlib.sha256()
    for path in sorted(SRC.glob('*/motion.npz')):
        key=path.parent.name
        a,b,r,s=one(key)
        stats_sp.append(r)
        stats_ds.append(s)
        if a[0]:
            sp[key]=a
            ds[key]=b
            for f in (a,b):
                for v in f[2].values():
                    v.setflags(write=False)
                    digest.update(v.tobytes())
        print('fit',len(stats_sp),peak(),round(time.monotonic()-sta,1),flush=True)
        gc.collect()
    assert len(sp)==len(ds)==15 and len(stats_sp)==16
    print('frozen',digest.hexdigest(),flush=True)
    a=score(sp,stats_sp)
    b=score(ds,stats_ds,True)
    csvout(OUT/'pair.csv',a+b)
    print('done',peak(),round(time.monotonic()-sta,1),flush=True)


if __name__=='__main__':
    main()

