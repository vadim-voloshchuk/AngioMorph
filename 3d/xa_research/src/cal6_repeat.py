"""Additional controls for the common positioning prior, with exact box projections."""
from cal6_run import (np,cv,OUT,BASE,SRC,score,baseline,posterior,project,shift_world,
                      gc,sha,csvout,time,hashlib,peak)
from itertools import product,combinations

BITS=np.array(list(product([0,1],repeat=3)),bool)
A,B=np.array([(i,j) for i,j in combinations(range(8),2) if (i^j) in (1,2,4)]).T


def vox(ids,side,pitch,o):
    ijk=np.column_stack([ids%side,ids//side%side,ids//(side*side)])
    return o+(ijk+.5-side*.5)*pitch


def scan(P,n,lo,hi):
    """Integer pixel centres inside the perspective projection of any AABB."""
    raster=np.zeros((n,n+1),'i4')
    for s in range(0,len(lo),3072):
        boxes=np.where(BITS[None],hi[s:s+3072,None],lo[s:s+3072,None])
        v=project(P,boxes.reshape(-1,3)).reshape(len(boxes),8,2)
        beg=np.ceil(v[:,:,1].min(1)).astype(int).clip(0,n)
        end=(np.floor(v[:,:,1].max(1)).astype(int)+1).clip(0,n)
        count=end-beg
        if not np.any(count):
            continue
        tree=np.repeat(np.arange(len(count)),count)
        row=np.arange(len(tree))+np.repeat(end-count.cumsum(),count)
        line=row[:,None]
        ai=v[tree[:,None],A[None]]
        bi=v[tree[:,None],B[None]]
        y0,y1=ai[:,:,1],bi[:,:,1]
        on=(line>=np.minimum(y0,y1))&(line<=np.maximum(y0,y1))
        x=ai[:,:,0]+(line-y0)/np.where(y0==y1,1.,y1-y0)*(bi[:,:,0]-ai[:,:,0])
        left=np.ceil(np.where(on,x,np.inf).min(1)).clip(0,n).astype(int)
        right=(np.floor(np.where(on,x,-np.inf).max(1))+1).clip(0,n).astype(int)
        np.add.at(raster,(row,left),1)
        np.add.at(raster,(row,right),-1)
    return (np.cumsum(raster[:,:n],axis=1)>0).astype('u1')


def sample(st,en,s,p,o,seed=817):
    lengths=en-st+1
    total=lengths.sum()
    cuts=np.arange(7001,dtype='i8')*total//7000
    ranks=cuts[:-1]+np.random.default_rng(seed).integers(np.diff(cuts))
    ends=lengths.cumsum()
    ids=np.searchsorted(ends,ranks,side='right')
    return vox(en[ids]-(ends[ids]-ranks-1),s,p,o).astype('f').astype(float)


def offset(PQ,m,lam=.25,weak=False):
    return posterior(PQ,[project(M,m)[0] for M in PQ],lam,weak)-m


def pair(key):
    a,meta,x,_=baseline(key)
    h=a['held']
    cams=meta['cameras']
    PQ=[np.asarray(cams[k],float) for k in a['pair']]
    H=np.asarray(cams[h],float) if h else None
    d=BASE/key
    source=d/'guarded_rle.npz'
    assert sha(source)==meta['grid']['guarded']['sha256']
    with np.load(source,allow_pickle=False) as g:
        st=g['start'][g['keep']]
        en=g['stop'][g['keep']]
        s=int(g['side'])
        p=float(g['pitch'])
        o=g['center']
    assert np.all(st//s==en//s)
    lo=vox(st,s,p,o)-p*.5
    hi=vox(en,s,p,o)+p*.5
    center=np.average((lo+hi)*.5,axis=0,weights=en-st+1)
    second=sample(st,en,s,p,o)
    m=x.mean(axis=0)
    d0=offset(PQ,m)
    d1=offset(PQ,second.mean(0))
    dc=offset(PQ,center)
    dense={'dense':np.zeros(3),'dense_prior':d0,'dense_exact_center':dc,'dense_depth':offset(PQ,m,.25,True)}
    sparse={
        'nominal':(x,np.zeros(3)),
        'weak_0625':(x,offset(PQ,m,.0625)),
        'weak_125':(x,offset(PQ,m,.125)),
        'center_prior':(x,d0),
        'strong_5':(x,offset(PQ,m,.5)),
        'tight_prior':(x,offset(PQ,m,1.)),
        'anti_prior':(x,-d0),
        'center_of_volume':(x,dc),
        'prior_median':(x,offset(PQ,np.median(x,axis=0))),
        'different_sample':(second,np.zeros(3)),
        'different_prior':(second,d1),
    }
    dense_pred={}
    sparse_pred={}
    dense_stats={}
    sparse_stats={}
    n=0
    def check(points,delta):
        err=np.array([np.linalg.norm(project(M,points)-
                      project(shift_world(M,delta),points+delta),axis=1) for M in PQ])
        assert err.max()<1.e-8
        return float(err.mean()),float(np.percentile(err,95)),0.,float(np.linalg.norm(delta))
    for label,(cloud,t) in sparse.items():
        sparse_stats[label]=check(cloud,t)
        if h:
            sparse_pred[label]=project(H,cloud+t)
    for label in ('shift_only','perspective_only'):
        sparse_stats[label]=check(x,d0)
    if h:
        disp=project(H,m+d0)[0]-project(H,m)[0]
        sparse_pred['shift_only']=sparse_pred['nominal']+disp
        sparse_pred['perspective_only']=sparse_pred['center_prior']-disp
        with np.load(d/'guarded_largest.npz',allow_pickle=False) as z:
            prev=z['pred'].astype('u1')
        n=len(prev)
    for label,t in dense.items():
        dense_stats[label]=check(x,t)
        if h:
            r=scan(H,n,lo+t,hi+t)
            if label=='dense':
                assert np.array_equal(prev,r)
            dense_pred[label]=np.packbits(r)
    return (h,n,sparse_pred),(h,n,dense_pred),sparse_stats,dense_stats


def main():
    sta=time.monotonic()
    sp,ds={},{}
    stats_sp,stats_ds=[],[]
    digest=hashlib.sha256()
    for path in sorted(SRC.glob('*/motion.npz')):
        key=path.parent.name
        a,b,r,s=pair(key)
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
    a=score(sp,stats_sp,references={'different_prior':'different_sample'})
    b=score(ds,stats_ds,True)
    csvout(OUT/'repeat.csv',a)
    csvout(OUT/'dense.csv',b)
    print('done',peak(),round(time.monotonic()-sta,1),flush=True)


if __name__=='__main__':
    main()

