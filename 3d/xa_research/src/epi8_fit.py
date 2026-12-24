"""Rebuild the largest six-connected 400^3 hull after a relative correction."""
from epi8_core import *
from cal6_offset import uv

def largest(ids):
    if not len(ids):return ids
    a=np.flatnonzero((np.diff(ids)!=1)|(ids[1:]%N==0))+1
    st=ids[np.r_[0,a]]
    en=ids[np.r_[a,len(ids)]-1]
    weight=en-st+1
    edges=[]
    for step in (N,N*N):
        lo=np.searchsorted(en,st+step)
        hi=np.searchsorted(st,en+step,side='right')
        counts=np.where((st//step)%N<N-1,hi-lo,0)
        left=np.repeat(np.arange(len(lo),dtype='i'),counts)
        right=np.arange(len(left))+np.repeat(lo+counts-np.cumsum(counts),counts)
        edges.append(np.stack([left,right]))
    i,j=np.hstack(edges)
    adj=sparse.csr_matrix((np.ones(len(i),'u1'),(i,j)),shape=(len(st),len(st)))
    count,labels=connected_components(adj,directed=False)
    keep=labels==np.argmax(np.bincount(labels,weights=weight))
    return ids[np.repeat(keep,weight)]

def xyz(ids,o):
    return ((np.stack([ids%N,ids//N%N,ids//(N*N)],1)+.5-N*.5)*.36+o).astype('f')

def carve(P,m,o,shifts):
    assert P.dtype==np.float64 and P.shape==(2,3,4)
    t=(np.arange(N)+.5-N*.5)*.36
    cols=t+o[0];rows=t+o[1]
    planes=[np.stack([v[0]*cols+v[1]*rows[:,None]+v[3] for v in p]).reshape(3,-1) for p in P]
    def hit(u,v,a):
        x=np.floor(u+.5).astype('i');y=np.floor(v+.5).astype('i')
        n=len(a)
        return a[y.clip(0,n-1),x.clip(0,n-1)]&(x>=0)&(y>=0)&(x<n)&(y<n)
    records={k:[] for k in shifts}
    for l,z in enumerate(t+o[2]):
        u,v,w=planes[0]+P[0,:,2,None]*z
        assert w.min()>0
        ids=np.flatnonzero(hit(u/w,v/w,m[0])).astype('i')
        if not len(ids):continue
        u,v,w=planes[1][:,ids]+P[1,:,2,None]*z
        assert w.min()>0
        u=u/w;v=v/w
        for k,(dx,dy) in shifts.items():
            records[k].append(ids[hit(u+dx,v+dy,m[1])]+l*N*N)
    for k in shifts:
        yield k,largest(np.concatenate(records.pop(k)))

def sample(ids,seed):
    cuts=np.arange(7001,dtype='i8')*len(ids)//7000
    return ids[cuts[:-1]+np.random.default_rng(seed).integers(np.diff(cuts))]

def perturbation(P,m,frames,base,n):
    for direction,v in [('normal',n),('tangent',np.array([-n[1],n[0]]))]:
        for amount in (4,12):
            for sign in (-1,1):
                delta=np.rint(v*amount*sign).astype(int)
                moved=[m[0],move(m[1],delta)]
                f=frames.copy()
                f[1]=cv.warpAffine(frames[1],np.column_stack([np.eye(2),delta*256/len(m[1])]),
                                   (256,256),flags=cv.INTER_LINEAR,borderMode=cv.BORDER_REFLECT)
                new,_=solve(P,moved,f)
                yield direction+str(amount),{k:d-base[k] for k,d in new.items()},delta@n

def fit():
    start=time.monotonic()
    OUT.mkdir(exist_ok=True,parents=True)
    file=OUT/'protocol.json'
    protocol=dict(seeds=list(SEEDS),modes=list(METHODS),reference='pair',primary='bounded',
                  calibration='relative normal of B only, A fixed',size=N,pitch=.36,
                  digests={s:sha(Path(__file__).with_name(s)) for s in
                           ('epi8_core.py','epi8_fit.py','cal6_offset.py','dc6_select.py')},
                  pairs=sha(D/'pairs/freeze.json'),variance=sha(D/'variance.json'))
    if file.exists():assert read(file)==protocol
    else:write(file,protocol)
    frozen=read(D/'pairs/freeze.json')
    ratios=read(D/'variance.json')
    assert set(frozen)==set(ratios) and len(frozen)==16
    rec={};tests=[];sizes={k:[] for k in METHODS}
    for key,h in frozen.items():
        p=D/'pairs'/(key+'.npz')
        assert sha(p)==h
        with np.load(p,allow_pickle=False) as data:
            P,m,o,x,frames=[data[k] for k in ('P','masks','center','x','frames')]
            truth=data['xyz'][data['ismain']]
            assert float(data['size'])==144.
        m=m.astype(bool)
        values,n=solve(P,m,frames)
        assert tuple(values)==METHODS
        tests.extend(perturbation(P,m,frames,values,n))
        # Keep the original pair-only pose prior fixed. Only relative calibration changes.
        d=displacement({'P':P,'x':x},ratios[key]).astype('f')
        result={}
        for name,ids in carve(P,m,o,{k:n*v for k,v in values.items()}):
            if name=='pair':
                y=xyz(ids,o)
                assert len(y)==len(truth) and np.allclose(y,truth,atol=2.e-5,rtol=0.)
            points=[]
            for seed in SEEDS:
                if len(ids)<7000:
                    # Predeclared fallback to corresponding uncorrected draw.
                    assert name!='pair'
                    pts=result['pair'][len(points)]
                else:
                    a=xyz(sample(ids,seed),o)
                    if name=='pair' and seed==SEEDS[0]:
                        assert np.allclose(a,x,atol=2e-5,rtol=0.)
                        a=x.astype('f')
                    pts=a+d
                points.append(pts)
            result[name]=np.stack(points)
            sizes[name].append((abs(values[name]),len(ids)/len(truth),float(len(ids)<7000)))
        dest=OUT/(key+'.npz')
        np.savez_compressed(dest,**result)
        rec[key]=dict(sha=sha(dest),src=h)
        print('frozen pair',len(rec),'elapsed',round(time.monotonic()-start,2),flush=True)
    emit('increment.csv',aggregate(tests))
    emit('support.csv',[dict(method=k,pairs=len(v),abs_px=np.mean(v,0)[0],size_ratio=np.mean(v,0)[1],
                        fallbacks=int(np.sum(v,0)[2])) for k,v in sizes.items()])
    write(OUT/'freeze.json',rec)
    print('done',len(rec),flush=True)

if __name__=='__main__':fit()
