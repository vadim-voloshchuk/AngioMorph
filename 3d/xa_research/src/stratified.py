"""Spatial quota and farthest-first alternatives. Input-only freeze."""
import temporal_gate as tg
from temporal_gate import ROOT,read,digest,np,peak,time,gc,json
OUT=tg.OUT.parent/'stratified'
KEEP=4900
CELL=4.


def quotas(x):
    lattice=np.floor(x/CELL).astype('i')
    _,ids,n=np.unique(lattice,axis=0,return_inverse=True,return_counts=True)
    ids=ids.ravel()
    raw=n*KEEP
    counts=raw//len(x)
    rank=np.lexsort((np.random.default_rng(8149).random(len(n)),-(raw%len(x))))
    counts[rank[:KEEP-int(counts.sum())]]+=1
    assert counts.sum()==KEEP and np.all(counts<=n)
    return ids,counts


def choose(groups,counts,score):
    tie=np.random.default_rng(3127).random(len(groups))
    order=np.lexsort((tie,-score,groups))
    pos=np.arange(len(groups))-np.repeat(np.r_[0,np.cumsum(np.bincount(groups))[:-1]],np.bincount(groups))
    out=np.sort(order[pos<counts[groups[order]]])
    assert np.array_equal(np.bincount(groups[out],minlength=len(counts)),counts)
    assert len(out)==KEEP
    return out.astype('u2')


def farthest(x,n):
    a=np.ascontiguousarray(x,dtype='d')
    sq=np.einsum('ij,ij->i',a,a)
    best=np.full(len(a),np.inf)
    idx=np.empty(n,'u2')
    j=np.linalg.norm(a-a.mean(0),axis=1).argmin()
    for k in range(n):
        idx[k]=j
        dist=sq+sq[j]-2*(a@a[j])
        np.minimum(best,dist,out=best)
        best[j]=-np.inf
        j=best.argmax()
    assert np.unique(idx).size==n
    return np.sort(idx)


def score(path):
    with np.load(path) as arrays:
        x=arrays['xyz'];u=arrays['cardiac']
        a,b=[tg.measure(arrays,x,u,j) for j in (0,1)]
    rad=np.exp(-np.abs(np.log((a['radius']+.2)/(b['radius']+.2))))
    moving=np.sqrt(a['moving']*b['moving'])
    dark=.76*(moving*(.65+.35*rad))+.24*np.sqrt(a['dark']*b['dark'])
    phase=(a['profile']*b['profile']).sum(0)
    return x,dark*(.8+.2*np.clip((1+phase)*.5,0,1))


def main():
    OUT.mkdir(exist_ok=True,parents=True)
    start=time.monotonic();prior=read(tg.OUT/'freeze.json')
    assert digest(tg.Path(tg.__file__))==prior['source']
    cfg=dict(keep=KEEP,pitch=CELL,script=digest(tg.Path(__file__)),
             previous=digest(tg.OUT/'freeze.json'),renderer='static',files={})
    for k,h in sorted(prior['inputs'].items()):
        src=tg.SRC/(k+'-train.npz')
        assert digest(src)==h
        x,profile=score(src)
        tie=np.random.default_rng(3127).random(len(x))
        global_profile=np.sort(np.lexsort((tie,-profile))[:KEEP])
        with np.load(tg.OUT/(k+'.npz')) as z:assert np.array_equal(global_profile,z['profile'])
        g,q=quotas(x)
        r=dict(strat_profile=choose(g,q,profile),strat_random=choose(g,q,np.zeros(len(x))),
               farthest=farthest(x,KEEP))
        dest=OUT/(k+'.npz')
        np.savez_compressed(dest,**r)
        cfg['files'][k]=digest(dest)
        gc.collect()
    file=OUT/'freeze.json'
    if file.exists():assert read(file)==cfg
    else:file.write_text(json.dumps(cfg,indent=2),encoding='utf-8')
    print(len(cfg['files']),'frozen, peak',peak(),'seconds',round(time.monotonic()-start,1))


if __name__=='__main__':main()
