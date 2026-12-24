"""Inference from two views and out-of-sample synthetic correspondence controls."""
import gimm5 as g
from gimm5 import ROOT,OUT,np,T,sha,read,write,time,memory,gc,tensor,Path
import gimm5_geometry as match
TMP=ROOT/'tmp/gimm5_inputs'
METHODS=('geometry','random','weak_epi','no_film','trained','refined')


def load_weights(net):
    p=OUT/'trained.npz'
    assert sha(p)==read(OUT/'training.json')['sha']
    with np.load(p) as z:
        net.load_state_dict({k:T.from_numpy(z[k]) for k in z},strict=True)
    return net.eval()


def directed(i,j,score,n,m):
    # Symmetric matching by row and column dual softmax. Keep the union
    # of each endpoint's best partners; diagnostic reciprocity is separate.
    raw=np.exp(np.clip(score-score.max(),-70.,0.))
    confidence=raw**2/(np.bincount(i,weights=raw,minlength=n)[i]*
                       np.bincount(j,weights=raw,minlength=m)[j]+1e-40)
    def choose(idx):
        rank=np.lexsort((-confidence,idx))
        return rank[np.r_[True,np.diff(idx[rank])!=0]]
    left=choose(i);right=choose(j)
    return np.union1d(left,right),np.intersect1d(left,right)


def pairbank(data):
    x,y=data['points0'],data['points1']
    P,Q=data['cams']
    p,q=tensor(x[:,:2]),tensor(y[:,:2])
    G=tensor(g.fundamental(P,Q))
    pairs=[]
    for k in range(0,len(p),48):
        D=g.pair_dist(p[k:k+48],q,G).numpy()
        a,b=np.nonzero(D<=2*2.35**2)
        pairs.append(np.column_stack([a+k,b,D[a,b]]))
    a,b,d=np.vstack(pairs).T
    a=a.astype('i');b=b.astype('i')
    point,_,_,gap=match.nearest(P,Q,x[a],y[b])
    ra=match.pitch(P,point)*x[a,2];rb=match.pitch(Q,point)*y[b,2]
    r=.7*np.minimum(ra,rb)+.3*np.maximum(ra,rb)
    dist=np.linalg.norm(point,axis=1)
    keep=(dist<116)&(ra>.05)&(rb>.05)&(gap<6.0)
    bias=-1.25*np.abs(np.log((ra+.08)/(rb+.08)))-.3*(dist/85.)**2
    return tuple(s[keep] for s in (a,b,d,point,r,bias))


def scorepairs(net,bank,p,q,a,b):
    out=[]
    for k in range(0,len(a),96):
        x,y=p[a[k:k+96]],q[b[k:k+96]]
        left,right=g.patch(net,bank,x,y)
        rows=T.arange(len(x))
        z=left[rows,g.point_index(x)]
        w=right[rows,g.point_index(y)]
        out.append((z*w).sum(1).numpy())
    return np.concatenate(out)


def descriptor_score(net,images,cams,p,q,film=True):
    bank=g.extract(net,images,cams,film)
    a,b=g.descriptors(bank,(p,q))
    return bank,((a@b.T)*8.).numpy()


def reconstruct(net,untrained,data):
    p=tensor(data['points0'][:,:2]);q=tensor(data['points1'][:,:2])
    a,b,d,x,r,bias=pairbank(data)
    inp=data['images'],data['cams'],p,q
    _,rnd=descriptor_score(untrained,*inp)
    _,plain=descriptor_score(net,*inp,film=False)
    bank,trained=descriptor_score(net,*inp)
    # Prior and learned scores are ablated separately at an identical
    # candidate budget. Strong gate is applied at refinement, before triangulation.
    close=d<2*1.25**2
    strong=bias-.55*d
    scores=dict(geometry=strong,random=strong+rnd[a,b],
                weak_epi=bias-.035*d+trained[a,b],
                no_film=strong+plain[a,b],trained=strong+trained[a,b])
    # Refine the three best geometric-consistent choices per endpoint
    # using the trained author fine-window modules.
    def top3(index):
        rank=np.lexsort((-scores['trained'],index))
        rank=rank[close[rank]]
        return rank[np.r_[np.ones(3,bool),index[rank][3:]!=index[rank][:-3]]]
    refine=np.union1d(top3(a),top3(b))
    scores['refined']=scores['trained'].copy()
    scores['refined'][refine]+=3.5*(scorepairs(net,bank,p,q,a[refine],b[refine])-.5)
    gate=np.zeros(len(a),bool);gate[refine]=True
    out=dict(reference=data['baseline'])
    stats={}
    for m in METHODS:
        idx=np.flatnonzero(gate if m=='refined' else (np.ones(len(a),bool) if m=='weak_epi' else close))
        chosen,mutual=directed(a[idx],b[idx],scores[m][idx],len(p),len(q))
        keep=idx[chosen]
        out[m]=np.column_stack([x[keep],r[keep]]).astype('f')
        out[m+'_mutual']=np.column_stack([x[idx[mutual]],r[idx[mutual]]]).astype('f')
        stats[m]=dict(candidate_pairs=len(idx),matches=len(keep),mutual=len(mutual))
    return out,stats


def phantom_test(net,untrained):
    bag={}
    for k in range(32):
        im,cam,pts=g.phantom(g.SEED+10000+k)
        p,q=tensor(pts)
        G=tensor(g.fundamental(*cam))
        d=g.pair_dist(p,q,G).numpy()
        _,rnd=descriptor_score(untrained,im,cam,p,q)
        _,plain=descriptor_score(net,im,cam,p,q,False)
        bank,vis=descriptor_score(net,im,cam,p,q)
        methods=dict(epi_only=-d,random=rnd,trained=vis,no_film=plain,
                     random_epi=rnd-.55*d,trained_epi=vis-.55*d)
        top=np.argsort(-methods['trained_epi'],axis=1)[:,:3]
        a=np.repeat(np.arange(len(p)),3);b=top.ravel()
        fine=scorepairs(net,bank,p,q,a,b).reshape(len(p),3)
        rank=np.take_along_axis(methods['trained_epi'],top,axis=1)+3.5*fine
        methods['refined']=np.full_like(vis,-1.e8)
        np.put_along_axis(methods['refined'],top,rank,axis=1)
        for m,score in methods.items():
            idx=score.argmax(1)
            err=np.linalg.norm(pts[1]-pts[1][idx],axis=1)
            bag.setdefault(m,[]).extend(err)
    return {m:dict(n=len(e),median_px=float(np.median(e)),within3=float(np.mean(np.asarray(e)<=3.)))
            for m,e in bag.items()}


@T.no_grad()
def main():
    start=time.monotonic()
    net=load_weights(g.build())
    seed_net=g.build().eval()
    synthetic=phantom_test(net,seed_net)
    write(OUT/'synthetic.json',synthetic)
    print('synthetic',synthetic,flush=True)
    cfg=dict(methods=METHODS,source=sha(Path(__file__)),learned=sha(OUT/'trained.npz'),
            card='guarded-pair silhouettes, no withheld image or time in predictions',
            raster='radius from the two input centreline widths; reference 2px point splat',
            unions=['geometry','refined'],files={})
    for file in sorted(TMP.glob('C??_??.npz')):
        with np.load(file) as data:
            result,stats=reconstruct(net,seed_net,dict(data))
        out=OUT/(file.stem+'.npz')
        np.savez_compressed(out,**result)
        cfg['files'][file.stem]=dict(input_sha=sha(file),output_sha=sha(out),details=stats)
        del result
        gc.collect()
        print('pairs',len(cfg['files']),'elapsed',round(time.monotonic()-start,1),'peak MiB',memory(),flush=True)
    assert len(cfg['files'])==16
    cfg['peak_mib']=memory()
    write(OUT/'freeze.json',cfg)


if __name__=='__main__':main()
