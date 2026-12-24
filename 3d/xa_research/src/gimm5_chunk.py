"""Memory-limited equivalent of pairbank and score lookups for the repeat."""
import gimm5 as g
from gimm5 import tensor, np
import match


def pairbank(data):
    x,y=data['points0'],data['points1']
    P,Q=data['cams']
    p,q=tensor(x[:,:2]),tensor(y[:,:2])
    G=tensor(g.fundamental(P,Q))
    result=[[] for _ in range(6)]
    for k in range(0,len(p),24):
        D=g.pair_dist(p[k:k+24],q,G).numpy()
        a,b=np.nonzero(D<=2*2.35**2)
        d=D[a,b].astype(float)
        a=(a+k).astype('i');b=b.astype('i')
        point,_,_,gap=match.nearest(P,Q,x[a],y[b])
        ra=match.pitch(P,point)*x[a,2];rb=match.pitch(Q,point)*y[b,2]
        r=.7*np.minimum(ra,rb)+.3*np.maximum(ra,rb)
        dist=np.linalg.norm(point,axis=1)
        keep=(dist<116)&(ra>.05)&(rb>.05)&(gap<6.0)
        bias=-1.25*np.abs(np.log((ra+.08)/(rb+.08)))-.3*(dist/85.)**2
        for dst,source in zip(result,(a,b,d,point,r,bias)):
            dst.append(source[keep])
    return tuple(np.concatenate(x) for x in result)


class TileScore:
    def __init__(self,a,b):self.a=a;self.b=b
    def __getitem__(self,key):
        i,j=key
        assert np.all(np.diff(i)>=0)
        out=np.empty(len(i),'f')
        for k in range(0,len(self.a),64):
            sl=slice(*np.searchsorted(i,[k,k+64]))
            raw=((self.a[k:k+64]@self.b.T)*8.).numpy()
            out[sl]=raw[i[sl]-k,j[sl]]
        return out


def configure(predict):
    original=predict.descriptor_score
    def tiled(net,images,cams,p,q,film=True):
        if len(p)<128:return original(net,images,cams,p,q,film)
        bank=g.extract(net,images,cams,film)
        a,b=g.descriptors(bank,(p,q))
        return bank,TileScore(a,b)
    predict.pairbank=pairbank
    predict.descriptor_score=tiled
