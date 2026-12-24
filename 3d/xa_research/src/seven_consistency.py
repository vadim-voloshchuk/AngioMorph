"""Audit *support* and sampling separately across CUDA backends using frozen geometry."""
import numpy as np
from seven_summary import D,D7,sha,read,write
from scipy.spatial import cKDTree
def stats(seed):
    a=read(D/('xra'+seed)/'freeze.json')
    b=read(D7/('unet'+seed)/'freeze.json')
    assert set(a)==set(b) and len(a)==16
    values=[]
    for key in a:
        p=D/('xra'+seed)/(key+'.npz');q=D7/('unet'+seed)/(key+'.npz')
        assert sha(p)==a[key]['sha'] and sha(q)==b[key]['sha']
        with np.load(D/'pairs'/(key+'.npz')) as z:
            size=float(z['size']);center=z['center'].astype(float);x=z['x'].astype(float)
        def bins(points):
            ix=np.floor(((points-center)*[1,-1,1]/size+.5)*60).astype(int)
            assert ix.min()>=0 and ix.max()<=59
            return set(np.ravel_multi_index(ix.T,(60,)*3).tolist())
        with np.load(p) as before,np.load(q) as after:
            assert np.array_equal(before['central'],after['central'])
            assert np.array_equal(before['resample'],after['resample'])
            x=x-before['central'][0]
            for ref,name in [('fit','direct'),('wide','wide'),('unet_prior','weighted')]:
                u=x+before[ref][0];v=x+after[name][0]
                first,second=bins(u),bins(v)
                d1=cKDTree(u).query(v)[0];d2=cKDTree(v).query(u)[0]
                if name=='direct':assert abs(len(first)-a[key]['diag']['fit']['bins'])<=2
                values.append(dict(method=name,exact=float((u==v).all(1).mean()),
                        common_001=float((d1<.01).mean()),same_cell=2*len(first&second)/(len(first)+len(second)),
                        average_u=np.mean(np.r_[d1,d2]),p95_u=np.percentile(np.r_[d1,d2],95),
                        changed_cells=len(first^second)))
    return values
def main():
    a=stats('31')+stats('129')
    result=[]
    for m in ['direct','wide','weighted']:
        r=dict(method=m,runs=32)
        for k in a[0]:
            if k=='method':continue
            v=[u[k] for u in a if u['method']==m]
            assert len(v)==32
            r['mean_'+k]=float(np.mean(v))
            r['min_'+k]=float(np.min(v))
            r['max_'+k]=float(np.max(v))
        result.append(r)
        print(m,*[round(r['mean_'+k],6) for k in ['exact','common_001','same_cell','p95_u','changed_cells']])
    write(D7/'review/cells.csv',result)
if __name__=='__main__':main()
