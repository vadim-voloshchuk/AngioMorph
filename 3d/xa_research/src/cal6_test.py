"""Synthetic-only tests for classic XA, gauge ambiguity and exact box rendering."""
import cal6
from cal6_repeat import scan, vox, sample, offset
from cal6_pair import condition
from cal6_cv import test_cv
from cal6_phase import test as phase_test
import numpy as np


def run():
    report=cal6.test()
    report['estimated_variance_ratio']=test_cv()
    report['phase_control']=phase_test()
    P,Q=[cal6.Sensor(v,910.,625.,(.42,.36),(88,96),(-2.,3.)).matrix()
         for v in [(32.,18.),(-7.,-23.)]]
    center=np.array([2.,-3.,1.])
    y=[cal6.project(m,center)[0] for m in (P,Q)]
    assert condition((P,Q),y)<1.e-16
    assert np.linalg.norm(offset([P,Q],center,0.))<1.e-8
    # Compare scan-line box projection against explicit ray-box intersections.
    n=96
    y,x=np.indices((n,n))
    C,d=cal6.rays(P,np.column_stack([x.ravel(),y.ravel()]))
    lo=np.array([[-6.3,-4.2,-4.1],[2.5,4.,-.2],[-1.3,-3.,-4.]])
    hi=np.array([[-4.2,1.3,1.],[5.3,7.6,4.1],[.2,-2.6,.33]])
    truth=np.zeros(n*n,bool)
    for a,b in zip(lo,hi):
        p,q=(a-C)/d,(b-C)/d
        truth|=np.minimum(p,q).max(axis=1)<=np.maximum(p,q).min(axis=1)
    pred=scan(P,n,lo,hi).astype(bool)
    assert truth.any() and np.array_equal(pred,truth.reshape(n,n))
    report['box_pixel_disagreement']=0
    # Sampled support must consist of actual cell centres of existing runs.
    st=np.arange(0,32**3,32,dtype=np.int64)
    en=st+15
    a=sample(st,en,32,.36,center)
    xyz=vox(np.concatenate([np.arange(i,j+1) for i,j in zip(st,en)]),32,.36,center)
    def keys(q):
        return set(map(tuple,np.rint((q-center)/.36+15.5).astype(int)))
    assert len(keys(a))==7000 and keys(a)<=keys(xyz)
    return report


if __name__=='__main__':
    print(run())

