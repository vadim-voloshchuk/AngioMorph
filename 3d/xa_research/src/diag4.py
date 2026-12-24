"""Pair-only motion diagnostics. The routines here do not read experiment data."""
import os
for _k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[_k]='1'
import numpy as np
import cv2 as cv
from skimage.morphology import skeletonize
from scipy.spatial import cKDTree
cv.setNumThreads(1)
cv.ocl.setUseOpenCL(False)

GAIN=np.array([(a,b) for a in (0.,.5,1.,1.5) for b in (0.,.5,1.,1.5)])
METRICS=('dice','axis_f1','error_x','error_y','pred_x','pred_y','true_x','true_y','log_radius_ratio')
MODELS=('static','local','periodic','cardiac','global','bias','oscillation','half','gain150',
        'translation','no_translation','no_scale','negate_osc','shift6','shuffle_xyz','input_gain')


def render(P,x,n):
    p=x@P[:,:3].T+P[:,3]
    assert p[:,2].min()>0
    px=np.floor(p[:,:2]/p[:,2:]+.5).astype(np.int32)
    px=px[((px>=0)&(px<n)).all(1)]
    raw=np.zeros((n,n),'u1')
    raw[px[:,1],px[:,0]]=1
    return cv.dilate(raw,cv.getStructuringElement(cv.MORPH_ELLIPSE,(5,5)))


def describe(m):
    q=cv.moments(m,binaryImage=True)
    size=q['m00']
    if not size:raise ValueError('Empty silhouette')
    xy=np.array([q['m10'],q['m01']])/size
    spread=np.sqrt((q['mu20']+q['mu02'])/size)
    ax=np.argwhere(skeletonize(m>0))
    return m,size,xy,spread,ax,cKDTree(ax)


def dice(x,y):
    return 2*cv.countNonZero(cv.bitwise_and(x,y))/(cv.countNonZero(x)+cv.countNonZero(y))


def compare(a,b):
    x,n,u,r,p,tree=a
    y,m,v,s,q,other=b
    recall=np.mean(other.query(p)[0]<=2.)
    precision=np.mean(tree.query(q)[0]<=2.)
    return np.array([2*cv.countNonZero(cv.bitwise_and(x,y))/(n+m),
                     2*precision*recall/max(precision+recall,1.e-12),
                     *(v-u),*v,*u,np.log(s/r)])


def tune(score,ids,quality):
    """Choose mean and cyclic amplitudes on bins disjoint in BOTH inputs."""
    valid=~(ids[:,None,:]==ids[None,:,:]).any(2)
    W=valid*quality[None,:]
    assert np.all(W.sum(1)>0)
    W/=W.sum(1,keepdims=True)
    balanced=.5*score.mean(2)+.5*score.min(2)
    prior=.003*np.sum((GAIN-.75)**2,axis=1)
    return GAIN[np.argmax(W@balanced-prior,axis=1)]


def fields(x,local):
    bias=local.mean(0)
    ac=local-bias
    translation=local.mean(1,keepdims=True)
    z=x-x.mean(0)
    scale=(local*z).sum((1,2))/(z*z).sum()
    return bias,ac,translation,scale[:,None,None]*z


def variants(x,d,gain):
    local=d['local']
    bias,ac,trans,expansion=fields(x,local)
    perm=np.random.default_rng(8143).permutation(len(x))
    yield 'static',np.zeros_like(local)
    yield 'local',local
    for key in ('periodic','cardiac','global'):
        yield key,d[key]
    yield 'bias',np.broadcast_to(bias,local.shape)
    yield 'oscillation',ac
    yield 'half',local*.5
    yield 'gain150',local*1.5
    yield 'translation',np.broadcast_to(trans,local.shape)
    yield 'no_translation',local-trans
    yield 'no_scale',local-expansion
    yield 'negate_osc',bias-ac
    yield 'shift6',np.roll(local,len(local)//2,axis=0)
    yield 'shuffle_xyz',local[:,perm]
    yield 'input_gain',bias*gain[:,0,None,None]+ac*gain[:,1,None,None]


def motion_stats(scores):
    """Within a single camera and fold, compare centred projected trajectories."""
    pred=scores[:,4:6]
    ref=scores[:,6:8]
    a=pred-pred.mean(0)
    b=ref-ref.mean(0)
    num=np.linalg.norm(a)
    den=np.linalg.norm(b)
    return np.array([np.linalg.norm((pred-ref).mean(0)),
                     np.mean(abs(scores[:,8])),num/max(den,1.e-10),
                     np.sum(a*b)/max(num*den,1.e-10)])


def cyclic_test(cube):
    """Exact randomization test by common cyclic offsets within each case."""
    assert cube.shape==(5,3,12)
    group=cube.mean(1)
    null=np.zeros(1)
    for g in group:
        null=(null[:,None]+g[None,:]).ravel()
    null/=5.
    observed=float(group[:,0].mean())
    return dict(observed=observed,null_mean=float(null.mean()),n=len(null),
                upper_fraction=float(np.mean(null>=observed-1.e-12)))


def test():
    # Pure translation of a synthetic 3D curve. Wrong sign and temporal phase
    # are known, as is the imposed global offset and excessive model amplitude.
    t=np.linspace(-1,1,110)
    x=np.stack((16*t,6*np.sin(5*t),3*np.sin(4*t)),axis=1)
    K=np.array([[280.,0.,80.],[0.,280.,80.],[0.,0.,1.]])
    P=K@np.column_stack((np.eye(3),[0.,0.,130.]))
    phi=np.arange(12)*np.pi/6.
    d=np.stack((2*np.cos(phi)+3.,4*np.sin(phi)-1.,np.zeros(12)),1)[:,None,:]
    d=np.broadcast_to(d,(12,len(x),3))
    bias,ac,_,_=fields(x,d)
    truth=[describe(render(P,x+q,160)) for q in d]
    shifted=np.stack([compare(truth[k],truth[(k+6)%12]) for k in range(12)])
    assert motion_stats(shifted)[3]<-.95
    grid=np.array([[dice(truth[k][0],render(P,x+2*(a*bias+b*ac[k]),160))
                    for a,b in GAIN] for k in range(12)])
    ids=np.column_stack([np.arange(12)]*2)
    ids[3,0]=ids[4,0]
    scores=np.repeat(grid[:,:,None],2,axis=2)
    fit=tune(scores,ids,np.ones(12))
    assert np.all(fit==.5)
    scores[3:5]=0.
    assert np.array_equal(tune(scores,ids,np.ones(12))[3],fit[3])
    phase=np.array([[dice(truth[k][0],truth[(k+j+3)%12][0]) for j in range(12)] for k in range(12)])
    assert int(phase.mean(0).argmax())==9 and np.allclose(phase[:,9],1.)
    z=np.zeros((5,3,12));z[:,:,0]=1.
    assert np.isclose(cyclic_test(z)['upper_fraction'],1/12**5)
    return dict(recovered_gain=fit[0].tolist(),antiphase_cosine=float(motion_stats(shifted)[3]),
                phase_alignment_bins=9,aligned_dice=1.)


if __name__=='__main__':
    print(test())
