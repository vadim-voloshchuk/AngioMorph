"""Small independent CPU deformation solver and a hash-locked adapter to the authors' components."""
import ast
import hashlib
from types import SimpleNamespace
from typing import List
from zipfile import ZipFile
import numpy as np
import cv2 as cv
from scipy.optimize import minimize
from scipy.spatial import KDTree
from scipy.spatial.distance import cdist
from scipy.spatial.transform import Rotation
from skimage.morphology import skeletonize


def upstream(path):
    fingerprints = {
        'image_optical_flow_estimator': '95b406097367a2868f8f309d03ab77777efd5ebd47c9927dc1a33bf841a3beed',
        'correspondence': '74b199c54e5c959abbb80d80265fe4ee4c50281ff1c5c196fc8e86bb82be67bb',
    }
    ns = dict(np=np, KDTree=KDTree, List=List)
    with ZipFile(path) as z:
        for name, sig in fingerprints.items():
            suffix = '/src/geometry/' + name + '.py'
            found = [n for n in z.namelist() if n.startswith('autocar_release-') and n.endswith(suffix)]
            if len(found) != 1:
                raise ValueError('Expected exactly one copy in the author archive')
            src = found[0]
            if z.getinfo(src).file_size > 100000:
                raise ValueError('Unexpected public archive')
            code = z.read(src)
            if hashlib.sha256(code).hexdigest() != sig:
                raise ValueError('Re-audit the upstream functions')
            if name == 'correspondence':
                # Use only the audited numpy entry points, skipping all torch and numba imports.
                body = ast.parse(code).body
                seq = [f for f in body if isinstance(f, ast.FunctionDef)
                       and f.name in ('curve_tangent', 'curve_scatter_matching')]
                cls = next(f for f in body if isinstance(f, ast.ClassDef) and f.name == 'Correspondence')
                seq.append(next(f for f in cls.body if isinstance(f, ast.FunctionDef) and f.name == '_fit'))
                code = ast.Module(body=seq, type_ignores=[])
            exec(compile(code, src, 'exec'), ns)
    return ns['ImageOpticalFlowEstimator'], ns['_fit']


def sample_curves(xyz, offsets, n=23, stride=3):
    lengths = np.diff(offsets)
    paths, points = [], []
    start = 0
    for i in np.argsort(-lengths, kind='stable')[:n]:
        count = int(lengths[i])
        if count < 3:
            continue
        take = np.linspace(offsets[i], offsets[i+1]-1, min(22, max(3, (count+stride-1)//stride)))
        points.append(xyz[take.round().astype(int)])
        paths.append(np.arange(start, start+len(take)))
        start += len(take)
    return np.vstack(points).astype(float), paths


def keypoints(mask):
    pts = np.argwhere(skeletonize(mask>0))[:, ::-1].astype(float)
    tree = KDTree(pts)
    adj = tree.sparse_distance_matrix(tree, 5., output_type='coo_matrix').tocsr()
    adj.data.fill(1.)
    n = np.asarray(adj.sum(axis=1)).ravel()
    x, y = pts.T
    a, b, aa, ab, bb = ((adj @ np.column_stack([x,y,x*x,x*y,y*y]))/n[:,None]).T
    xx, xy, yy = aa-a*a, ab-a*b, bb-b*b
    quality = (.5*(xx+yy+np.hypot(xx-yy, 2*xy))+.001)/(xx+yy+.001)
    keep = (n>=3) & (quality>.95)
    return KDTree(pts[keep] if keep.sum()>=10 else pts)


def project(x, P):
    s = x@P[:,:3].T + P[:,3]
    return s[:,:2]/s[:,2:]


def flow_target(flow, a, b, uv):
    def bgr(m):
        return cv.cvtColor((255*m).astype('u1'), cv.COLOR_GRAY2BGR)
    obj = flow()
    obj.estimate_flow(bgr(a), bgr(b))
    return obj.warp_points(uv[:,::-1])[:,::-1]


def correspond(fit, x, paths, tree):
    obj = SimpleNamespace(dist_quality_threshold=10.)
    fit(obj, x, paths, tree)
    t = np.nan_to_num(obj.fused_dual_tangent)
    valid = obj.fused_valid_mask
    w = (t*t+(1-t)**2)*valid[:,None]/max(1,valid.sum())
    return obj.fused_dual_pts, w


def identity_h(x):
    return np.column_stack([x,np.ones(len(x))])


class Graph:
    def __init__(self, x, paths, cameras, delta=5.):
        self.x, self.paths = x, paths
        self.P = [*cameras,None]
        self.h = identity_h(x)
        self.delta = delta
        self.g = np.unique(np.ceil(x/delta),axis=0)*delta
        self.w = self.weights(x)
        k = min(len(self.g),4)
        self.i = np.repeat(np.arange(len(self.g)),k)
        self.j = KDTree(self.g).query(self.g,k=k)[1].ravel()
        self.edge = self.g[self.j]-self.g[self.i]
        self.zero = np.zeros(6*len(self.g))

    def weights(self,x):
        d = cdist(x,self.g,metric='sqeuclidean')
        d *= -.5/self.delta**2
        np.exp(d,out=d)
        d /= d.sum(axis=1)[:,None]+1.e-5
        return d

    def matrices(self,p):
        p = p.reshape(-1,6)
        r,t = p[:,:3],p[:,3:]
        R = Rotation.from_rotvec(r).as_matrix()
        off = self.g+t-np.einsum('ijk,ik->ij',R,self.g)
        A = np.concatenate([R,off[:,:,None]],axis=2).reshape(len(r),12)
        return A,r,t,R

    @staticmethod
    def apply(w,A,h):
        return np.einsum('ijk,ik->ij',(w@A).reshape(len(h),3,4),h)

    def loss(self,p,targets,reg):
        A,r,t,R = self.matrices(p)
        y = self.apply(self.w,A,self.h)
        dy = np.zeros_like(y)
        value = 0.
        for P,(q,w) in zip(self.P,targets):
            if P is not None:
                cam = y@P[:,:3].T+P[:,3]
                uv = cam[:,:2]/cam[:,2:]
            else:
                uv = y
            res = uv-q
            if w is None:
                norms = np.sqrt((res*res).sum(axis=1)+1.e-14)
                value += norms.mean()
                grad = res/(len(y)*norms[:,None])
            else:
                wr = w*res
                value += (wr*res).sum()
                grad = 2*wr
            if P is None:
                dy += grad
            else:
                dy += (grad@P[:2,:3]-(grad*uv).sum(axis=1)[:,None]*P[2,:3])/cam[:,2:]
        da = (self.w.T@(dy[:,:,None]*self.h[:,None,:]).reshape(len(y),12)).reshape(-1,3,4)
        dt = da[:,:,3].copy()
        dr = da[:,:,:3]-dt[:,:,None]*self.g[:,None,:]
        M = dr@R.transpose(0,2,1)
        torque = np.column_stack([M[:,2,1]-M[:,1,2],M[:,0,2]-M[:,2,0],M[:,1,0]-M[:,0,1]])
        d = np.einsum('ijk,ik->ij',R[self.i],self.edge)
        e = d-self.edge+t[self.i]-t[self.j]
        value += reg*np.sum(e*e)/len(e)
        de = 2*reg*e/len(e)
        np.add.at(dt,self.i,de)
        np.add.at(dt,self.j,-de)
        np.add.at(torque,self.i,np.cross(d,de))
        th = np.maximum(1.e-7,np.linalg.norm(r,axis=1))[:,None]
        a = np.where(th<1.e-4,.5,(1-np.cos(th))/th**2)
        b = np.where(th<1.e-4,1/6,(th-np.sin(th))/th**3)
        v = np.cross(r,torque)
        dr = torque-a*v+b*np.cross(r,v)
        return value,np.column_stack([dr,dt]).ravel()

    def init(self,targets):
        p = self.zero.copy()
        acc = p.copy()
        for _ in range(100):
            _,grad = self.loss(p,targets,10.)
            acc += grad**2
            p -= .01*grad/(np.sqrt(acc)+1.e-10)
        return p

    def fit(self,api,base,obs,xyz):
        flow,match = api
        pts = [project(self.x,P) for P in self.P[:-1]]
        targets = [(flow_target(flow,a,b,uv),None) for a,b,uv in zip(base,obs,pts)]
        initial = self.init(targets)
        trees = [keypoints(m) for m in obs]+[KDTree(xyz)]
        p = initial.copy()
        all_valid = []
        for _ in range(3):
            y = self.apply(self.w,self.matrices(p)[0],self.h)
            sets = [project(y,P) for P in self.P[:-1]]+[y]
            pairs = [correspond(match,q,self.paths,tr) for q,tr in zip(sets,trees)]
            all_valid.append([(w[:,0]>0).mean() for q,w in pairs])
            result = minimize(self.loss,p,args=(pairs,1.),jac=True,method='L-BFGS-B',
                              options=dict(maxiter=20,maxcor=7,ftol=1.e-9))
            p = result.x
        assert np.isfinite(p).all()
        return np.stack([initial,p]), np.array(all_valid)


def test(api=None):
    """Without a ZIP, exercise the independent solver only."""
    rng = np.random.default_rng(42)
    x = np.column_stack([np.linspace(-14.,14.,36),np.sin(np.arange(36)/8)*5,np.arange(36)/5])
    P = np.array([[270.,0,60,6000],[0,270.,60,6000],[0,0,1,100]])
    Q = P[:,[2,1,0,3]]
    paths = [np.arange(len(x))]
    g = Graph(x,paths,[P,Q])
    target = x+[.65,.45,.22]
    targets = [(project(target,A),None) for A in [P,Q]]
    pairs = ([correspond(api[1],x,paths,KDTree(x))] if api is not None
             else [(x, np.ones_like(x)/len(x))])
    assert (pairs[0][1].sum(axis=1)>0).all() and np.max(np.abs(pairs[0][0]-x))<.0001
    v = rng.normal(size=len(g.zero))
    p = rng.normal(scale=.04,size=len(v))
    err = []
    for c in [targets,targets+pairs]:
        a = g.loss(p+v*1.e-6,c,10.)[0]
        b = g.loss(p-v*1.e-6,c,10.)[0]
        err.append(abs((a-b)/2.e-6-v@g.loss(p,c,10.)[1]))
    assert max(err)<1.e-6
    end = g.apply(g.w,g.matrices(g.init(targets))[0],g.h)
    ratio = np.linalg.norm(end-target)/np.linalg.norm(x-target)
    assert ratio<1.
    m = np.zeros((128,128),'u1')
    cv.line(m,(18,52),(100,90),1,4)
    q = np.round(project(x,P))
    if api is not None:
        assert np.abs(flow_target(api[0],m,m,q)-q).max()<.05
    return max(err),ratio

