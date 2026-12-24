"""Camera construction from classic XA and two-ray conditional repositioning.
Only NumPy is needed for the physical model and the synthetic checks.
"""
from dataclasses import dataclass, replace
import numpy as np


def unit(x):
    length=np.linalg.norm(x,axis=-1,keepdims=True)
    if np.any(length<1.e-10):
        raise ValueError('Undefined unit direction')
    return x/length


def project(P,x):
    x=np.atleast_2d(x)
    w=x@P[:,:3].T+P[:,3]
    if np.any(w[:,2]<=0):
        raise ValueError('Nonpositive depth')
    return w[:,:2]/w[:,2:]


def rays(P,y):
    Kinv=np.linalg.inv(P[:,:3])
    return -Kinv@P[:,3],unit(np.column_stack([y,np.ones(len(y))])@Kinv.T)


def resection(P,Q,y,z):
    a,d=rays(P,y)
    b,e=rays(Q,z)
    cos=np.sum(d*e,axis=1)
    den=1.-cos**2
    if np.any(den<1.e-7):
        raise ValueError('Nearly parallel rays')
    v=b-a
    u=d@v
    w=e@v
    s=(u-cos*w)/den
    t=(cos*u-w)/den
    x1=a+s[:,None]*d
    x2=b+t[:,None]*e
    return .5*(x1+x2),np.linalg.norm(x1-x2,axis=1)


@dataclass(frozen=True)
class Sensor:
    angles: tuple
    sid: float
    sod: float
    spacing: tuple
    size: tuple
    shift: tuple=(0.,0.)
    shutter: tuple=(0.,0.)

    @property
    def principal(self):
        return (np.asarray(self.size[::-1])-1.)*.5+np.asarray(self.shift)

    def axes(self,model='nominal'):
        a,b=np.radians(self.angles)
        # World coordinates: patient left, posterior, superior.
        n=np.array([np.sin(a)*np.cos(b),-np.cos(a)*np.cos(b),np.sin(b)])
        left=np.array([1.,0.,0.])
        if model=='mechanical':
            # Alternative axis with left direction projected onto the detector.
            u=unit(left-n*left.dot(n))
        elif model=='shortest':
            # Minimal rotation of the zero detector about the normal to the two beams.
            z=np.array([0.,-1.,0.])
            if n.dot(z)<-.999999:
                raise ValueError('Ambiguous half-turn')
            axis=np.cross(z,n)
            u=left+np.cross(axis,left)+np.cross(axis,np.cross(axis,left))/(1+n.dot(z))
        else:
            u=unit(np.cross([0.,0.,1.],n))
        v=np.cross(u,n)
        if model=='mirror':
            u=-u
        return np.stack([u,v,n])

    def matrix(self,model='nominal'):
        if not (0.<self.sod<self.sid and min(self.spacing)>0 and min(self.size)>0):
            raise ValueError('Invalid source/detector geometry')
        if model not in ('nominal','shortest','mechanical','mirror','half_pixel','shutter',
                         'farther','nearer','less_roll','reverse_roll'):
            raise ValueError('Unknown geometry model')
        R=self.axes(model)
        if model in ('less_roll','reverse_roll'):
            sign=.25 if model=='less_roll' else -.25
            u=self.axes('shortest')[0]
            phi=sign*np.arctan2(u.dot(R[1]),u.dot(R[0]))
            c,s=np.cos(phi),np.sin(phi)
            R[:2]=np.array([[c,s],[-s,c]])@R[:2]
        p=self.principal.copy()
        if model=='shutter':
            p+=self.shutter
        if model=='half_pixel':
            p+=.5
        r,c=self.spacing
        K=np.diag([self.sid/c,self.sid/r,1.])
        K[:2,2]=p
        scale={'farther':1.03,'nearer':.97}.get(model,1.)
        return K@np.column_stack([R,[0.,0.,scale*self.sod]])

    def plane_projection(self,x):
        # Independent ray / sensor-plane intersection in physical lengths.
        u,v,n=self.axes()
        a=-n*self.sod
        d=a+n*self.sid
        t=self.sid/((x-a)@n)
        hit=(x-a)*t[:,None]+a
        return (hit-d)@np.column_stack([u,v])/np.array(self.spacing[::-1])+self.principal


def shift_world(P,delta):
    # A translated 3D object and translated source+detector retain identical projections.
    Q=P.copy()
    Q[:,3]-=P[:,:3]@delta
    return Q


def posterior(cameras,measurements,lam=.25,weak=False):
    """Gaussian centre prior for the common target, with iid off-centre table errors.
    Input pixels are rays, not known depths. Solve in the common world system.
    """
    if len(cameras)!=2 or len(measurements)!=2 or lam<0:
        raise ValueError('Expected two views and nonnegative variance ratio')
    info=np.zeros((3,3))
    rhs=np.zeros(3)
    for P,y in zip(cameras,measurements):
        c,d=rays(P,np.asarray(y).reshape(1,2))
        H=np.eye(3)-np.outer(d,d)
        info+=H
        rhs+=H@c
    prior=np.eye(3)
    if weak:
        d=np.linalg.eigh(info)[1][:,0]
        prior=np.outer(d,d)
    return np.linalg.solve(info+lam*prior,rhs)


def test():
    rng=np.random.default_rng(616)
    sensors=[Sensor(ab,1163.,735.,(.31,.38),(468,628),shift=(13.,-23.))
             for ab in [(35.,-22.),(-12.,32.),(-46.,-7.)]]
    Ps=[s.matrix() for s in sensors]
    P,Q,H=Ps
    x=rng.uniform(-42.,42.,(700,3))
    y,z,h=[project(M,x) for M in Ps]
    truth=np.stack([s.plane_projection(x) for s in sensors])
    error=float(np.max(abs(truth-[y,z,h])))
    assert error<1.e-8
    for s in sensors:
        R=s.axes()
        assert np.allclose(R@R.T,np.eye(3)) and np.isclose(np.linalg.det(R),-1.)
    zero=replace(sensors[0],angles=(0.,0.))
    assert np.allclose(zero.axes(),[[1,0,0],[0,0,-1],[0,-1,0]])
    assert np.allclose(replace(zero,angles=(90.,0.)).axes()[2],[1,0,0])
    assert np.allclose(replace(zero,angles=(-90.,0.)).axes()[2],[-1,0,0])
    assert np.allclose(replace(zero,angles=(0.,89.99999)).axes()[2],[0,0,1],atol=2.e-7)
    a,g=resection(P,Q,y,z)
    err=float(np.max(np.linalg.norm(x-a,axis=1)))
    assert err<1.e-8 and g.max()<1.e-8
    assert np.max(np.abs(posterior([P,Q],[y[0],z[0]],0.)-x[0]))<1.e-8
    delta=np.array([8.,-6.,4.])
    held_gap=float(np.median(np.linalg.norm(project(H,x+delta)-h,axis=1)))
    assert held_gap>1.
    for M in (P,Q):
        assert np.max(abs(project(shift_world(M,delta),x+delta)-project(M,x)))<1.e-8
    # Deliberately generated minimum-rotation camera, separated from the nominal rule.
    Pm,Qm,Hm=[s.matrix('shortest') for s in sensors]
    w,r=[project(M,x) for M in [Pm,Qm]]
    corrected,_=resection(Pm,Qm,w,r)
    wrong,_=resection(P,Q,w,r)
    assert np.max(abs(corrected-x))<1.e-8
    rot_error=float(np.median(np.linalg.norm(project(Hm,x)-project(H,wrong),axis=1)))
    assert rot_error>1.
    # Known random target and table positions. Held view measured at the mean position.
    mu=rng.normal(size=(1024,3))*16.
    stats={}
    for label,sd in [('fixed',0.),('offset',8.)]:
        ys=[project(M,mu+rng.normal(size=mu.shape)*sd) for M in (P,Q)]
        res=[]
        for lam in (0.,.25):
            estimates=np.stack([posterior([P,Q],q,lam) for q in zip(*ys)])
            res.append(float(np.sqrt(np.mean(np.sum((project(H,estimates)-project(H,mu))**2,axis=1)))))
        stats[label]=res
    assert stats['offset'][0]>stats['offset'][1] and stats['fixed'][1]>stats['fixed'][0]
    return dict(max_detector_px=error,max_stereo_u=err,held_gap_px=held_gap,
                wrong_roll_px=rot_error,rms_px=stats)

