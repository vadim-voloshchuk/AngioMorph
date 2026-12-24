"""Synthetic-only integration test, with optional upstream Dyna3DGR. No patient inputs."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent/'src'))
from five_xa import *
import five_cardio as ca

def phantom():
    # A trunk and two daughters. Only the two inputs are used by fitters.
    rng=np.random.default_rng(42)
    a=np.linspace(0,1,680)
    curves=[np.stack([1.2*np.sin(np.pi*a),29*a-29,3*np.sin(np.pi*a)],-1)]
    for sign in (-1,1):
        curves.append(np.stack([sign*19*a,26*a,sign*8*a**2],-1))
    X=np.vstack(curves)+.62*rng.normal(size=(2040,3))
    def field(t):
        theta=2*np.pi*t[:,None]
        return np.stack([(2.6+.02*X[:,1])*np.sin(theta),
            (.9-.024*X[:,0])*np.cos(theta),(1.4+.03*X[:,1])*np.sin(theta+.45)],-1)
    target=field(np.arange(12)/12)
    v=dict(xyz=X,cardiac=np.zeros_like(target))
    for j,ang in enumerate((-.65,.71,1.52)):
        c,s=np.cos(ang),np.sin(ang)
        R=np.array([[c,0,s],[0,1,0],[-s,0,c]])
        P=np.array([[450,0,48],[0,450,48],[0,0,1]])@np.column_stack([R,[0,0,430]])
        if j==2:return v,put(target),put(P)
        t=np.linspace(0,1,34)
        u=2.3*t+.23*j+.044*np.sin(2*np.pi*t)
        mass=1.45*(.87-.2*np.cos(2*np.pi*t))
        # Independent soft reference using direct line-centre rasterization + blur
        # rather than the training projector.
        from scipy.ndimage import gaussian_filter
        y=(X[None]+field(u))@P[:,:3].T+P[:,3]
        p=y[...,:2]/y[...,2:]
        frames=[]
        for q,m in zip(p,mass):
            pix=np.zeros((96,96))
            ii=np.round(q).astype(int)
            np.add.at(pix,(ii[:,1],ii[:,0]),m)
            frames.append(1-np.exp(-gaussian_filter(pix,1.18)))
        for k,r in dict(P=P,mask=frames,dark=frames,drift=np.zeros((len(t),2)),t=t,u=u).items():
            v[k+str(j)]=np.asarray(r)

def main():
    print('Numerical checks',sanity(),ca.check(),flush=True)
    data,target,P=phantom()
    obs=Observations(data,96)
    def score(f):
        err=(f-target).norm(dim=-1).mean()
        pos=obs.x[None]+f
        g=(pos@P[:,:3].T+P[:,3])
        gt=(obs.x[None]+target)@P[:,:3].T+P[:,3]
        xy=(g[...,:2]/g[...,2:]-gt[...,:2]/gt[...,2:]).norm(dim=-1).mean()
        return [float(err),float(xy)]
    base=score(T.zeros_like(target))
    print('static',base,flush=True)
    methods=[(ca.Cardio,'card_linear'),(ca.Cardio,'cardio')]
    if '--dyna' in sys.argv:
        import five_dyna as dy
        print('Dyna3DGR',dy.check(),flush=True)
        methods.append((dy.Model,'dyna'))
    record=dict(static=base)
    for cls,name in methods:
        T.manual_seed(701)
        net=cls(obs,name)
        fields,stats=run_one(net,701,185,4)
        scores=score(fields[name])
        record[name]=scores
        assert np.isfinite(scores).all() and stats['train_last']<stats['train_first']
        print(name,scores,'half-cycle',score(fields[name].roll(6,0)),flush=True)
    if '--save' in sys.argv:
        OUT.mkdir(exist_ok=True,parents=True)
        dump(OUT/'phantom.json',record)
if __name__=='__main__':main()
