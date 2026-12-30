"""Independent 3-D + time vascular phantom. No external images or input files."""
import os
for v in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS','VECLIB_MAXIMUM_THREADS'):
    os.environ[v]='1'
from pathlib import Path
import numpy as np
from scipy import sparse
from scipy.optimize import least_squares
from scipy.special import gamma
import sys,csv,time,json,hashlib,math,gc

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'out/eleven/transport'
TREES=(1173,1439,1831,2111)
# heart, breath, injection lag, missing frames, forward-model mismatch
CASES={'clean':(0,0,0,0,0),'heart':(1,0,0,0,0),'breath':(0,1,0,0,0),
       'motion':(1,1,0,0,0),'gaps':(1,1,0,1,0),'lag':(1,1,1,0,0),
       'combined':(1,1,1,1,0),'mismatch':(1,1,1,1,1)}
METHODS=('static','motion_only','instant','transport_static','heart_transport','breath_transport',
         'two_clocks','single_clock','slow','reversed','oracle')
PARAMS=('v0_mm_s','D0_mm2_s','tA_s','tB_s','amplitude_A','amplitude_B')
ANGLES=((-35,9),(28,-18),(72,20))
M=128
FOCAL=792.
SOURCE=600.
SIGMA=.55
FRAME=np.arange(67)/16.
PERIOD=12.8
OMEGA=2*np.pi*np.arange(161)/PERIOD
K=4
SCALE=.070
THRESH=.48
BINS=3
OFF=np.indices((11,11)).reshape(2,-1)-5
GROUPS=np.arange(15)
LEAVES=GROUPS>=7


def save(name,d):
    (OUT/name).write_text(json.dumps(d,indent=2,allow_nan=False),encoding='utf-8')


def csvout(name,records):
    with (OUT/name).open('w',encoding='utf-8',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=records[0].keys())
        writer.writeheader()
        writer.writerows(records)


def graph(seed):
    """Binary tree. Geometry in mm, constant section and speed within each edge."""
    rng=np.random.default_rng(seed)
    ends=np.array([[0,-16,0],[-13,-4,4],[12,-5,-5],[-24,9,-3],[-7,12,10],
                  [7,11,-11],[24,9,1],[-32,23,-12],[-22,27,6],[-15,33,1],
                  [-3,30,19],[3,32,-21],[16,28,-5],[20,32,12],[32,20,-7]],float)
    ends+=rng.uniform(-2.2,2.2,ends.shape)
    root=np.array([0.,-33.,1.])
    parent=(GROUPS-1)//2
    fraction=np.ones(len(ends))
    for k in range(7):
        a=rng.uniform(.31,.69)
        fraction[2*k+1:2*k+3]=fraction[k]*np.array([a,1.-a])
    speed=fraction**(1/3)
    radius=2.*speed
    lengths=[]
    polylines=[]
    samples=[]
    weights=[]
    owners=[]
    distances=[]
    bins=[]
    for i,b in enumerate(ends):
        a=root if i==0 else ends[parent[i]]
        u=np.linspace(0.,1.,256)[:,None]
        arc=(1-u)*a+u*b+np.sin(np.pi*u)*rng.uniform(-2.,2.,3)+np.sin(2*np.pi*u)*rng.uniform(-.5,.5,3)
        s=np.r_[0.,np.cumsum(np.linalg.norm(np.diff(arc,axis=0),axis=1))]
        L=float(s[-1])
        lengths.append(L)
        def interp(d):
            return np.stack([np.interp(d,s,q) for q in arc.T],axis=1)
        polylines.append(interp(np.linspace(0,L,21)))
        # Each third of an edge has equal midpoint quadrature mass.
        n=BINS*int(np.ceil(L/(.90*BINS)))
        d=L*(np.arange(n)+.5)/n
        samples.append(interp(d))
        weights.append(np.full(n,np.pi*radius[i]**2*L/n))
        owners.append(np.full(n,i))
        distances.append(d)
        bins.append(i*BINS+np.arange(n)//(n//BINS))
    depth=np.floor(np.log2(GROUPS+1)).astype(int)
    start=np.zeros((15,15))
    lengths=np.array(lengths)
    for i in range(1,15):
        p=parent[i]
        start[i]=start[p]
        start[i,p]=lengths[p]
    end=start+np.diag(lengths)
    def paths(owner,dist):
        return start[owner]+np.eye(15)[owner]*dist[:,None]
    owner=np.concatenate(owners)
    dist=np.concatenate(distances)
    obs=paths(owner,dist)
    knots=paths(np.repeat(GROUPS,BINS),np.ravel(lengths[:,None]*(np.arange(BINS)+.5)/BINS))
    v0=rng.uniform(83.,121.)
    d0=rng.uniform(18.,43.)
    arrival=rng.uniform(.39,.50)
    lag=(1 if TREES.index(seed)%2==0 else -1)*rng.uniform(.24,.33)
    return dict(seed=seed,root=root,parent=parent,ends=ends,depth=depth,L=lengths,
                frac=fraction,r=radius,speed=speed,disp=speed**.75,start=start,end=end,
                line=np.array(polylines),xyz=np.concatenate(samples),weight=np.concatenate(weights),
                owner=owner,dist=dist,bin=np.concatenate(bins),obs=obs,knots=knots,
                true=np.array([v0,d0,arrival,arrival+lag,1.,.86]))


def wave(w,scale=SCALE):
    # Unit peak gamma-variate inlet, shape K. Fourier convention exp(-i*w*t).
    area=scale*gamma(K)*np.exp(K-1)/(K-1)**(K-1)
    return area/(1+1j*w*scale)**K


def transfer(g,w,v0,D0,path):
    """Inverse-Gaussian first-passage kernels, cascaded over each path."""
    v=v0*g['speed'][:,None]
    D=D0*g['disp'][:,None]
    rate=-2j*w[None,:]/(v+np.sqrt(v*v+4j*D*w[None,:]))
    return np.exp(path@rate)


def concentrations(g,path,t,v0,D0,t0,amplitude=1.,scale=SCALE,w=OMEGA,clip=True):
    spectrum=transfer(g,w,v0,D0,path)*wave(w,scale)[None,:]
    spectrum[:,0]*=.5
    basis=np.exp(1j*(np.asarray(t)[:,None]-t0)*w)
    signal=(2./PERIOD)*amplitude*(basis@spectrum.T).real
    return np.maximum(0,signal) if clip else signal


def verification(g):
    v,D=g['true'][:2]
    Q=np.pi*g['r']**2*g['speed']*v
    errq=max(abs(Q[i]-Q[2*i+1]-Q[2*i+2]) for i in range(7))/Q[0]
    # Check every time step at every node and the full-period integrated dose.
    t=np.arange(1024)*PERIOD/1024
    a=concentrations(g,g['start'],t,v,D,.5,clip=False)
    b=concentrations(g,g['end'],t,v,D,.5,clip=False)
    node=max(np.max(abs(Q[i]*b[:,i]-Q[2*i+1]*a[:,2*i+1]-Q[2*i+2]*a[:,2*i+2]))
             for i in range(7))/Q[0]
    dose=abs((b[:,LEAVES]@Q[LEAVES]).sum()/(Q[0]*a[:,0].sum())-1)
    # Independent first two moments of the impulse response via time integration.
    trial=g['end'][[3,7,9,13]]
    w=np.arange(601)*(2*np.pi/PERIOD)
    h=transfer(g,w,v,D,trial)
    kernels=np.fft.irfft(h,n=4096,axis=1)*4096/PERIOD
    grid=np.arange(4096)*PERIOD/4096
    integral=kernels.sum(1)*PERIOD/4096
    mu=(kernels@grid)*PERIOD/4096
    var=(kernels@grid**2)*PERIOD/4096-mu**2
    theory=trial@(1/(g['speed']*v))
    truevar=trial@(2*g['disp']*D/(g['speed']*v)**3)
    moment=float(np.max(abs(mu-theory)))
    spread=float(np.max(abs(var-truevar)))
    assert max(errq,node,dose,np.max(abs(integral-1)))<1.e-9
    assert moment<1.e-6 and spread<1.e-6
    return dict(flow_relative=errq,node_tracer_relative=node,dose_relative=dose,
                transit_mean_s=moment,transit_variance_s2=spread)


def move(g,t,heart,breath,phase=0.,perturb=0.):
    """Each edge undergoes a rigid rotation about a moving proximal joint."""
    root=g['root'].copy()
    h=2.*np.pi*t/.86+phase+perturb*.18
    b=2.*np.pi*t/3.45+.7+.25*phase+perturb*.17
    if breath:
        root+=np.array([.65*np.cos(b),3.7*np.sin(b),1.2*np.sin(b+.22)])
    if heart:
        root+=np.array([1.2*np.sin(h),1.35*np.cos(h),.65*np.sin(h-.24)])
    a=heart*(.057*np.sin(h-.20*g['depth'])+.017*np.sin(2*h+.7*GROUPS))
    c=heart*(.041*np.cos(h-.22*GROUPS))
    R=np.zeros((15,3,3))
    R[:,0,0]=np.cos(a)
    R[:,0,1]=-np.sin(a)*np.cos(c)
    R[:,0,2]=np.sin(a)*np.sin(c)
    R[:,1,0]=np.sin(a)
    R[:,1,1]=np.cos(a)*np.cos(c)
    R[:,1,2]=-np.cos(a)*np.sin(c)
    R[:,2,1]=np.sin(c)
    R[:,2,2]=np.cos(c)
    start=np.vstack((g['root'],g['ends'][g['parent'][1:]]))
    shifts=np.empty_like(start)
    distal=np.empty_like(start)
    for i,p in enumerate(g['parent']):
        anchor=root if i==0 else distal[p]
        shifts[i]=anchor-R[i]@start[i]
        distal[i]=R[i]@g['ends'][i]+shifts[i]
    owner=g['owner']
    return np.einsum('ijk,ik->ij',R[owner],g['xyz'])+shifts[owner]


def rotation(angle):
    yaw,pitch=np.deg2rad(angle)
    f=np.array([np.sin(yaw)*np.cos(pitch),np.sin(pitch),np.cos(yaw)*np.cos(pitch)])
    h=np.array([np.cos(yaw),0.,-np.sin(yaw)])
    return np.stack([h,np.cross(f,h),f])


def operator(g,x,angle,blur=SIGMA):
    """Discrete line-integral proxy: volume elements deposited with unit-mass PSF."""
    coords=x@rotation(angle).T+[0,0,SOURCE]
    z=coords[:,2]
    uv=coords[:,:2]*(FOCAL/z[:,None])+(M-1)*.5
    pix=np.floor(uv+.5).astype('i')
    J=FOCAL**2*np.linalg.norm(coords,axis=1)/z**3
    variance=(.5*g['r'][g['owner']]*FOCAL/z)**2+blur**2
    a,b=pix.T[:,:,None]+OFF[:,None,:]
    assert min(a.min(),b.min())>=0 and max(a.max(),b.max())<M
    k=np.exp(-.5*((a-uv[:,0,None])**2+(b-uv[:,1,None])**2)/variance[:,None])
    k*=((g['weight']*J)/k.sum(1))[:,None]
    indices=b*M+a
    return indices.ravel(),k.ravel()


def raster(indices,w,conc):
    return np.bincount(indices,weights=(w.reshape(len(conc),-1)*conc[:,None]).ravel(),minlength=M*M)


def unmix(g,op,signal):
    """From detector pixels to 45 bin estimates. Do not see true concentrations."""
    idx,w=op
    compressed,inv=np.unique(idx,return_inverse=True)
    cols=np.repeat(g['bin'],OFF.shape[1])
    mat=sparse.csr_matrix((w,(inv,cols)),shape=(len(compressed),15*BINS))
    H=(mat.T@mat).toarray()
    b=mat.T@signal[compressed]
    strength=np.maximum(H.diagonal(),1.e-6)
    H+=np.diag(.002*strength+.01)
    return np.linalg.solve(H,b)


def true_parameters(g,case):
    p=g['true'].copy()
    if not case[2]:p[3]=p[2]
    return p


def observations(g,case,view):
    assert view in (0,1)
    heart,breath,_,gaps,error=case
    amplitude=true_parameters(g,case)
    # Seed is independent of case to pair noise and missingness across ablations.
    rng=np.random.default_rng([g['seed'],801,view])
    present=np.ones(len(FRAME),bool)
    draw=rng.random(len(FRAME))
    if gaps:
        present=draw>.30
        present[14+view*7:19+view*7]=False
    v,D=amplitude[:2]
    scale=SCALE*(1.22 if error and view else 1.)
    conc=concentrations(g,g['obs'],FRAME,v,D,amplitude[2+view],amplitude[4+view],scale)
    values=[]
    angle=ANGLES[view]
    phase=.86*view
    for j,t in enumerate(FRAME):
        noise=rng.normal(0,.026,M*M)
        if not present[j]:continue
        obs=operator(g,move(g,t,heart,breath,phase,error),angle,SIGMA+error*.12)
        signal=raster(*obs,conc[j])+noise
        est=obs if not error else operator(g,move(g,t,heart,breath,phase),angle)
        values.append(unmix(g,est,signal))
    return FRAME[present],np.array(values)


def estimate(g,series,shared):
    """Continuous robust fit. Estimated transit, dispersion, one or two clocks and gains."""
    w=OMEGA[:111]
    gain=wave(w)
    gain[0]*=.5
    timebasis=[(2/PERIOD)*np.exp(1j*t[:,None]*w) for t,_ in series]
    def expand(v):
        return np.insert(v,3,v[2]) if shared else v
    def objective(q):
        v,D,a,b,h,k=expand(q)
        T=transfer(g,w,v,D,g['knots'])*gain
        diffs=[]
        for (_,y),base,offset,amp in zip(series,timebasis,[a,b],[h,k]):
            fit=amp*(base@(T*np.exp(-1j*offset*w)).T).real
            diffs.append((fit-y).ravel())
        return np.concatenate(diffs)
    x=np.array([95.,26.,.42,.42,.95,.95])
    lo=np.array([52.,4.,.01,.01,.5,.5])
    hi=np.array([165.,90.,1.1,1.1,1.5,1.5])
    if shared:x,lo,hi=(np.delete(v,3) for v in (x,lo,hi))
    fit=least_squares(objective,x,bounds=(lo,hi),x_scale='jac',loss='soft_l1',f_scale=.075,
                      max_nfev=70,ftol=1.e-7,xtol=1.e-7)
    assert np.isfinite(fit.x).all() and fit.success
    return expand(fit.x)

def signals(g,p,vfactor=1.):
    return concentrations(g,g['obs'],FRAME,p[0]*vfactor,p[1],p[2],p[4])


def parameter_errors(g,case,fit):
    p=true_parameters(g,case)
    leaves=g['end'][LEAVES]
    ta=p[2]+leaves@(1/(g['speed']*p[0]))
    tb=fit[2]+leaves@(1/(g['speed']*fit[0]))
    return dict(v_mae_mm_s=abs(fit[0]-p[0]),v_mape_pct=100*abs(fit[0]/p[0]-1),
        D_mae_mm2_s=abs(fit[1]-p[1]),D_mape_pct=100*abs(fit[1]/p[1]-1),
        onset_A_mae_ms=1000*abs(fit[2]-p[2]),onset_B_mae_ms=1000*abs(fit[3]-p[3]),
        lag_mae_ms=1000*abs((fit[3]-fit[2])-(p[3]-p[2])),leaves_mae_ms=1000*np.mean(abs(ta-tb)),
        amp_A_mae=abs(fit[4]-p[4]),amp_B_mae=abs(fit[5]-p[5]))


def comparison(g,case,payload):
    # Only here, after the fit was locked, instantiate the control movie.
    heart,breath,_,_,error=case
    params=true_parameters(g,case)
    fit,single,global_fill=payload
    real=signals(g,params)
    recovered=signals(g,fit)
    slow=signals(g,fit,.60)
    tied=signals(g,single)
    all_one=np.ones(len(g['owner']))
    fine=LEAVES[g['owner']]
    rng=np.random.default_rng([g['seed'],649])
    pooled=np.zeros((len(METHODS),8))
    # C shares the injection trigger of A. The C camera is never a fit input.
    for i,t in enumerate(FRAME):
        operators={}
        def basis(h,b,err=0):
            if (h,b,err) not in operators:
                operators[h,b,err]=operator(g,move(g,t,h,b,0.,err),ANGLES[2],SIGMA+err*.12)
            return operators[h,b,err]
        ideal=basis(heart,breath,error)
        y=raster(*ideal,real[i])+rng.normal(0,.026,M*M)
        support=y>=THRESH
        active=(raster(*ideal,real[i]*fine)>=THRESH)&support
        moving=basis(heart,breath)
        rest=basis(0,0)
        pairs=((rest,all_one),(moving,all_one),(moving,all_one*global_fill[i]),(rest,recovered[i]),
               (basis(heart,0),recovered[i]),(basis(0,breath),recovered[i]),(moving,recovered[i]),
               (moving,tied[i]),(moving,slow[i]),(moving,recovered[-1-i]),(ideal,real[i]))
        assert len(pairs)==len(METHODS)
        for k,(op,c) in enumerate(pairs):
            estimated=raster(*op,c)
            valid=estimated>=THRESH
            pooled[k]+=[np.sum((estimated-y)**2),np.sum(y*y),np.sum(valid&support),np.sum(valid),
                        np.sum(support),np.sum(valid&active),np.sum(active),np.sum(abs(estimated-y))]
    stats=[]
    for err,energy,tp,size,target,fhit,ftotal,mae in pooled:
        assert min(target,size,ftotal)>0
        stats.append(dict(nrmse=np.sqrt(err/energy),dice=2*tp/(size+target),precision=tp/size,
                     recall=tp/target,terminal_recall=fhit/ftotal,excess=(size-tp)/target,
                     mae=mae/(M*M*len(FRAME))))
    return stats


def test():
    g=graph(TREES[0])
    x=move(g,.7,0,0)
    assert np.max(abs(x-g['xyz']))<1.e-10
    for t in (0.,.70,2.1):
        for h,b in ((1,0),(0,1),(1,1)):
            y=move(g,t,h,b)
            for i in GROUPS:
                idx=g['owner']==i
                a=np.linalg.norm(np.diff(g['xyz'][idx],axis=0),axis=1)
                d=np.linalg.norm(np.diff(y[idx],axis=0),axis=1)
                assert np.max(abs(a-d))<1.e-10
    tests=verification(g)
    idx,w=operator(g,x,ANGLES[0])
    unit=raster(idx,w,np.ones(len(x)))
    assert np.isclose(unit.sum(),w.sum())
    est=unmix(g,(idx,w),unit)
    assert np.mean(abs(est-1))<.04
    print('Passed conservation, impulse, rigid edge and unmixing checks',flush=True)
    return tests


def aggregates(values):
    return {k:float(np.mean([row[k] for row in values])) for k in values[0]}


def solve():
    start=time.monotonic()
    test()
    OUT.mkdir(exist_ok=True,parents=True)
    plan=dict(source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        seeds=list(TREES),conditions={k:list(v) for k,v in CASES.items()},angles=ANGLES,
        frames=len(FRAME),detector=M,focal_px=FOCAL,sdd_to_centre_mm=SOURCE,fps=16,methods=METHODS,
        visibility_mm=THRESH,noise_sd_mm=.026,source_shape=K,source_scale_s=SCALE,bins=BINS,
        clock_C='same injection and clock as A',fit='known graph, nominal motion, only noisy projection frames A and B',
        closure='verify per-time junction balances and full-cycle integrals',
        controls='assess pooled pixel-time Dice, terminal recall and relative L2 separately for each tree')
    save('protocol.json',plan)
    locked={}
    integrals=[]
    missing={}
    for i,seed in enumerate(TREES):
        g=graph(seed)
        integrals.append(verification(g))
        for name,case in CASES.items():
            series=[observations(g,case,j) for j in (0,1)]
            fit=estimate(g,series,False)
            single=estimate(g,series,True)
            # Strong uniform-intensity control from A, interpolated only for this baseline.
            t,y=series[0]
            uniform=np.interp(FRAME,t,np.mean(y,axis=1)).clip(0,1.3)
            locked[seed,name]=np.r_[fit,single,uniform]
            missing[seed,name]=1.-sum(len(z[0]) for z in series)/(2*len(FRAME))
        print('inputs',i+1,'/4',round(time.monotonic()-start,1),flush=True)
        gc.collect()
    buffer=np.ascontiguousarray(list(locked.values()),dtype='<f8')
    buffer.flags.writeable=False
    token=hashlib.sha256(buffer).hexdigest()
    save('freeze.json',dict(parameters_sha256=token,shape=list(buffer.shape),
        protocol_sha256=hashlib.sha256((OUT/'protocol.json').read_bytes()).hexdigest()))
    summary=[]
    params=[]
    cursor=0
    for i,seed in enumerate(TREES):
        g=graph(seed)
        for name,case in CASES.items():
            fit,single,uniform=np.split(buffer[cursor],[6,12])
            cursor+=1
            for method,p in [('two_clocks',fit),('single_clock',single)]:
                params.append((name,method,dict(missing=missing[seed,name],**parameter_errors(g,case,p))))
            stats=comparison(g,case,(fit,single,uniform))
            for method,value in zip(METHODS,stats):
                summary.append((name,method,value))
        print('controls',i+1,'/4',round(time.monotonic()-start,1),flush=True)
        gc.collect()
    assert hashlib.sha256(buffer).hexdigest()==token
    for file,results,methods in [('parameters.csv',params,('two_clocks','single_clock')),
                                ('summary.csv',summary,METHODS)]:
        rows=[]
        for name in (*CASES,'all'):
            for method in methods:
                values=[value for group,m,value in results if m==method and (group==name or name=='all')]
                row=dict(case=name,method=method,trees=len(TREES),scenarios=len(values),**aggregates(values))
                if file=='summary.csv':
                    base=[value for group,m,value in results if m=='instant' and (group==name or name=='all')]
                    row['wins_dice_vs_uniform_curve']=sum(int(a['dice']>b['dice']+1.e-10) for a,b in zip(values,base))
                rows.append(row)
                if name in ('combined','mismatch','all') and method in ('two_clocks','single_clock','instant'):
                    print(name,method,*np.round(list(aggregates(values).values()),4),flush=True)
        csvout(file,rows)
    save('checks.json',dict(seconds=round(time.monotonic()-start,1),frozen=True,
        conservation_max={k:max(d[k] for d in integrals) for k in integrals[0]},scenarios=len(TREES)*len(CASES),
        forecasts=len(summary),input_views=2,held_frames=len(FRAME)*len(TREES)*len(CASES)))


def main():
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--test', action='store_true', help='Only run conservation checks')
    parser.add_argument('--metrics-only', action='store_true', help='Generate the synthetic CSVs (default)')
    args = parser.parse_args()
    if args.test:
        test()
    else:
        solve()


if __name__ == '__main__':
    main()
