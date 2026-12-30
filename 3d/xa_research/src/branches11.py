"""Two-input, temporally informed Y matching with an explicit reject option.

Exploratory follow-up on previously scored projections. The generator needs
only two binary source masks, the matching two input time series and their
locked camera geometry. No omitted camera is used to place or choose a node.
"""
import junction10 as j
from junction10 import (np,cv,Path,cKDTree,ZipFile,immutable,hashlib,read,sha,
                        check,csv,json,argparse,dataclass,time)
from scipy.optimize import linear_sum_assignment
import gc
ROOT=j.HOME/'out'
OUT=ROOT/'eleven/branches'
CLOCK=ROOT/'dualclock'
METHODS=('junction10','geometry','profile','strict_t50','joint','joint_shuffle','joint_center')
CTRL=(('projected',0,1),('rotate_minus60',9,10),('rotate_plus60',10,11),('shift8_mean',1,9))
SEED=111401
NULL=.55
SCALE=176/512.
FRAC=np.array([4.,6.,9.,12.,15.])
DIAM=6.
SLOT=1./15
N_BINS=6

def protocol():
    return dict(code=sha(Path(__file__)),reference=sha(Path(j.__file__)),methods=list(METHODS),
        inputs='two source masks and masked local darkening in two acquisitions, measured times and drift',
        assignment='one-to-one linear sum assignment with private dummy column for each first-view node',
        unmatched_cost=NULL,shuffle_seed=SEED,training_root_px=DIAM,
        temporal='per-injection amplitude, profiles in 6 relative time bins, near and far intensity T50 only at observed onset',
        rejected_time='neutral when left censored, unreliable, separated by >1.6 nominal frames, or flat',
        primary='joint vs reconstructed junction10 and joint_shuffle, no selection',
        exploratory='strict paired T50 sparse in input-only pilot, add adjacent signed contrast order when T50 is absent',
        extra='joint_center moves to robust two-source mid-position. all pairs and assignments count in ceiling only',
        endpoint='unique triangulated candidates with a strict match on >=3 frames, plus consecutive runs, total hits, precision, coverage and sensitivity',
        strict='normalized center distance <=3, nearest eligible Y, feasible arms, max angle <=35 degrees, one-to-one',
        controls=['rotate +/-60 around fixed center','8 shifts by 8 px','second-view trace and arm permutation'],
        subsets=['all457','visible173'],context='retrospective, repeated use of same five studies; no new confirmatory cohort')

def dump(name,rows):
    with (OUT/(name+'.csv')).open('w',encoding='utf-8',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0].keys(),lineterminator='\n')
        writer.writeheader();writer.writerows(rows)

def sample(img,p):
    return cv.remap(np.ascontiguousarray(img,'f'),np.ascontiguousarray(p,'f').reshape(-1,1,2),
                    None,cv.INTER_LINEAR).reshape(p.shape[:-1])

def track(m,d,ref,points,drift):
    # Direct bidirectional flow against the guarded mask. The source of
    # displacement is restricted to that view. No trajectory gap filling.
    video=np.rint(255*np.clip(.55*m+.45*d,0.,1.)).astype('u1')
    start=np.ascontiguousarray(points,'f').reshape(-1,1,2)
    opts=dict(winSize=(11,11),maxLevel=2,criteria=(3,24,.02),flags=cv.OPTFLOW_USE_INITIAL_FLOW)
    uv=[];valid=[]
    for i,img in enumerate(video):
        if i==ref:
            uv.append(points.copy());valid.append(np.ones(len(points),bool));continue
        guess=(start+drift[i]-drift[ref]).astype('f')
        ahead,ok,_=cv.calcOpticalFlowPyrLK(video[ref],img,start,guess.copy(),**opts)
        back,good,_=cv.calcOpticalFlowPyrLK(img,video[ref],ahead,start.copy(),**opts)
        a=ahead[:,0,:]
        accepted=ok[:,0].astype(bool)&good[:,0].astype(bool)
        accepted&=np.linalg.norm(back[:,0,:]-points,axis=1)<=1.5
        accepted&=np.linalg.norm(a-guess[:,0,:],axis=1)<=12.
        accepted&=((a>=1)&(a<=174)).all(1)&np.isfinite(a).all(1)
        uv.append(np.where(accepted[:,None],a,points));valid.append(accepted)
    return np.stack(uv),np.stack(valid)

def crossing(y,valid,t):
    # Estimate the first resolved rising front in a *single* injection.
    n=len(t)
    check(n>=3 and valid.shape==y.shape,'Unexpected trace shape')
    high=np.max(np.where(valid,y,0.),axis=0)
    threshold=.5*high
    state=(y>=threshold)&valid
    hit=np.argmax(state,axis=0)
    row=np.arange(y.shape[1])
    i=np.maximum(hit-1,0);k=np.minimum(hit+1,n-1)
    left,right=y[i,row],y[hit,row]
    ok=(hit>0)&(hit<n-1)&(high>=.09)&valid[i,row]&valid[k,row]
    ok&=(valid.sum(0)>=4)&(t[hit]-t[i]<=1.6*SLOT)&(t[k]-t[hit]<=1.6*SLOT)
    ok&=(right-left>=.015)&(y[k,row]>=.75*threshold)
    at=t[i]+(t[hit]-t[i])*(threshold-left)/np.maximum(.001,right-left)
    return np.where(ok,at,np.nan)

def geometry(mask):
    y,axes=j.junctions(mask)
    take=y.good
    kept=j.Junctions(*[x[take] for x in (y.xy,y.degree,y.arms,y.widths,y.quality)])
    # Anchor near and far samples to the actual input skeleton if close.
    # A missing distal station does not license a measurement on a neighbour.
    line=kept.xy[:,None,None,:]+kept.arms[:,:,None,:]*FRAC[None,None,:,None]
    dist,near=cKDTree(axes).query(line,workers=1)
    return kept,axes[near],dist<=(1.+FRAC*.175)

@dataclass(frozen=True)
class Trace:
    profile:np.ndarray
    slope:np.ndarray
    quality:np.ndarray
    move:np.ndarray
    trend:np.ndarray

def lead(signal,support,t):
    # Signed discrete area for a pair of observed, locally varying traces.
    # Near then far yields positive area for a traveling pulse. No gap
    # bridging. This is an ordering proxy, never a recovered propagation time.
    near,far=signal[...,0],signal[...,1]
    obs=support.all(-1)
    neighbor=obs[1:]&obs[:-1]&(np.diff(t)[:,None,None]<=1.6*SLOT)
    ds=np.diff(signal,axis=0)
    flux=near[:-1]*far[1:]-far[:-1]*near[1:]
    total=np.sum(np.where(neighbor,flux,0.),axis=0)
    valid=(neighbor.sum(0)>=3)&((abs(ds)*neighbor[...,None]).sum(0).min(-1)>.12)
    path=np.sqrt((ds*ds).sum(-1))
    scale=np.sum(np.where(neighbor,path*(near[:-1]+far[:-1])*.5,0.),axis=0)
    return np.where(valid,np.tanh(2*total/np.maximum(.05,scale)),np.nan)

def traces(z,which,mask,P,roots,arms,possible):
    pull=lambda k:z[k+str(which)]
    m,d,t,drift=map(pull,('mask','dark','t','drift'))
    duration=t[-1]-t[0]
    check(m.shape==d.shape==(len(t),176,176) and (np.diff(t)>0).all(),'Incomplete dualclock')
    a=176/len(mask)
    H=np.array([[a,0,a*.5-.5],[0,a,a*.5-.5],[0,0,1.]])
    check(np.array_equal(H@P,pull('P')),'Input camera provenance mismatch')
    r=cv.resize(mask.astype('f'),(176,176),interpolation=cv.INTER_AREA)
    matches=np.flatnonzero(np.max(abs(m-r),axis=(1,2))<1.e-6)
    check(len(matches)==1,'Ambiguous input anchor')
    ref=matches[0]
    origin=roots.xy*SCALE+.5*a-.5
    uv,valid=track(m,d,ref,origin,drift)
    delta=uv-origin
    # Median displacement only on independently observed frames. Do not
    # translate anchors with little reliable tracking support.
    move=np.array([np.median(w[q],axis=0) if q.sum()>=4 else np.zeros(2)
                   for w,q in zip(delta.transpose(1,0,2),valid.T)])/SCALE
    line=arms*SCALE+.5*a-.5
    signal=np.empty((len(t),len(roots),3,2))
    support=np.empty_like(signal,dtype=bool)
    for i in range(len(t)):
        xy=line+delta[i,:,None,None,:]
        on=possible&((xy>0)&(xy<175)).all(3)&valid[i,:,None,None]
        # d is already the masked local log darkening, not a dye concentration.
        x=sample(cv.GaussianBlur(d[i],(0,0),.48),xy)
        cover=sample(cv.GaussianBlur(m[i],(0,0),.48),xy)
        signal0=.75*x+.25*cover
        for g,ids in enumerate((slice(None,2),slice(2,None))):
            points=on[...,ids]
            count=points.sum(-1)
            support[i,:,:,g]=count>=2
            signal[i,:,:,g]=(signal0[...,ids]*points).sum(-1)/np.maximum(1,count)
    onset=crossing(signal.reshape(len(t),-1),support.reshape(len(t),-1),t).reshape(-1,3,2)
    slope=np.tanh((onset[...,1]-onset[...,0])/SLOT)
    # Only the relative portion of the observed injection is compared. Each
    # series has its own normalization and no interpolation over missing times.
    times=(t-t[0])/duration
    segment=np.minimum((times*N_BINS).astype(int),N_BINS-1)
    profile=[]
    scale=np.maximum(.09,np.max(np.where(support,signal,0.),axis=0))
    for k in range(N_BINS):
        usable=support&(segment[:,None,None,None]==k)
        count=usable.sum(0)
        val=(signal*usable).sum(0)/(np.maximum(count,1)*scale)
        profile.append(np.where(count>0,val,np.nan))
    profile=np.stack(profile,-1).reshape(len(roots),3,-1)
    quality=support.mean((0,3))
    return Trace(profile,slope,quality,move,lead(signal,support,t))

def shuffle(rec,rng):
    # Destroy the link of the second input's temporal descriptors with its
    # anatomical candidate while preserving complete near/far trace pairs.
    n=len(rec.move)
    i=rng.permutation(n)[:,None]
    k=np.stack([rng.permutation(3) for _ in range(n)])
    return Trace(rec.profile[i,k],rec.slope[i,k],rec.quality[i,k],rec.move,rec.trend[i,k])

@dataclass(frozen=True)
class Catalog:
    ids:np.ndarray
    perm:np.ndarray
    model:np.ndarray
    measures:np.ndarray
    cost:np.ndarray
    centered:np.ndarray

def catalogue(a,b,P,Q,scale,tree,first,second):
    i,k=np.indices((len(a),len(b))).reshape(2,-1)
    xs,gaps=j.resection(P,Q,a.xy[i]*scale,b.xy[k]*scale)
    residual=np.maximum(np.linalg.norm(j.project(P,xs)/scale-a.xy[i],axis=1),
                        np.linalg.norm(j.project(Q,xs)/scale-b.xy[k],axis=1))
    ok=np.flatnonzero(residual<=DIAM)
    dist=tree.query(xs[ok],workers=1)[0]
    ok=ok[dist<=3.]
    shifted,_=j.resection(P,Q,(a.xy[i[ok]]+first.move[i[ok]])*scale,
                              (b.xy[k[ok]]+second.move[k[ok]])*scale)
    dx=shifted-xs[ok]
    dx*=np.minimum(1.,4./np.maximum(1.e-6,np.linalg.norm(dx,axis=1)))[:,None]
    rec=[]
    for e,h in enumerate(ok):
        start,end=i[h],k[h]
        n=j.beam(P,a.xy[start]*scale,a.arms[start])
        m=j.beam(Q,b.xy[end]*scale,b.arms[end])
        x=xs[h]
        proposals=np.cross(n[None,:,:],m[j.PERM])
        poses=np.flatnonzero(np.linalg.norm(proposals,axis=2).min(1)>=.08)
        if not len(poses):continue
        choices=j.PERM[poses]
        rays=j.unit(proposals[poses])
        _,directions,_=j.screen(P,x,rays.reshape(-1,3))
        signs=(directions.reshape(-1,3,2)*a.arms[start]).sum(2)
        rays*=np.where(signs>=0,1.,-1.)[:,:,None]
        take=j.separation(rays)>=15.
        err=np.zeros(len(rays))
        for H,ref in ((P,a.arms[start]),(Q,b.arms[end][choices])):
            _,uv,lens=j.screen(H,x,rays.reshape(-1,3))
            take&=lens.reshape(-1,3).min(1)/scale>=3.
            err=np.maximum(err,j.angle((uv.reshape(-1,3,2)*ref).sum(2)).max(1))
        take&=err<=j.MAX_ANGLE
        if not take.any():continue
        radii=a.widths[start]
        ds=tree.query(x+rays[take,:,None,:]*j.SAMPLES[None,None,:,None],workers=1)[0]
        distance=tree.query(x,workers=1)[0]
        for c,hyp in enumerate(np.flatnonzero(take)):
            perm=choices[hyp];arm=rays[hyp]
            radii2=b.widths[end][perm]
            penalty=np.mean(np.minimum(abs(np.log((radii+.35)/(radii2+.35))),1.))
            support=np.minimum(ds[c].max(1)/3.,1.).mean()
            loss=(.30*residual[h]/DIAM+.12*err[hyp]/j.MAX_ANGLE+.16*distance/3.
                  +.22*support+.20*penalty)
            thin=np.maximum(radii,radii2)<=2.
            rec.append(([start,end],perm,np.vstack([x,arm]),
                        [thin.any(),residual[h],gaps[h],err[hyp],*thin],loss,x+dx[e]))
    check(len(rec)>0,'Empty catalog')
    return Catalog(*[np.asarray(v) for v in zip(*rec)])

def costs(bank,a,b):
    f=bank.ids[:,0,None];g=bank.ids[:,1,None]
    r=bank.perm
    v=abs(a.profile[f[:,0]]-b.profile[g,r])
    q=np.sqrt(a.quality[f[:,0]]*b.quality[g,r])
    shared=np.isfinite(v)
    # Unknown bins and insufficiently tracked arms receive neutral costs.
    h=np.where(shared,np.minimum(v/.6,1.),.5).mean(2)
    profile=(q*h+(1.-q)*.5).mean(1)
    s1=a.slope[f[:,0]];s2=b.slope[g,r]
    valid=np.isfinite(s1)&np.isfinite(s2)
    slope=np.where(valid,abs(s1-s2)/2,.5)
    # A minimally resolved direction must be consistent both in sign and
    # between-arm ordering. Unobserved parts stay at the neutral cost.
    d1=s1-np.roll(s1,1,axis=1);d2=s2-np.roll(s2,1,axis=1)
    order=np.where(valid&np.roll(valid,1,axis=1),abs(d1-d2)/4,.5)
    directional=(.75*slope+.25*order).mean(1)
    base=.65*bank.cost+.22*profile
    u=a.trend[f[:,0]];v=b.trend[g,r]
    known=np.isfinite(u)&np.isfinite(v)
    proxy=np.where(known,abs(u-v)/2,.5)
    mixed=np.where(valid,.75*slope+.25*order,proxy).mean(1)
    return base+.13*.5,base+.13*directional,base+.13*mixed,valid,known

def reject(cost,indices,shape):
    # Unmatched B items are unassigned, each A has its own rejection column.
    x,y=shape
    cost=np.asarray(cost)
    grid=np.full((x,x+y),10.)
    grid[np.arange(x),y+np.arange(x)]=NULL
    best=np.full((x,y),-1,int)
    for idx,(r,k) in enumerate(indices):
        if cost[idx]<min(grid[r,k],NULL):
            grid[r,k]=cost[idx]
            best[r,k]=idx
    i,k=linear_sum_assignment(grid)
    use=k<y
    out=best[i[use],k[use]]
    check((out>=0).all() and (cost[out]<NULL).all(),'Bad rejection')
    return out

def prediction(model,details,n,d):
    geom=np.array(model,float).reshape(-1,4,3)
    geom[:,0]+=d
    return j.Prediction(immutable(geom),immutable(np.asarray(details,float).reshape(-1,7)),None,{},n)

def pair(source,cine,var):
    with np.load(source,allow_pickle=False) as z:
        masks,P,cloud,x=z['masks'],z['P'],z['xyz'],z['x']
    n=len(masks[0]);scale=n/512.
    check(len(masks)==len(P)==2,'Expected two views')
    d=j.displacement(dict(x=x,P=P),var)
    tree=cKDTree(cloud)
    original,_=j.reconstruct(masks,P,tree)
    result={'junction10':prediction([v[3] for v in original],[v[4:] for v in original],n,d)}
    views=[geometry(m) for m in masks]
    with np.load(cine,allow_pickle=False) as z:
        a,b=[traces(z,i,m,p,*v) for i,(m,p,v) in enumerate(zip(masks,P,views))]
    roots=[v[0] for v in views]
    dims=tuple(map(len,roots))
    bank=catalogue(*roots,*P,scale,tree,a,b)
    profile,t50,joint,valid,known=costs(bank,a,b)
    shuffled=costs(bank,a,shuffle(b,np.random.default_rng(SEED)))[2]
    sel={}
    for tag,cost in zip(METHODS[1:6],(bank.cost,profile,t50,joint,shuffled)):
        ix=reject(cost,bank.ids,dims)
        sel[tag]=ix
        result[tag]=prediction(bank.model[ix],bank.measures[ix],n,d)
    ix=sel['joint']
    center=bank.model[ix].copy()
    center[:,0]=bank.centered[ix]
    result['joint_center']=prediction(center,bank.measures[ix],n,d)
    # Diagnostic upper bound before exclusivity or temporal scoring. All
    # admissible alternatives remain available. No winner per view is inferred.
    _,code=np.unique(bank.ids,axis=0,return_inverse=True)
    total_pairs=int(code.max())+1
    stats=dict(eligible_input_roots=sum(dims),possible_pairs=total_pairs,
               alternatives=len(code),assigned=len(ix),rejected_input_roots=sum(dims)-2*len(ix),
               tracked_arms=sum(len(r.quality.ravel()) for r in (a,b)),
               both_onsets=sum(int(np.isfinite(r.slope).sum()) for r in (a,b)),
               joint_arms=len(ix)*3,comparable_onsets=int(valid[ix].sum()),
               any_comparable=int(valid[ix].any(1).sum()),three_comparable=int(valid[ix].all(1).sum()),
               comparable_proxy=int(known[ix].sum()),full_proxy=int(known[ix].all(1).sum()),
               changed_t50_vs_profile=len(np.setdiff1d(sel['strict_t50'],sel['profile'])),
               changed_profile=len(np.setdiff1d(ix,sel['profile'])),
               changed_geometry=len(np.setdiff1d(ix,sel['geometry'])),
               changed_shuffle=len(np.setdiff1d(ix,sel['joint_shuffle'])))
    return result,prediction(bank.model,bank.measures,n,d),immutable(code),stats

def extract():
    sources=read(j.SOURCE/'freeze.json')
    variance=read(j.SOURCE.parent/'variance.json')
    cines=read(CLOCK/'inputs.json')
    prior=read(j.LAYOUT/'protocol.json')
    check(len(sources)==16 and set(sources)==set(cines),'Input folds')
    check(prior['source']==sha(j.SOURCE/'freeze.json') and
          prior['variance']==sha(j.SOURCE.parent/'variance.json'),'Mismatched geometry')
    items={}
    for key in sorted(sources):
        p=j.SOURCE/(key+'.npz');f=CLOCK/(key+'-train.npz')
        check(sha(p)==sources[key] and sha(f)==cines[key],'Input checksum')
        items[key]=pair(p,f,variance[key])
        gc.collect()
        print('Frozen input pair',len(items),'peak MiB',j.peak(),flush=True)
    check(sum(len(row[0]['junction10'].geometry) for row in items.values())==244,'Reference mismatch')
    return items

def fingerprint(data):
    h=hashlib.sha256()
    for results,oracle,codes,stats in data.values():
        for p in [*results.values(),oracle]:
            for a in (p.geometry,p.measurements):
                check(not a.flags.writeable,'Mutable input geometry')
                h.update(a.tobytes())
        check(not codes.flags.writeable,'Mutable pair set')
        h.update(codes.tobytes())
    return h.digest()

def image(z,case,r,n):
    label,digest,count=r
    raw=z.read(case+'/'+label)
    check(hashlib.sha256(raw).hexdigest()==digest,'Mask integrity mismatch')
    m=cv.imdecode(np.frombuffer(raw,'u1'),cv.IMREAD_GRAYSCALE)>0
    check(m.shape==(n,n) and int(m.sum())==count,'Mask layout mismatch')
    return m

def bound(ids,raw,code):
    # Count distinct source root pairs that could ever pass the unperturbed
    # centre/angle tests if assignment conflicts were ignored. Count a pair
    # as repeated only if ONE fixed arm permutation passes on >=3 frames.
    dist=raw[:,j.SCORES.index('trivalent_distance')]
    direct=raw[:,j.SCORES.index('directions3')]>0
    check(direct.shape==dist.shape,'Bound matrix')
    out=dict(frames=len(ids),alternatives=len(code),root_pairs=int(code.max())+1)
    for name,v in [('root',dist<=3),('strict',direct)]:
        one=np.zeros((len(ids),out['root_pairs']),bool)
        for u,t in zip(one,v): np.logical_or.at(u,code,t)
        out[name+'_positions']=int(one.sum())
        out[name+'_any']=int(one.any(0).sum())
        out[name+'_three']=int(len(np.unique(code[v.sum(0)>=3])))
    return out

def summarize(screen,indices,obs,q,control,a,b,ninputs):
    # Keep each perturbation independent. The eight translations below are
    # averaged, including counts, after measuring per-perturbation recurrences.
    freq=j.repeat_score(indices,obs[:,a:b])
    strict=obs[:,a:b,:,j.SCORES.index('strict')]
    count=lambda v:float(v.sum()/(b-a))
    n=len(screen.center)
    out=dict(nodes=n,frames=len(indices),positions=n*len(indices),resolvable=int(screen.resolvable.sum()),
             input_roots=ninputs,observed_ys=int(q.sum()),hits=count(strict),
             strict_thin=count(obs[:,a:b,:,j.SCORES.index('strict_thin')]),
             root_hits=count(obs[:,a:b,:,j.SCORES.index('degree3')]),
             loose_hits=count(obs[:,a:b,:,j.SCORES.index('strict8')]),
             unique=count(freq['any']),repeated=count(freq['three']),consecutive=count(freq['three_consecutive']),
             half_frames=count(freq['repeat']),frames_hit=count(strict.any(2)))
    check(out['consecutive']<=out['repeated']<=out['unique']<=out['nodes'],'Inconsistent recurrence')
    check((strict.sum(2)<=q[:,None]).all(),'One-to-one constraint failed')
    return out

def totals(rows):
    return {k:sum(r[k] for r in rows) for k in rows[0]}

def rates(r):
    def div(x,y):return x/y if y else 0.
    return dict(precision=div(r['hits'],r['positions']),sensitivity=div(r['hits'],r['observed_ys']),
                node_coverage=div(r['unique'],r['nodes']),repeat_rate=div(r['repeated'],r['nodes']),
                frame_coverage=div(r['frames_hit'],r['frames']),assigned_fraction=div(2*r['nodes'],r['input_roots']))

def collect(items,archives):
    # Phase boundary: locked arrays and both cameras precede any evaluation reads.
    frozen=fingerprint(items)
    baseline=j.omit_stage({key:args[0]['junction10'] for key,args in items.items()})
    cameras=read(j.CAMERAS/'freeze.json')
    projections={}
    for key,(case,h,ref) in baseline.items():
        path=j.CAMERAS/'pred'/key/'fit.json'
        check(sha(path)==cameras[key],'Held camera changed')
        H=np.asarray(read(path)['cameras'][h],float)
        candidates,oracle,code,stats=items[key]
        screens={name:j.projection(p,H) for name,p in candidates.items()}
        check(np.array_equal(screens['junction10'].center,ref.center),'Changed old projection')
        projections[key]=(case,h,screens,j.projection(oracle,H))
    check(fingerprint(items)==frozen,'Changed during projection')
    aggregates={};envelopes={};statsrows=[]
    for ix,(key,(case,h,screens,all_screen)) in enumerate(projections.items()):
        candidates,oracle,code,stats=items[key]
        statsrows.append(stats)
        records={tag:[] for tag in METHODS}
        envelope=[];counts=[]
        with ZipFile(archives/(case+'.zip')) as z:
            frames=j.manual(z,case,h)
            ids=np.array(sorted(frames))
            area=np.array([frames[i][2] for i in ids])
            for i in ids:
                mask=image(z,case,frames[i],oracle.n)
                obs,axes=j.junctions(mask)
                counts.append(int(obs.good.sum()))
                for tag,screen in screens.items():
                    records[tag].append(j.compare(screen,obs,axes))
                envelope.append(j.compare(all_screen,obs,axes)[0].T.copy())
        counts=np.array(counts)
        envelope=np.array(envelope)
        for subset,sel in [('all457',np.ones(len(ids),bool)),('visible173',4*area>=3*area.max())]:
            upper=bound(ids[sel],envelope[sel],code)
            envelopes.setdefault(subset,[]).append(upper)
            for tag in METHODS:
                raw=np.asarray(records[tag])[sel]
                for ctrl,lo,hi in CTRL:
                    row=summarize(screens[tag],ids[sel],raw,counts[sel],ctrl,lo,hi,stats['eligible_input_roots'])
                    if tag not in ('junction10','joint_center') and ctrl=='projected':
                        check(row['hits']<=upper['strict_positions'] and row['repeated']<=upper['strict_three'],
                              'Invalid upper bound')
                    aggregates.setdefault((subset,tag,ctrl),[]).append((case,row))
        gc.collect()
        print('Scored fixed projection',ix+1,'peak MiB',j.peak(),flush=True)
    check(fingerprint(items)==frozen,'Inputs were modified')
    report(aggregates,envelopes,statsrows)

def report(groups,envelopes,stats):
    rows=[];study={};comparisons=[]
    check(len(groups)==2*len(CTRL)*len(METHODS),'Incomplete evaluation')
    for (subset,tag,control),data in groups.items():
        cases=sorted(set(k for k,_ in data))
        check(len(data)==15 and len(cases)==5,'Missing folds')
        v=totals([r for _,r in data])
        check(v['frames']==(457 if subset=='all457' else 173),'Masked frame count')
        a=rates(v)
        r=dict(subset=subset,method=tag,control=control,studies=len(cases),pairs=len(data),**v,**a)
        if tag=='junction10' and subset=='all457' and control=='projected':
            check((v['nodes'],v['positions'],v['hits'],v['unique'],v['repeated'])==(221,6718,7.,7.,0.),
                  'Exact static reference failed')
        per=[]
        for case in cases:
            folds=[x for c,x in data if c==case]
            check(len(folds)==3,'Rotation count')
            per.append({k:np.mean([rates(x)[k] for x in folds]) for k in a})
        for name in a:
            r['macro_'+name]=float(np.mean([d[name] for d in per]))
        study[subset,tag,control]=per
        rows.append(r)
    for subset in envelopes:
        order=['junction10','geometry','profile','strict_t50','joint_shuffle']
        for tag in ('joint','joint_center'):
            for ref,ctrl in [(s,'projected') for s in order]+[(tag,k) for k,_,_ in CTRL[1:]]:
                for name in ('precision','sensitivity','node_coverage','repeat_rate'):
                    current,base=[np.array([r[name] for r in study[subset,a,b]]) for a,b
                                  in [(tag,'projected'),(ref,ctrl)]]
                    delta=current-base
                    loo=(delta.sum()-delta)/4
                    comparisons.append(dict(subset=subset,method=tag,reference=ref,control=ctrl,metric=name,
                                            mean=current.mean(),baseline=base.mean(),delta=delta.mean(),
                                            studies=len(delta),wins=int((delta>1e-12).sum()),losses=int((delta< -1e-12).sum()),
                                            leave_one_min=loo.min(),leave_one_max=loo.max()))
    dump('summary',rows)
    dump('comparison',comparisons)
    dump('ceiling',[dict(subset=k,**totals(v)) for k,v in envelopes.items()])
    dump('inputs',[dict(pairs=len(stats),**totals(stats))])

def synthetic():
    j.synthetic()
    t=np.arange(12)*SLOT
    near=np.array([0,0,.1,.7,.9,1.,.8,.4,.1,0.,0.,0.])
    far=np.roll(near,2)
    s=np.stack([near,far],1)
    good=np.ones_like(s,bool)
    v=crossing(s,good,t)
    check(np.isclose(v[1]-v[0],2*SLOT),'Synthetic lag')
    u=s[:,None,None,:];m=good[:,None,None,:]
    check(lead(u,m,t).item()>0 and lead(u[...,::-1],m,t).item()<0,'Reversed arrival')
    broken=t.copy();broken[3:]+=SLOT*3
    check(np.isnan(crossing(s,good,broken)[0]),'Gap bridged')
    check(np.isnan(crossing(s[5:],good[5:],t[5:])).all(),'Censored front')
    indices=np.array([[0,0],[1,0],[0,1],[1,1],[2,2]])
    selected=reject([.2,.22,.21,.53,.9],indices,(3,3))
    check(set(selected)=={1,2},'Null and assignment')
    check(np.array_equal(reject([.8]*5,indices,(3,3)),[]),'Forced pair')
    # Six artificial cyclic alternatives can hit six frames while no
    # individual geometry repeats on three of them.
    test=np.zeros((6,len(j.SCORES),6))
    test[:,j.SCORES.index('directions3')]=np.eye(6)
    result=bound(np.arange(6),test,np.zeros(6,int))
    check(result['strict_any']==1 and result['strict_three']==0,'Mixed candidates')
    print('Synthetic temporal, gap, reversed propagation, rejection and recurrence checks passed',flush=True)

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archives',type=Path,default=Path('../work/batch/archives'))
    parser.add_argument('--test',action='store_true')
    parser.add_argument('--inputs',action='store_true')
    args=parser.parse_args()
    synthetic()
    if args.test:return
    OUT.mkdir(exist_ok=True,parents=True)
    path=OUT/'protocol.json'
    if path.exists():check(read(path)==protocol(),'Protocol mismatch')
    else:path.write_text(json.dumps(protocol(),indent=2),encoding='utf-8')
    data=extract()
    check(len(fingerprint(data))==32,'Freeze failed')
    progress=dict(pairs=len(data),methods=list(METHODS),nodes={name:sum(len(r[0][name].geometry)
                    for r in data.values()) for name in METHODS},
                    full_catalog=sum(len(r[1].geometry) for r in data.values()),arrays='immutable')
    verify=OUT/'freeze.json'
    if verify.exists():check(read(verify)==progress,'Aggregate freeze mismatch')
    else:verify.write_text(json.dumps(progress,indent=2),encoding='utf-8')
    if args.inputs:return
    collect(data,args.archives)
    print('Verified counts, frozen inputs and masks. Peak MiB',j.peak())

if __name__=='__main__':main()
