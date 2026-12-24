"""Matched common-random-number comparison on exactly the original detector raster.

All scores are generated after the 16 pair files are locked. The two replay
offsets are excluded from reported means. Each new offset is shared across
all weight maps. No patient control input is read by freeze().
"""
import os
for name in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[name]='1'
import time, itertools, hashlib, gc, ctypes, sys
from pathlib import Path
import cv2 as cv
import numpy as np
from scipy import ndimage as ndi
from dc6_select import D,read,sha,write,project,sample_weights
import radius7_stability as rs
cv.setNumThreads(1)
cv.ocl.setUseOpenCL(False)
ROOT=D.parent/'seven'
LOG=ROOT.parents[1]/'log'
DEST=ROOT/'keys'
SEEDS=(7,19,47,83,151,233,311,499)
CHECK=(31,129)
KINDS=('systematic','exponential')
METHODS=('resample','paired_thin','axis_share','mild','soft')
METRICS=('dice','axis_f1','thin','axis_precision','coverage')
TOL=1.e-10
FREEZE=LOG/'keys7_freeze.json'
PROTOCOL=LOG/'keys7_protocol.json'


def peak():
    if os.name!='nt':
        return None
    stats=(ctypes.c_size_t*10)()
    stats[0]=ctypes.sizeof(stats)
    ctypes.windll.psapi.GetProcessMemoryInfo(ctypes.c_void_p(-1),ctypes.byref(stats),ctypes.sizeof(stats))
    return round(stats[1]/2**20,2)


def file_digest(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for chunk in iter(lambda:f.read(1024**2),b''):
            h.update(chunk)
    return h.hexdigest()


def digest(a):
    assert a.flags.c_contiguous
    return hashlib.sha256(memoryview(a)).hexdigest()


def rel_depth(P,masks,xyz):
    values=[]
    for p,m in zip(P,masks):
        dist=cv.distanceTransform(m.astype('u1'),cv.DIST_L2,cv.DIST_MASK_PRECISE)
        ratio=dist/np.maximum(ndi.maximum_filter(dist,size=9),1)
        q=project(p,xyz)
        values.append(ndi.map_coordinates(ratio,q[:,::-1].T,order=1,mode='grid-constant',prefilter=False))
    r=np.minimum(*values)
    return .25+.75*r/max(.01,r.mean())


def network_maps(score,xyz,center,size,P,masks):
    grid=(60*((xyz-center)*np.array([1.,-1.,1.])/size+.5)-.5).T
    p=ndi.map_coordinates(score,grid,order=1,mode='grid-constant')
    del grid
    w=.14+.86*np.minimum(4,p/max(1e-8,p.mean()))
    r=rel_depth(P,masks,xyz)
    return .75+.25*w,np.sqrt(w*r)


def artifact(k):
    return LOG/('keys7_'+k+'.npz')


def make_pair(k,pair_hash,previous,controls):
    src=D/'pairs'/(k+'.npz')
    prev=ROOT/'repeat'/src.name
    net=ROOT/'unet'/src.name
    assert file_digest(src)==pair_hash==previous['input']
    assert file_digest(prev)==previous['sha']
    net_sha=file_digest(net)
    with np.load(net,allow_pickle=False) as z:
        score=z['31']
        assert np.array_equal(score,z['129']) and score.shape==(60,60,60)
    with np.load(src,allow_pickle=False) as z:
        xyz=z['xyz'][z['ismain']].astype(float)
        assert len(z['P'])==len(z['masks'])==2
        mild,soft=network_maps(score,xyz,z['center'],float(z['size']),z['P'],z['masks'])
        x=z['x']
    assert net_sha==file_digest(net)
    with np.load(prev,allow_pickle=False) as z:
        assert np.array_equal(z['x'],x)
        offset=z['translation']
        weights=(z['uniform'],z['paired'],z['share'],mild,soft)
        old=z['delta']
    assert all(len(w)==len(xyz) and np.isfinite(w).all() and w.min()>0 for w in weights)
    assert np.all(weights[0]==1.)
    ids=np.arange(len(xyz))
    samples=np.empty((len(CHECK+SEEDS),len(KINDS),len(METHODS),7000),dtype='i')
    key_sha=[]
    for i,seed in enumerate(CHECK+SEEDS):
        # The main component has the same voxel ordering for all five methods.
        keys=np.random.default_rng(seed).standard_exponential(size=len(xyz))
        key_sha.append(digest(keys))
        for j,w in enumerate(weights):
            samples[i,0,j]=sample_weights(ids,w,seed)
            samples[i,1,j]=rs.exponential(w,keys)
            assert np.all(np.diff(samples[i,:,j],axis=-1)>0)
    fields=np.empty(samples.shape+(3,),dtype='f')
    for i in range(len(CHECK+SEEDS)):
        fields[i]=(xyz[samples[i]]+offset-x.astype(float)).astype('f')
    assert np.array_equal(old,fields[:,0,:3]) and np.isfinite(fields).all()
    for i,s in enumerate(CHECK):
        p=ROOT/('unet'+str(s))/src.name
        assert file_digest(p)==controls[s][k]['sha']
        with np.load(p,allow_pickle=False) as z:
            for j in (0,3,4):
                assert np.all(z[METHODS[j]]==fields[i,0,j])
    target=artifact(k)
    np.savez(target,x=x,indices=samples,delta=fields)
    return dict(sha=file_digest(target),weights=[digest(w) for w in weights],
                keys=key_sha,source=pair_hash,unet=net_sha,repeat=previous['sha'])


def freeze():
    protocol=dict(seeds=list(SEEDS),checks=list(CHECK),budget=7000,code=sha(__file__),
                  sampler=sha(rs.__file__),pair_sha=sha(D/'pairs/freeze.json'),
                  previous=sha(ROOT/'repeat/freeze.json'),schemes=list(KINDS),
                  scores=list(METHODS),metrics=list(METRICS))
    if PROTOCOL.exists():
        assert protocol==read(PROTOCOL)
    else:
        write(PROTOCOL,protocol)
    if FREEZE.exists():
        assert read(FREEZE)['protocol']==sha(PROTOCOL)
        return
    old=read(ROOT/'repeat/freeze.json')
    assert old['protocol']==sha(ROOT/'repeat/protocol.json')
    assert read(ROOT/'repeat/protocol.json')['seeds']==list(CHECK+SEEDS)
    controls={s:read(ROOT/('unet'+str(s))/'freeze.json') for s in CHECK}
    rec={}
    start=time.monotonic()
    for k,h in read(D/'pairs/freeze.json').items():
        rec[k]=make_pair(k,h,old['pairs'][k],controls)
        gc.collect()
        print('frozen pair',len(rec),peak(),round(time.monotonic()-start,1),flush=True)
    assert len(rec)==16
    write(FREEZE,dict(protocol=sha(PROTOCOL),pairs=rec))
    print('all sampling designs and checks locked',flush=True)


def score_pair(ev,k,frames,known):
    root=ev.BASE/k
    assert file_digest(root/'fit.json')==read(ev.BASE.parent/'freeze.json')[k]
    info=read(root/'fit.json')
    c,h=info['case'],info['held']
    assert h and h not in info['pair']
    P=np.asarray(info['cameras'][h],float)
    with np.load(artifact(k),allow_pickle=False) as z:
        pos=z['x']+z['delta']
    # Store references once and only one predicted mask at a time.
    refs=[]
    with ev.ZipFile(ev.ARCH/(c+'.zip')) as z:
        full=ev.manifest(z,c,h)
        maximum=max(r[2] for r in full.values())
        assert set(frames)=={j for j,r in full.items() if 4*r[2]>=3*maximum}
        for frame in frames:
            m=ev.verified(z,c,full[frame])
            target=ev.describe(m)
            dist=cv.distanceTransform(m,cv.DIST_L2,cv.DIST_MASK_PRECISE)
            thin=(target[1]&((dist-.5)*512./len(m)<=2.)).astype('u1')
            refs.append((target,thin,full[frame][2]/maximum))
    result=np.empty((len(SEEDS),len(KINDS),len(METHODS),len(METRICS)))
    worst=0.
    I=len(CHECK)
    for i,s in enumerate(CHECK+SEEDS):
        for d in range(len(KINDS)):
            if i<I and d!=0:continue
            for j,method in enumerate(METHODS):
                pred=ev.describe(ev.render(P,pos[i,d,j],len(m)))
                scores=np.stack([ev.metric(r,t,pred,a)[:5] for r,t,a in refs])
                if i<I:
                    for frame,v in zip(frames,scores):
                        key=s,k,frame,method
                        if key not in known:
                            assert j>=3
                            continue
                        ref=known.pop(key)
                        assert np.allclose(v,ref,atol=TOL,rtol=0.,equal_nan=True)
                        worst=max(worst,float(np.nanmax(abs(v-ref))))
                else:
                    result[i-I,d,j]=np.nanmedian(scores,axis=0)
    return c,result,worst


def report(ev,values,verification):
    # Equal weight to studies. Each method sees identical seed, pose and inputs.
    signs=np.array(list(itertools.product((-1.,1.),repeat=len(values))))
    aggregate=values.mean(0)
    retained=ev.table(ROOT/'repeat/seeds.csv')
    old={(int(r['seed']),r['method']):np.array([float(r[k]) for k in METRICS]) for r in retained}
    detail=[]
    summary=[]
    for d,kind in enumerate(KINDS):
        for j,method in enumerate(METHODS):
            for i,s in enumerate(SEEDS):
                row=dict(seed=s,sampler=kind,method=method)
                if d==0 and j<3:
                    assert np.allclose(aggregate[i,d,j],old[s,method],atol=TOL,rtol=0.)
                for t,k in enumerate(METRICS):
                    v=aggregate[i,d,j,t]
                    row[k]=v
                    row['delta_'+k]=v-aggregate[i,d,0,t]
                    row['vs_systematic_'+k]=v-aggregate[i,0,j,t]
                detail.append(row)
            diff=values[:,:,d,j]-values[:,:,d,0]
            direct=values[:,:,d,j]-values[:,:,0,j]
            joint=diff.mean(0)
            for t,k in enumerate(METRICS):
                x=diff[...,t]
                seed=x.mean(0)
                study=x.mean(1)
                other=direct[...,t].mean(0)
                loo=(study.sum()-study)/(len(study)-1)
                summary.append(dict(sampler=kind,method=method,metric=k,
                    value=float(aggregate[:,d,j,t].mean()),delta=float(seed.mean()),
                    seed_sd=float(seed.std(ddof=1)),sampling_se=float(seed.std(ddof=1)/np.sqrt(len(seed))),
                    positive_seeds=int(sum(seed>TOL)),positive_studies=int(sum(study>TOL)),
                    leave_min=float(loo.min()),leave_max=float(loo.max()),
                    sign_flip_2sided=float(np.mean(abs(signs@study)>=abs(study.sum())-TOL)),
                    joint_dice_thin_precision_seeds=int(np.sum((joint[:,0]>TOL)&(joint[:,2]>TOL)&(joint[:,3]>=-TOL))),
                    vs_systematic_same_method=float(other.mean()),
                    vs_systematic_same_method_positive_seeds=int(sum(other>TOL)),
                    vs_systematic_resample=float((aggregate[:,d,j,t]-aggregate[:,0,0,t]).mean()),
                    **verification))
            print(kind,method,*np.round(aggregate[:,d,j].mean(0),7),
                  'delta',*np.round(joint.mean(0),7),flush=True)
    DEST.mkdir(exist_ok=True,parents=True)
    ev.csvout(DEST/'seeds.csv',detail)
    ev.csvout(DEST/'summary.csv',summary)


def evaluate():
    lock=read(FREEZE)
    assert lock['protocol']==sha(PROTOCOL) and len(lock['pairs'])==16
    for k,r in lock['pairs'].items():assert file_digest(artifact(k))==r['sha']
    import cal6_visibility as ev
    assert ev.KEYS[:5]==METRICS
    selected=[(r['key'],int(r['frame'])) for r in ev.table(ev.CYCLE/'frames.csv')
              if r['cut']=='largest' and r['offset']=='0']
    assert len(selected)==len(set(selected))==173
    known={}
    for s in CHECK:
        for prefix,allowed in (('radius',METHODS[:3]),('unet',METHODS[3:])):
            path=ROOT/(prefix+str(s))/'frames.csv'
            if not path.exists():
                assert prefix=='unet'
                continue
            for row in ev.table(path):
                if row['method'] in allowed:
                    tag=s,row['case']+'_'+row['pair'],int(row['frame']),row['method']
                    assert tag not in known
                    known[tag]=np.array([float(row[m]) for m in METRICS])
    count=len(known)*len(METRICS)
    outputs={}
    error=0.
    start=time.monotonic()
    keys=sorted(set(k for k,_ in selected))
    assert len(keys)==15
    for i,k in enumerate(keys):
        frames=sorted(f for pair,f in selected if pair==k)
        c,result,err=score_pair(ev,k,frames,known)
        outputs.setdefault(c,[]).append(result)
        error=max(error,err)
        gc.collect()
        print('evaluated',i+1,peak(),round(time.monotonic()-start,1),flush=True)
    assert not known and count>=5190 and len(outputs)==5 and all(len(v)==3 for v in outputs.values())
    values=np.stack([np.mean(outputs[c],axis=0) for c in sorted(outputs)])
    assert values.shape==(5,8,2,5,5) and np.isfinite(values).all()
    verification=dict(replayed_values=count,replay_max_error=error,freeze_sha256=sha(FREEZE))
    report(ev,values,verification)
    print('passed',count,error,peak(),flush=True)


if __name__=='__main__':
    freeze()
    if '--lock-only' not in sys.argv:
        evaluate()
