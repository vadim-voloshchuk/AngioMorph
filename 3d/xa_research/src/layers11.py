"""Layer-inspired, non-neural XA contrast isolation. Local-only arrays.

The synthetic check and all movie predictions precede any manual-mask reads.
Only aggregate CSVs may leave the working directory.
"""
import os
for v in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS','BLIS_NUM_THREADS'):
    os.environ[v]='1'
import argparse, csv, ctypes, gc, hashlib, io, json, logging, time, warnings, zipfile
from pathlib import Path
import numpy as np
import cv2 as cv
cv.setNumThreads(1)
cv.ocl.setUseOpenCL(False)
OUT=Path(__file__).resolve().parents[1]/'out/eleven/layers'
N=256
Y,X=np.mgrid[:N,:N].astype('f')
XY=np.stack([X,Y],axis=-1)
DISC=(X-127.5)**2+(Y-127.5)**2<118**2
METHODS=('temporal','spatial','rigid','local','layers')
FRACTIONS=(.03,.01,.05)
ORDER=np.random.default_rng(41123).permutation(np.flatnonzero(DISC))
KINDS=('all457','high173','weak284')
RUNS=('full','block')
SEEDS=(281,823,1215,5189)
def read(p):return json.loads(Path(p).read_bytes())
def sha(p):
    with open(p,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def lock(p,d):
    if p.exists():
        if read(p)!=d:raise ValueError('Frozen record differs')
    else:p.write_text(json.dumps(d,indent=2,allow_nan=False),encoding='utf-8')
def table(p,rows):
    with p.open('w',encoding='utf-8',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0]);writer.writeheader();writer.writerows(rows)
def peak():
    if os.name=='nt':
        q=(ctypes.c_size_t*10)();q[0]=ctypes.sizeof(q)
        if ctypes.windll.psapi.GetProcessMemoryInfo(ctypes.c_void_p(-1),ctypes.byref(q),q[0]):
            return int(q[2]/2**20)
    return 0
def plan():
    return dict(code=sha(__file__),numpy=np.__version__,opencv=cv.__version__,seeds=list(SEEDS),
        side=N,methods=list(METHODS),fractions=list(FRACTIONS),runs=list(RUNS),
        clock='DICOM FrameIncrementPointer and explicit FrameTimeVector or FrameTime, seconds from frame 0',
        lock='All predictions before any manual masks. No learned parameters. Complete movie and out-of-block baselines.',
        primary='3 percent of the 256 grid. Fractional mask Dice, all frames. Full and three contiguous held time blocks. Equal view then study weight.',
        secondary='1 and 5 percent. Thin-axis coverage and correlation of top 3 percent signal with visible area. No tuning on clinical data.',
        split='Three equal elapsed-time windows. Fit reference and reference motion only from the two complementary windows. Test frame used to measure motion relative to this reference and to extract its own signal.',
        method='Global displacement, smooth local warp, spatially slow residual and multiscale dark ridge response. Independent engineering approximation, not the PIAD network.')
def blur(x,s):
    return cv.GaussianBlur(x,(0,0),s,borderType=cv.BORDER_REFLECT_101)
def warp(x,d):
    return cv.remap(x,XY+np.asarray(d,'f'),None,cv.INTER_LINEAR,borderMode=cv.BORDER_REFLECT_101)
def support(frames):
    high=frames.max(0);low=frames.min(0)
    fixed=(high-low)<=1
    edge=(high<=8)|(low>=245)|fixed
    # Burned-in light or dark labels and persistent high-gradient outlines.
    avg=frames.mean(0,dtype=np.float32)
    outline=(abs(avg-blur(avg,1.3))>32)&(high-low<12)
    reject=cv.dilate(np.uint8(edge|outline),np.ones((5,5),'u1')).astype(bool)
    return DISC&~reject
def prepare(frames):
    # A monotone attenuation proxy with a floor for processed 8-bit imagery.
    a=np.log(20.+frames.astype('f'))
    for t in range(len(a)):
        a[t]-=np.median(a[t][DISC])
    return a
def appearance(a,roi):
    y=blur(a,1.25)-blur(a,7.)
    return np.uint8(np.clip(128+850*blur(y*roi,1.0),0,255))
def motion(anchor,query,p):
    if p is None or len(p)<8:return np.zeros(2,'f'),np.zeros((N,N,2),'f')
    op=dict(winSize=(21,21),maxLevel=2,criteria=(3,14,.025))
    q,st,e=cv.calcOpticalFlowPyrLK(anchor,query,p,None,**op)
    rev,ok,_=cv.calcOpticalFlowPyrLK(query,anchor,q,None,**op)
    delta=q[:,0]-p[:,0]
    err=np.linalg.norm(rev[:,0]-p[:,0],axis=1)
    valid=(st[:,0]>0)&(ok[:,0]>0)&(err<1.6)&(np.linalg.norm(delta,axis=1)<17)
    if valid.sum()<6:return np.zeros(2,'f'),np.zeros((N,N,2),'f')
    offset=delta[valid]
    ij=(p[valid,0]/8).astype(int).clip(0,31)
    glob=np.median(offset,axis=0).astype('f')
    res=offset-glob
    weights=np.exp(-.4*err[valid]**2-.5*np.square(e[valid,0]/26.)-.5*np.square(np.linalg.norm(res,axis=1)/6.))
    # Robust displacement interpolation on a smooth tissue grid.
    acc=np.zeros((32,32,3),'f')
    np.add.at(acc,(ij[:,1],ij[:,0]),np.column_stack([res*weights[:,None],weights]))
    acc=blur(acc,1.95)
    local=acc[:,:,:2]/(.010+acc[:,:,2,None])
    local=cv.resize(local,(N,N),interpolation=cv.INTER_CUBIC)
    return glob,glob+local
def reference(arrays):
    a=np.stack(arrays)
    k=round(.72*(len(a)-1))
    a.partition(k,axis=0)
    return a[k].copy()
def encode(x,roi):
    return np.uint8(np.rint(255*(-np.expm1(-np.maximum(x,0)*7))))*roi
def ridge(im):
    x=blur(im,.56)
    # Opposite bright flanks penalize one-sided edges such as diaphragms.
    edge=np.zeros_like(x)
    for r in (2,4,7):
        a,b=np.rint(r/np.sqrt(2)).astype(int),r
        for dy,dx in ((0,b),(b,0),(a,a),(-a,a)):
            left=np.roll(x,(dy,dx),(0,1))
            right=np.roll(x,(-dy,-dx),(0,1))
            edge=np.maximum(edge,np.minimum(left-x,right-x))
    dog=.57*blur(im,3.2)+.43*blur(im,6.8)-x
    return np.maximum(dog,0),edge
def infer(frames,log,train,test):
    assert len(train)>3 and len(test)>0
    roi=support(frames[train])
    assert roi.mean()>.20
    anchor=appearance(log[train[0]],roi)
    p=cv.goodFeaturesToTrack(anchor,450,.002,7,mask=roi.astype('u1'),blockSize=5)
    move=[motion(anchor,appearance(x,roi),p) for x in log]
    temporal=reference([log[i] for i in train])
    rigid=reference([warp(log[i],move[i][0]) for i in train])
    tissue=reference([warp(log[i],move[i][1]) for i in train])
    output=np.zeros((len(METHODS),len(test),N,N),'u1')
    for j,k in enumerate(test):
        glob,d=move[k]
        inv=-warp(d,-d)
        im=log[k]
        temp=blur(temporal-im,.60)
        rg=blur(warp(rigid,-glob)-im,.60)
        residual=warp(tissue,inv)-im
        slow=blur(np.clip(residual,-.06,.06),8.)
        local=blur(residual-slow,.60)
        raw,flank=ridge(im)
        thin=.70*raw+.30*flank
        # The temporal residual rejects fixed dark structures. A weak
        # single-frame component preserves dark ridges visible for a long time.
        tube=np.maximum(local,0)*.62+np.maximum(rg-slow,0)*.20+.18*thin
        fused=np.sqrt(np.maximum(tube-.003,0)*thin)
        output[:,j]=[encode(v,roi) for v in (temp,raw,rg,local,fused)]
    return output,roi
def extract(frames,t):
    assert len(t)==len(frames) and np.all(np.diff(t)>0)
    bins=np.minimum(2,((t-t[0])*3/(t[-1]-t[0])).astype(int))
    log=prepare(frames)
    all_ids=np.arange(len(t))
    full,roi=infer(frames,log,all_ids,all_ids)
    other=np.zeros_like(full)
    for b in range(3):
        train=all_ids[bins!=b];test=all_ids[bins==b]
        assert not np.intersect1d(train,test).size
        z,_=infer(frames,log,train,test)
        other[:,test]=z
    assert not full[:,:,~roi].any()
    return full,other,roi,bins
def rankmap(score):
    # One common tie order, independent of geometry, training and labels.
    kmax=round(N*N*max(FRACTIONS))
    flat=score.ravel()
    top=ORDER[np.argpartition(-flat[ORDER].astype('i2'),kmax-1)[:kmax]]
    rank=np.argsort(-flat[top].astype('i2'),kind='stable')
    return top[rank]
def corr(x,y):
    if np.ptp(x)==0 or np.ptp(y)==0:return 0.
    return float(np.corrcoef(x,y)[0,1])
def synthetic(seed):
    rng=np.random.default_rng(seed)
    t=np.cumsum(rng.uniform(.058,.075,36));t-=t[0]
    fixed=blur(rng.normal(size=(N,N)).astype('f'),2.1)*.31
    soft=blur(rng.normal(size=(N,N)).astype('f'),8)*1.5
    for j in range(7):
        line=20+30*j+.0016*(X-132)**2
        fixed+=.165*np.exp(-((Y-line)/3)**2)
    soft+=.30*np.tanh((Y-135-.001*(X-90)**2)/5.)
    lines=[((109,46),(131,112),5,.0),((131,112),(142,162),4,.18),((142,162),(171,214),3,.35),
           ((131,112),(90,146),3,.19),((90,146),(47,155),2,.34),((142,162),(105,203),2,.37),
           ((131,112),(173,101),2,.2),((173,101),(205,110),1,.38),((90,146),(64,187),1,.35)]
    layers=[];delays=[]
    for a,b,w,delay in lines:
        for i in range(6):
            p=np.array(a);d=np.array(b)-p
            x=np.zeros_like(X)
            cv.line(x,np.rint(p+i*d/6).astype(int),np.rint(p+(i+1)*d/6).astype(int),1.,w)
            layers.append(blur(x,.65)*(min(1,w/3)**.5))
            delays.append(delay+.15*i/6.)
    data=[];truth=[];delta=[]
    g=np.array(layers);a=np.array(delays)
    for s in t:
        h=s*2*np.pi/.81
        d=np.float32([3*np.sin(2.4*s),2.3*np.cos(s*1.8)])
        u=np.stack([3*np.sin(Y/46+h),4.5*np.sin(X/59+2.6*s)],-1)
        v=np.stack([4*np.cos(h)+Y*.014*np.sin(h),3*np.sin(h)+X*.018*np.cos(h)],-1)
        amt=np.clip((s-.33-a)/.19,0,1)*np.clip((2.02+.36*a-s)/.37,0,1)
        contrast=warp(np.max(g*amt.astype('f')[:,None,None],axis=0),v+d)
        tissue=warp(soft,u+d)
        image=5.02+.04*np.sin(2.1*s)-warp(fixed,d)-tissue-.26*contrast
        raw=np.exp(image)+rng.normal(0,1.8,image.shape)
        raw[~DISC]=10.
        raw=np.uint8(np.clip(raw,1,255))
        cv.putText(raw,'S',(49,68),cv.FONT_HERSHEY_SIMPLEX,.45,255,1)
        data.append(raw)
        truth.append(contrast)
        delta.append(d)
    return np.stack(data),t,np.stack(truth),np.array(delta)
def synth_test():
    acc=[]
    for seed in SEEDS:
        x,t,truth,d=synthetic(seed)
        y,u,roi,bins=extract(x,t)
        masks=truth>.12
        pos=np.flatnonzero(masks.sum((1,2))>100)
        control=np.flatnonzero(truth.sum((1,2))==0)
        assert len(pos)>12 and len(control)>=4
        # A controlled translation check, independent of the two-layer mixture.
        a=appearance(prepare(x[:1])[0],roi)
        p=cv.goodFeaturesToTrack(a,450,.002,7,mask=roi.astype('u1'),blockSize=5)
        recovered,_=motion(a,warp(a,-np.float32([3.,-2.])),p)
        assert np.linalg.norm(recovered-[3.,-2.])<.6
        for ri,maps in enumerate((y,u)):
            for j,m in enumerate(maps):
                k=round(N*N*.03)
                dice=[];thin=[];signal=[]
                for idx,i in enumerate(m):
                    selected=rankmap(i)[:k]
                    signal.append(i.ravel()[selected].mean())
                    if idx in pos:
                        mask=masks[idx]
                        dice.append(2*mask.ravel()[selected].sum()/(mask.sum()+k))
                        narrow=(truth[idx]>.12)&(truth[idx]<.56)
                        thin.append(narrow.ravel()[selected].sum()/max(1,narrow.sum()))
                curve=truth.sum((1,2))
                signal=np.array(signal)
                arrival=lambda v:t[np.argmax(v>=.35*np.max(v))]
                acc.append([ri,j,np.mean(dice),np.mean(thin),corr(curve,signal),
                    np.mean(signal[control])/np.max(signal),abs(arrival(curve)-arrival(signal)),
                    abs(arrival(curve)-relative_onset(t,signal))])
        gc.collect()
    arr=np.array(acc).reshape(len(SEEDS),2,len(METHODS),-1)
    assert np.isfinite(arr).all()
    rows=[]
    for i,run in enumerate(RUNS):
        for j,k in enumerate(METHODS):
            v=arr[:,i,j,2:]
            rows.append(dict(mode=run,method=k,sequences=len(SEEDS),dice=v[:,0].mean(),
                 weak_recall=v[:,1].mean(),curve_r=v[:,2].mean(),blank_ratio=v[:,3].mean(),
                 arrival_mae_s=v[:,4].mean(),relative_mae_s=v[:,5].mean()))
    return rows

def clock(d):
    n=int(d.NumberOfFrames)
    p=int(d.FrameIncrementPointer)
    if p==0x00181065:
        delta=np.asarray(d.FrameTimeVector,dtype=np.float64)
        assert delta.shape==(n,) and delta[0]==0.
        t=np.cumsum(delta)
    elif p==0x00181063:
        t=np.arange(n)*float(d.FrameTime)
    else:raise ValueError('Missing explicit sampling information')
    assert np.all(np.diff(t)>0)
    return t/1000.
def series(archives):
    # Read only cine member names from verified local study containers.
    out=[]
    for p in sorted(archives.glob('C??.zip')):
        case=p.stem
        with zipfile.ZipFile(p) as z:
            views=sorted([nm.split('/')[1] for nm in z.namelist()
                          if nm.startswith(case+'/') and nm.endswith('/cine.dcm')])
            assert len(set(views))==len(views) and len(views) in (2,3) and set(views)<=set('ABC')
            out.extend((p,case,v,len(views)==3) for v in views)
    assert len(out)==17 and sum(q[-1] for q in out)==15
    return out
def loadcine(p,c,v):
    import pydicom
    fname=v+'/cine.dcm'
    logging.getLogger('pydicom').disabled=True
    with warnings.catch_warnings(),zipfile.ZipFile(p) as z:
        warnings.simplefilter('ignore',UserWarning)
        hashes=[s.split('  ',1)[0] for s in z.read(c+'/SHA256SUMS').decode('utf-8-sig').splitlines() if s.endswith('  '+fname)]
        raw=z.read(c+'/'+fname)
        assert len(hashes)==1 and hashlib.sha256(raw).hexdigest()==hashes[0]
        with io.BytesIO(raw) as stream:
            ds=pydicom.dcmread(stream,stop_before_pixels=True,specific_tags=['Rows','Columns','BitsStored','PhotometricInterpretation',
                 'NumberOfFrames','FrameTime','FrameTimeVector','FrameIncrementPointer'])
            assert ds.PhotometricInterpretation=='MONOCHROME2' and ds.Rows==ds.Columns and ds.BitsStored==8
            t=clock(ds)
            frames=np.empty((len(t),N,N),'u1')
            stream.seek(0)
            for i,image in zip(range(len(t)),pydicom.pixels.iter_pixels(stream),strict=True):
                cv.resize(image,(N,N),dst=frames[i],interpolation=cv.INTER_AREA)
    return frames,t,hashes[0]
def freeze(archives):
    sources=series(archives)
    cache=OUT/'private'
    cache.mkdir(exist_ok=True,parents=True)
    spec=plan()
    assert read(OUT/'protocol.json')==spec
    frozen={}
    start=time.monotonic()
    for p,c,v,_ in sources:
        name=c+'_'+v
        path=OUT/(name+'.npz')
        destination=cache/path.name
        item=cache/(name+'.json')
        if item.exists():
            rec=read(item)
            assert sha(path)==rec['signal'] and sha(destination)==rec['controls'] and rec['code']==spec['code']
        else:
            frames,t,digest=loadcine(p,c,v)
            full,blocked,roi,blocks=extract(frames,t)
            assert full.shape==blocked.shape==(len(METHODS),len(t),N,N)
            assert full[-1].max()>0 and not full[-1,:,~roi].any()
            np.savez_compressed(path,contrast=full[-1],t=t,roi=roi)
            np.savez_compressed(destination,full=full[:-1],blocked=blocked,blocks=blocks)
            rec=dict(signal=sha(path),controls=sha(destination),cine=digest,code=spec['code'])
            lock(item,rec)
            del full,blocked,frames
        frozen[name]=rec
        gc.collect()
        print('predicted',len(frozen),'seconds',round(time.monotonic()-start,1),'peak MiB',peak(),flush=True)
    lock(OUT/'freeze.json',frozen)
def relative_onset(t,v):
    # Crossing relative to the lower decile, not a percent of a biased maximum.
    low=np.quantile(v,.10)
    return t[np.argmax(v>=low+.35*(v.max()-low))]
def pixel_metrics(im,full,blocked):
    from skimage.morphology import skeletonize
    soft=cv.resize(im.astype('f'),(N,N),interpolation=cv.INTER_AREA).ravel()
    total=soft.sum(dtype=np.float64)
    axis=skeletonize(np.ascontiguousarray(im>0))
    narrow=axis&((cv.distanceTransform(im,cv.DIST_L2,cv.DIST_MASK_PRECISE)-.5)*512./len(im)<=2.)
    y,x=np.nonzero(narrow)
    native=((y+.5)*N/len(im)).astype(int)*N+((x+.5)*N/len(im)).astype(int)
    records=np.empty((2,len(METHODS),len(FRACTIONS),5))
    for j,maps in enumerate((full,blocked)):
        for k,m in enumerate(maps):
            ranks=rankmap(m)
            for i,f in enumerate(FRACTIONS):
                count=round(N*N*f)
                ix=ranks[:count]
                hits=soft[ix].sum(dtype=np.float64)
                thin=np.nan
                if len(native):
                    a=np.zeros(N*N,bool)
                    a[ix]=True
                    thin=a[native].mean()
                records[j,k,i]=[2*hits/(count+total),hits/count,hits/total,thin,
                                float(m.ravel()[ix].mean())/255.]
    return records
def evaluate_series(p,c,v,rec):
    # The first manual mask read takes place here, after the 17-film lock.
    from cal6_visibility import manifest,verified
    target=OUT/(c+'_'+v+'.npz')
    other=OUT/'private'/target.name
    assert sha(target)==rec['signal'] and sha(other)==rec['controls']
    with np.load(target,allow_pickle=False) as a,np.load(other,allow_pickle=False) as b:
        full=np.concatenate([b['full'],a['contrast'][None]])
        blocked=b['blocked']
        blocks=b['blocks']
        t=a['t']
        assert len(t)==full.shape[1]==blocked.shape[1] and np.all(np.diff(t)>0)
        assert not a['contrast'][:,~a['roi']].any() and set(blocks)=={0,1,2}
    with zipfile.ZipFile(p) as z:
        rows=manifest(z,c,v)
        ids=np.array(sorted(rows))
        area=np.array([rows[i][2] for i in ids],float)
        area/=area.max()
        m=[]
        for i in ids:
            im=verified(z,c,rows[i])
            m.append(pixel_metrics(im,full[:,i],blocked[:,i]))
    return dict(case=c,t=t[ids],blocks=blocks[ids],area=area,m=np.stack(m))
def pooled(pairs):
    groups={}
    for c,x in pairs:groups.setdefault(c,[]).append(x)
    return np.array([np.nanmean(q,axis=0) for q in groups.values()])
def summary(data):
    out=[]
    for group,total in zip(KINDS,(457,173,284)):
        parts=[];correlations=[];count=0;folds=0
        for d in data:
            use={'all457':np.ones_like(d['area'],bool),'high173':d['area']>=.75,'weak284':d['area']<.75}[group]
            if not np.any(use):continue
            val=d['m'][use]
            area=d['area'][use]
            count+=len(area)
            folds+=len(np.unique(d['blocks'][use]))
            parts.append((d['case'],np.nanmean(val[:,:,:,:,:4],axis=0)))
            if len(area)>3 and np.ptp(area)>0:
                x=np.apply_along_axis(lambda v:corr(v,area),0,val[...,4])
                correlations.append((d['case'],x))
        assert count==total and len(parts)==15
        z=pooled(parts)
        assert len(z)==5
        r=pooled(correlations)
        for i,run in enumerate(RUNS):
            for j,method in enumerate(METHODS):
                for k,frac in enumerate(FRACTIONS):
                    mean=np.nanmean(z[:,i,j,k],axis=0)
                    row=dict(group=group,mode=run,method=method,pixel_fraction=frac,pixels=round(N*N*frac),
                        frames=total,views=len(parts),studies=len(z),nonempty_blocks=folds,
                        dice=mean[0],precision=mean[1],recall=mean[2],thin_axis=mean[3],
                        area_r=np.mean(r[:,i,j,k]),r_views=len(correlations))
                    for ctrl in ('temporal','spatial','rigid','local'):
                        delta=z[:,i,j,k,0]-z[:,i,METHODS.index(ctrl),k,0]
                        loo=(delta.sum()-delta)/(len(delta)-1)
                        row['gain_'+ctrl]=delta.mean()
                        row['wins_'+ctrl]=int((delta>1.e-10).sum())
                        row['drop_min_'+ctrl]=loo.min()
                        row['drop_max_'+ctrl]=loo.max()
                    out.append(row)
    return out
def time_results(data):
    rows=[]
    for i,run in enumerate(RUNS):
        for j,method in enumerate(METHODS):
            items=[]
            for d in data:
                t=d['t']
                area=d['area']
                strength=d['m'][:,i,j,0,4]
                if area[0]>=.35 or np.ptp(area)<.45:continue
                target=t[np.argmax(area>=.35)]
                delta=relative_onset(t,strength)-target
                items.append((d['case'],np.array([delta,abs(delta),abs(t[np.argmax(strength)]-t[np.argmax(area)])])))
            if not items:continue
            z=pooled(items)
            rows.append(dict(mode=run,method=method,views=len(items),studies=len(z),
                relative_bias_s=z[:,0].mean(),relative_mae_s=z[:,1].mean(),peak_mae_s=z[:,2].mean()))
    return rows
def score(archives):
    assert read(OUT/'protocol.json')==plan()
    frozen=read(OUT/'freeze.json')
    assert len(frozen)==17
    sources=series(archives)
    for p,c,v,_ in sources:
        name=c+'_'+v
        assert frozen[name]['signal']==sha(OUT/(name+'.npz'))
        assert frozen[name]['controls']==sha(OUT/'private'/(name+'.npz'))
    results=[]
    for p,c,v,use in sources:
        if use:
            results.append(evaluate_series(p,c,v,frozen[c+'_'+v]))
            gc.collect()
            print('scored',len(results),'peak MiB',peak(),flush=True)
    rows=summary(results)
    times=time_results(results)
    table(OUT/'summary.csv',rows)
    if times:table(OUT/'timing.csv',times)
    for row in rows:
        if row['pixel_fraction']==.03:
            print(row['group'],row['mode'],row['method'],*[round(row[k],5) for k in ('dice','thin_axis','area_r')])

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archives',type=Path,default=Path('../work/batch/archives'))
    parser.add_argument('stage',choices=('synthetic','freeze','score','all'))
    args=parser.parse_args()
    OUT.mkdir(exist_ok=True,parents=True)
    if args.stage in ('synthetic','all'):
        rows=synth_test()
        table(OUT/'synthetic.csv',rows)
        for row in rows:
            print(row['mode'],row['method'],round(row['dice'],5),round(row['curve_r'],5),flush=True)
        if args.stage=='all':lock(OUT/'protocol.json',plan())
    if args.stage in ('freeze','all'):
        if not (OUT/'protocol.json').exists():
            assert (OUT/'synthetic.csv').exists()
            lock(OUT/'protocol.json',plan())
        freeze(args.archives)
    if args.stage in ('score','all'):
        score(args.archives)

if __name__=='__main__':main()
