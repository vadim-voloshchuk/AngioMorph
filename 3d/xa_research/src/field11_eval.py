"""Fixed geometry, two-input predictions, and a separate mask-free target clock.
The time-independent baseline uses no control-video signal. The synchronized
protocol gets target heart phase and global visibility, never its spatial map.
"""
import os
for v in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[v]='1'
from field11_data import (HOME,DATA,lock,sha,read,write,np,Path,cv,CYCLE,BASE,ml,sm,
                          time,sys,gc,clock_landmarks)
from seven_motion import clock
from cal6_visibility import render,describe,csvout,table,peak
from cal6 import project
from spread8 import fixed_mask
from scipy.special import expit
from itertools import product
import hashlib
BASELINE=HOME/'models'
EVAL=HOME/'audit'
LABELS=('static','motion','steady','shape','abundance','transport','shuffled','backwards','halfbeat','frozen','unrefined')
KEYS=sm.METRICS
SUBSETS=('all457','selected173','other284')
RASTERS=('native','fixed_area')
EPS=1.e-10
def plan():
    return dict(code=sha(__file__),inputs=sha(DATA/'freeze.json'),training=sha(BASELINE/'protocol.json'),
        options=list(LABELS),metrics=list(KEYS),rasters=list(RASTERS),groups=list(SUBSETS),layouts=[37,61],
        primary='transport vs original static and motion on all457. Strict rise of first four metrics in both rasters; at least 4/5 study Dice wins. Compare delay-free and permuted controls separately.',
        schedule='Third cine is used only via its pulse strength proxy and motion clock. Absolute timestamps are never equated across studies or injections. No target spatial feature in selection.',
        q='neural opacity times arrival and washout gates. Soft active budget N = round(7000*(.56+.36*v)) with v the five-point quantized global visibility; v taken from mask-free proxy. Fixed area equals native static within each layout.',
        held_free='Static and mean over all 12 positions for field-only variants, no held phase or visibility. Reported separately.',
        note='Two replicas pair layouts 37 and 61 with body and body817, respectively. Field-only positions receive no temporal selection.')
def parameters(bundle,r,tag):
    pre=tag+str(r)+'_'
    return {k[len(pre):]:x for k,x in bundle.items() if k.startswith(pre)}
def moments(t,interval):
    # Quantize time relative to the closer injection flank for repeatability.
    on,off=interval
    return np.round((t-on)*10.)/10.,np.round((off-t)*10.)/10.
def activation(a,b,p,mode):
    A=p['strength']
    d=p['lag'];w=p['width']
    if mode=='abundance':return A
    if mode=='backwards':d=-d
    if mode=='shuffled':
        j=np.random.default_rng(4118).permutation(len(A))
        d=d[j];w=w[j]
    return A*expit((a-d)/w)*expit((b+d)/(w*1.35))
def choose(t,interval,v,p):
    left,right=moments(t,interval)
    counts=np.rint(len(p['lag'])*(.56+.36*(np.rint(v*4)/4))).astype('i')
    result={'k':counts}
    for mode in ('transport','abundance','shuffled','backwards'):
        rows=[]
        for a,b,n in zip(left,right,counts):
            y=activation(a,b,p,mode)
            assert np.isfinite(y).all() and (y>=0).all() and n<=len(y)
            ids=np.argsort(-y,kind='stable')[:n]
            use=np.zeros(len(y),'u1')
            use[ids]=1
            rows.append(np.packbits(use))
        result[mode]=np.stack(rows)
        assert np.array_equal(np.unpackbits(result[mode],axis=1).sum(1),counts)
    return result
def test():
    g=np.linspace(-.4,.4,7000)
    p=dict(lag=g,strength=np.ones(len(g)),width=np.full(len(g),.11))
    t=np.array([.3,1.3])
    a=choose(t,[.3,1.3],np.ones(2),p)
    assert a['k'][0]==6440 and g[np.unpackbits(a['transport'][0])>0].mean()<0
    assert g[np.unpackbits(a['transport'][1])>0].mean()>0
    print('transport directions and quotas passed',flush=True)
def freeze():
    test()
    EVAL.mkdir(parents=True,exist_ok=True)
    lock(EVAL/'protocol.json',plan())
    if '--plan' in sys.argv:return
    models=read(BASELINE/'freeze.json')
    source=read(DATA/'freeze.json')
    assert set(models)==set(source) and len(source)==16
    marks={};summary={}
    for key,h in sorted(models.items()):
        p=BASELINE/(key+'.npz')
        assert sha(p)==h
        with np.load(p,allow_pickle=False) as z:bundle=dict(z)
        meta=BASE/key/'fit.json';assert sha(meta)==read(BASE.parent/'freeze.json')[key]
        m=read(meta);c=m['case'];target=m['held']
        for mode in ('steady','bolus'):
            for r in range(2):
                v=parameters(bundle,r,mode)
                summary.setdefault(mode,[]).append([*v['fit'],np.mean(np.linalg.norm(v['delta'],axis=1)),
                      np.mean(v['scale']),np.mean(v['strength']),np.std(v['lag']),np.mean(v['width'])])
        if not target:
            marks[key]=dict(model=h)
            continue
        assert target not in m['pair']
        pulse=CYCLE.parent/'pulse'/(c+'_'+target+'.npz')
        with np.load(pulse,allow_pickle=False) as q:
            t=q['t'];interval,v=clock_landmarks(t,q['visibility'])
        bins=np.rint(clock(c,m['pair'][0],target)*12).astype('i')%12
        record=dict(bins=bins)
        for r in range(2):
            s=choose(t,interval,v,parameters(bundle,r,'bolus'))
            record.update({k+str(r):a for k,a in s.items()})
        out=EVAL/p.name
        if not out.exists():np.savez_compressed(out,**record)
        with np.load(out,allow_pickle=False) as z:assert all(np.array_equal(z[k],a) for k,a in record.items())
        marks[key]=dict(model=h,indices=sha(out),timing=sha(pulse))
    assert sum('indices' in v for v in marks.values())==15
    lock(EVAL/'freeze.json',marks)
    names=['initial_fit','final_fit','mean_shift_u','motion_factor','attenuation','delay_sd_s','rise_width_s']
    csvout(EVAL/'train.csv',[dict(mode=k,pairs=16,replicas=2,**dict(zip(names,np.mean(v,0)))) for k,v in summary.items()])
    print('locked',len(marks),flush=True)
def bundle(key):
    entry=read(EVAL/'freeze.json')[key]
    assert 'indices' in entry
    def get(folder,verify):
        p=folder/(key+'.npz')
        assert sha(p)==verify
        with np.load(p,allow_pickle=False) as z:return dict(z)
    z=get(DATA,read(DATA/'freeze.json')[key]['sha'])
    fit=get(BASELINE,entry['model'])
    use=get(EVAL,entry['indices'])
    return z,fit,use
def evaluate(key):
    from cal6_visibility import ARCH,ZipFile,manifest,verified
    t=time.monotonic()
    z,f,U=bundle(key)
    path=BASE/key/'fit.json';assert sha(path)==read(BASE.parent/'freeze.json')[key]
    m=read(path);c=m['case'];h=m['held']
    P=np.asarray(m['cameras'][h],float);n=int(z['n'])
    labels=[];idx=[];area=[]
    with ZipFile(ARCH/(c+'.zip')) as archive:
        for i,r in sorted(manifest(archive,c,h).items()):
            mask=verified(archive,c,r)
            assert mask.shape==(n,n)
            labels.append(sm.reference(mask,describe))
            idx.append(i);area.append(int(mask.sum()))
    frames=len(idx)
    bins=U['bins'][idx]
    values=np.full((frames,2,len(LABELS),2,len(KEYS)),np.nan)
    sizes=np.zeros(values.shape[:-2])
    blind=np.zeros((frames,2,4,2,len(KEYS)))
    for r in range(2):
        x=z['points'][r];dx=z['motion'][r]
        base=render(P,x,n);k=int(base.sum())
        a=parameters(f,r,'steady')
        b=parameters(f,r,'bolus')
        def warp(p):
            return x[None]+p['delta'][None]+p['scale'][None,:,None]*dx
        moving=warp(b)
        fields=[np.broadcast_to(x,(12,*x.shape)),x+dx,warp(a),moving]
        def score(pos,ids):
            uv=project(P,pos)
            native,equal=fixed_mask(uv,n,k)
            assert int(equal.sum())==k
            assert np.array_equal(native,render(P,pos,n))
            def measure(y):return sm.scores(describe(y),[labels[l] for l in ids])
            A=measure(native)
            B=A if np.array_equal(native,equal) else measure(equal)
            return np.stack((A,B),axis=1),int(native.sum())/k
        for j,mode in enumerate(LABELS[:4]):
            arr=[];sz=[]
            for pos in fields[j][:1 if j==0 else 12]:
                v,sz0=score(pos,range(frames))
                arr.append(v);sz.append(sz0)
            blind[:,r,j]=np.mean(arr,0)
            p0=bins if j else np.zeros(len(bins),'i')
            values[:,r,j]=np.stack(arr)[p0,np.arange(frames)]
            sizes[:,r,j]=np.array(sz)[p0]
        for j,mode in enumerate(LABELS[4:],4):
            keep=mode if mode in ('abundance','shuffled','backwards') else 'transport'
            masks=U[keep+str(r)][idx]
            groups={}
            for l,bits in enumerate(masks):
                q=(bins[l]+6*int(mode=='halfbeat'))%12
                if mode=='frozen':q=0
                groups.setdefault((q,bits.tobytes()),[]).append(l)
            for (p0,bits),rows in groups.items():
                act=np.unpackbits(np.frombuffer(bits,'u1')).astype(bool)
                assert len(act)==len(x) and act.sum()==U['k'+str(r)][idx[rows[0]]]
                if mode=='frozen':pos=x+b['delta']
                elif mode=='unrefined':pos=x+dx[p0]
                else:pos=moving[p0]
                val,rel=score(pos[act],rows)
                values[rows,r,j]=val;sizes[rows,r,j]=rel
    assert np.isfinite(values[...,[0,1,3,4]]).all() and np.all(sizes>0)
    return c,np.array(area)/max(area),values,blind,sizes,round(time.monotonic()-t,1),peak()
def aggregate(records,which):
    # Median over frames first. Do not mix the two training runs before this step.
    groups=[];sizes=[]
    for group,total in enumerate((457,173,284)):
        subset={};area={};n=0
        for c,ratio,v,b,s in records:
            keep=(ratio>0,ratio>=.75,ratio<.75)[group]
            n+=int(keep.sum())
            subset.setdefault(c,[]).append(np.nanmedian((v if which=='clock' else b)[keep],axis=0))
            area.setdefault(c,[]).append(np.mean(s[keep],axis=0))
        assert n==total and len(subset)==5 and all(len(w)==3 for w in subset.values())
        groups.append(np.stack([np.mean(subset[k],0) for k in sorted(subset)]))
        sizes.append(np.stack([np.mean(area[k],0) for k in sorted(area)]))
    return np.stack(groups),np.stack(sizes)
def summarize(records,which):
    values,sizes=aggregate(records,which)
    signs=np.array(list(product([-1.,1.],repeat=5)))
    rows=[];gates=[];runs=[]
    for g,group in enumerate(SUBSETS):
        methods=LABELS if which=='clock' else LABELS[:4]
        for j,method in enumerate(methods):
            for l,layout in enumerate(['37','61','mean']):
                v=values[g,:,l,j] if l<2 else values[g,:,:,j].mean(1)
                for q,raster in enumerate(RASTERS):
                    runs.append(dict(subset=group,mode=which,method=method,layout=layout,render=raster,**dict(zip(KEYS,v[:,q].mean(0)))))
            current=values[g,:,:,j].mean(1)
            assert np.isfinite(current).all()
            for q,raster in enumerate(RASTERS):
                v=current[:,q]
                row=dict(subset=group,mode=which,method=method,render=raster,studies=len(v),
                  native_area=float(sizes[g,:,:,j].mean()) if which=='clock' else '',
                  **dict(zip(KEYS,v.mean(0))))
                rows.append(row)
                if which=='clock' and g==0 and q==0:
                    print('all457',method,*np.round(v.mean(0),6),flush=True)
            refs=('static','motion','shape','steady','abundance','shuffled','backwards','halfbeat','frozen','unrefined') if method=='transport' else ('static','motion')
            for ref in refs:
                if ref==method:continue
                dif=current-values[g,:,:,methods.index(ref)].mean(1)
                strict=(dif.mean(0)[:,:4]>EPS)
                joint=np.all(dif[:,:,:4]>EPS,axis=(1,2))
                row=dict(subset=group,mode=which,method=method,reference=ref,improved=int(strict.sum()),required=8,
                         joint_studies=int(joint.sum()))
                for q,tag in enumerate(('native','fixed')):
                    d=dif[:,q]
                    for i,k in enumerate(KEYS[:4]):
                        delta=d[:,i]
                        row[tag+'_'+k]=float(delta.mean())
                        row[tag+'_wins_'+k]=int((delta>EPS).sum())
                    delta=d[:,0]
                    row[tag+'_dice_loo_min']=(delta.sum()-delta.max())/4
                    row[tag+'_dice_loo_max']=(delta.sum()-delta.min())/4
                    row[tag+'_dice_tail']=float(np.mean(np.abs(signs@delta)>=abs(delta.sum())-EPS))
                gates.append(row)
    for name,data in [('summary',rows),('contrasts',gates),('replicas',runs)]:
        csvout(EVAL/(which+'_'+name+'.csv'),data)
    return rows
def score_all():
    from concurrent.futures import ProcessPoolExecutor
    assert read(EVAL/'protocol.json')==plan()
    marks=read(EVAL/'freeze.json')
    todo=[k for k,m in marks.items() if 'indices' in m]
    assert len(todo)==15
    records=[]
    with ProcessPoolExecutor(max_workers=2) as pool:
        for outcome in pool.map(evaluate,todo):
            records.append(outcome[:-2])
            print('view',len(records),'seconds','peak',*outcome[-2:],flush=True)
    a=summarize(records,'clock')
    b=summarize(records,'blind')
    ref=table(ml.OUT/'summary.csv');err=[]
    for row in a+b:
        if row['method']!='static' or row['render']!='native':continue
        old=next(v for v in ref if v['group']==row['subset'] and v['timing']=='cine_clock' and
            v['method']=='pair' and v['layout']==ml.MODEL and v['run']=='mean')
        err.extend(abs(float(old[k])-row[k]) for k in KEYS)
    assert max(err)<1.e-9 and len(err)==30
    lock(EVAL/'checks.json',dict(replay=max(err),compared=len(err),frames=457,studies=5,source_pairs=16))
    print('validated',len(err),max(err),flush=True)
if __name__=='__main__':
    if '--test' in sys.argv:test()
    elif '--evaluate' in sys.argv:score_all()
    else:freeze()
