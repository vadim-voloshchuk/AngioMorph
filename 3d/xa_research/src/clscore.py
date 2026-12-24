"""Binary clDice on frozen dense projections, with the original 2-px axis F1."""
from ceiling import (np,cv,Path,ZipFile,read,save,peak,sha,SRC,SYNC,
                     ARCH,time,gc,describe,compare,transform,csvout,csv)
from dense_inverse import infer
from deform import project

OUT=SRC.parent/'clscore'
RIG=SRC.parent/'scalexa'
DUAL=SRC.parent/'dualclock'
BASE=SYNC/'check3d'
MODES=('static','dual','dual_motion')


def cldice(ref,pred):
    """Topological precision, topological sensitivity and harmonic mean."""
    truth,truth_skeleton=ref[:2]
    predicted,pred_skeleton=pred[:2]
    n=cv.countNonZero(pred_skeleton)
    m=cv.countNonZero(truth_skeleton)
    if not n or not m:
        raise ValueError('This protocol expects two nonempty skeletons')
    precision=cv.countNonZero(cv.bitwise_and(pred_skeleton,truth))/n
    sensitivity=cv.countNonZero(cv.bitwise_and(truth_skeleton,predicted))/m
    cl=2*precision*sensitivity/(precision+sensitivity) if precision+sensitivity else 0.
    return dict(tprec=precision,tsens=sensitivity,cldice=cl)


def test():
    a=np.zeros((20,20),'u1')
    a[6,4:13]=1
    b=a.copy()
    b[6,9:13]=0
    ref=describe(a)
    val=cldice(ref,describe(b))
    assert val['tprec']==1. and val['tsens']==5/9
    assert abs(val['cldice']-5/7)<1.e-12
    assert cldice(ref,ref)['cldice']==1.
    shifted=describe(np.roll(a,1,axis=0))
    assert cldice(ref,shifted)['cldice']==0.
    assert compare(ref,shifted)['axis_f1']==1.
    return val


def evaluate(key,register,fields,selected):
    assert sha(RIG/(key+'.npz'))==register['sha']
    assert sha(DUAL/(key+'.npz'))==fields['sha']
    assert sha(SRC/key/'motion.npz')==register['source']
    assert sha(BASE/'pred'/key/'fit.json')==read(BASE/'freeze.json')[key]
    meta=read(BASE/'pred'/key/'fit.json')
    c=meta['case'];h=meta['held']
    assert h and h not in meta['pair']
    P=np.asarray(meta['cameras'][h],float)
    with np.load(RIG/(key+'.npz'),allow_pickle=False) as d:
        params=d['regular_near']
    with np.load(SRC/key/'motion.npz',allow_pickle=False) as d:
        x=d['xyz']
    with np.load(BASE/'pred'/key/'guarded_largest.npz',allow_pickle=False) as d:
        assert np.array_equal(x,d['xyz']) and np.array_equal(d['pred'],d[h])
        static=d['pred'].astype('u1')
    n=len(static)
    uv=project(P,x)
    sel=[(j,t) for name,j,t in selected if name==key]
    phases=sorted(set((t+i)%12 for j,t in sel for i in [0,6]))
    cache={}
    with np.load(DUAL/(key+'.npz'),allow_pickle=False) as d:
        for label in MODES[1:]:
            delta=d[label]
            assert delta.shape==(12,len(x),3)
            for t in phases:
                dense=infer(static,uv,project(P,x+delta[t]))
                cache[label,t]=np.packbits(dense,axis=1)
    out=[]
    with ZipFile(ARCH/(c+'.zip')) as z:
        for j,t in sel:
            data=z.read(f'{c}/{h}/masks/frame_{j:04d}.png')
            ref=describe((cv.imdecode(np.frombuffer(data,'u1'),0)>0).astype('u1'))
            for label in MODES:
                for off in ([0] if label=='static' else [0,6]):
                    pred=static if label=='static' else np.unpackbits(cache[label,(t+off)%12],axis=1,count=n)
                    for name,y in [('raw',pred),('regular_near',transform(pred,*params[j]))]:
                        obj=describe(y)
                        v=compare(ref,obj)
                        out.append(dict(key=key,frame=j,phase=t,offset=off,setting=name,
                                        method=label,**cldice(ref,obj),axis_f1=v['axis_f1'],dice=v['dice']))
    return out


def summarize(rows):
    with (SRC.parent/'scaledense/frames.csv').open(encoding='utf-8-sig') as fp:
        previous={(q['key'],int(q['frame']),q['method']):q for q in csv.DictReader(fp)
                  if q['support']=='dense'}
    with (SRC.parent/'dense_inverse/frames.csv').open(encoding='utf-8-sig') as fp:
        old={(q['case']+'_'+q['pair'],int(q['frame']),q['method']):q for q in csv.DictReader(fp)}
    for r in rows:
        k=r['key'],r['frame'],r['method']
        if r['setting']=='regular_near':
            v=previous[k]
            fk,dk=('wrong_axis','wrong') if r['offset'] else ('axis_f1','dice')
        else:
            v=old[k]
            fk,dk=(None,'opposite') if r['offset'] else ('axis_f1','dice')
        assert abs(float(v[dk])-r['dice'])<1.e-10
        if fk:assert abs(float(v[fk])-r['axis_f1'])<1.e-10
    folds=[];summary=[]
    keys=sorted(set(r['key'] for r in rows))
    assert len(keys)==15
    metrics=('cldice','tprec','tsens','axis_f1','dice')
    for setting in ('raw','regular_near'):
        for label in MODES:
            for off in ([0] if label=='static' else [0,6]):
                part=[r for r in rows if r['setting']==setting and r['method']==label and r['offset']==off]
                assert len(part)==173
                vals=[]
                for key in keys:
                    med=[np.median([r[k] for r in part if r['key']==key]) for k in metrics]
                    folds.append(dict(key=key,setting=setting,method=label,offset=off,**dict(zip(metrics,med))))
                    vals.append(med)
                a=np.array(vals)
                if label=='static':base=a
                delta=a-base
                case=delta[:,0].reshape(5,3).mean(1)
                loo=(case.sum()-case)/4
                summary.append(dict(setting=setting,method=label,offset=off,frames=len(part),
                    **dict(zip(metrics,a.mean(0))),delta_cldice=delta[:,0].mean(),delta_f1=delta[:,3].mean(),
                    better_folds=int((delta[:,0]>0).sum()),better_cases=int((case>0).sum()),
                    loo_min=float(loo.min()),loo_max=float(loo.max())))
                print(setting,label,off,*[round(x,6) for x in a.mean(0)],round(delta[:,0].mean(),6),
                      int((delta[:,0]>0).sum()),int((case>0).sum()),round(loo.min(),6),round(loo.max(),6))
    csvout(OUT/'folds.csv',folds)
    csvout(OUT/'summary.csv',summary)


def main():
    OUT.mkdir(exist_ok=True,parents=True)
    start=time.monotonic()
    check=test()
    regs=read(RIG/'freeze.json')
    assert regs['lib']==sha(Path(__file__).with_name('ceiling.py'))
    models=read(DUAL/'freeze.json')
    prior=read(SRC.parent/'scaledense/protocol.json')
    assert sha(RIG/'freeze.json')==prior['registration_hash']
    assert sha(DUAL/'freeze.json')==prior['model_hash']
    assert sha(Path(__file__).with_name('dense_inverse.py'))==prior['lib']
    with (SYNC/'cycle/frames.csv').open(encoding='utf-8-sig') as fp:
        sel=[(r['key'],int(r['frame']),int(r['bin'])) for r in csv.DictReader(fp)
             if r['cut']=='largest' and r['offset']=='0']
    assert len(sel)==173
    rows=[]
    for i,(key,rec) in enumerate(regs['records'].items()):
        rows.extend(evaluate(key,rec,models[key],sel))
        gc.collect()
        print('fold',i+1,peak(),flush=True)
    assert len(rows)==len(sel)*10
    csvout(OUT/'frames.csv',rows)
    summarize(rows)
    save(OUT/'run.json',dict(peak=peak(),seconds=time.monotonic()-start,synthetic=check,
                             code=sha(Path(__file__))))


if __name__=='__main__':
    main()
