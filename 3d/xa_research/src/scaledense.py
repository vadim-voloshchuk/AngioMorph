"""Use the same frozen XA-assisted registration on two support representations."""
from ceiling import (np,cv,Path,ZipFile,read,save,peak,sha,render,SRC,SYNC,
                     ARCH,time,gc,describe,compare,transform,csvout,csv)
from dense_inverse import infer, synthetic
from deform import project

OUT=SRC.parent/'scaledense'
RIG=SRC.parent/'scalexa'
DUAL=SRC.parent/'dualclock'
BASE=SYNC/'check3d'
MODES=('static','dual','dual_motion')


def dice(m,p):
    return 2*cv.countNonZero(cv.bitwise_and(m,p))/(cv.countNonZero(m)+cv.countNonZero(p))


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
        unit=d['unit_near']
        assert np.all(unit[:,0]==1.)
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
                pos=x+delta[t]
                dense=infer(static,uv,project(P,pos))
                cache['dense',label,t]=np.packbits(dense,axis=1)
                cache['points',label,t]=np.packbits(render(P,pos,n),axis=1)
    baselines={'points':render(P,x,n),'dense':static}
    out=[]
    with ZipFile(ARCH/(c+'.zip')) as z:
        for j,t in sel:
            data=z.read(f'{c}/{h}/masks/frame_{j:04d}.png')
            m=(cv.imdecode(np.frombuffer(data,'u1'),0)>0).astype('u1')
            assert m.shape==(n,n)
            ref=describe(m)
            width=cv.distanceTransform(m,cv.DIST_L2,cv.DIST_MASK_PRECISE)
            thin=(ref[1]>0)&((width-.5)*512./n<=2.)
            del width
            for rep in ('dense','points'):
                for label in MODES:
                    def image(a):
                        if label=='static':return baselines[rep]
                        return np.unpackbits(cache[rep,label,a],axis=1,count=n)
                    pred=image(t)
                    moved=transform(pred,*params[j])
                    obj=describe(moved)
                    res=compare(ref,obj)
                    thin_recall=float(obj[2][thin].mean()) if thin.any() else None
                    wrong=transform(image((t+6)%12),*params[j])
                    anti=compare(ref,describe(wrong)) if label!='static' else res
                    out.append(dict(key=key,frame=j,phase=t,support=rep,method=label,
                                    raw=dice(m,pred),unit=dice(m,transform(pred,*unit[j])),
                                    wrong=anti['dice'],wrong_axis=anti['axis_f1'],
                                    thin=thin_recall,**res))
    return out


def main():
    OUT.mkdir(exist_ok=True,parents=True)
    start=time.monotonic()
    assert synthetic()
    regs=read(RIG/'freeze.json')
    assert regs['code']==sha(Path(__file__).with_name('scalexa.py'))
    assert regs['lib']==sha(Path(__file__).with_name('ceiling.py'))
    models=read(DUAL/'freeze.json')
    with (SYNC/'cycle/frames.csv').open(encoding='utf-8-sig') as fp:
        sel=[(r['key'],int(r['frame']),int(r['bin'])) for r in csv.DictReader(fp)
             if r['cut']=='largest' and r['offset']=='0']
    assert len(sel)==173
    save(OUT/'protocol.json',dict(methods=MODES,registration='regular_near',negative_phase_offset=6,
        registration_hash=sha(RIG/'freeze.json'),model_hash=sha(DUAL/'freeze.json'),
        code=sha(Path(__file__)),lib=sha(Path(__file__).with_name('dense_inverse.py'))))
    rows=[]
    for i,(key,rec) in enumerate(regs['records'].items()):
        group=evaluate(key,rec,models[key],sel)
        rows.extend(group)
        gc.collect()
        print('fold',i+1,peak(),flush=True)
    assert len(rows)==len(sel)*6
    csvout(OUT/'frames.csv',rows)
    save(OUT/'run.json',dict(peak=peak(),seconds=time.monotonic()-start,synthetic=True))


if __name__=='__main__':
    main()
