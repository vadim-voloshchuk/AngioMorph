"""Use labelled control outlines only after all image registration is frozen."""
from ceiling import (np,cv,Path,ZipFile,read,save,peak,sha,render,SRC,SYNC,
                     ARCH,time,gc,describe,compare,transform,MODES,csvout,csv)

OUT=SRC.parent/'scalexa'


def evaluate(key,rec,sel,methods):
    p=OUT/(key+'.npz')
    assert sha(p)==rec['sha']
    with np.load(p,allow_pickle=False) as d:
        params=dict(d)
    m=read(SRC/key/'fit.json')
    c=m['case'];h=m['held']
    assert sha(SRC/key/'motion.npz')==rec['source']
    with np.load(SRC/key/'motion.npz',allow_pickle=False) as d:
        x=d['xyz'];u={k:d[k] for k in ('local','cardiac')}
    P=np.asarray(read(SYNC/'check3d/pred'/key/'fit.json')['cameras'][h])
    rows=[]
    with ZipFile(ARCH/(c+'.zip')) as z:
        for fold,j,phase in sel:
            if fold!=key:continue
            data=z.read(f'{c}/{h}/masks/frame_{j:04d}.png')
            m=(cv.imdecode(np.frombuffer(data,'u1'),0)>0).astype('u1')
            ref=describe(m)
            for mode in MODES:
                pos=x if mode=='static' else x+u[mode][phase]
                base=render(P,pos,len(m))
                cache={}
                for setting in methods:
                    vals=tuple(params[setting][j])
                    if vals not in cache:
                        cache[vals]=compare(ref,describe(transform(base,*vals)))
                    rows.append(dict(key=key,frame=j,phase=phase,method=mode,setting=setting,
                                     scale=vals[0],dx=vals[1],dy=vals[2],**cache[vals]))
    return rows


def main():
    start=time.monotonic()
    lock=read(OUT/'freeze.json')
    assert sha(Path(__file__).with_name('scalexa.py'))==lock['code']
    assert sha(Path(__file__).with_name('ceiling.py'))==lock['lib']
    with (SYNC/'cycle/frames.csv').open(encoding='utf-8-sig') as fp:
        sel=[(r['key'],int(r['frame']),int(r['bin'])) for r in csv.DictReader(fp)
             if r['cut']=='largest' and r['offset']=='0']
    assert len(sel)==173
    methods=lock['methods']
    rows=[]
    for i,(k,r) in enumerate(lock['records'].items()):
        rows.extend(evaluate(k,r,sel,methods))
        gc.collect()
        print('score',i+1,peak(),flush=True)
    assert len(rows)==len(methods)*len(MODES)*173
    with (SRC/'frames.csv').open(encoding='utf-8-sig') as fp:
        old={(q['case']+'_'+q['pair'],int(q['frame']),q['method']):q for q in csv.DictReader(fp)}
    for q in rows:
        if q['setting']!='raw':continue
        expected=old[q['key'],q['frame'],q['method']]
        assert all(abs(q[k]-float(expected[k]))<1.e-10 for k in ('dice','axis_f1'))
    csvout(OUT/'frames.csv',rows)
    keys=list(lock['records'])
    table=[];folds=[];values={}
    fields=('dice','axis_f1','coverage','axis_precision','centroid_gap')
    for name in methods:
        for mode in MODES:
            part=[r for r in rows if r['method']==mode and r['setting']==name]
            mat=[]
            for k in keys:
                group=[r for r in part if r['key']==k]
                v=[np.median([q[i] for q in group]) for i in fields]
                mat.append(v)
                folds.append(dict(key=k,method=mode,setting=name,**dict(zip(fields,v))))
            a=np.array(mat)
            values[name,mode]=a
            base='unit_near' if name.endswith('_near') else 'unit'
            d=a-values.get((base,mode),a)
            ds=a-values[name,'static']
            table.append(dict(setting=name,method=mode,**dict(zip(fields,a.mean(0))),
                              delta_raw=float((a-values['raw',mode])[:,0].mean()),
                              delta_static=float(ds[:,0].mean()),delta_axis_static=float(ds[:,1].mean()),
                              delta_unit=float(d[:,0].mean()) if name!='raw' else None,
                              improved_unit_folds=int((d[:,0]>1.e-10).sum()) if name!='raw' else None,
                              improved_unit_cases=int((d[:,0].reshape(5,3).mean(1)>1.e-10).sum()) if name!='raw' else None,
                              non_unit=sum(r['scale']!=1. for r in part)))
    csvout(OUT/'folds.csv',folds)
    csvout(OUT/'summary.csv',table)
    save(OUT/'score.json',dict(peak=peak(),seconds=time.monotonic()-start,frames=len(sel)))
    for r in table:
        print(r['setting'],r['method'],*[round(r[k],5) for k in ('dice','axis_f1','centroid_gap','delta_static')],
              r['improved_unit_folds'],r['improved_unit_cases'],r['non_unit'])


if __name__=='__main__':
    main()
