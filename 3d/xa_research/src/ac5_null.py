"""Paired cyclic-shift controls. No score-optimizing phase selection."""
from ac5_run import (np,cv,ZipFile,read,sha,SRC,ARCH,time,gc,describe,compare,
                     render,csvout,csv,peak,CYCLE,BASE,OUT,expand,mask,fit,
                     upstream,hashlib,os)
from ac5_score import cldice


def table(path):
    with path.open(encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))


def fold(key,records,sel):
    c,pair=key.split('_')
    meta=read(BASE/key/'fit.json')
    h=meta['held']
    assert h and h not in pair
    P=np.asarray(meta['cameras'][h],float)
    with np.load(SRC/key/'motion.npz',allow_pickle=False) as d:
        x=d['xyz']
        assert x.shape==(7000,3)
        u=expand(*records[key],x)
        u['prior_local']=d['local']
        u['cardiac']=d['cardiac']
    v=u['matched_graph']
    u['matched_motion']=v-v.mean(axis=0)
    u['matched_mean']=v.mean(axis=0,keepdims=True)
    u['static']=np.zeros_like(v[:1])
    order=list(u)
    angles=np.arange(12)
    out=[]
    with ZipFile(ARCH/(c+'.zip')) as z:
        cached={}
        for j,t in sel:
            m=mask(z,c,h,j)
            ref=describe(m)
            dist=cv.distanceTransform(m,cv.DIST_L2,cv.DIST_MASK_PRECISE)
            thin=(ref[1]&((dist-.5)*512./len(m)<=2.)).astype('u1')
            denom=cv.countNonZero(thin)
            del dist
            row=[]
            for name in order:
                fields=u[name]
                if name not in cached:
                    cached[name]=[np.flatnonzero(render(P,x+d,len(m))).astype('i4') for d in fields]
                sets=cached[name]
                dice=np.array([2*m.ravel()[ids].sum()/(len(ids)+cv.countNonZero(m)) for ids in sets])
                ds=dice[(angles+t)%len(sets)]
                pos=x+fields[t%len(fields)]
                r=describe(render(P,pos,len(m)))
                scores=compare(ref,r)
                assert abs(ds[0]-scores['dice'])<1.e-10
                frac=(cv.countNonZero(cv.bitwise_and(r[2],thin))/denom if denom else np.nan)
                row.append(np.r_[ds,scores['axis_f1'],scores['coverage'],scores['axis_precision'],frac,cldice(ref,r)])
            out.append(row)
    return order,np.stack(out)


def aggregate(records):
    selected=[(a['key'],int(a['frame']),int(a['bin'])) for a in table(CYCLE/'frames.csv')
              if a['cut']=='largest' and a['offset']=='0']
    keys=sorted(set(k for k,j,t in selected))
    assert len(selected)==173 and len(keys)==15
    values=[]
    for key in keys:
        choices=[(j,t) for k,j,t in selected if k==key]
        methods,vals=fold(key,records,choices)
        values.append(np.nanmedian(vals,axis=0))
        gc.collect()
        print('scored',len(values),peak(),flush=True)
    F=np.array(values)
    assert np.isfinite(F).all()
    ids=np.array([k.split('_')[0] for k in keys])
    C=np.stack([F[ids==k].mean(axis=0) for k in np.unique(ids)])
    assert len(C)==5
    i=methods.index('static')
    out=[]
    for j,m in enumerate(methods):
        v=F[:,j]
        delta=v[:,0]-F[:,i,0]
        d=C[:,j,0]-C[:,i,0]
        loo=(d.sum()-d)/4
        wrong=v[:,1:12].mean(axis=1)
        gain=C[:,j,0]-C[:,j,1:12].mean(axis=1)
        u=v.mean(axis=0)
        row=dict(method=m,frames=173,folds=15,studies=5,dice=u[0],
                 axis_f1=u[12],coverage=u[13],axis_precision=u[14],thin=u[15],cldice=u[16],
                 phase_vs_mean=float((v[:,0]-wrong).mean()),opposite=u[6],
                 wrong_mean=wrong.mean(),delta=delta.mean(),better_folds=int((delta>1.e-10).sum()),
                 better_cases=int((d>1.e-10).sum()),phase_cases=int((gain>1.e-10).sum()),
                 loo_min=loo.min(),loo_max=loo.max(),wrong_higher=int((u[1:12]-u[0]>1.e-10).sum()),
                 phase_min_loo=((gain.sum()-gain)/4).min(),
                 **{'dice_shift_%02d'%k:u[k] for k in range(12)})
        out.append(row)
    return out


def verify(rows):
    base={r['method']:r for r in table(OUT/'summary.csv')}
    data={r['method']:r for r in rows}
    for k in set(base)&set(data):
        for metric in ('dice','axis_f1','cldice','coverage','axis_precision'):
            assert abs(float(base[k][metric])-data[k][metric])<5.1e-8
    for a,b in [('matched_plus6','matched_graph'),('motion_plus6','matched_motion')]:
        assert abs(float(base[a]['dice'])-data[b]['opposite'])<5.1e-8
    old={r['method']:r for r in table(SRC/'summary.csv')}
    for k in ('static','cardiac'):
        for metric in ('dice','axis_f1','coverage','axis_precision','thin'):
            if abs(float(old[k][metric])-data[k][metric])>=1.e-8:
                raise ValueError(f'Check original comparator {metric}')


def main():
    start=time.monotonic()
    api=upstream(os.environ.get('AUTOCAR_ZIP',OUT/'public/upstream.zip'))
    records={}
    lock=hashlib.sha256()
    for path in sorted(SRC.glob('*/motion.npz')):
        key=path.parent.name
        G,T,_=fit(key,api)
        for obj in [G.x,G.g,T]:
            obj.setflags(write=False)
            lock.update(obj.tobytes())
        records[key]=(G,T)
        print('fit',len(records),peak(),round(time.monotonic()-start,1),flush=True)
        gc.collect()
    assert len(records)==16
    print('frozen',lock.hexdigest(),flush=True)
    rows=aggregate(records)
    for r in rows:
        print(r['method'],r['dice'],r['thin'],r['phase_vs_mean'],r['wrong_higher'],flush=True)
    verify(rows)
    csvout(OUT/'phase.csv',rows)
    print('end',peak(),round(time.monotonic()-start,1),flush=True)


if __name__=='__main__':
    main()

