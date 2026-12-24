"""Score only frozen inputs. No registration against target labels."""
from ac5_run import (np,cv,Path,ZipFile,read,sha,SRC,SYNC,
                     ARCH,time,gc,describe,compare,render,csvout,csv,peak,
                     FIELDS,CYCLE,BASE,expand,mask)

METRICS=('dice','cldice','axis_f1','coverage','axis_precision','centroid_gap')


def cldice(ref,pred):
    a,b=ref[:2]
    c,d=pred[:2]
    precision=cv.countNonZero(cv.bitwise_and(a,d))/max(1,cv.countNonZero(d))
    recall=cv.countNonZero(cv.bitwise_and(b,c))/max(1,cv.countNonZero(b))
    return 2*precision*recall/max(precision+recall,1.e-12)


def evaluate(key,selection,record):
    c,pair=key.split('_')
    meta=read(BASE/key/'fit.json')
    h=meta['held']
    assert h and h not in pair
    P=np.asarray(meta['cameras'][h],float)
    with np.load(SRC/key/'motion.npz',allow_pickle=False) as d:
        x=d['xyz']
        local=d['local']
    u=expand(*record,x)
    v=u['matched_graph']
    u['matched_motion']=v-v.mean(axis=0)
    u['prior_local']=local
    u['matched_mean']=np.broadcast_to(v.mean(axis=0),v.shape)
    u['matched_plus6']=np.roll(v,-6,axis=0)
    u['motion_plus6']=np.roll(u['matched_motion'],-6,axis=0)
    u['static']=np.zeros_like(v)
    order=list(u)
    vals=[]
    with ZipFile(ARCH/(c+'.zip')) as z:
        for i,b in selection:
            m=mask(z,c,h,i)
            target=describe(m)
            row=[]
            for name in order:
                pred=describe(render(P,x+u[name][b],len(m)))
                metrics=compare(target,pred)
                metrics['cldice']=cldice(target,pred)
                row.append([metrics[k] for k in METRICS])
            vals.append(row)
    return order,np.array(vals)


def score(records):
    with (CYCLE/'frames.csv').open(encoding='utf-8-sig') as f:
        sel=[(r['key'],int(r['frame']),int(r['bin'])) for r in csv.DictReader(f)
             if r['cut']=='largest' and r['offset']=='0']
    assert len(sel)==173
    keys=sorted(set(k for k,_,_ in sel))
    assert len(keys)==15
    results=[]
    for key in keys:
        choices=[(j,t) for k,j,t in sel if k==key]
        methods,vals=evaluate(key,choices,records[key])
        assert np.isfinite(vals).all()
        results.append(vals)
        print('scored folds',len(results),'peak',peak(),flush=True)
        gc.collect()
    folds=np.stack([np.median(x,axis=0) for x in results])
    frame=np.concatenate(results,axis=0)
    c=np.array([k.split('_')[0] for k in keys])
    cases=np.stack([folds[c==i].mean(0) for i in np.unique(c)])
    rows=[]
    s=methods.index('static')
    for j,m in enumerate(methods):
        v=folds[:,j]
        delta=v-folds[:,s]
        result=dict(method=m,frames=len(frame),folds=len(folds),studies=len(cases))
        for i,metric in enumerate(METRICS):
            result[metric]=round(v[:,i].mean(),7)
            result[metric+'_delta']=round(delta[:,i].mean(),7)
            if i<3:
                result[metric+'_fold_wins']=int((delta[:,i]>0).sum())
                result[metric+'_study_wins']=int((cases[:,j,i]>cases[:,s,i]).sum())
                result[metric+'_mean_frame']=round(frame[:,j,i].mean(),7)
        rows.append(result)
        print(m,v[:,:3].mean(axis=0).round(5),flush=True)
    return rows

