"""Mask-free visibility controls *using target XA*. Not blind to target pixels.
Prior shape fixed. No target contour, label selection or projected position is used to
select the temporal weight. Compare against static, original, reversed and shifted.
"""
from seven_motion import *
from cal6_visibility import metric,KEYS
from scipy import stats
DEST=ROOT.parent/'seven'/'visibility_gate'
def digest(path):return hashlib.sha256(path.read_bytes()).hexdigest()
labels=('pair','full','gate','half','low','shift','rigid','rigid_gate','anti')
def make(key):
    f=read(BASE/key/'fit.json')
    assert sha(BASE/key/'fit.json')==read(BASE.parent/'freeze.json')[key]
    c,h=f['case'],f['held']
    assert h and h not in f['pair']
    u=clock(c,f['pair'][0],h)
    path=CYCLE.parent/'pulse'/(c+'_'+h+'.npz')
    with np.load(path,allow_pickle=False) as data:v=data['visibility'].astype(float)
    assert np.isfinite(v).all() and len(v)==len(u) and v.min()>=0 and v.max()<=1
    # 0 below 25%, half correction in [25%, 75%), full above.
    a=(v>=.75).astype('i')
    b=(v>=.25).astype('i')+a
    j=np.rint(u*12).astype('i')%12
    field={'pair':j*0,'full':j+1,'gate':(j+1)*a,
           'half':np.where(b==2,j+1,np.where(b==1,j+13,0)),
           'low':(j+1)*(1-a),'shift':(j+1)*np.roll(a,len(a)//2),
           'rigid':j+25,'rigid_gate':(j+25)*a,'anti':((j+6)%12+1)*a}
    out=DEST/(key+'.npz')
    np.savez_compressed(out,v=v,**field)
    return dict(sha=digest(out),input=digest(path))
def evaluate(key,rec):
    f=read(BASE/key/'fit.json')
    c,h=f['case'],f['held']
    P=np.asarray(f['cameras'][h])
    p=DEST/(key+'.npz')
    assert digest(p)==rec['sha']
    with np.load(p,allow_pickle=False) as d:g=dict(d)
    source=SRC/key/'motion.npz'
    assert sha(source)==read(source.parent/'fit.json')['sha']
    with np.load(source,allow_pickle=False) as d:x=d['xyz'].copy()
    arrays=[]
    for run in ('body','body817'):
        path=ROOT/run/(key+'.npz')
        assert sha(path)==read(path.parent/'freeze.json')[key]['sha']
        with np.load(path,allow_pickle=False) as z:
            anchor=z['pair'][0]
            arrays.append(x+np.concatenate([anchor[None],z['full'],.5*(anchor+z['full']),z['rigid']]))
    data=[];cache={}
    with ZipFile(ARCH/(c+'.zip')) as archive:
        records=manifest(archive,c,h);top=max(v[-1] for v in records.values())
        for j,r in sorted(records.items()):
            m=verified(archive,c,r)
            ref=describe(m)
            thin=(ref[1]&((cv.distanceTransform(m,cv.DIST_L2,cv.DIST_MASK_PRECISE)-.5)*512./len(m)<=2.)).astype('u1')
            scores=[];relative=float(r[2])/top
            for s,a in enumerate(arrays):
                evaluated={}
                for name in labels:
                    idx=int(g[name][j])
                    if idx in evaluated:continue
                    k=(s if idx else 0,idx)
                    if k not in cache:cache[k]=describe(render(P,a[idx],len(m)))
                    evaluated[idx]=metric(ref,thin,cache[k],relative)[:5]
                scores.append([evaluated[g[name][j]] for name in labels])
            data.append((relative,g['v'][j],scores))
    rel=np.asarray([a for a,b,v in data])
    vis=np.asarray([b for a,b,v in data])
    matrix=np.asarray([v for a,b,v in data])
    av={}
    for group,idx in [('all',rel>0),('selected',rel>=.75),('excluded',rel<.75)]:
        av[group]=(int(idx.sum()),np.nanmedian(matrix[idx],axis=0),float(np.mean(vis[idx]>=.75)))
    return c,av,float(stats.spearmanr(rel,vis).statistic)
def main():
    DEST.mkdir(exist_ok=True,parents=True)
    t=time.monotonic()
    keys=[key for key in read(ROOT/'pairs/freeze.json') if read(BASE/key/'fit.json')['held']]
    assert len(keys)==15
    preds={k:make(k) for k in keys}
    p=DEST/'freeze.json'
    if p.exists():assert read(p)==preds
    else:p.write_text(json.dumps(preds),encoding='ascii')
    old=table(DEST.parent/'motion/summary.csv')
    data=[]
    for key in keys:
        data.append(evaluate(key,preds[key]))
        print(len(data),round(time.monotonic()-t,1),peak(),flush=True);gc.collect()
    table_out=[]
    for group,total in [('all',457),('selected',173),('excluded',284)]:
        assert sum(a[group][0] for _,a,r in data)==total
        cases=defaultdict(list)
        for c,a,r in data:cases[c].append(a[group][1])
        assert len(cases)==5 and all(len(a)==3 for a in cases.values())
        values=np.stack([np.mean(a,axis=0) for a in cases.values()])
        frac=np.mean([a[group][2] for c,a,r in data])
        rho=np.nanmean([r for c,a,r in data])
        for s,run in enumerate(('body','body817','mean')):
            obs=values[:,s] if s<2 else values.mean(axis=1)
            for i,k in enumerate(labels):
                gain=obs[:,i,0]-obs[:,0,0]
                result=dict(group=group,frames=total,run=run,method=k,active_fraction=frac,rank_correlation=rho,
                    **dict(zip(KEYS[:5],obs[:,i].mean(0))),gain=gain.mean(),wins=int((gain>1e-9).sum()),min_loo=(gain.sum()-gain.max())/4)
                if k in ('pair','full','rigid'):
                    saved=next(r for r in old if r['run']==run and r['group']==group and r['method']==k)
                    for n in ('dice','axis_f1','axis_precision','coverage'):assert abs(result[n]-float(saved[n]))<1e-8
                table_out.append(result)
                if s==2:print(group,k,round(result['dice'],6),round(result['gain'],6),result['wins'],flush=True)
    csvout(DEST/'summary.csv',table_out)
if __name__=='__main__':main()
