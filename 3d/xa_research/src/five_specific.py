"""Follow up any segment passing the original test. No fitting on these controls."""
from five_paths import *

def score_path(path,frames,refs,n):
    # 48 angular translations at three distances and the 11 wrong phase shifts.
    theta=np.arange(16)*np.pi/8
    offsets=np.vstack([np.zeros((1,2))]+[r*n/512.*np.c_[np.cos(theta),np.sin(theta)] for r in (4,8,12)])
    hits=[]
    for g,(tree,thin,tangent,oriented) in zip(frames,refs):
        v=path[(int(g['bin'])+np.arange(12))%12]
        yy=np.concatenate([v[:1,None,:,:2]+offsets[None,:,None,:]],0)[0]
        xy=np.vstack([yy,v[1:,:,:2]])
        vectors=np.vstack([np.repeat(v[:1,:,2:],len(offsets),0),v[1:,:,2:]])
        d,j=tree.query(xy)
        good=(d<=2.)&thin[j]&oriented[j]&((abs((tangent[j]*vectors).sum(-1)))>=np.cos(np.deg2rad(35)))
        hits.append((good.mean(1)>=.6))
    z=np.stack(hits)
    success=z.mean(0)>=.5
    k=int(z[:,0].sum())
    return dict(n=len(z),hits=k,stable=int(success[0]),space=int(success[1:49].sum()),
        phase=int(success[49:].sum()),better_or_tied_wrong=int((z[:,49:].sum(0)>=k).sum()),
        survives_any_one_drop=int((k-1)>=.5*(len(z)-1)))
def run_checks(group,repeat=False):
    root=fields.base/group
    new=fields.base/(group+'817')
    new.mkdir(exist_ok=True)
    records=read(root/'freeze.json')
    sel=objectives()
    out=[]
    for v in rows(root/'folds.csv'):
        if int(v['delta']) or not int(v['stable']):continue
        kind=v['model'];method=v['method']
        q=next(q for q in FOLDS[:-1] if q['case']==v['case'] and str(q['pair'])==v['pair'])
        name=K(q);key=kind+'_'+name
        p=root/(key+'.npz')
        assert rot.sha(p)==records[key]['sha']
        a=load(p)
        frames=[g for g in sel if g['key']==name]
        with ZipFile(ARCH/(q['case']+'.zip')) as z:
            refs=[b.reference(rot.mask(z,q['case'],q['held'],int(g['frame']))) for g in frames]
        flags=np.stack([check(a[method][int(g['bin'])],ref,np.zeros(2),a) for g,ref in zip(frames,refs)])
        valid=a['eligible']&(a['bridge']==(v['kind']=='link'))
        mask=valid&(flags[:,0].mean(0)>=.5)
        assert mask.sum()==int(v['stable'])
        modes=[('first',a)]
        if repeat:
            folder=next(d for d,labels in GROUPS[group].items() if method in labels)
            mode=fields.load(fields.base/(folder+'817'),name,method)
            fit3(q,kind,{method:mode},new)
            second=load(new/(key+'.npz'))
            assert np.array_equal(a['which'],second['which'])
            modes.append(('repeat',second))
        for i in np.flatnonzero(mask):
            for seed,source in modes:
                stats=score_path(source[method][:,a['which']==i],frames,refs,int(a['n']))
                out.append(dict(model=kind,method=method,kind=v['kind'],seed=seed,**stats))
    # Do not publish individual fragment statistics. Counts only.
    report=dict(screened=len(out)//(2 if repeat else 1))
    for label in ('first','repeat'):
        r=[v for v in out if v['seed']==label]
        if r:
            report[label]=dict(stable=sum(x['stable'] for x in r),wrong_phase=sum(x['phase'] for x in r),
                translated=sum(x['space'] for x in r),leave_one_frame=sum(x['survives_any_one_drop'] for x in r),
                specific=sum(int(x['stable'] and not x['space'] and not x['phase'] and x['survives_any_one_drop']) for x in r))
    print(report)
    (root/'specific.json').write_text(json.dumps(report),encoding='utf8')
if __name__=='__main__':run_checks(sys.argv[1],'--repeat' in sys.argv)
