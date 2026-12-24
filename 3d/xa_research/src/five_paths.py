"""Fixed original thin-path tests, with blind 3D motion from frozen control fields.
Test coordinates are computed before examining a reference mask.
"""
from pathflow import *
import five_fusion as fields
GROUPS={'dynpaths':{'dyna':['dyna','dyna_prior','dyna_prior_ac'],'strain':['half','no_bulk','strain','cautious']},
        'anchored':{'dyna':['dyna','dyna_prior'],'strain':['cautious'],'card':['cardio','card_anchor']},
        'cardpaths':{'card':['cardio','cardio_ac','card_anchor','card_anchor_ac'],'vote':['vote','agree','agree_bulk']}}
def reanchor(q,kind,x,dx):
    # Field displacement relative to the pair of actual source instants.
    # Resolve differences between the two cameras by regularized lifting.
    c=q['case'];pair=q['pair'];name=K(q)
    if kind=='branch':
        cams=br.inputs(q)[1]
        source=dict(zip(pair,read(br.BASE/'pred'/name/'fit.json')['models']['epigate']['frames'],strict=True))
    else:
        cams=combine.inputs(q)[1]
        source=fold(q)['frames']['guarded']
    Ps=np.stack([cams[k] for k in pair])
    ref=[]
    with np.load(ROOT/'out/dualclock'/(name+'-train.npz'),allow_pickle=False) as data:
        for i,k in enumerate(pair):
            with np.load(ROOT/'out/dualclock'/(c+'_'+k+'-input.npz'),allow_pickle=False) as cache:
                # Endpoint clamping if outside the high-contrast interval.
                u=np.interp(source[k],cache['idx'],data['u'+str(i)])
            t=(u%1)*12
            ref.append(dx[int(t)%12]*(1-t%1)+dx[(int(t)+1)%12]*(t%1))
    y=[b.uv(P,x+d) for P,d in zip(Ps,ref)]
    return np.stack([de.lift(x,Ps,np.stack([b.uv(P,x+d)-p for P,p in zip(Ps,y)]),np.ones((2,len(x)))) for d in dx])

def fit3(q,kind,modes,target):
    name=K(q)
    d=ROOT/'out'/kind
    f=d/'pred'/name
    assert rot.sha(f/'fit.json')==read(d/'freeze.json')[name]
    assert rot.sha(f/'hypotheses.npz')==read(f/'fit.json')['prediction']
    a=load(f/'hypotheses.npz')
    prev=ROOT/'out/pathflow'/(kind+'_'+name+'.npz')
    assert rot.sha(prev)==read(prev.parent/'freeze.json')[prev.stem]['sha']
    with np.load(prev,allow_pickle=False) as data:n=int(data['n'])
    h=a['held_matrix']
    y,xy,tan,which,eligible,keep=stations(a,h,n)
    ok=eligible[which]&keep
    keys=np.unique(which[ok])
    inds=np.isin(which,keys)
    y,xy,tan,which,ok=y[inds],xy[inds],tan[inds],which[inds],ok[inds]
    total=np.bincount(which[ok],minlength=len(eligible))
    assert np.array_equal(total>0,eligible)
    spans=np.cumsum([0]+[int(sum(which==j)) for j in keys])
    record=dict(total=total,bridge=a['source']>=0,eligible=eligible,which=which[ok],n=n)
    x=inp(q)['xyz']
    dist,j=cKDTree(x).query(y,k=8)
    # Spatial extrapolation is attenuated to zero for paths away from
    # the supported volume. Paths retain their original two-view geometry.
    w=np.exp(-.5*(dist/4.)**2)
    w/=1.e-6+w.sum(1,keepdims=True)
    w*=np.exp(-.5*(dist[:,:1]/8.)**2)
    for method,dx in modes.items():
        if target.name.startswith('anchored') and method!='static':
            dx=reanchor(q,kind,x,dx)
        path=[]
        for dxyz in dx:
            d=(dxyz[j]*w[...,None]).sum(1)
            p=b.uv(h,y+d)
            directions=np.vstack([b.unit(np.gradient(p[i:j],axis=0)) for i,j in zip(spans[:-1],spans[1:])])
            path.append(np.c_[p[ok],directions[ok]])
        record[method]=np.stack(path).astype('f')
    path=target/(kind+'_'+name+'.npz')
    np.savez_compressed(path,**record)
    return dict(sha=rot.sha(path),methods=list(modes))

def run(group):
    target=ROOT/'out/five'/group
    target.mkdir(parents=True,exist_ok=True)
    records={}
    for q in FOLDS[:-1]:
        name=K(q)
        modes={'static':np.zeros((12,7000,3))}
        for folder,names in GROUPS[group].items():
            for method in names:modes[method]=fields.load(fields.base/folder,name,method)
        for kind in ['branch','combined']:
            records[kind+'_'+name]=fit3(q,kind,modes,target)
    rot.lock(target/'freeze.json',records)
    sel=objectives();summary={};detail=[]
    for q in FOLDS[:-1]:
        name=K(q);frames=[g for g in sel if g['key']==name]
        with ZipFile(ARCH/(q['case']+'.zip')) as z:
            refs=[b.reference(rot.mask(z,q['case'],q['held'],int(g['frame']))) for g in frames]
        for kind in ['branch','combined']:
            key=kind+'_'+name;path=target/(key+'.npz')
            assert rot.sha(path)==records[key]['sha']
            a=load(path)
            prev=load(ROOT/'out'/kind/'pred'/name/'evaluation.npz')
            assert list(prev['frames'])==[int(g['frame']) for g in frames]
            for method in records[key]['methods']:
                for delta in ([0] if method=='static' else [0,6]):
                    flags=np.stack([check(a[method][(int(g['bin'])+delta)%12],ref,np.zeros(2),a)
                         for g,ref in zip(frames,refs)])
                    if method=='static':assert np.array_equal(flags,prev['flags'])
                    for cls in ['segment','link']:
                        valid=a['eligible']&(a['bridge']==(cls=='link'))
                        part=flags[:,:,valid];stable=part.mean(axis=0)>=.50
                        stats=dict(paths=int(valid.sum()),trials=int(part[:,0].size),hits=int(part[:,0].sum()),null=int(part[:,1:].sum()),
                            stable=int(stable[0].sum()),null_stable=int(stable[1:].sum()),exclusive=int((stable[0]&~stable[1:].any(axis=0)).sum()))
                        detail.append(dict(**q,model=kind,delta=delta,method=method,kind=cls,**stats))
                        groupstats=summary.setdefault((kind,delta,method,cls),dict.fromkeys(stats,0))
                        for k in stats:groupstats[k]+=stats[k]
    rot.writecsv(target/'folds.csv',detail)
    items=[]
    for (model,delta,method,kind),r in summary.items():
        items.append(dict(model=model,delta=delta,method=method,kind=kind,**r,rate=r['hits']/r['trials'],null_rate=r['null']/(4*r['trials'])))
    rot.writecsv(target/'summary.csv',items)
    print('done',len(items),max(a['stable'] for a in items),max(a['exclusive'] for a in items),rot.peak_mb(),flush=True)
if __name__=='__main__':run(sys.argv[1])
