"""Move the original hypotheses in 3D without looking at the third view.
Re-use the eligibility and point sampling rule of the earlier experiment.
"""
from challenger import *
import branch_run as br
import branch as b
import combine
from scipy.ndimage import gaussian_filter1d
dst=ROOT/'out/pathflow'
def stations(a,P,n):
    xy,tan,which,eligible,keep=b.projected(a,P,n)
    assert np.array_equal(eligible,a['eligible'])
    q=b.uv(P,a['xyz'])
    y=np.zeros((len(xy),3))
    # Perspective-correct interpolation of the native projected samples.
    for i in np.unique(which):
        j,k=a['offsets'][i:i+2]
        vals=a['xyz'][j:k]
        p=q[j:k]
        length=np.r_[0,np.cumsum(np.linalg.norm(np.diff(p,axis=0),axis=1))]
        ids=(which==i)
        dist=np.linspace(0,length[-1],ids.sum())
        depth=vals@P[2,:3]+P[2,3]
        omega=np.interp(dist,length,1./depth)
        y[ids]=np.stack([np.interp(dist,length,col/depth) for col in vals.T],axis=1)/omega[:,None]
    assert np.max(abs(b.uv(P,y)-xy))<1e-5
    return y,xy,tan,which,eligible,keep
def fit(q,kind):
    c=q['case'];pair=q['pair'];name=K(q)
    base=ROOT/'out'/kind
    f=base/'pred'/name
    assert rot.sha(f/'fit.json')==read(base/'freeze.json')[name]
    assert rot.sha(f/'hypotheses.npz')==read(f/'fit.json')['prediction']
    a=load(f/'hypotheses.npz')
    init,cams,_,_=br.inputs(q) if kind=='branch' else combine.inputs(q)
    if kind=='branch':reference=read(br.BASE/'pred'/name/'fit.json')['models']['epigate']['frames']
    else:reference=[fold(q)['frames']['guarded'][k] for k in pair]
    tr=inp(q)
    h=a['held_matrix'];y,xy,tan,which,eligible,keep=stations(a,h,len(init[0]))
    ok=eligible[which]&keep
    # Keep one station of padding per end for derivative evaluation.
    keys=np.unique(which[ok])
    inds=np.isin(which,keys)
    y,xy,tan,which,ok=y[inds],xy[inds],tan[inds],which[inds],ok[inds]
    Ps=np.stack([cams[k] for k in pair])
    total=np.bincount(which[ok],minlength=len(eligible))
    assert np.array_equal(total>0,eligible)
    spans=np.cumsum([0]+[int(sum(which==j)) for j in keys])
    uv=[b.uv(P,y) for P in Ps]
    shifts=[]
    for i,k in enumerate(pair):
        series=load(ROOT/'out/separate'/(c+'_'+k+'.npz'))['joint']
        shifts.append(series[tr['ids'][:,i]]-series[reference[i]])
    shifts=np.stack(shifts,axis=1)
    motions=[]
    with ZipFile(ARCH/(c+'.zip')) as z:
        for i,ids in enumerate(tr['ids']):
            masks=[rot.mask(z,c,k,int(j)) for k,j in zip(pair,ids)]
            flow,conf=map(np.asarray,zip(*(de.motion2d(p,m,m0,d) for p,m,m0,d in zip(uv,masks,init,shifts[i]))))
            motion=de.lift(y,Ps,flow,conf)
            for s,e in zip(spans[:-1],spans[1:]):motion[s:e]=gaussian_filter1d(motion[s:e],3.,axis=0,mode='nearest')
            motions.append(motion)
    motions=np.stack(motions)
    reg=de.periodic(motions,tr['quality'])
    modes=dict(static=motions*0,local=motions,periodic=reg,oscillatory=reg-reg.mean(0),reversed=np.roll(reg,6,0))
    record=dict(total=total,bridge=a['source']>=0,eligible=eligible,which=which[ok],n=len(init[0]))
    for method,dx in modes.items():
        path=[]
        for d in dx:
            p=b.uv(h,y+d)
            directions=np.vstack([b.unit(np.gradient(p[i:j],axis=0)) for i,j in zip(spans[:-1],spans[1:])])
            path.append(np.c_[p[ok],directions[ok]])
        record[method]=np.stack(path).astype('f')
    path=dst/(kind+'_'+name+'.npz')
    np.savez_compressed(path,**record)
    return dict(sha=rot.sha(path),methods=list(modes))
def check(data,ref,offset,a):
    tree,thin,tangent,oriented=ref
    xy=data[:,:2]+offset;v=data[:,2:];idx=a['which']
    out=[]
    for delta in b.OFFSETS:
        d,j=tree.query(xy+delta*int(a['n'])/512.)
        agree=np.abs((tangent[j]*v).sum(1))>=np.cos(np.deg2rad(35))
        hits=(d<=2.)&thin[j]&oriented[j]&agree
        votes=np.bincount(idx,weights=hits,minlength=len(a['total']))
        out.append((votes>=.6*a['total'])&a['eligible'])
    return np.stack(out)
def main():
    dst.mkdir(parents=True,exist_ok=True)
    rot.lock(dst/'protocol.json',dict(sha=rot.sha(Path(__file__)),rules=b.SPEC,kind='retrospective, fixed eligibility and tangent re-evaluation'))
    records={}
    for kind in ['branch','combined']:
        for q in FOLDS[:-1]:
            records[kind+'_'+K(q)]=fit(q,kind)
        print('fit',kind,rot.peak_mb(),flush=True)
    rot.lock(dst/'freeze.json',records)
    sel=objectives();summary={};detail=[]
    shifts=read(ROOT/'out/branch/assisted/freeze.json')
    for q in FOLDS[:-1]:
        name=K(q);frames=[g for g in sel if g['key']==name]
        with ZipFile(ARCH/(q['case']+'.zip')) as z:
            refs=[b.reference(rot.mask(z,q['case'],q['held'],int(g['frame']))) for g in frames]
        for kind in ['branch','combined']:
            key=kind+'_'+name;path=dst/(key+'.npz')
            assert rot.sha(path)==records[key]['sha']
            a=load(path)
            prev=load(ROOT/'out'/kind/'pred'/name/'evaluation.npz')
            assert list(prev['frames'])==[int(g['frame']) for g in frames]
            for shift in ['blind','far_nominal','local_nominal']:
                for method in records[key]['methods']:
                    flags=[]
                    for g,ref in zip(frames,refs):
                        offset=np.zeros(2) if shift=='blind' else np.array(shifts[name]['shifts'][shift][g['frame']])
                        flags.append(check(a[method][int(g['bin'])],ref,offset,a))
                    flags=np.stack(flags)
                    if method=='static' and shift=='blind':assert np.array_equal(flags,prev['flags'])
                    for cls in ['segment','link']:
                        valid=a['eligible']&(a['bridge']==(cls=='link'))
                        part=flags[:,:,valid];stable=part.mean(axis=0)>=.50
                        stats=dict(paths=int(valid.sum()),trials=int(part[:,0].size),hits=int(part[:,0].sum()),null=int(part[:,1:].sum()),
                            stable=int(stable[0].sum()),null_stable=int(stable[1:].sum()),exclusive=int((stable[0]&~stable[1:].any(axis=0)).sum()))
                        detail.append(dict(**q,model=kind,shift=shift,method=method,kind=cls,**stats))
                        group=summary.setdefault((kind,shift,method,cls),dict.fromkeys(stats,0))
                        for k in stats:group[k]+=stats[k]
    rot.writecsv(dst/'folds.csv',detail)
    items=[]
    for (model,shift,method,kind),r in summary.items():
        items.append(dict(model=model,shift=shift,method=method,kind=kind,**r,
               rate=r['hits']/r['trials'],null_rate=r['null']/(4*r['trials'])))
    rot.writecsv(dst/'summary.csv',items)
    print('done',len(items),max(a['stable'] for a in items),max(a['exclusive'] for a in items),rot.peak_mb(),flush=True)
if __name__=='__main__':main()
