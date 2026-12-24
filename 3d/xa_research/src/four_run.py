from core import *
import deform as de
from scipy.spatial import cKDTree
ROOT=R.parent/'research'
D=ROOT/'out/four'
SOURCE=OLD.parent/'cycle'
def render(P,pos,n):
    p=np.floor(de.project(P,pos)+.5).astype('i4')
    p=p[((p>=0)&(p<n)).all(1)]
    raw=np.zeros((n,n),'u1')
    raw[p[:,1],p[:,0]]=1
    return cv.dilate(raw,cv.getStructuringElement(cv.MORPH_ELLIPSE,(5,5)))>0
def fit(q):
    r=fold(q);c=q['case'];pair=q['pair'];name=K(q)
    to=D/name;to.mkdir(parents=True,exist_ok=True)
    t0=time.monotonic()
    f=read(SOURCE/name/'fit.json')
    assert read(SOURCE/'freeze.json')[name]==rot.sha(SOURCE/name/'fit.json')
    fr=r['frames']['guarded']
    xyz=load(OLD/'pred'/name/'guarded_largest.npz')['xyz'].astype(float)
    Ps=np.stack([r['cameras'][k] for k in pair])
    ids=np.array([[g['i'],g['j']] for g in f['bins']])
    signals=[load(ROOT/'out/separate'/(c+'_'+k+'.npz')) for k in pair]
    def shifts(m):
        return np.stack([s[m][idx]-s[m][fr[v]] for v,idx,s in zip(pair,ids.T,signals)],axis=1)
    quality=np.array([max(.05,min(g['area_a'],g['area_b'])*np.exp(-.5*(g['gap']/.105)**2)) for g in f['bins']])
    with ZipFile(ARCH/(c+'.zip')) as z:
        masks=[[rot.mask(z,c,k,int(i)) for k,i in zip(pair,row)] for row in ids]
        base=[rot.mask(z,c,k,fr[k]) for k in pair]
    U=de.reconstruct(xyz,Ps,masks,base,shifts('joint'),shifts('joint_slow'),quality)
    # Additional baseline from direct integrated translations.
    U['integrated']=np.stack([de.lift(xyz,Ps,np.repeat(d[:,None],len(xyz),axis=1),np.ones((2,len(xyz)))) for d in shifts('direct')])
    delta={k:x.astype('f') for k,x in U.items()}
    for val in delta.values():assert np.isfinite(val).all()
    np.savez_compressed(to/'motion.npz',xyz=xyz,ids=ids,quality=quality,**delta)
    profile={}
    _,nei=cKDTree(xyz).query(xyz,k=2)
    length=np.linalg.norm(xyz-xyz[nei[:,1]],axis=1)
    for m,dx in delta.items():
        x=xyz+dx
        d=np.linalg.norm(x-x[:,nei[:,1]],axis=2)/length
        acc=np.linalg.norm(np.roll(x,1,0)+np.roll(x,-1,0)-2*x,axis=2)
        profile[m]=dict(accel=float(np.median(acc)),excursion=float(np.median(np.linalg.norm(dx,axis=2))),
                        p95_stretch=float(np.percentile(d,95)),short_fraction=float((d<.5).mean()))
    dump(to/'fit.json',dict(**q,methods=list(U),frames=fr,points=len(xyz),motion=profile,sha=rot.sha(to/'motion.npz'),clock='input_pair'))
    print(name,len(xyz),round(time.monotonic()-t0,2),rot.peak_mb(),flush=True)
def score(q,choices):
    key=K(q);h=q['held'];c=q['case']
    f=fold(q);P=np.array(f['cameras'][h])
    meta=read(D/key/'fit.json')
    assert meta['sha']==rot.sha(D/key/'motion.npz')
    tr=load(D/key/'motion.npz')
    data=[]
    with ZipFile(ARCH/(c+'.zip')) as z:
        for j,phase in choices:
            mask=rot.mask(z,c,h,j);ref=rot.reference(mask)
            for m in meta['methods']:
                pos=tr['xyz']+tr[m][phase]
                pred=render(P,pos,len(mask))
                metrics=rot.compare(ref,pred,rot.axis(pred))
                data.append(dict(**q,frame=j,phase=phase,method=m,**metrics))
    return data
def main():
    D.mkdir(parents=True,exist_ok=True)
    dump(D/'synthetic.json',de.test())
    cfg=dict(method='same point identities, centre splat with radius two px, periodic low rank order 2, no held labels in fit',code=rot.sha(Path(__file__)),lib=rot.sha(ROOT/'src/deform.py'))
    rot.lock(D/'protocol.json',cfg)
    for q in FOLDS:
        if not (D/K(q)/'fit.json').exists():fit(q);gc.collect()
    rot.lock(D/'freeze.json',{K(q):rot.sha(D/K(q)/'fit.json') for q in FOLDS})
    # After all fields are frozen, use the same test beat assignments as the 12-bin trial.
    sel=[x for x in rows(SOURCE/'frames.csv') if x['offset']=='0' and x['cut']=='largest']
    assert len(sel)==173
    data=[]
    for q in FOLDS[:-1]:
        data+=score(q,[(int(x['frame']),int(x['bin'])) for x in sel if x['key']==K(q)])
        print('score',K(q),flush=True)
    rot.writecsv(D/'frames.csv',data)
    summ=[];cases=[]
    for m in dict.fromkeys(x['method'] for x in data):
        scores=[dict(**q,**rot.aggregate([x for x in data if x['method']==m and K(q)==K(x)],np.median)) for q in FOLDS[:-1]]
        aux=[read(D/K(q)/'fit.json')['motion'][m] for q in FOLDS]
        for c in sorted(set(x['case'] for x in scores)):
            cases.append(dict(case=c,method=m,**rot.aggregate([x for x in scores if x['case']==c])))
        result=dict(method=m,**rot.aggregate(scores),**{k:np.median([v[k] for v in aux]) for k in aux[0]})
        print(m,result['dice'],result['axis_f1'],result['accel'])
        summ.append(result)
    rot.writecsv(D/'cases.csv',cases)
    rot.writecsv(D/'summary.csv',summ)
if __name__=='__main__':main()
