"""Does sparse point rendering hide the benefit of movement?
Use the SAME dense static visual hull as support for every displacement.
An inverse 2D motion model; overlapping depths are necessarily mixed.
"""
from challenger import *
from register import warp
DST=ROOT/'out/dense_inverse'
def infer(img,base,moving):
    n=len(img)
    # Backward interpolation on a coarse grid of target pixels.
    k=144
    xx=(np.arange(k)+.5)*n/k-.5
    y,x=np.meshgrid(xx,xx,indexing='ij')
    a=np.stack([x,y],2).reshape(-1,2)
    d,j=cKDTree(moving).query(a,k=12)
    w=1/(d*d+(5.*n/512)**2)
    w/=w.sum(1,keepdims=True)
    corr=np.einsum('ij,ijk->ik',w,(base-moving)[j]).reshape(k,k,2)
    map_=cv.resize(corr.astype('f'),(n,n),interpolation=cv.INTER_LINEAR)
    map_[:,:,0]+=np.arange(n,dtype='f')[None]
    map_[:,:,1]+=np.arange(n,dtype='f')[:,None]
    return cv.remap(img.astype('u1'),map_,None,cv.INTER_NEAREST)>0
def synthetic():
    a=np.zeros((104,104),bool);a[22:44,32:55]=1
    x=np.random.default_rng(42).uniform(3,98,(142,2))
    b=infer(a,x,x+[5.,-4.])
    assert np.array_equal(b,warp(a,[5.,-4.]))
    assert np.array_equal(infer(a,x,x),a)
    return True
def main():
    DST.mkdir(parents=True,exist_ok=True)
    rot.lock(DST/'protocol.json',dict(sha=rot.sha(Path(__file__)),synthetic=synthetic(),input=['cardiac','dual','dual_motion','local'],field='inverse interpolation on silhouette, pixels, paired'))
    sel=objectives();data=[];table=[]
    dual=ROOT/'out/dualclock';frozen=read(dual/'freeze.json')
    shifts=read(ROOT/'out/branch/assisted/freeze.json')
    for q in FOLDS[:-1]:
        name=K(q);h=q['held'];f=fold(q);x=inp(q)
        orig=load(OLD/'pred'/name/'guarded_largest.npz')
        assert np.array_equal(orig['xyz'],x['xyz']) and np.array_equal(orig[h],orig['pred'])
        static=orig['pred'].astype(bool);P=np.array(f['cameras'][h])
        f=dual/(name+'.npz');assert rot.sha(f)==frozen[name]['sha']
        with np.load(f,allow_pickle=False) as d:modes=dict(static=x['static'],cardiac=x['cardiac'],local=x['local'],dual=d['dual'],dual_motion=d['dual_motion'])
        v=de.project(P,x['xyz'])
        rows1=[g for g in sel if g['key']==name]
        phases=sorted(set((int(g['bin'])+j)%12 for g in rows1 for j in (0,6)))
        with ZipFile(ARCH/(q['case']+'.zip')) as z:
            masks=[rot.mask(z,q['case'],h,int(g['frame'])) for g in rows1]
        ref=[rot.reference(a) for a in masks]
        for label,dx in modes.items():
            cache={}
            for t in phases:
                y=static if label=='static' else infer(static,v,de.project(P,x['xyz']+dx[t]))
                cache[t]=y,rot.axis(y)
            for i,g in enumerate(rows1):
                t=int(g['bin'])
                y,ax=cache[t];wrong=cache[(t+6)%12][0]
                metric=rot.compare(ref[i],y,ax)
                row=dict(**q,method=label,frame=g['frame'],dice=metric['dice'],axis_f1=metric['axis_f1'],thin=metric['thin'])
                def dice(a):return float(2*(masks[i]&a).sum()/(masks[i].sum()+a.sum()))
                row['opposite']=dice(wrong)
                for k,mode in [('far','far_nominal'),('near','local_nominal')]:
                    d=shifts[name]['shifts'][mode][g['frame']]
                    row[k]=dice(warp(y,d))
                    row[k+'_wrong']=dice(warp(wrong,d))
                data.append(row)
        del cache,ref,masks
        print('evaluated',len(data),rot.peak_mb(),flush=True)
    rot.writecsv(DST/'frames.csv',data)
    for label in modes:
        for q in FOLDS[:-1]:
            obs=[v for v in data if v['method']==label and K(v)==K(q)]
            table.append(dict(**q,method=label,**{k:float(np.median([r[k] for r in obs])) for k in ('dice','axis_f1','thin','opposite','far','near','far_wrong','near_wrong')}))
    rot.writecsv(DST/'folds.csv',table)
    out=[]
    for label in modes:
        v=[r for r in table if r['method']==label]
        b=[r for r in table if r['method']=='static']
        assert len(v)==len(b)==15
        delta=np.array([r['dice']-s['dice'] for r,s in zip(v,b)]).reshape(5,3).mean(1)
        out.append(dict(method=label,**{k:np.mean([r[k] for r in v]) for k in ('dice','axis_f1','thin','opposite','far','near','far_wrong','near_wrong')},
                        better_cases=int(sum(delta>0)),min_loo=float((delta.sum()-delta.max())/4),max_loo=float((delta.sum()-delta.min())/4)))
        print(label,out[-1]['dice'],out[-1]['axis_f1'])
    rot.writecsv(DST/'summary.csv',out)
if __name__=='__main__':main()
