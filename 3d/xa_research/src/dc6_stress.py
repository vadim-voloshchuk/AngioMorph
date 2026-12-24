"""Fixed synthetic stress test. Same object, varying baseline and residual offset.
No clinical volumes or held labels are accessed here.
"""
from dc6_fit import *
from skimage.morphology import skeletonize
import csv
def scores(v,t,skel,thin):
    r={}
    for threshold in (.05,.15):
        key='%02d'%round(threshold*100)
        pred=v>=threshold
        r['dice'+key]=overlaps(pred,t)
        r['recall'+key]=float(pred[skel].mean())
        r['thin'+key]=float(pred[thin].mean())
        r['precision'+key]=float(t[pred].mean()) if pred.any() else 0.
        r['components'+key]=int(ndi.label(pred,np.ones((3,3,3)))[1])
    return r
def main():
    dst=D/'diff_phantom'
    dst.mkdir(parents=True,exist_ok=True)
    model=Author()
    rows=[]
    for angle in (28,55):
        x=synthetic(angle)
        truth=x['truth'];skel=skeletonize(truth).astype(bool)
        thin=skel&(ndi.distance_transform_edt(truth)<=1.5)
        assert 0<thin.sum()<skel.sum()
        ratio=192/512
        trans=np.array([[ratio,0,.5*ratio-.5],[0,ratio,.5*ratio-.5],[0,0,1]])
        ray=Rays(trans@x['P'],x['center'],128,1.,192)
        for shift in (0,4,12):
            m=x['masks'].copy()
            m[1]=ndi.shift(m[1],(shift,-shift),order=0,mode='constant',cval=0,prefilter=False)
            h=visual(x['P'],m,x['center'],128,1.)
            obs=[cv.resize(a.astype('f'),(192,192),interpolation=cv.INTER_AREA) for a in m]
            for seed in [31,129]:
                def record(name,v):
                    row=dict(angle=angle,shift=shift,seed=seed,method=name,**scores(v,truth,skel,thin))
                    if not shift:
                        old=read(dst/'freeze.json')[str(angle)]['metrics']['hull' if name=='hull' else name+'_'+str(seed)]
                        row['repeat_error']=max(abs(row[k]-old[k]) for k in ('dice05','dice15'))
                    else:row['repeat_error']=''
                    rows.append(row)
                record('hull',h)
                for name,t in [('guided',10),('deep',20)]:
                    record(name,model.infer(h,ray,obs,t,seed,.03,True))
                print('synthetic',angle,shift,seed,round(rows[-1]['dice05'],5),flush=True)
        del ray
    assert len(rows)==36
    with (dst/'stress.csv').open('w',newline='',encoding='utf8') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
if __name__=='__main__':main()
