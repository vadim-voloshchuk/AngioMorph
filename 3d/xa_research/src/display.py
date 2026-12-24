"""Write a private, offline viewer payload. Never put its outputs in Git."""
import base64
from four_run import *
from pathlib import Path
import json
def pack(a,typ):return base64.b64encode(np.ascontiguousarray(a,dtype=typ).tobytes()).decode()
def build(q,to):
    key=K(q)
    f=fold(q);names=list(q['pair'])
    record=read(D/key/'fit.json')
    assert record['sha']==rot.sha(D/key/'motion.npz')
    tr=load(D/key/'motion.npz')
    x=tr['xyz']
    center=(x.min(0)+x.max(0))/2.
    radius=np.linalg.norm(x-center,axis=1).max()
    obj=dict(key=key,count=len(x),xyz=pack(x,'<f4'),center=center.tolist(),radius=float(radius),
            cameras=[f['cameras'][k] for k in names],views=names,ids=tr['ids'].tolist(),masks={},modes={})
    for k in record['methods']:
        if k=='static':continue
        d=np.rint(tr[k]*100.)
        assert np.isfinite(d).all() and abs(d).max()<32768
        obj['modes'][k]=pack(d,'<i2')
    with ZipFile(ARCH/(q['case']+'.zip')) as z:
        for i,k in enumerate(names):
            for j in np.unique(tr['ids'][:,i]):
                m=rot.mask(z,q['case'],k,int(j))
                assert m.shape[0]==m.shape[1]
                obj['size']=len(m)
                ok,b=cv.imencode('.png',m.astype('u1')*255,[cv.IMWRITE_PNG_COMPRESSION,8])
                assert ok
                obj['masks'][k+str(j)]=base64.b64encode(b).decode()
    (to/(key+'.js')).write_text('loadModel('+json.dumps(obj,separators=(',',':'))+');',encoding='utf8')
if __name__=='__main__':
    dest=ROOT/'out/display'
    dest.mkdir(exist_ok=True,parents=True)
    for q in FOLDS:build(q,dest)
    print(len(FOLDS),sum(p.stat().st_size for p in dest.glob('*.js')))
