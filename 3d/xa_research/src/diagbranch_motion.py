"""Assisted transfer of frozen thin paths and tangent controls. Never modifies 3D."""
from diagbranch import (np,cv,Path,OUT as BASE,SOURCE,read,sha,lock,save,peak,b,positive,real_curves,refdata,
                        key,mask,ZipFile,ARCH,collect,merge,COS,DIST,CUTOFF)
from pydicom.pixels import iter_pixels
import time,hashlib,gc,csv
OUT=BASE/'motion'
SEP=BASE.parent/'separate'
S=352
MODES=['zero','joint','direct','flow_fb']
SPEC=dict(width=S,strict_prior=sha(BASE/'protocol.json'),separate=sha(SEP/'freeze.json'),
    modes=MODES,anchor_3d='peak 99th percentile of dark bandpass image across ALL XA frames, no masks',
    anchor_2d='peak mask, unchanged previous tangent control, tested on all other eligible frames',
    motion='DIS medium forward and reverse to target XA. Reject residual >1.5 or length >42 at width 352. Fall back to direct. Same transport for four shifted controls.',
    scope='assisted retrospective, all previously eligible frames, no new geometry, no true ECG, no label fitting')
class Reader:
    def __init__(self,f):
        self.f=f;self.read=f.read;self.tell=f.tell
    def seek(self,offset,whence=0):
        if whence==2:return self.f.seek(offset,whence)
        end=offset if whence==0 else self.tell()+offset
        if end<self.tell():return self.f.seek(end)
        while self.tell()<end:
            if not self.read(min(262144,end-self.tell())):break
        return self.tell()

def xa(z,c,h,n):
    images=[];amp=[]
    with z.open(c+'/'+h+'/cine.dcm') as fp:
        for img in iter_pixels(Reader(fp)):
            assert img.shape==(n,n)
            x=cv.resize(img,(S,S),interpolation=cv.INTER_AREA).astype('f')
            v=cv.GaussianBlur(x,(0,0),4.8)-cv.GaussianBlur(x,(0,0),.7)
            v[:,:18]=v[:,-18:]=v[:18]=v[-18:]=0
            amp.append(np.percentile(v,99))
            images.append(np.clip(v*(180/max(amp[-1],1.))-14,0,255).astype('u1'))
    return images,int(np.argmax(amp))

def interp(field,xy):
    out=cv.remap(field,np.ascontiguousarray(xy.reshape(-1,1,2),dtype='f'),None,cv.INTER_LINEAR,borderMode=cv.BORDER_REPLICATE)
    return out.reshape(xy.shape)

def transform(x,t,n,forward,backward,d):
    scale=S/n
    X=(x+.5)*scale-.5
    delta=interp(forward,X)
    target=X+delta
    err=np.linalg.norm(delta+interp(backward,target),axis=-1)
    good=(err<=1.5)&(np.linalg.norm(delta,axis=-1)<=42.)&np.all((target>=0)&(target<S-1)&(X>=0)&(X<S-1),axis=-1)
    u=3.*t
    direction=b.unit((2*u+interp(forward,X+u)-interp(forward,X-u)))
    good&=np.linalg.norm(direction,axis=-1)>.9
    return (x+np.where(good[...,None],delta/scale,d),np.where(good[...,None],direction,t)),good

def forecast(curves,n,images,anchor,trace,frames):
    x,t,starts=curves
    xx=x[None,:,:]+b.OFFSETS[:,None]*n/512.
    tt=np.broadcast_to(t,xx.shape)
    out=[];valid=[]
    dis=cv.DISOpticalFlow_create(cv.DISOPTICAL_FLOW_PRESET_MEDIUM)
    for j in frames:
        p=dict(zero=(xx,tt))
        for mode in ('direct','joint'):
            d=trace[mode][j]-trace[mode][anchor]
            p[mode]=(xx+d,tt)
        if j==anchor:p['flow_fb']=p['zero']
        else:
            ab=dis.calc(images[anchor],images[j],None)
            ba=dis.calc(images[j],images[anchor],None)
            p['flow_fb'],ok=transform(xx,tt,n,ab,ba,trace['direct'][j]-trace['direct'][anchor])
            valid.append([int(ok[0].sum()),ok.shape[1],int(ok[1:].sum()),ok[1:].size])
        out.append(p)
    return out,np.sum(valid,axis=0)

def strict(p,ref,starts):
    tree,thin,tangent,oriented=ref[:4]
    x,t=p
    d,j=tree.query(x,workers=1)
    ok=(d<=DIST)&thin[j]&oriented[j]&(np.abs((t*tangent[j]).sum(axis=2))>=COS)
    return np.add.reduceat(ok,starts,axis=1,dtype=float)/np.diff(np.r_[starts,x.shape[1]])

def test():
    im=np.zeros((S,S),'u1')
    rng=np.random.default_rng(16)
    for _ in range(60):
        a,b1=rng.integers(30,320,size=2)
        cv.line(im,(a,b1),(a+15,b1+15),int(rng.integers(70,255)),3)
    y=cv.warpAffine(im,np.float32([[1,0,5],[0,1,-3]]),(S,S))
    engine=cv.DISOpticalFlow_create(cv.DISOPTICAL_FLOW_PRESET_MEDIUM)
    x=np.argwhere(im>0)[::7,::-1].astype(float)[None]
    t=np.zeros_like(x);t[...,0]=1
    (xx,_),ok=transform(x,t,S,engine.calc(im,y,None),engine.calc(y,im,None),[0,0])
    err=np.linalg.norm((xx-x)-[5,-3],axis=-1)
    assert np.median(err)<.5 and ok.mean()>.8
    (_, _),bad=transform(x,t,S,np.zeros((S,S,2),'f'),np.full((S,S,2),5,'f'),[0,0])
    assert not bad.any()
    return dict(median=float(np.median(err)),ok=float(ok.mean()),bad_rejected=True)

def fold(q):
    c=q['case'];h=q['held'];name=key(q)
    d=SOURCE/'pred'/name
    assert sha(d/'fit.json')==read(SOURCE/'freeze.json')[name]
    fit=read(d/'fit.json')
    assert sha(d/'hypotheses.npz')==fit['prediction']
    with np.load(d/'hypotheses.npz',allow_pickle=False) as f:model=dict(f)
    with np.load(d/'evaluation.npz',allow_pickle=False) as f:frames=f['frames']
    src=c+'_'+h+'.npz'
    assert sha(SEP/src)==read(SEP/'freeze.json')[src]
    with np.load(SEP/src,allow_pickle=False) as f:trace={k:f[k] for k in ('direct','joint')}
    n=fit['n']
    curves,idx,_=real_curves(model,n)
    link=model['source'][idx]>=0
    with ZipFile(ARCH/(c+'.zip')) as z:
        images,a=xa(z,c,h,n)
        assert len(images)==len(trace['direct'])
        forecasts,v3=forecast(curves,n,images,a,trace,frames)
        digest=hashlib.sha256()
        for p in forecasts:
            for k in MODES:
                for x in p[k]:digest.update(x.tobytes())
        lock(OUT/(name+'.json'),dict(prediction=digest.hexdigest(),fixed=fit['prediction'],trace=sha(SEP/src)))
        anchor=max(frames,key=lambda j:mask(z,c,h,j).sum())
        pos=positive(refdata(mask(z,c,h,anchor)),n)
        controls,v2=forecast(pos,n,images,anchor,trace,frames)
        del images
        dr=[];cp=[]
        for i,j in enumerate(frames):
            ref=refdata(mask(z,c,h,j))
            dr.append({k:strict(p,ref,curves[2]) for k,p in forecasts[i].items()})
            if j!=anchor:cp.append({k:strict(p,ref,pos[2]) for k,p in controls[i].items()})
    with np.load(d/'evaluation.npz',allow_pickle=False) as f:
        assert np.array_equal(f['flags'][:,:,idx],np.array([a['zero'] for a in dr])>=CUTOFF)
    rows=[]
    for k in MODES:
        for role,subset in [('original',~link),('link',link),('positive',np.ones(len(pos[2]),bool))]:
            data,cr=(cp,pos) if role=='positive' else (dr,curves)
            scores=np.array([v[k] for v in data])
            r=collect(k,role,dict(strict=scores),subset,np.diff(np.r_[cr[2],len(cr[0])]),np.ones(len(data),bool))[0]
            rows.append(dict(case=c,pair=q['pair'],**r))
    return rows,v3,v2

def main():
    start=time.monotonic()
    OUT.mkdir(exist_ok=True,parents=True)
    stats=test()
    lock(OUT/'protocol.json',dict(**SPEC,code=sha(Path(__file__))))
    rows=[];ok=[]
    for i,q in enumerate(read(SOURCE/'protocol.json')['paired_folds']):
        a,v3,v2=fold(q);rows+=a;ok.append([v3,v2]);gc.collect()
        print(i+1,round(time.monotonic()-start,1),peak(),flush=True)
    groups=('condition','kind','method')
    summary=merge(rows,groups,True)
    cases=merge(rows,('case',)+groups,True)
    baseline=read(BASE/'report.json')['summary']
    for r in summary:
        if r['condition']=='zero':
            prior=next(s for s in baseline if s['kind']==r['kind'] and s['method']=='strict' and
                       s['condition']==('anchor_other' if r['kind']=='positive' else 'blind'))
            for k in ('hits','negative','stable','negative_stable','unique','trials','paths'):assert r[k]==prior[k]
    for name,data in [('summary',summary),('folds',rows),('cases',cases)]:
        with (OUT/(name+'.csv')).open('w',encoding='utf-8-sig',newline='') as fp:
            wr=csv.DictWriter(fp,fieldnames=data[0]);wr.writeheader();wr.writerows(data)
    save(OUT/'report.json',dict(test=stats,flow_counts=np.sum(ok,axis=0),summary=summary,peak=peak(),seconds=time.monotonic()-start))
    for r in summary:print(*[r[k] for k in ('condition','kind','hits','negative','stable','negative_stable','unique')])
if __name__=='__main__':main()
