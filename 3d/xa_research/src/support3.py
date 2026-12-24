"""One mask in third view for local support. Assisted and retrospective only."""
from diagbranch_motion import (np,cv,Path,SOURCE,read,sha,lock,save,peak,b,key,mask,ZipFile,ARCH,SEP,
                                transform,Reader,iter_pixels,S,COS,DIST,CUTOFF,test,gc,csv,time,hashlib)
from branch_run import inputs,check
OUT=SOURCE.parent/'support3'
A=np.arange(8)*np.pi/4
CONTROL=np.vstack([np.zeros((1,2))]+[np.c_[np.cos(A),np.sin(A)]*d for d in (10,18)])
SEARCH=np.array([(i,j) for i in range(-4,5) for j in range(-4,5) if i*i+j*j<=16])
N=9
SPEC=dict(assisted=True,prior_known=True,prior=sha(SOURCE/'freeze.json'),offsets=CONTROL,search=SEARCH,
  unit='512 horizontal pixels, except 2 native pixels strict tolerance',samples=N,
  eligibility='non-overlapping 4-8 pixel stretches with both input views strict >=60% and predicted thin >=60%, all views span >=3 px',
  origin='raw XA 99th percentile dark bandpass peak among fixed eligible frame IDs. No mask comparison to select origin.',
  modes=['fixed','global','local'],gate='strict>=60% on anchor and >=50% of all remaining frames, at least 3 hits. Same processing on all displaced controls.',
  tests='rank among 17, ties against original. Exploratory only. Lower resolution bound 1/17 even before multiple comparison.',
  global_fit='One scale among .94,.97,1,1.03,1.06, x/y translation +/-40, all original projected paths against anchor mask via cross correlation.',
  local_fit='Global plus independently maximizing strict score of each translated candidate on anchor, continuous tie break.')
def write(name,rows):
    with (OUT/name).open('w',encoding='utf-8-sig',newline='') as f:
        wr=csv.DictWriter(f,fieldnames=rows[0]);wr.writeheader();wr.writerows(rows)

def project(P,x):
    return b.uv(P,x.reshape(-1,3)).reshape(*x.shape[:-1],2)
def tangent(x):return b.unit(np.gradient(x,axis=-2))
def metric(x,t,ref):
    tree,thin,tan,orient=ref
    d,j=tree.query(x,workers=1)
    co=np.abs((t*tan[j]).sum(axis=-1))
    cross=thin[j]&orient[j]&(co>=COS)
    hits=((d<=DIST)&cross).mean(axis=-1)
    extra=(np.exp(-.5*d*d)*co*cross).mean(axis=-1)
    return hits,extra
def windows(q,m,n):
    masks,cams,_,_=inputs(q)
    hp=m['held_matrix']
    u=b.uv(hp,m['xyz'])
    ids=[];curves=[]
    for k in np.flatnonzero(m['selected'].any(axis=0)):
        i,j=m['offsets'][k:k+2]
        arc=np.r_[0,np.cumsum(np.linalg.norm(np.diff(u[i:j],axis=0),axis=-1))]*512/n
        if arc[-1]<4:continue
        nw=max(1,int(np.floor(arc[-1]/6+.5)))
        if arc[-1]/nw<4:nw-=1
        for w in range(nw):
            a=np.linspace(w,w+1,N)*arc[-1]/nw
            if (np.interp(a,arc,m['thin'][i:j])>.5).mean()<.6:continue
            curves.append(np.stack([np.interp(a,arc,v) for v in m['xyz'][i:j].T],axis=-1))
            ids.append((k,w,nw,int(m['source'][k]>=0)))
    x=np.array(curves)
    scores=[]
    for a,h in zip(masks,q['pair']):
        p=project(cams[h],x)
        v,_=metric(p,tangent(p),b.reference(a))
        scores.append(v*(np.linalg.norm(p[:,-1]-p[:,0],axis=-1)*512/n>=3))
    pred=project(hp,x)
    ok=(np.minimum(*scores)>=CUTOFF)&(np.linalg.norm(pred[:,-1]-pred[:,0],axis=-1)*512/n>=3)
    return np.array(ids)[ok],pred[ok],np.array(scores).T[ok],u[:m['offsets'][int(m['base'])]],len(ids)
def register(p,m):
    L=40;n=len(m)
    y=cv.resize(m.astype('f'),(512,512),interpolation=cv.INTER_AREA)
    y=cv.GaussianBlur(y,(0,0),2.)
    yy=np.pad(y,L)
    d=np.arange(-L,L+1);dist=d[None,:]**2+d[:,None]**2
    best=(-np.inf,None,None)
    for s in [.94,.97,1.,1.03,1.06]:
        x=np.zeros_like(y)
        pts=np.rint((p*512/n-256)*s+256).astype(int)
        ix,iy=pts[((pts>=0)&(pts<512)).all(axis=1)].T
        x[iy,ix]=1
        x=cv.GaussianBlur(x,(0,0),2.)
        z=cv.matchTemplate(yy,x,cv.TM_CCORR)/(np.linalg.norm(x)*np.linalg.norm(y)+1e-8)-.01*dist/(L*L)-.005*((s-1)/.06)**2
        iy,ix=np.unravel_index(np.argmax(z),z.shape)
        if z[iy,ix]>best[0]:best=(float(z[iy,ix]),s,np.array([ix-L,iy-L]))
    return best[1:]
def align(p,ref,s,d,n):
    scale=n/512.
    x=p[:,None,:,:]+CONTROL[None,:,None,:]*scale
    t=tangent(x)
    central=(p-n/2)*s+n/2+d*scale
    y=central[:,None,:,:]+CONTROL[None,:,None,:]*scale
    base=metric(x,t,ref)[0]
    glob=metric(y,t,ref)[0]
    best=np.full(glob.shape,-np.inf);choice=np.zeros(glob.shape,int);local=glob.copy()
    for i,offset in enumerate(SEARCH):
        val,score=metric(y+offset*scale,t,ref)
        total=val+.08*score-.006*np.linalg.norm(offset)
        better=total>best
        choice[better]=i;local[better]=val[better];best[better]=total[better]
    return np.stack([x,y,y+SEARCH[choice][:,:,None,:]*scale]),np.stack([base,glob,local]),choice
def xa(z,c,h,frames):
    images={};score={}
    with z.open(c+'/'+h+'/cine.dcm') as fp:
        for i,img in zip(frames,iter_pixels(Reader(fp),indices=frames.tolist()),strict=True):
            x=cv.resize(img,(S,S),interpolation=cv.INTER_AREA).astype('f')
            v=cv.GaussianBlur(x,(0,0),4.8)-cv.GaussianBlur(x,(0,0),.7)
            v[:,:18]=v[:,-18:]=v[:18]=v[-18:]=0
            score[i]=np.percentile(v,99)
            images[i]=np.clip(v*(180/max(score[i],1.))-14,0,255).astype('u1')
    return images,max(frames,key=score.get)
def fold(q):
    c=q['case'];h=q['held'];name=key(q);record=check(q);n=record['n'];d=SOURCE/'pred'/name
    with np.load(d/'hypotheses.npz',allow_pickle=False) as f:m=dict(f)
    with np.load(d/'evaluation.npz',allow_pickle=False) as f:frames=f['frames']
    src=c+'_'+h+'.npz'
    assert sha(SEP/src)==read(SEP/'freeze.json')[src]
    with np.load(SEP/src,allow_pickle=False) as f:direct=f['direct']
    ids,pts,score,base,pool=windows(q,m,n)
    rows=[]
    with ZipFile(ARCH/(c+'.zip')) as z:
        images,a=xa(z,c,h,frames)
        others=frames[frames!=a]
        anchor=mask(z,c,h,a)
        s,delta=register(base,anchor)
        x,hit,choice=align(pts,b.reference(anchor),s,delta,n)
        use=hit>=CUTOFF
        xx=x[use];tt=tangent(xx) if len(xx) else xx
        dis=cv.DISOpticalFlow_create(cv.DISOPTICAL_FLOW_PRESET_MEDIUM)
        forecasts=[];digest=hashlib.sha256()
        for v in (hit,choice,ids,score,x):digest.update(v.tobytes())
        if len(xx):
            for j in others:
                ab=dis.calc(images[a],images[j],None);ba=dis.calc(images[j],images[a],None)
                pred,ok=transform(xx,tt,n,ab,ba,direct[j]-direct[a])
                forecasts.append(pred)
                for v in pred:digest.update(v.tobytes())
        lock(OUT/(name+'.json'),dict(pred=digest.hexdigest(),fixed=record['prediction'],anchor=int(a),scale=s,translation=delta,frames=others))
        hits=np.zeros(use.shape,int);avg=np.zeros(use.shape)
        for j,pr in zip(others,forecasts):
            v=metric(*pr,b.reference(mask(z,c,h,j)))[0]
            hits[use]+=v>=CUTOFF;avg[use]+=v/len(others)
    stable=use&(hits>=3)&(hits*2>=len(others))
    for mode,k in enumerate(SPEC['modes']):
        for i,(path,index,num,link) in enumerate(ids):
            values=hits[mode,i];ctrl=values[1:];any_neg=stable[mode,i,1:]
            rows.append(dict(case=c,pair=q['pair'],kind='link' if link else 'original',mode=k,path=int(path),window=int(index),parts=int(num),
              input1=float(score[i,0]),input2=float(score[i,1]),anchor_score=float(hit[mode,i,0]),anchor=int(use[mode,i,0]),
              negative_anchor=int(use[mode,i,1:].sum()),tested=len(others),hits=int(values[0]),negative_hits=int(ctrl.sum()),negative_max=int(ctrl.max()),
              stable=int(stable[mode,i,0]),negative_stable=int(any_neg.sum()),unique=int(stable[mode,i,0] and not any_neg.any()),
              average=float(avg[mode,i,0]),rank_p=(1+int((ctrl>=values[0]).sum()))/len(CONTROL),
              local_px=float(np.linalg.norm(SEARCH[choice[i,0]])) if k=='local' else 0.))
    return rows,dict(case=c,pair=q['pair'],pool=pool,pair_ok=len(ids),held_n=len(others))
def main():
    start=time.monotonic();OUT.mkdir(exist_ok=True,parents=True)
    spec=dict(**SPEC,code=sha(Path(__file__)),motion=sha(Path(__file__).with_name('diagbranch_motion.py')))
    lock(OUT/'protocol.json',__import__('json').loads(__import__('json').dumps(spec,default=lambda x:x.tolist())))
    synth=test()
    rows=[];gates=[]
    for i,q in enumerate(read(SOURCE/'protocol.json')['paired_folds']):
        rr,gate=fold(q);rows+=rr;gates.append(gate);gc.collect()
        print(i+1,round(time.monotonic()-start,1),peak(),flush=True)
    assert sum(v['held_n'] for v in gates)==158
    summary=[]
    for mode in SPEC['modes']:
        for kind in ('original','link'):
            rr=[r for r in rows if r['kind']==kind and r['mode']==mode]
            def count(k):return sum(r[k] for r in rr)
            summary.append(dict(mode=mode,kind=kind,candidates=len(rr),controls=len(rr)*16,
                    anchors=count('anchor'),negative_anchors=count('negative_anchor'),frames=count('tested'),hit=count('hits'),
                    negative_hit=count('negative_hits'),stable=count('stable'),negative_stable=count('negative_stable'),
                    unique=count('unique'),unique_cases=len(set(v['case'] for v in rr if v['unique'])),min_rank=min((x['rank_p'] for x in rr),default=None)))
    for file,data in [('summary',summary),('folds',gates),('candidates',rows)]:write(file+'.csv',data)
    report=dict(summary=summary,tests=len(rows),synth=synth,peak=peak(),seconds=time.monotonic()-start)
    save(OUT/'report.json',report)
    for r in summary:print(*r.values())
if __name__=='__main__':main()
