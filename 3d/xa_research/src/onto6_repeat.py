"""Motion-assisted repetition on adjacent frames after a fixed connected hypothesis."""
from onto6_cases import *
from onto6_motion import xa,transform,SEP
def assess(mapped,ref,side,n):
    # mapped shape = translation controls, links, 4 arms x 13 stations plus node, xy.
    a,b=mapped.shape[:2]
    arms=mapped[:,:,:52].reshape(a,b,4,13,2)
    root=mapped[:,:,52]
    tree,tan,ori,w,fork,mask=ref
    d,j=tree.query(arms,workers=1);nearest=j
    near=d<=2.
    t=o.unit(np.gradient(arms,axis=3))
    agreed=near&ori[j]&(np.abs((tan[j]*t).sum(-1))>=o.COS)
    px=np.rint(arms).astype('i4')
    on=np.all((px>=0)&(px<n),axis=-1)
    i,j=px.clip(0,n-1).transpose(4,0,1,2,3)
    visible=on&mask[j,i]
    span=np.linalg.norm(np.diff(arms,axis=3),axis=-1).sum(-1)*512/n
    ok=(agreed.mean(-1)>=.55)&(visible.mean(-1)>=.8)&(span>=3.)
    junction=np.zeros((a,b),bool) if fork is None else fork.query(root)[0]<=3.*n/512.
    match=ok[:,:,0]&ok[:,:,1]&(~side|(ok[:,:,2]&junction))
    valid=(near[:,:,3].mean(-1)>=.55)&(visible[:,:,3].mean(-1)>=.80)
    return match&valid,(match&valid)&((agreed[:,:,0]&(w[nearest[:,:,0]]<=2.)).mean(-1)>=.55)
def evaluate(case):
    model=case['models']['connected'];c=case['id'];paths=model['paths']
    links=junctions(paths);side=np.array([v['side'] for v in links])
    selected={p['id']:p for p in paths if p['parent'] is not None}
    assert [v['child'] for v in links]==list(selected)
    pts=np.stack([np.vstack([v['arms'].reshape(-1,3),v['root']]) for v in links])
    results=[]
    with ZipFile(ARCH/(c+'.zip')) as z:
        for h,camera in model['cameras'].items():
            P=np.asarray(camera['P']);n=camera['size'];a=camera['frame']
            proj=o.uv(P,pts)
            positions=np.vstack([np.zeros((1,2)),o.NEG*n/512])
            x=proj[None]+positions[:,None,None,:]
            ref=o.reference(mask(z,c,h,a))
            anchor,thin=assess(x,ref,side,n)
            base=o.links_eval(links,P,ref,positions)
            assert np.array_equal(anchor,base['hit']) and np.array_equal(thin,base['thin_hit'])
            jitter=np.sum([o.links_eval(links,P,ref,positions+offset)['hit'] for offset in o.JITTER],axis=0)>=3
            prefix=c+'/'+h+'/masks/frame_'
            pool=sorted(int(v[-8:-4]) for v in z.namelist() if v.startswith(prefix))
            trials=sorted([j for j in pool if 0<abs(a-j)<=2])
            if not trials:continue
            basefile=SEP/(c+'_'+h+'.npz')
            assert sha(basefile)==read(SEP/'freeze.json')[basefile.name]
            with np.load(basefile,allow_pickle=False) as g:direct=g['direct']
            imgs,_=xa(z,c,h,np.array(sorted(trials+[a])))
            engine=cv.DISOpticalFlow_create(cv.DISOPTICAL_FLOW_PRESET_MEDIUM)
            scores=[];narrow=[];consistent=[]
            for j in trials:
                m=mask(z,c,h,j)
                if m.sum()<25:continue
                try:ref=o.reference(m)
                except ValueError:continue
                ab=engine.calc(imgs[a],imgs[j],None);ba=engine.calc(imgs[j],imgs[a],None)
                (mapped,_),good=transform(x,np.broadcast_to(np.array([1.,0.]),x.shape),n,ab,ba,direct[j]-direct[a])
                h0,t0=assess(mapped,ref,side,n)
                scores.append(h0);narrow.append(t0)
                consistent.append(good[:,:,52]&(good[:,:,:26].mean(-1)>=.8))
            if not scores:continue
            trials=len(scores);counts=np.sum(scores,axis=0)
            ok=np.array(consistent)
            def stable(x):return (x>=2)&(x*2>=trials)
            usable=np.sum(ok&np.array(scores),axis=0)
            accepted=anchor&jitter&stable(usable)
            low=np.sum(ok&np.array(narrow),axis=0)
            passes=accepted&thin&stable(low)&base['thin'][None]
            for idx,p in enumerate(selected.values()):
                checked=p['motion_by_view'][h]
                assert int(counts[0,idx])==checked['hits'] and int(counts[[1,3,5,7],idx].max())==checked['best_shifted']
                doc=dict(id=p['id'],view=h,degree=p['attachment_degree'],trials=trials,stable_hits=usable[0,idx],
                    thin_hits=low[0,idx],anchor_thin=bool(thin[0,idx] and base['thin'][idx]),strict=False,strict_thin=False,
                    raw_control_stable=int(stable(counts[1:,idx]).sum()),positive_control_index=np.flatnonzero(accepted[:,idx]).tolist(),
                    thin_control_index=np.flatnonzero(passes[:,idx]).tolist())
                if p['status']!='rejected' and accepted[0,idx] and doc['raw_control_stable']==0:
                    doc.update(strict=True,strict_thin=bool(passes[0,idx]))
                results.append(doc)
    save(OUT/'detail'/(c+'.json'),results)
    return results

def main():
    from onto6_flags import annotate
    allrows=[];attempts=Counter()
    for f in sorted((OUT/'cases').glob('*.json')):
        data=read(f);r=evaluate(data);allrows.extend(r)
        for p in data['models']['connected']['paths']:
            if p['parent'] is None or p['status']=='rejected':continue
            rows=[v for v in r if v['id']==p['id']]
            for field in ('positive_control_index','thin_control_index'):
                for j in range(9):
                    if sum(j in v[field] for v in rows)>=2:attempts[field+('_baseline' if j==0 else '_offset')]+=1
    print(dict(attempts))
    annotate()
    paths=[v for f in sorted((OUT/'cases').glob('*.json')) for v in read(f)['models']['connected']['paths']]
    result=dict(robust=sum(p.get('motion_robust',False) for p in paths),thin=sum(p.get('motion_thin',False) for p in paths),
         supported=sum(p['motion_supported'] for p in paths),robust_degree3=sum(p.get('motion_robust',False) and p['attachment_degree']==3 for p in paths),
         attempts=dict(attempts))
    print(result)
    save(OUT/'detail.json',result)
if __name__=='__main__':main()

