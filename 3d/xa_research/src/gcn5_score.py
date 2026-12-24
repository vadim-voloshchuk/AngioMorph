"""Only after both SHA manifests are complete: score locked held-out labels."""
from gcn5_render import ROOT,ROT,OUT,read,sha,save,peak,np,time
import rot
import csv
from zipfile import ZipFile
import gcn5_render as sf
def write(name,data):
    with (OUT/name).open('w',encoding='utf-8-sig',newline='') as f:
        wr=csv.DictWriter(f,fieldnames=data[0]);wr.writeheader();wr.writerows(data)
def native_check(d,cam,proj,faces):
    mats=np.load(d/'gcn.npy',allow_pickle=False,mmap_mode='r')
    n=len(proj);a=np.zeros((n,n+1),np.int32)
    for body in mats:
        p=sf.project(cam,body)
        sf.raster(p[faces],[(0,1),(1,2),(2,0)],a)
    assert np.array_equal(a[:,:-1].cumsum(axis=1)>0,proj)
def main():
    start=time.monotonic()
    qlist=sf.paired_folds()
    names=[q['case']+'_'+q['pair'] for q in qlist]
    freeze=read(OUT/'freeze.json');render=read(OUT/'render_freeze.json')
    assert set(freeze)==set(names)==set(render)
    modes=['epigate']+read(OUT/'protocol.json')['modes']+['safe']
    checks={}
    factors=[];flipped={}
    assert sha(OUT/'faces.npy')==read(OUT/'render_protocol.json')['faces']
    for name in names:
        d=OUT/'pred'/name
        assert sha(d/'frozen.json')==freeze[name]
        assert sha(d/'render.json')==render[name]
        rec=read(d/'render.json')
        assert rec['sha']==sha(d/'projections.npz') and rec['source']==freeze[name]
        assert rec['safe_sha']==sha(d/'safe.npy')
        factors+=rec['factors']
        for k,r in rec['audit'].items():
            if k not in flipped:flipped[k]={a:0 for a in r}
            for a,x in r.items():flipped[k][a]+=x
    checks['total_fragments']=len(factors)
    assert len(factors)==907
    checks['attenuation_counts']={str(f):factors.count(f) for f in sorted(set(factors))}
    checks['geometry']=flipped
    faces=np.load(OUT/'faces.npy',allow_pickle=False)
    folds=[];nf=0
    for ix,(q,name) in enumerate(zip(qlist,names)):
        d=OUT/'pred'/name
        src=ROT/'pred'/name
        fit=read(src/'fit.json')
        assert sha(src/'epigate.npz')==read(d/'frozen.json')['source']
        with np.load(src/'epigate.npz',allow_pickle=False) as g:pred={'epigate':g['pred']}
        with np.load(d/'projections.npz',allow_pickle=False) as g:
            for k in g.files:pred[k]=g[k]
        if ix==0:native_check(d,np.asarray(fit['cameras'][q['held']]),pred['gcn'],faces)
        axes={k:rot.axis(v) for k,v in pred.items()}
        c=q['case'];h=q['held']
        rows={k:[] for k in modes}
        with ZipFile(sf.ARCH/(c+'.zip')) as z:
            eligible=sf.area_test(z,c,h)
            nf+=len(eligible)
            for i in eligible:
                m=rot.mask(z,c,h,i)
                target=rot.reference(m)
                for k in modes:rows[k].append(rot.compare(target,pred[k],axes[k]))
        for k in modes:
            folds.append(dict(case=c,mode=k,**rot.aggregate(rows[k],np.median)))
        print('score',ix+1,round(time.monotonic()-start,1),peak(),flush=True)
    assert nf==173 and len(folds)==15*len(modes)
    summary=[]
    for k in modes:
        r=dict(method=k,folds=15,frames=nf,**rot.aggregate([v for v in folds if v['mode']==k]))
        info=flipped.get(k,{})
        r['mean_shift_u']=info['motion']/info['vertices'] if info else None
        r['flip_fraction']=info['flip']/info['total_faces'] if info else None
        r['collapsed_fraction']=info['collapse']/info['total_faces'] if info else None
        r['affected_fragments']=info.get('fragments_affected')
        summary.append(r)
        print(k,*[round(r[f],7) if r[f] is not None else '-' for f in ['dice','axis_f1','precision','thin','mean_shift_u','flip_fraction','collapsed_fraction','affected_fragments']])
    with (ROT/'summary.csv').open(encoding='utf-8-sig') as f:
        prior=next(x for x in csv.DictReader(f) if x['method']=='epigate')
    for m in ['dice','axis_f1','precision','thin']:assert abs(summary[0][m]-float(prior[m]))<1e-12
    cases=sorted(set(q['case'] for q in qlist))
    changes=[]
    for first,last in [('epigate','mesh'),('epigate','gcn'),('mesh','gcn'),('geometric','gcn'),('no_graph','gcn'),('gcn','safe'),('mesh','safe')]:
        for m in ['dice','axis_f1','precision','thin']:
            def macro(c,key):return np.mean([r[m] for r in folds if r['case']==c and r['mode']==key])
            diff=np.array([macro(c,last)-macro(c,first) for c in cases])
            loo=[np.delete(diff,i).mean() for i in range(len(diff))]
            changes.append(dict(first=first,last=last,metric=m,delta=diff.mean(),better=int(np.sum(diff>1e-9)),
                       min_excluding_one=min(loo),max_excluding_one=max(loo)))
    checks.update(common_epigate_exact=True,native_renderer_first_fold=True,peak=peak(),seconds=round(time.monotonic()-start,2))
    save(OUT/'checks.json',checks)
    write('summary.csv',summary);write('changes.csv',changes)
if __name__=='__main__':main()

