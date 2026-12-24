"""Post-hoc uniform-radius negative control. Keep every ring centroid fixed."""
from gcn5_render import ARCH,area_test,Path,ROOT,ROT,OUT,read,sha,save,peak,np,time,paint
import csv,sys
D=OUT/'radius'
FACTOR=1.10
def expand(mesh):
    rings=mesh[300:6300].reshape(100,60,3)
    c=rings.mean(axis=1,dtype=float)
    axes=np.vstack([np.repeat(c[:1],300,axis=0),np.repeat(c,60,axis=0),np.repeat(c[-1:],300,axis=0),c[0],c[-1]])
    x=axes+FACTOR*(mesh-axes)
    p=x[300:6300].reshape(100,60,3)
    assert np.max(abs(p.mean(axis=1)-c))<1e-8
    ratio=np.mean(np.linalg.norm(p-c[:,None],axis=-1))/np.mean(np.linalg.norm(rings-c[:,None],axis=-1))
    assert abs(ratio-FACTOR)<1e-8
    return x.astype('f')
def render():
    start=time.monotonic()
    D.mkdir(exist_ok=True,parents=True)
    spec=dict(code=sha(Path(__file__)),factor=FACTOR,base=sha(OUT/'freeze.json'),
            retrospective=True,motivation='Observed aggregate GCN radius expansion rounded to 10 percent. Previous held-view results known.')
    if (D/'protocol.json').exists():assert spec==read(D/'protocol.json')
    else:save(D/'protocol.json',spec)
    records={};area=[]
    faces=np.load(OUT/'faces.npy',allow_pickle=False)
    for i,(name,fs) in enumerate(read(OUT/'freeze.json').items()):
        path=OUT/'pred'/name
        assert sha(path/'frozen.json')==fs
        assert sha(path/'mesh.npy')==read(path/'frozen.json')['mesh']
        src=read(ROT/'pred'/name/'fit.json')
        cam=np.asarray(src['cameras'][src['held']])
        with np.load(path/'projections.npz',allow_pickle=False) as g:m=g['mesh']
        buf=np.zeros((len(m),len(m)+1),np.int32)
        mats=np.load(path/'mesh.npy',allow_pickle=False,mmap_mode='r')
        for v in mats:paint(expand(v),faces,cam,buf)
        mask=buf[:,:-1].cumsum(axis=1)>0
        area.append(float(mask.sum()/m.sum()))
        file=D/(name+'.npz')
        np.savez_compressed(file,pred=mask)
        records[name]=sha(file)
        if i%4==0:print(i+1,round(time.monotonic()-start,1),peak(),flush=True)
    assert len(records)==15
    save(D/'freeze.json',records)
    save(D/'geometry.json',dict(relative_area=np.mean(area),peak=peak(),seconds=time.monotonic()-start))
def evaluate():
    import rot
    from zipfile import ZipFile
    start=time.monotonic()
    frz=read(D/'freeze.json');fc=read(OUT/'render_freeze.json')
    assert set(frz)==set(fc)
    for name in frz:
        assert sha(D/(name+'.npz'))==frz[name]
        assert sha(OUT/'pred'/name/'render.json')==fc[name]
    rows=[];total=0
    for name in frz:
        src=read(ROT/'pred'/name/'fit.json')
        h=src['held'];case=src['case']
        with np.load(D/(name+'.npz')) as d:pred={'radius110':d['pred']}
        with np.load(OUT/'pred'/name/'projections.npz') as d:
            for k in ('mesh','gcn','geometric','safe'):pred[k]=d[k]
        axes={k:rot.axis(v) for k,v in pred.items()}
        scores={k:[] for k in pred}
        with ZipFile(ARCH/(case+'.zip')) as z:
            eligible=area_test(z,case,h)
            total+=len(eligible)
            for i in eligible:
                t=rot.reference(rot.mask(z,case,h,i))
                for k,v in pred.items():scores[k].append(rot.compare(t,v,axes[k]))
        for k,r in scores.items():
            rows.append(dict(case=case,model=k,**rot.aggregate(r,np.median)))
    assert total==173
    cases=set(r['case'] for r in rows)
    def mean(k,m,c):return np.mean([r[m] for r in rows if r['case']==c and r['model']==k])
    summary=[]
    for k in pred:
        row=dict(model=k,folds=15,frames=total,**rot.aggregate([r for r in rows if r['model']==k]))
        for m in ['dice','axis_f1','thin']:
            d=np.array([mean(k,m,c)-mean('radius110',m,c) for c in sorted(cases)])
            row[m+'_minus_radius110']=d.mean();row[m+'_better_than_radius110']=int((d>1.e-9).sum())
        summary.append(row)
    with (D/'summary.csv').open('w',encoding='utf-8-sig',newline='') as f:
        wr=csv.DictWriter(f,fieldnames=summary[0]);wr.writeheader();wr.writerows(summary)
    for r in summary:print(r['model'],*[round(r[k],6) for k in ['dice','axis_f1','precision','thin']])
if __name__=='__main__':
    if sys.argv[1]=='draw':render()
    elif sys.argv[1]=='score':evaluate()
    else:raise ValueError('draw or score')

