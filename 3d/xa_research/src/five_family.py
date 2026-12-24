"""Multiplicity diagnostic. Count any false positive over all eligible segments
for each common offset. One family at a time; no significance claim."""
from five_paths import *

def scan(group,kind,method,category='segment'):
    root=fields.base/group
    records=read(root/'freeze.json')
    sel=objectives()
    theta=np.arange(16)*np.pi/8
    offsets=np.vstack([np.zeros((1,2))]+[r/512.*np.c_[np.cos(theta),np.sin(theta)] for r in (4,8,12)])
    total=np.zeros(60,int)
    trials=0
    for q in FOLDS[:-1]:
        name=K(q);key=kind+'_'+name
        p=root/(key+'.npz')
        assert rot.sha(p)==records[key]['sha']
        a=load(p)
        frames=[g for g in sel if g['key']==name]
        mask=a['eligible']&(a['bridge']==(category=='link'))
        keep=mask[a['which']]
        path=a[method][:,keep]
        sizes=a['total'][mask]
        trials+=len(sizes)
        if not len(sizes):continue
        idx=np.cumsum(np.r_[0,sizes[:-1]])
        assert np.all(sizes>0) and np.all(np.diff(a['which'][keep])>=0)
        counts=np.zeros((60,len(sizes)),int)
        with ZipFile(ARCH/(q['case']+'.zip')) as z:
            for g in frames:
                tree,thin,tangent,oriented=b.reference(rot.mask(z,q['case'],q['held'],int(g['frame'])))
                v=path[(int(g['bin'])+np.arange(12))%12]
                for i in range(0,60,10):
                    jj=np.arange(i,i+10)
                    d=v[np.maximum(0,jj-48)]
                    xy=d[...,:2]+int(a['n'])*offsets[np.where(jj>48,0,jj),None]
                    dist,k=tree.query(xy,distance_upper_bound=2.00001)
                    k=np.minimum(len(thin)-1,k)
                    good=(dist<=2)&thin[k]&oriented[k]&(np.abs((tangent[k]*d[...,2:]).sum(-1))>=np.cos(np.deg2rad(35)))
                    counts[i:i+10]+=(np.add.reduceat(good,idx,axis=1)>=.6*sizes)
        total+=(counts>=.5*len(frames)).sum(1)
    original=next(r for r in rows(root/'summary.csv') if r['model']==kind and r['method']==method and r['kind']==category and r['delta']=='0')
    assert int(original['stable'])==total[0] and int(original['paths'])==trials
    report=dict(screened=trials,accepted=int(total[0]),wrong_phase=int(np.count_nonzero(total[49:])),
                translated=int(np.count_nonzero(total[1:49])),worst_shift=int(total[1:].max()))
    (root/('family_'+kind+'_'+method+'.json')).write_text(json.dumps(report),encoding='utf8')
    print(report,flush=True)
if __name__=='__main__':scan(*sys.argv[1:])
