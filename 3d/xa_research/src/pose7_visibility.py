"""Audit of frozen, static two-view samplers on all verified manual masks.

No model fitting. Duplicate seeds are paired within each view after its
frame median, never counted as independent examples. Study is the unit of
comparison. Export aggregates only. Input manifests and masks are verified
using the checksums in cal6_visibility.
"""
from cal6_visibility import (np,cv,ROOT,BASE,CYCLE,SRC,ARCH,ZipFile,read,sha,
    render,csvout,table,peak,time,gc,describe,manifest,verified,metric,KEYS,TOL)
from itertools import product

DEST=ROOT.parent/'seven'
SEEDS=('31','129')
METHODS=('pair','resample','paired_thin','axis_share')
METRICS=KEYS[:6]
GROUPS={'all_manual':(0.,2.),'selected_173':(.75,2.),'excluded':(0.,.75),
        'area_lt_25':(0.,.25),'area_25_50':(.25,.5),'area_50_75':(.5,.75)}
ROOTS={s:DEST/('radius'+s) for s in SEEDS}
BASELINE=ROOT/'body'


def check_freezes():
    pairhash=sha(ROOT/'pairs/freeze.json')
    variance=sha(ROOT/'variance.json')
    both={s:sha(root/'freeze.json') for s,root in ROOTS.items()}
    for root in ROOTS.values():
        a=read(root/'protocol.json')
        assert a['source']==pairhash and a['variance']==variance
        assert both==read(root/'both.json')
        assert len(read(root/'freeze.json'))==16
    return both


def fetch(root,key,methods):
    path=root/(key+'.npz')
    assert sha(path)==read(root/'freeze.json')[key]['sha']
    out={}
    with np.load(path,allow_pickle=False) as data:
        for method in methods:
            field=data[method]
            assert field.shape==(12,7000,3) and np.isfinite(field).all()
            assert np.all(field==field[0])
            out[method]=field[0].copy()
    return out


def evaluate(key,selected):
    meta=read(BASE/key/'fit.json')
    assert sha(BASE/key/'fit.json')==read(BASE.parent/'freeze.json')[key]
    c,h=meta['case'],meta['held']
    assert h and h not in meta['pair']
    P=np.asarray(meta['cameras'][h],float)
    path=SRC/key/'motion.npz'
    assert sha(path)==read(path.parent/'fit.json')['sha']
    with np.load(path,allow_pickle=False) as data:
        x=data['xyz']
        assert x.shape==(7000,3) and np.all(data['static']==0)
    pair=fetch(BASELINE,key,['pair'])['pair']
    assert np.array_equal(pair,fetch(ROOT/'body817',key,['pair'])['pair'])
    positions={('common','pair'):x+pair}
    for seed,root in ROOTS.items():
        fields=fetch(root,key,METHODS[1:])
        for method,d in fields.items():
            positions[seed,method]=x+d
    records=[]
    legacy={}
    with ZipFile(ARCH/(c+'.zip')) as z:
        frames=manifest(z,c,h)
        high=max(r[2] for r in frames.values())
        cutoff={j for j,r in frames.items() if 4*r[2]>=3*high}
        assert cutoff==selected and cutoff and len(cutoff)<len(frames)
        predicted={}
        for j,r in sorted(frames.items()):
            m=verified(z,c,r)
            if not predicted:
                predicted={k:describe(render(P,pos,len(m))) for k,pos in positions.items()}
            ref=describe(m)
            dist=cv.distanceTransform(m,cv.DIST_L2,cv.DIST_MASK_PRECISE)
            thin=(ref[1]&((dist-.5)*512./len(m)<=2.)).astype('u1')
            scores={k:metric(ref,thin,q,r[2]/high) for k,q in predicted.items()}
            if j in cutoff:
                for k,v in scores.items():legacy[(key,j)+k]=v[:5].copy()
            records.append(np.stack([np.stack([scores['common','pair']]+[
                scores[seed,method] for method in METHODS[1:]]) for seed in SEEDS]))
    return (c,h),np.stack(records),legacy


def verify(records):
    # Compare every metric on every original selected frame, not just averages.
    assert len(records)==173*7
    maximum=0.
    for seed,root in [('common',BASELINE),*ROOTS.items()]:
        deadline=time.monotonic()+300.
        while not (root/'frames.csv').exists():
            if time.monotonic()>deadline:raise FileNotFoundError('Previous frame scores required')
            time.sleep(3)
        seen=set()
        for row in table(root/'frames.csv'):
            method=row['method']
            if method not in (['pair'] if seed=='common' else METHODS[1:]):continue
            key=row['case']+'_'+row['pair'],int(row['frame']),seed,method
            assert key not in seen and key in records
            seen.add(key)
            ref=np.array([float(row[k]) for k in METRICS[:5]])
            val=records[key]
            assert np.allclose(val,ref,rtol=0.,atol=TOL,equal_nan=True)
            maximum=max(maximum,float(np.nanmax(abs(ref-val))))
        assert len(seen)==173*(1 if seed=='common' else 3)
    print('legacy comparisons',len(records)*5,'max error',maximum,flush=True)
    return maximum


def aggregate(records,err):
    out=[]
    for group,(lo,hi) in GROUPS.items():
        views={}
        for key,data in records.items():
            rel=data[:,0,0,KEYS.index('relative_mask_area')]
            f=data[(rel>=lo)&(rel<hi)]
            if len(f):views[key]=f
        if not views:continue
        cases=sorted(set(k[0] for k in views))
        sizes=[sum(k[0]==c for k in views) for c in cases]
        frame=np.concatenate(list(views.values()))
        expected={'all_manual':457,'selected_173':173,'excluded':284}
        if group in expected:
            assert len(frame)==expected[group] and sizes==[3]*5
        full=np.stack([np.nanmedian(v,axis=0) for v in views.values()])
        # Average over views of the same study, then across studies.
        perstudy=np.stack([np.nanmean(full[[k[0]==c for k in views]],axis=0) for c in cases])
        for seed,idx in [('31',[0]),('129',[1]),('mean',[0,1])]:
            stats=np.nanmean(perstudy[:,idx],axis=1)
            mean=np.nanmean(stats,axis=0)
            for i,method in enumerate(METHODS):
                row=dict(subset=group,seed=seed,method=method,frames=len(frame),views=len(views),
                        studies=len(cases),complete_studies=sizes.count(3),
                        thin_frames=int(np.isfinite(frame[:,0,0,2]).sum()),
                        checked_legacy_scores=173*7*5,max_abs_legacy_error=err)
                row.update(dict(zip(KEYS,mean[i])))
                for base in ('resample','pair'):
                    j=METHODS.index(base)
                    diff=stats[:,i]-stats[:,j]
                    for k,name in enumerate(METRICS):
                        a=diff[:,k]
                        a=a[np.isfinite(a)]
                        field=name+'_vs_'+base
                        row['delta_'+field]=a.mean() if len(a) else ''
                        row['wins_'+field]=int((a>TOL).sum())
                        row['min_loo_'+field]=(a.sum()-a.max())/(len(a)-1) if len(a)>1 else ''
                        row['max_loo_'+field]=(a.sum()-a.min())/(len(a)-1) if len(a)>1 else ''
                        if name in ('dice','thin','axis_f1'):
                            flips=np.array(list(product([-1,1],repeat=len(a))),float)
                            row['sign_tail_'+field]=float(np.mean(abs(flips@a)>=abs(a.sum())-TOL)) if len(a) else ''
                out.append(row)
    return out


def main():
    t=time.monotonic()
    frozen=check_freezes()
    sel=[(a['key'],int(a['frame'])) for a in table(CYCLE/'frames.csv')
         if a['cut']=='largest' and a['offset']=='0']
    assert len(sel)==len(set(sel))==173
    records={};prior={}
    for key in sorted({s[0] for s in sel}):
        k,stats,checks=evaluate(key,{j for h,j in sel if h==key})
        assert k not in records
        records[k]=stats
        prior.update(checks)
        print('views',len(records),'peak',peak(),'elapsed',round(time.monotonic()-t,1),flush=True)
        gc.collect()
    assert len(records)==15 and check_freezes()==frozen
    rows=aggregate(records,verify(prior))
    for r in rows:
        if r['seed']=='mean' and r['subset'] in list(GROUPS)[:3]:
            print(r['subset'],r['method'],r['frames'],np.round([r[k] for k in (
                'dice','axis_f1','thin','delta_dice_vs_resample','delta_thin_vs_resample',
                'wins_dice_vs_resample','wins_thin_vs_resample')],6),flush=True)
    csvout(DEST/'pose/coverage.csv',rows)
    print('done',len(rows),peak(),round(time.monotonic()-t,1),flush=True)


if __name__=='__main__':main()

