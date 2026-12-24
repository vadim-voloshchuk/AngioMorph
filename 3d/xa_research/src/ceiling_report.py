"""Aggregate paired comparisons after shared control-only diagnostics."""
from ceiling import OUT,SRC,np,csv,read,csvout,Path,sha,MODES


def main():
    assert read(OUT/'run.json')['code']==sha(Path(__file__).with_name('ceiling.py'))
    with (OUT/'frames.csv').open(encoding='utf8') as fp:
        rows=list(csv.DictReader(fp))
    with (SRC/'frames.csv').open(encoding='utf-8-sig') as fp:
        baseline={(r['case']+'_'+r['pair'],r['frame'],r['method']):r for r in csv.DictReader(fp)}
    for r in rows:
        if r['setting']!='raw':continue
        ref=baseline[r['key'],r['frame'],r['method']]
        for k in ('dice','axis_f1','coverage','axis_precision'):
            assert abs(float(ref[k])-float(r[k]))<1e-10
    folds=[]
    summary=[]
    keys=sorted(set(r['key'] for r in rows))
    assert len(keys)==15
    settings=list(dict.fromkeys(r['setting'] for r in rows))
    prior={}
    for setting in settings:
        for method in MODES:
            sub=[r for r in rows if r['setting']==setting and r['method']==method]
            assert len(sub)==173
            metrics=('dice','axis_f1','coverage','axis_precision','centroid_gap')
            med=[]
            for k in keys:
                group=[r for r in sub if r['key']==k]
                score=[np.median([float(x[m]) for x in group]) for m in metrics]
                med.append(score)
                folds.append(dict(key=k,setting=setting,method=method,**dict(zip(metrics,score))))
            score=np.array(med)
            if setting=='raw':prior[method]=score
            if method=='static':static=score
            diff=score-static
            case=diff[:,0].reshape(5,3).mean(1)
            summary.append(dict(setting=setting,method=method,frames=len(sub),folds=len(keys),
                         **dict(zip(metrics,score.mean(0))),
                         delta_dice_raw=float(np.mean(score[:,0]-prior[method][:,0])),
                         delta_axis_raw=float(np.mean(score[:,1]-prior[method][:,1])),
                         delta_dice_static=float(diff[:,0].mean()),delta_axis_static=float(diff[:,1].mean()),
                         better_folds=int((diff[:,0]>0).sum()),better_cases=int((case>0).sum())))
    csvout(OUT/'summary.csv',summary)
    csvout(OUT/'folds.csv',folds)
    for r in summary:
        print(r['setting'],r['method'],*[round(r[k],5) for k in
              ('dice','axis_f1','centroid_gap','delta_dice_raw','delta_dice_static')],r['better_folds'],r['better_cases'])
    unique={(r['key'],r['trained_on']):r for r in rows if r['setting']=='oracle_similarity'}
    print('scale bounds',sum(float(r['scale']) in (.8,1.2) for r in unique.values()),
          'non-unit',sum(float(r['scale'])!=1 for r in unique.values()))


if __name__=='__main__':
    main()
