"""Re-check both frozen result sets, compute joint fold/case statistics."""
import joint_local as run
from joint_local import np,load,save,OUT,digest,Path,csv


def main():
    first=load(OUT/'summary.json')
    methods=dict(first['methods'])
    fold=dict(first['folds'])
    warm=OUT/'warm'
    for folder in (OUT,warm):
        frozen=load(folder/'freeze.json')
        for src,sha in frozen['code'].items():
            assert digest(Path(__file__).parent/src)==sha
        for key,d in frozen['records'].items():
            assert digest(folder/(key+'.npz'))==d['sha']
    keys=list(fold['initial'])
    run.OUT=warm
    run.METHODS=list(load(warm/'summary.json'))
    records=load(warm/'freeze.json')['records']
    rows=[row for k in keys for row in run.evaluate(k,records[k])]
    with (warm/'frames.csv').open('w',encoding='utf-8',newline='') as fp:
        writer=csv.DictWriter(fp,fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    for name,g in load(warm/'summary.json').items():
        fold[name]={key:float(np.median([r['f1'] for r in rows if r['method']==name and r['pair']==key])) for key in keys}
        assert abs(np.mean(list(fold[name].values()))-g['f1'])<1e-10
        methods[name]=g
    for name,g in methods.items():
        dif=np.array([fold[name][k]-fold['initial'][k] for k in keys])
        case=dif.reshape(5,3).mean(1)
        loo=(case.sum()-case)/4
        g.update(delta=float(case.mean()),better_folds=int(np.sum(dif>0)),better_cases=int(np.sum(case>0)),
                 loo_delta=[float(loo.min()),float(loo.max())])
    save(OUT/'combined.json',dict(methods=methods,folds=fold,synthetic=first['synthetic']))
    for method in ('joint','profile_warm'):
        print(method,methods[method])


if __name__=='__main__':
    main()
