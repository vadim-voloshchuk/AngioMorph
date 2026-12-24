"""Aggregate challenger outputs explicitly by study. No individual identifiers."""
import csv
from itertools import product
from pose7_fit import OUT,SOURCE,read,sha,np,group


def main():
    frozen=read(OUT/'freeze.json')
    assert len(frozen)==16
    protocol=read(OUT/'protocol.json')
    assert protocol['ratio']==sha(SOURCE/'variance.json')
    prior=read(SOURCE/'adaptive/freeze.json')
    for key,item in frozen.items():
        assert all(group(d)!=group(key) for d in item['donors'])
        p=OUT/(key+'.npz')
        assert item['sha']==sha(p)
        with np.load(p,allow_pickle=False) as d:
            assert np.allclose(prior[key]['d'],d['pair'][0,0],atol=1.e-5)
    def table(name):
        with (OUT/name).open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
    data=table('folds.csv')
    cases=sorted(set(r['case'] for r in data))
    pairs=sorted(set(r['pair'] for r in data))
    assert len(cases)==5 and len(pairs)==3
    methods=['static','pair','zero','loo_cov','loo_angle']
    records=[]
    signs=np.array(list(product([-1,1],repeat=len(cases))))
    for method in methods:
        record={'method':method}
        for metric in ('dice','axis_f1','thin'):
            def values(name):
                g={(row['case'],row['pair']):float(row[metric]) for row in data if row['method']==name}
                assert len(g)==15
                return np.array([[g[c,p] for p in pairs] for c in cases])
            scores=values(method)
            gap=scores-values('pair')
            effects=gap.mean(1)
            record[metric]=scores.mean()
            record[metric+'_delta_pair']=effects.mean()
            record[metric+'_better_cases']=int((effects>1.e-10).sum())
            record[metric+'_min_case']=effects.min()
            record[metric+'_max_case']=effects.max()
            record[metric+'_drop_one_min']=((effects.sum()-effects)/4).min()
            record[metric+'_drop_one_max']=((effects.sum()-effects)/4).max()
            record[metric+'_descriptive_sign_tail']=float((np.abs(signs@effects)>=abs(effects.sum())-1.e-12).mean())
        records.append(record)
        print(method,*[round(record[k],6) for k in ('dice','dice_delta_pair','dice_better_cases','axis_f1','thin','dice_min_case','dice_max_case','dice_descriptive_sign_tail')],flush=True)
    with (OUT/'grouped.csv').open('w',newline='',encoding='ascii') as f:
        writer=csv.DictWriter(f,fieldnames=records[0]);writer.writeheader();writer.writerows(records)


if __name__=='__main__':main()

