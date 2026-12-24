"""Paired reporting versus exact uniform samples at each common sampling seed."""
import csv
import json
from pathlib import Path
from statistics import mean

D = Path(__file__).resolve().parents[1]/'out'/'seven'
METHODS = ('resample','paired_thin','axis_share','exchange')
METRICS = ('dice','axis_f1','thin','coverage','axis_precision')


def readcsv(p):
    with p.open(encoding='utf-8-sig',newline='') as f:
        return list(csv.DictReader(f))


def report():
    roots = [D/('radius'+s) for s in ('31','129')]
    scores = {}
    for i,root in enumerate(roots):
        rows = readcsv(root/'folds.csv')
        cases = sorted({r['case'] for r in rows})
        assert len(cases)==5
        for method in METHODS:
            s = [r for r in rows if r['method']==method]
            assert len(s)==15
            for metric in METRICS:
                for c in cases:
                    part = [r for r in s if r['case']==c]
                    assert len(part)==3
                    scores[i,method,metric,c] = mean(float(r[metric]) for r in part)
    output = []
    for label,rep in [('31',[0]),('129',[1]),('mean',[0,1])]:
        for method in METHODS:
            z = dict(seed=label,method=method)
            for metric in METRICS:
                def caseavg(m,c):
                    return mean(scores[i,m,metric,c] for i in rep)
                vals = [caseavg(method,c) for c in cases]
                diff = [u-caseavg('resample',c) for c,u in zip(cases,vals)]
                z[metric] = mean(vals)
                z['delta_'+metric] = mean(diff)
                z['wins_'+metric] = sum(d>1.e-10 for d in diff)
                z['loomin_'+metric] = (sum(diff)-max(diff))/4
                z['loomax_'+metric] = (sum(diff)-min(diff))/4
            output.append(z)
            print(label,method,*[round(z[k],6) for k in ('dice','delta_dice','axis_f1','delta_axis_f1','thin','delta_thin','axis_precision','wins_dice','loomin_dice','loomax_dice')])
    for root in roots:
        with (root/'paired.csv').open('w',encoding='utf-8',newline='') as f:
            w = csv.DictWriter(f,fieldnames=output[0].keys())
            w.writeheader()
            w.writerows(output)
    for r in roots:
        stats = json.loads((r/'freeze.json').read_text(encoding='utf-8'))
        x = [v['exchange'] for v in stats.values()]
        print('exchanged',min(x),mean(x),max(x))


if __name__=='__main__':
    report()
