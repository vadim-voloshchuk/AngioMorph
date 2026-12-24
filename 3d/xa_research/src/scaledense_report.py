"""Verify raw predictions and aggregate the frozen combined experiment."""
from pathlib import Path
from statistics import median, mean
import csv

OUT=Path(__file__).resolve().parents[1]/'out'
DST=OUT/'scaledense'


def read(name):
    with (OUT/name/'frames.csv').open(encoding='utf-8-sig') as fp:
        return list(csv.DictReader(fp))


def write(name,rows):
    with (DST/name).open('w',encoding='utf8',newline='') as fp:
        w=csv.DictWriter(fp,fieldnames=rows[0].keys());w.writeheader();w.writerows(rows)


def main():
    rows=read('scaledense')
    assert len(rows)==1038
    for domain,src in (('dense','dense_inverse'),('points','dualclock')):
        raw={(r['case']+'_'+r['pair'],r['frame'],r['method']):float(r['dice']) for r in read(src)}
        for r in rows:
            if r['support']==domain:
                assert abs(float(r['raw'])-raw[r['key'],r['frame'],r['method']])<1.e-10
    static={(r['key'],r['frame']):r for r in read('scalexa')
            if r['method']=='static' and r['setting']=='regular_near'}
    for r in rows:
        if r['support']=='points' and r['method']=='static':
            for k in ('dice','axis_f1'):
                assert abs(float(r[k])-float(static[r['key'],r['frame']][k]))<1.e-10
    keys=sorted(set(r['key'] for r in rows))
    cases=sorted(set(k.split('_')[0] for k in keys))
    assert len(keys)==15 and len(cases)==5
    folds=[];summary=[];bycase=[]
    metrics=('raw','unit','dice','axis_f1','coverage','axis_precision','thin','wrong','wrong_axis')
    for support in ('dense','points'):
        for method in ('static','dual','dual_motion'):
            group=[r for r in rows if r['method']==method and r['support']==support]
            local={}
            for key in keys:
                sample=[r for r in group if r['key']==key]
                local[key]={k:median(float(r[k]) for r in sample if r[k]) for k in metrics}
                folds.append(dict(key=key,support=support,method=method,**local[key]))
            if method=='static':ref=local
            v={m:mean(d[m] for d in local.values()) for m in metrics}
            dif=[local[k]['dice']-ref[k]['dice'] for k in keys]
            case_deltas=[]
            for c in cases:
                cs=[k for k in keys if k.split('_')[0]==c]
                assert len(cs)==3
                delta=mean(local[k]['dice']-ref[k]['dice'] for k in cs)
                case_deltas.append(delta)
                bycase.append(dict(case=c,support=support,method=method,delta=delta,
                                   phase_gain=mean(local[k]['dice']-local[k]['wrong'] for k in cs)))
            loo=[(sum(case_deltas)-d)/4 for d in case_deltas]
            summary.append(dict(support=support,method=method,**v,delta=mean(dif),
                        delta_axis=mean(local[k]['axis_f1']-ref[k]['axis_f1'] for k in keys),
                        phase_gain=v['dice']-v['wrong'],scale_gain=v['dice']-v['unit'],
                        better_folds=sum(d>0 for d in dif),better_cases=sum(d>0 for d in case_deltas),
                        loo_min=min(loo),loo_max=max(loo)))
            s=summary[-1]
            print(support,method,*[round(s[k],5) for k in ('raw','unit','dice','axis_f1','thin',
                'wrong','delta','phase_gain','loo_min','loo_max')],s['better_folds'],s['better_cases'])
    write('summary.csv',summary)
    write('folds.csv',folds)
    write('cases.csv',bycase)


if __name__=='__main__':
    main()
