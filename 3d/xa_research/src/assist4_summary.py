"""Summaries of the shared-translation 4D control, using only tabular data."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
import csv,json,hashlib
from pathlib import Path
from collections import defaultdict
import numpy as np

OUT=Path(__file__).resolve().parents[1]/'out/assist4'
METRICS=('dice','axis_f1','thin','precision','p95')


def read(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def rows(p):
    with p.open(encoding='utf-8-sig',newline='') as f:yield from csv.DictReader(f)
def write(name,items):
    with (OUT/name).open('w',encoding='utf-8-sig',newline='') as f:
        wr=csv.DictWriter(f,fieldnames=items[0]);wr.writeheader();wr.writerows(items)


def paired(x,y):
    diff=x-y
    loo=(diff.sum()-diff)/(len(diff)-1)
    return dict(delta=float(diff.mean()),wins=int(np.sum(diff>1e-10)),
                losses=int(np.sum(diff< -1e-10)),min_loo=float(loo.min()),max_loo=float(loo.max()))


def main():
    verified=read(OUT/'verified.json')
    assert verified['baselines']==1038
    assert verified['plan']==hashlib.sha256((OUT/'plan.json').read_bytes()).hexdigest()
    spec=read(OUT/'plan.json')
    methods=spec['methods'];regs=spec['registrations']
    keys=list(spec['plans']);cases=sorted({k.split('_')[0] for k in keys})
    assert len(keys)==15 and len(cases)==5
    folded=defaultdict(list);foldrows=[];casescores={};caserows=[]
    total=0
    for k,jobs in spec['plans'].items():
        scores=defaultdict(dict)
        for r in rows(OUT/(k+'.csv')):
            reg,m,off=r['registration'],r['method'],int(r['offset'])
            assert r['fold']==k and int(r['phase'])==(jobs[r['frame']]['phase']+off)%12
            assert r['frame'] not in scores[reg,m,off]
            scores[reg,m,off][r['frame']]=np.asarray([float(r[q]) for q in METRICS])
            total+=1
        assert len(scores)==len(regs)*(len(methods)*2-1)
        for key,data in scores.items():
            assert set(data)==set(jobs)
            med=np.nanmedian(np.array(list(data.values())),axis=0)
            assert np.isfinite(med).all()
            folded[key].append(med)
            foldrows.append(dict(fold=k,registration=key[0],method=key[1],offset=key[2],
                                 frames=len(jobs),**dict(zip(METRICS,med))))
    for key,all_folds in folded.items():
        cdata=[]
        for case in cases:
            values=np.array([v for k,v in zip(keys,all_folds) if k.startswith(case+'_')])
            assert values.shape==(3,len(METRICS))
            cdata.append(values.mean(0))
            caserows.append(dict(case=case,registration=key[0],method=key[1],offset=key[2],
                                 **dict(zip(METRICS,cdata[-1]))))
        casescores[key]=np.asarray(cdata)
    for r in rows(OUT.parent/'four/summary.csv'):
        values=casescores['zero',r['method'],0].mean(0)
        assert np.allclose(values,[float(r[m]) for m in METRICS],atol=1e-9,rtol=0.)
    summary=[];contrasts=[]
    for reg in regs:
        for m in methods:
            x=casescores[reg,m,0]
            stat=casescores[reg,'static',0]
            wrong=casescores[reg,m,6] if m!='static' else x
            base=casescores['zero',m,0]-casescores['zero','static',0]
            summary.append(dict(registration=reg,method=m,frames=173,folds=15,cases=5,
                    **dict(zip(METRICS,x.mean(0))),
                    wrong_phase_dice=wrong[:,0].mean() if m!='static' else '',
                    dice_vs_static=(x-stat)[:,0].mean(),axis_vs_static=(x-stat)[:,1].mean(),
                    thin_vs_static=(x-stat)[:,2].mean(),
                    dice_vs_wrong_phase=(x-wrong)[:,0].mean() if m!='static' else '',
                    interaction_dice=(x-stat-base)[:,0].mean()))
            tests={'vs_static':(x,stat),'interaction':(x-stat,base),
                   'vs_zero_shift':(x,casescores['zero',m,0])}
            if m!='static':tests['vs_wrong_phase']=(x,wrong)
            if m.endswith('_centered'):tests['vs_uncentered']=(x,casescores[reg,m.split('_')[0],0])
            for kind,(first,second) in tests.items():
                for j,metric in enumerate(METRICS):
                    # Preserve native metric signs. For p95 lower is better.
                    stats=paired(first[:,j],second[:,j])
                    if metric=='p95':stats['wins'],stats['losses']=stats['losses'],stats['wins']
                    contrasts.append(dict(registration=reg,method=m,metric=metric,contrast=kind,**stats))
    assert total==173*len(regs)*(2*len(methods)-1)
    write('summary.csv',summary);write('contrasts.csv',contrasts)
    write('folds.csv',foldrows);write('cases.csv',caserows)
    print('validated',total,'scores')
    for reg in regs:
        print(reg)
        for r in [z for z in summary if z['registration']==reg]:
            print(r['method'],*[round(r[k],5) for k in ('dice','axis_f1','thin','dice_vs_static',
                'axis_vs_static','interaction_dice')],round(r['dice_vs_wrong_phase'] or 0,5))


if __name__=='__main__':main()
