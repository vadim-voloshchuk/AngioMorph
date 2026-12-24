"""Independent static transfer audit. Only matched group summaries are publishable."""
from pathlib import Path
import numpy as np
import csv,sys,json,statistics as st
from collections import defaultdict
from dc6_select import D,read,sha
D7=D.parent/'seven'
def rows(d,file):
    with (d/(file+'.csv')).open(encoding='utf-8-sig',newline='') as h:
        return list(csv.DictReader(h))
def write(path,items):
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('w',encoding='utf8',newline='') as h:
        w=csv.DictWriter(h,fieldnames=items[0].keys());w.writeheader();w.writerows(items)
def folds(path):
    rec=read(path/'freeze.json')
    assert len(rec)==16 and set(rec)==set(read(D/'pairs/freeze.json'))
    for key,v in rec.items():assert v['sha']==sha(path/(key+'.npz'))
    data=defaultdict(dict)
    for r in rows(path,'folds'):
        k=(r['case'],r['pair'],r['held'])
        assert k not in data[r['method']]
        data[r['method']][k]=r
    for m in data:assert len(data[m])==15
    a=rows(path,'frames')
    for m in data:assert sum(r['method']==m for r in a)==173
    return data
metrics=['dice','axis_f1','thin','axis_precision','coverage']
def mean(groups):
    assert all(v.keys()==groups[0].keys() for v in groups)
    return {k:{m:st.mean([float(r[k][m]) for r in groups]) for m in metrics} for k in groups[0]}
def compare(run,label,obs,refname,ref):
    assert obs.keys()==ref.keys()
    v=dict(run=run,method=label,reference=refname)
    for k in metrics:
        studies=defaultdict(list)
        for q,r in obs.items():studies[q[0]].append(float(r[k])-float(ref[q][k]))
        assert len(studies)==5 and all(len(z)==3 for z in studies.values())
        d=list(map(st.mean,studies.values()))
        v[k]=st.mean(float(r[k]) for r in obs.values())
        v['gain_'+k]=st.mean(d)
        v['wins_'+k]=sum(x>1e-9 for x in d)
        v['min_loo_'+k]=(sum(d)-max(d))/4
    v['target']=int(v['dice']>=.30 and v['axis_f1']>=.22 and v['thin']>=.45)
    return v
def consistency():
    a=[]
    for seed in ['31','129']:
        before=folds(D/('xra'+seed))
        after=folds(D7/('unet'+seed))
        z=read(D7/('unet'+seed)/'freeze.json')
        for lab,base in [('direct','fit'),('wide','wide'),('weighted','unet_prior')]:
            values=np.array([v['agreement'][lab] for v in z.values()])
            row=compare(seed,lab,after[lab],base,before[base])
            row.update(exact=float(values[:,0].mean()),near=float(values[:,1].mean()),minimum=float(values[:,1].min()))
            a.append(row)
    write(D7/'review/repeat.csv',a)
def summarize(mode):
    base=folds(D/'body')['pair']
    groups=[''] if mode=='pose' else ['31','129']
    records={s:folds(D7/(mode+s)) for s in groups}
    other='pair' if mode=='pose' else 'resample'
    rows_out=[]
    for seed,v in records.items():
        ref=v[other]
        if mode!='pose':
            checks=[('resample',folds(D/('xra'+seed))['resample'])]
            if mode!='radius':checks.append(('central',base))
            for key,source in checks:
                for q,r in source.items():assert all(abs(float(v[key][q][k])-float(r[k]))<1e-9 for k in metrics)
        for label,obs in v.items():
            if label in ('cardiac','static'):continue
            rows_out.append(compare(mode+seed,label,obs,other,ref))
            if mode!='pose':rows_out.append(compare(mode+seed,label,obs,'pair',base))
    if len(records)==2:
        assert records['31'].keys()==records['129'].keys()
        grouped={label:mean([a[label] for a in records.values()]) for label in records['31']}
        for label,obs in grouped.items():
            if label in ('cardiac','static'):continue
            rows_out.append(compare('mean',label,obs,other,grouped[other]))
            rows_out.append(compare('mean',label,obs,'pair',base))
    for row in rows_out:
        if row['reference']=='pair' and row['run'] in ('mean','pose'):
            print(mode,row['method'],*[round(row[k],6) for k in metrics[:4]],row['wins_dice'],row['target'])
    write(D7/('review/'+mode+'.csv'),rows_out)
    if mode=='unet':consistency()
if __name__=='__main__':
    for name in sys.argv[1:]:
        assert name in ('pose','gan','unet','diff','radius')
        summarize(name)
