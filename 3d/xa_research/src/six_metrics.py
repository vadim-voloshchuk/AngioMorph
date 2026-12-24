"""Aggregate matching by fold, study and seed. Never write case identifiers to public tables."""
from six_pages import R,D,read
import csv,math,statistics as st
from collections import defaultdict
RESULT=D/'results'
def rows(f):
    with (D/(f+'.csv')).open(encoding='utf-8-sig',newline='') as h:
        return list(csv.DictReader(h))
def output(name,data):
    RESULT.mkdir(exist_ok=True)
    with (RESULT/(name+'.csv')).open('w',encoding='utf8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=data[0].keys());w.writeheader();w.writerows(data)
def values(folder):
    a=defaultdict(dict)
    for r in rows(folder+'/folds'):
        k=(r['case'],r['pair'],r['held'])
        assert k not in a[r['method']]
        a[r['method']][k]=r
    for v in rows(folder+'/summary'):
        g=a[v['method']]
        assert len(g)==15
        for key in ('dice','thin','axis_f1','axis_precision','coverage'):
            assert abs(float(v[key])-st.mean(float(j[key]) for j in g.values()))<1e-8
    return a
def delta(folder,method,ref,v,w):
    assert set(v)==set(w)
    cases=defaultdict(list)
    for key in sorted(v):
        cases[key[0]].append(float(v[key]['dice'])-float(w[key]['dice']))
    assert len(cases)==5 and all(len(h)==3 for h in cases.values())
    diff=list(map(st.mean,cases.values()))
    def avg(a,k):
        return st.mean(float(r[k]) for r in a.values())
    result=dict(run=folder,method=method,reference=ref)
    for k in ('dice','axis_f1','thin','axis_precision','coverage'):
        result[k]=avg(v,k)
        result['gain_'+k]=avg(v,k)-avg(w,k)
    assert abs(result['gain_dice']-st.mean(diff))<1e-8
    result.update(wins=sum(x>1e-9 for x in diff),min_loo=(sum(diff)-max(diff))/4,
                  max_loo=(sum(diff)-min(diff))/4)
    for k in ('phase_vs_mean','opposite'):
        result[k]=avg(v,k) if k in next(iter(v.values())) else ''
    result['joint']=int(result['dice']>=.30 and result['axis_f1']>=.22 and result['thin']>=.45)
    return result
def gather():
    res=[]
    for f in ('adaptive','adaptive817','body','body817','early31','early129','fields31','fields129','balance31','balance129','xra31','xra129'):
        v=values(f)
        for k,r in v.items():
            ref='static'
            if k not in ('static','cardiac','pair','central','mix_raw'):
                ref='pair' if 'pair' in v else 'central' if 'central' in v else 'resample'
                if k=='mix4':ref='mix'
            res.append(delta(f,k,ref,r,v[ref]))
    output('blind',res)
    a=values('assisted_base')
    assisted=[]
    for folder,v in [('assisted_base',a),('assisted_diff',values('assisted_diff'))]:
        for label,r in v.items():
            ref='anchor' if label in ('anchor','half','local') else 'local'
            base=a[ref]
            if label.startswith('mix4'):
                ref=label.replace('mix4','mix');base=v[ref]
            assisted.append(delta(folder,label,ref,r,base))
    for label,r in values('assisted_extra').items():
        if label not in ('local','resample31','resample129'):
            assisted.append(delta('assisted_extra',label,'local',r,a['local']))
    output('assisted',assisted)
    m=values('surfaces')
    output('mesh',[delta('surfaces',k,'reference',r,m['reference']) for k,r in m.items()])
    print('joint blind',sum(r['joint'] for r in res),'assisted',sum(r['joint'] for r in assisted))
    return res,assisted
def phantom():
    t=read(D/'diff_phantom/freeze.json')
    assert len(t)==2
    table=[]
    for name in ['hull','prior','dc','guided','deep']:
        v=[x['metrics'][name if s==0 else name+'_'+str(s)] for x in t.values() for s in ([0] if name=='hull' else [31,129])]
        table.append(dict(method=name,runs=len(v),**{k:st.mean(z[k] for z in v) for k in ('dice05','dice15','mass_ratio')}))
    output('phantom',table)
    u=read(D/'diff/freeze.json')
    assert len(u)==16
    items=[]
    for method in ('seg','inverse'):
        values=[e for x in u.values() for e in x['metrics'][method]]
        assert len(values)==32
        items.append(dict(method=method,inputs=len(values),mean=st.mean(values),median=st.median(values)))
    output('input',items)
    v=rows('diff_phantom/stress')
    tests=[]
    assert len(v)==36
    for shift in ['0','4','12']:
        for name in ['hull','guided','deep']:
            g=[r for r in v if r['shift']==shift and r['method']==name]
            assert len(g)==4
            tests.append(dict(shift=shift,method=name,**{k:st.mean(float(z[k]) for z in g) for k in ['dice05','dice15','precision05','recall05','thin05','thin15']}))
    output('stress',tests)
if __name__=='__main__':gather();phantom()
