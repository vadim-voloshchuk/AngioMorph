"""Matched tracer-input negative controls. Requires NumPy and bolus_core.

The supplied directory contains one subdirectory per study, each holding
observations.csv and order.csv. Only aggregate values leave memory.
The benchmark operates on precomputed signals, without imaging libraries.
"""
import os
for variable in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[variable]='1'
import argparse
import csv
from pathlib import Path
from collections import defaultdict
import numpy as np
import bolus_core as core


def rows(filename):
    with filename.open(encoding='utf-8-sig',newline='') as f:
        yield from csv.DictReader(f)


def observations(folder):
    traces=defaultdict(list)
    for r in rows(folder/'observations.csv'):
        key=r['view'],r['id']
        traces[key].append((int(r['frame0']),float(r['time_s']),float(r['raw'] or np.nan)))
    output={}
    for k,data in traces.items():
        idx,t,x=np.asarray(sorted(data)).T
        if not np.array_equal(idx,np.arange(len(t))) or not np.allclose(np.diff(t),1/15,atol=.00002):
            raise ValueError('Expected consecutive frames at 15 Hz')
        output[k]=x
    excluded=defaultdict(set)
    direct=[]
    for r in rows(folder/'order.csv'):
        a,b=[(r['view'],r[k]) for k in ('parent','descendant')]
        excluded[a].add(b);excluded[b].add(a)
        if int(r['edges'])==1:direct.append((a,b))
    return output,excluded,direct


def distractor(traces,rejected,source,target):
    # Rank by the locations of finite observations only. Never inspect a
    # candidate's values, the daughter's curve, or prediction errors.
    x=np.isfinite(traces[source])
    ranked=[]
    for k in sorted(traces):
        if k[0]!=source[0] or k in (source,target) or k in rejected[target]:continue
        z=np.isfinite(traces[k])
        if len(x)!=len(z):raise ValueError('Clock length changed within one view')
        similarity=(x&z).sum()/max(1,(x|z).sum())
        ranked.append((float(similarity),k))
    return max(ranked,key=lambda pair:pair[0]) if ranked else (None,None)


def paired(x,y,z,mode,gap,block=3,shift=4):
    controls={'proposed':x}
    if mode in ('substitution','joint'):
        if z is None:return
        controls['alternative']=z
    if mode in ('delay','joint'):
        lagged=np.full(len(x),np.nan)
        lagged[shift:]=x[:-shift]
        controls['delayed']=lagged
    banks={k:core.prepare(s,gap) for k,s in controls.items()}
    shared=np.isfinite(y)
    for bank in banks.values():shared &= np.isfinite(bank).all(1)
    if shared.sum()<10:return
    for bank in banks.values():bank[~shared]=np.nan
    for left in range(5,len(y)-block+1,block):
        test=np.flatnonzero(shared[left:left+block])+left
        if len(test)<2 or shared.sum()-len(test)<7:continue
        hidden=np.zeros(len(y),bool);hidden[left:left+block]=True
        error={}
        for name,signal in controls.items():
            bank=banks[name]
            forecasts,_=core.reconstruct(signal,y,bank,hidden)
            forecasts['adaptive']=core.blend(signal,y,bank,hidden,block,0,forecasts)
            cols={}
            for key in ('local','instant','gamma','mixture','adaptive'):
                assert len(forecasts[key])==len(test)
                cols[key]=float(np.mean(np.abs(forecasts[key]-y[test])))
            assert not error or cols['local']==error['proposed']['local']
            error[name]=cols
        yield len(test),error


def summarize(store,mode,gap):
    if not store:return []
    groups=defaultdict(list)
    for s,edge in store:groups[s].append(edge)
    counts=dict(studies=len(groups),edge_views=len(store),
                blocks=sum(len(q['obs']) for _,q in store),
                samples=sum(n for _,q in store for n,_ in q['obs']),
                median_visibility_iou=(float(np.median([q['similarity'] for _,q in store]))
                                       if mode!='delay' else ''))
    one=store[0][1]['obs'][0][1]
    answer=[]
    for method in one['proposed']:
        macro={};pooled={}
        for name in one:
            values=[];total=0.
            for edges in groups.values():
                errors=[]
                for q in edges:
                    num=sum(n*pred[name][method] for n,pred in q['obs'])
                    den=sum(n for n,_ in q['obs'])
                    total+=num;errors.append(num/den)
                values.append(np.mean(errors))
            macro[name]=np.asarray(values)
            pooled[name]=float(total/counts['samples'])
        for name in one:
            if name=='proposed':continue
            gain=macro[name]-macro['proposed']
            if method=='local':assert np.all(gain==0)
            loo=(gain.sum()-gain)/(len(gain)-1) if len(gain)>1 else []
            answer.append(dict(protocol=mode,gap=gap,control=name,method=method,**counts,
                       proposed_mae=float(macro['proposed'].mean()),control_mae=float(macro[name].mean()),
                       control_minus_proposed=float(gain.mean()),
                       proposed_wins=int((gain>1e-10).sum()),ties=int((abs(gain)<=1e-10).sum()),
                       proposed_losses=int((gain< -1e-10).sum()),
                       loo_delta_min=float(min(loo)) if len(loo) else '',
                       loo_delta_max=float(max(loo)) if len(loo) else '',
                       proposed_pooled=pooled['proposed'],control_pooled=pooled[name]))
    return answer


def benchmark(root):
    series=[p.parent for p in sorted(root.glob('*/observations.csv'))]
    if not series:raise ValueError('No derived signal tables found')
    total=defaultdict(list)
    for i,folder in enumerate(series):
        traces,excluded,edges=observations(folder)
        for a,b in edges:
            x,y=traces[a],traces[b]
            overlap=np.isfinite(core.prepare(x,2)).all(1)&np.isfinite(y)
            if overlap.sum()<10:continue
            similarity,other=distractor(traces,excluded,a,b)
            z=traces[other] if other else None
            for mode,gap in [('substitution',2),('delay',2),('joint',2),('substitution',0),('delay',0)]:
                blocks=list(paired(x,y,z,mode,gap))
                if blocks:total[mode,gap].append((i,dict(obs=blocks,similarity=similarity)))
    return [r for (mode,gap),items in total.items() for r in summarize(items,mode,gap)]


def main():
    parser=argparse.ArgumentParser(description='Paired controls using derived tracer signals only')
    parser.add_argument('--input',required=True,type=Path)
    parser.add_argument('--output',required=True,type=Path)
    args=parser.parse_args()
    result=benchmark(args.input)
    if not result:raise ValueError('No intervals qualified')
    args.output.mkdir(parents=True,exist_ok=True)
    with (args.output/'group.csv').open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=result[0]);writer.writeheader();writer.writerows(result)
    print('Aggregate rows',len(result))
    for r in result:
        if r['method'] not in ('local','gamma','adaptive'):continue
        print(r['protocol'],r['gap'],r['control'],r['method'],r['studies'],r['edge_views'],r['blocks'],r['samples'],
              *(round(r[k],6) for k in ('proposed_mae','control_mae','control_minus_proposed',
                                         'proposed_wins','loo_delta_min','loo_delta_max')),flush=True)


if __name__=='__main__':main()
