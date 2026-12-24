"""Local numerical adapter for previously derived branch observations."""
import os
for v in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[v]='1'
import csv,json,time
from pathlib import Path
from collections import defaultdict,Counter
import numpy as np
import bolus_core as b
import bolus_test as test
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'out/bolus'
DATA=ROOT.parent/'out/dynflow_methods'


def read(path):
    with path.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))


def write(path,rows):
    keys=list(dict.fromkeys(k for r in rows for k in r))
    with path.open('w',encoding='utf-8-sig',newline='') as f:
        wr=csv.DictWriter(f,fieldnames=keys);wr.writeheader();wr.writerows(rows)


def inputs(case):
    path=DATA/case
    traces=defaultdict(list)
    for r in read(path/'observations.csv'):
        traces[(r['view'],r['id'])].append(r)
    reliable={(r['view'],r['id']):int(r['strict']) for r in read(path/'summary.csv')}
    for key,rows in traces.items():
        rows.sort(key=lambda r:int(r['frame0']))
        times=np.array([float(r['time_s']) for r in rows])
        assert np.allclose(np.diff(times),1/15,atol=.00002)
        traces[key]={name:np.array([float(r[name] or np.nan) for r in rows]) for name in ('raw','flank_control')}
    edges=[]
    for link in read(path/'order.csv'):
        if int(link['edges'])!=1:continue
        x,y=[(link['view'],link[k]) for k in ('parent','descendant')]
        edges.append((x,y,bool(reliable[x] and reliable[y])))
    return traces,edges


def evaluate(c,tag,x,y,variant='primary'):
    block=5 if variant=='long' else 3
    gap=0 if variant=='no_bridge' else 2
    guard=int(variant=='guard')
    for left,idx,pred,lag in b.validate(x,y,block,gap,guard,adaptive=True):
        metrics={k:float(np.mean(np.abs(v-y[idx]))) for k,v in pred.items()}
        yield dict(case=c,edge=tag,variant=variant,block_start=left,count=int(len(idx)),
              error=metrics,delay=lag)


def direction(c,tag,x,y,gap=2):
    # Matched negative control. Fit the same gamma family with past versus
    # future input windows on exactly the same observations.
    F=b.prepare(x,gap);R=b.prepare(x[::-1],gap)[::-1]
    keep=np.isfinite(F).all(1)&np.isfinite(R).all(1)&np.isfinite(y)
    if keep.sum()<10:return
    F[~keep]=np.nan;R[~keep]=np.nan
    for left in range(5,len(x)-2,3):
        hide=np.zeros(len(y),bool);hide[left:left+3]=True
        idx=np.flatnonzero(hide&keep)
        if len(idx)<2:continue
        f,df=b.reconstruct(x,y,F,hide);r,dr=b.reconstruct(x,y,R,hide)
        if not f or not r:continue
        error={}
        for method in ('gamma','mixture','delay','instant'):
            for name,p in [('forward',f),('future',r)]:
                error[method+'_'+name]=float(np.mean(np.abs(p[method]-y[idx])))
        yield dict(case=c,edge=tag,variant='direction' if gap else 'direction_observed',
                   block_start=left,count=len(idx),error=error,delay={})


def aggregate(rows):
    if not rows:return dict(cases=0,edges=0,blocks=0,frames=0,methods={})
    groups=defaultdict(list)
    for r in rows:groups[(r['case'],r['edge'])].append(r)
    report=dict(cases=len(set(k[0] for k in groups)),edges=len(groups),blocks=len(rows),
                frames=sum(r['count'] for r in rows),methods={})
    methods=set.union(*(set(r['error']) for r in rows))
    for name in sorted(methods):
        eligible=[r for r in rows if name in r['error']]
        edge_error=defaultdict(list);case_error=defaultdict(list)
        for r in eligible:edge_error[(r['case'],r['edge'])].append((r['error'][name],r['count']))
        for (c,i),scores in edge_error.items():
            a,w=zip(*scores);case_error[c].append(np.average(a,weights=w))
        med=[np.mean(z) for z in case_error.values()]
        report['methods'][name]=dict(cases=len(case_error),edges=len(edge_error),blocks=len(eligible),
          frames=sum(r['count'] for r in eligible),macro_mae=float(np.mean(med)),
          pooled_mae=float(np.average([r['error'][name] for r in eligible],weights=[r['count'] for r in eligible])))
    return report


def main():
    tic=time.monotonic()
    OUT.mkdir(exist_ok=True,parents=True)
    test.test_core()
    synthetic=test.synthetic()
    (OUT/'phantom.json').write_text(json.dumps(synthetic,allow_nan=False,indent=2),encoding='utf-8')
    blocks=[];all_edges=[];counts=[];edge_rows=[]
    for i in range(1,7):
        c=f'C{i:02d}'
        traces,edges=inputs(c)
        all_edges.extend(edges)
        for tag,(a,z,strict) in enumerate(edges):
            x=traces[a]['raw'];y=traces[z]['raw']
            for variant in ('primary','no_bridge','guard','long','flank'):
                xx,yy=(traces[a]['flank_control'],traces[z]['flank_control']) if variant=='flank' else (x,y)
                out=list(evaluate(c,tag,xx,yy,variant))
                blocks.extend(out)
                if variant=='primary' and out:
                    med=np.array([r['delay']['mixture'] for r in out])
                    row=dict(case=c,edge=tag,view=a[0],parent=a[1],child=z[1],
                      blocks=len(out),frames=sum(r['count'] for r in out),strict_t50=bool(strict),
                      median_model_lag_frames=float(np.median(med)),spread_frames=float(np.ptp(med)))
                    for method,m in aggregate(out)['methods'].items():row[method]=m['macro_mae']
                    edge_rows.append(row)
            blocks.extend(direction(c,tag,x,y))
            blocks.extend(direction(c,tag,x,y,gap=0))
    primary=[r for r in blocks if r['variant']=='primary']
    summaries={v:aggregate([r for r in blocks if r['variant']==v]) for v in
               ('primary','no_bridge','guard','long','flank','direction','direction_observed')}
    summaries['t50_matched']=aggregate([r for r in primary if 't50' in r['error']])
    by_case={c:aggregate([r for r in primary if r['case']==c]) for c in sorted(set(r['case'] for r in primary))}
    for c,r in by_case.items():
        counts.append(dict(case=c,edges=r['edges'],frames=r['frames'],blocks=r['blocks'],
                       **{k:v['macro_mae'] for k,v in r['methods'].items()}))
    signed=[r['delay']['t50_signed'] for r in primary if 't50_signed' in r['delay']]
    data=dict(input='dynflow_methods',cases=6,series=17,eligible_edge_views=len(all_edges),
      strict_t50_edge_views=sum(int(r[-1]) for r in all_edges),
      signed_t50_blocks=len(signed),negative_t50_blocks=sum(x<0 for x in signed),
      large_t50_blocks=sum(x>5 for x in signed),studies=summaries,synthetic=synthetic)
    (OUT/'summary.json').write_text(json.dumps(data,allow_nan=False,indent=2),encoding='utf-8')
    write(OUT/'cases.csv',counts);write(OUT/'edge_views.csv',edge_rows)
    write(OUT/'blocks.csv',[dict(case=r['case'],edge=r['edge'],variant=r['variant'],block_start=r['block_start'],
         count=r['count'],**r['error'],**{'lag_'+k:v for k,v in r['delay'].items()}) for r in blocks])
    write(OUT/'summary.csv',[dict(variant=v,method=method,**scores) for v,group in summaries.items()
                                 for method,scores in group['methods'].items()])
    print('elapsed',round(time.monotonic()-tic,1),'all links',len(all_edges),'strict',data['strict_t50_edge_views'],
          'crossings',len(signed),data['negative_t50_blocks'],data['large_t50_blocks'])
    for v,r in summaries.items():
        print(v,r['cases'],r['edges'],r['blocks'],r['frames'],{k:round(z['macro_mae'],5) for k,z in r['methods'].items()})
    for level,z in synthetic['scores'].items():
        print(level,{k:round(y['mae'],5) for k,y in z['scores'].items()})


if __name__=='__main__':main()
