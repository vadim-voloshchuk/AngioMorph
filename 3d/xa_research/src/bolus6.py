"""Reproduce the local aggregate protocol. Never persist individual time series."""
import bolus6_data as d
from bolus6_data import OUT, np
import bolus6_validation as v
import bolus6_test as test
from collections import defaultdict
from pathlib import Path
import argparse, csv, json, time, hashlib


def write(path,rows):
    with path.open('w',encoding='utf-8-sig',newline='') as f:
        wr=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        wr.writeheader();wr.writerows(rows)


def dump(path,item):
    path.write_text(json.dumps(item,indent=2,allow_nan=False),encoding='utf-8')


def transfer(traces,h):
    cases=defaultdict(lambda:defaultdict(lambda:defaultdict(list)))
    edges=set();points=0;total=0
    for r,n,metrics in v.transfer(traces,h):
        i=r['group'];key=r['edge']
        edges.add(key);points+=n;total+=1
        for name,val in metrics.items():cases[name][i][key].append(val)
    m={k:np.array([np.mean([np.mean(q) for q in z[i].values()]) for i in sorted(z)])
       for k,z in cases.items()}
    return [dict(horizon=h,method=k,cases=len(a),links=len(edges),injections=total,
            samples=points,mean_correlation=float(a.mean()),
            vs_instant=float((a-m['instant']).mean()),wins_over_instant=int((a>m['instant']).sum()),
            vs_reverse=float((a-m['reverse']).mean()),wins_over_reverse=int((a>m['reverse']).sum()))
            for k,a in m.items()]


def pairs():
    traces=d.paired()
    assert len(traces)==205
    rows=[];id_rows=[]
    for mode in ('primary','long','guard','no_bridge','forecast','reverse','other','flank'):
        values=v.errors((dict(r,y=r['flank'][1]) if mode=='flank' else r,te,p)
                        for r in traces for te,p in v.blocks(r,mode))
        assert len(values)>0 and values[0]['cases']==6
        if mode=='primary':
            assert (values[0]['links'],values[0]['blocks'],values[0]['points'])==(22,171,456)
        if mode in ('primary','long','guard','no_bridge','flank'):
            for old in d.read(d.HOME/'baseline.csv'):
                if old['variant']!=mode or old['method'] not in ('local','adaptive','gamma'):continue
                estimate=next(z['mae'] for z in values if z['method']==old['method'])
                assert abs(estimate-float(old['macro_mae']))<1e-10
        rows.extend(dict(protocol=mode,**z) for z in values)
        print(mode,values[0]['points'],{z['method']:round(z['mae'],6) for z in values
            if z['method'] in ('local','gp_motion','motion_full','guarded_input','gp_wrong_motion')},flush=True)
    for h in (2,3,5):id_rows.extend(dict(horizon=h,**q) for q in v.profiles(traces,h))
    write(OUT/'identifiability.csv',id_rows)
    write(OUT/'transfer.csv',[row for h in (2,3,5) for row in transfer(traces,h)])
    write(OUT/'summary.csv',rows)
    fields=('protocol','method','cases','links','blocks','points','mae','pooled_mae',
            'improvement_over_local','wins_over_local','loo_min_over_local','loo_max_over_local')
    overview=[{k:(r[k] if k in fields[:6] or k=='wins_over_local'
                  else round(float(r[k]),8)) for k in fields} for r in rows]
    write(OUT/'overview.csv',overview)


def forks():
    traces,counts=d.junctions()
    rows=[]
    for h in (2,3):
        records=[];widths=[]
        for r in traces:
            for te,pred,width in v.fork_blocks(r,h):
                records.append((r,te,pred));widths.append(width)
        values=v.errors(records)
        if not values:continue
        rows.extend(dict(horizon=h,median_profile_split_width=float(np.median(widths)),**q) for q in values)
        print('fork',h,values[0]['cases'],values[0]['blocks'],values[0]['points'],
              {q['method']:round(q['mae'],6) for q in values},flush=True)
    write(OUT/'forks.csv',rows)
    dump(OUT/'junction_coverage.json',counts)


def main():
    cli=argparse.ArgumentParser()
    cli.add_argument('stage',choices=['all','synthetic','pairs','forks'],default='synthetic',nargs='?')
    args=cli.parse_args()
    OUT.mkdir(exist_ok=True,parents=True)
    start=time.monotonic()
    if args.stage in ('pairs','all') and not (d.HOME/'baseline.csv').is_file():
        raise SystemExit('Provide a compatible local numerical cache in BOLUS6_HOME or run synthetic')
    if args.stage in ('forks','all') and not (d.HOME/'models').is_dir():
        raise SystemExit('Fork remeasurement requires local models and archives in BOLUS6_HOME')
    if args.stage in ('synthetic','all'):
        test.checks()
        dump(OUT/'synthetic.json',test.phantom())
    if args.stage in ('pairs','all'):pairs()
    if args.stage in ('forks','all'):forks()
    sources=sorted(Path(__file__).parent.glob('bolus6*.py'))
    dump(OUT/f'{args.stage}_checksums.json',{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sources})
    print('elapsed seconds',round(time.monotonic()-start,1),flush=True)


if __name__=='__main__':main()
