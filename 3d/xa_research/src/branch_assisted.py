"""Assisted follow-up. Keep the blind hypothesis files and thresholds immutable."""
from branch_run import (ROOT,OUT as BASE,ARCH,lock,save,read,sha,key,mask,aggregate,check,peak,b)
from pathlib import Path
from zipfile import ZipFile
import numpy as np
import csv,gc,time

OUT=BASE/'assisted'
CAL=ROOT/'calibration'/'out'
SHIFTS={'far_nominal':CAL/'far'/'frames.csv','local_nominal':CAL/'eval'/'frames.csv'}


def write(name,items):
    with open(OUT/name,'w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=items[0])
        writer.writeheader();writer.writerows(items)


def freeze(folds):
    OUT.mkdir(exist_ok=True,parents=True)
    spec=read(BASE/'protocol.json')
    assert spec['spec']==b.SPEC and sha(Path(b.__file__))==spec['sources']['branch.py']
    lock(OUT/'protocol.json',dict(assisted=True,earlier_results_known=True,
        blind_sha=sha(BASE/'freeze.json'),blind_protocol=sha(BASE/'protocol.json'),
        code_sha=sha(Path(__file__)),shift_sha={m:sha(p) for m,p in SHIFTS.items()},
        selection='Only the frozen integer dx,dy. No optimization on observations.',
        controls='same four shifted negative controls AFTER assisted translation'))
    registered={}
    for m,path in SHIFTS.items():
        with open(path,encoding='utf-8-sig',newline='') as f:
            d={(key(r),int(r['frame'])):(int(r['dx']),int(r['dy'])) for r in csv.DictReader(f) if r['method']==m}
        assert len(d)==173
        registered[m]=d
    frozen=read(BASE/'freeze.json');records={}
    for q in folds:
        name=key(q);folder=BASE/'pred'/name
        assert sha(folder/'fit.json')==frozen[name]
        check(q)
        d={}
        for m,index in registered.items():
            shifts={i:xy for (k,i),xy in index.items() if k==name}
            p=CAL/('far' if m=='far_nominal' else 'assist')/name
            rec=read(p/'fit.json')
            assert rec['sha']==sha(p/'motion.npz')
            assert sha(p/'fit.json')==read(p.parent/'freeze.json')[name]
            with np.load(p/'motion.npz',allow_pickle=False) as data:
                raw=data['nominal']
                if m=='local_nominal':raw=raw[1]
                for i,xy in shifts.items():assert tuple(np.rint(raw[i]))==xy
            d[m]={str(i):list(xy) for i,xy in shifts.items()}
        assert len(set(tuple(sorted(t)) for t in d.values()))==1
        records[name]=dict(shifts=d,blind_prediction_sha=sha(folder/'hypotheses.npz'))
    lock(OUT/'freeze.json',records)
    return records


def test(q,rec):
    name=key(q);folder=BASE/'pred'/name
    n=read(folder/'fit.json')['n']
    with np.load(folder/'hypotheses.npz',allow_pickle=False) as a:p=dict(a)
    proj=b.projected(p,p['held_matrix'],n)
    assert np.array_equal(proj[3],p['eligible'])
    with np.load(folder/'evaluation.npz',allow_pickle=False) as d:
        frames=d['frames'];original=d['flags'];oldmetrics=d['metrics']
    decisions={m:[] for m in SHIFTS}
    metrics={m:[] for m in SHIFTS}
    assert sorted(map(int,rec['shifts']['far_nominal']))==list(frames)
    with ZipFile(ARCH/(q['case']+'.zip')) as z:
        for i in frames:
            ref=b.reference(mask(z,q['case'],q['held'],int(i)))
            for method in SHIFTS:
                shift=rec['shifts'][method][str(i)]
                shifted=(proj[0]+shift,*proj[1:])
                flags,values=b.evaluate(p,shifted,ref,n)
                decisions[method].append(flags)
                metrics[method].append(values)
    np.savez_compressed(OUT/(name+'.npz'),frames=frames,**decisions)
    events=[];rows=[]
    decisions['blind']=original;metrics['blind']=oldmetrics
    for registration,data in decisions.items():
        flags=np.asarray(data);med=np.nanmedian(metrics[registration],axis=0)
        stable=flags.mean(axis=0)>=b.SPEC['frame_fraction']
        strict=stable[0]&~stable[1:].any(axis=0)
        for h,mode in enumerate(b.MODES+('union',)):
            chosen=p['selected'][h] if mode!='union' else p['selected'].any(axis=0)
            valid=chosen&p['eligible']
            bridges=p['source']>=0
            for kind,subset in [('original',~bridges),('link',bridges)]:
                idx=valid&subset
                obs=flags[:,0,idx];ctrl=flags[:,1:,idx]
                events.append(dict(**q,registration=registration,mode=mode,kind=kind,
                    paths=int(idx.sum()),trials=int(obs.size),hits=int(obs.sum()),
                    control_trials=int(ctrl.size),control_hits=int(ctrl.sum()),
                    once=int(obs.any(axis=0).sum()),persistent=int(stable[0,idx].sum()),
                    control_persistent=int(stable[1:,idx].sum()),exclusive=int(strict[idx].sum())))
            if mode!='union':
                rows.append(dict(**q,registration=registration,method=mode,frames=len(frames),
                    precision=float(med[h,0]),axis_f1=float(med[h,1]),thin=float(med[h,2])))
    return events,rows


def summarize(event,rows):
    result=[];metrics=[]
    for reg in ('blind',*SHIFTS):
        for m in b.MODES+('union',):
            if m!='union':
                v=[r for r in rows if r['registration']==reg and r['method']==m]
                assert len(v)==15 and sum(q['frames'] for q in v)==173
                metrics.append(dict(registration=reg,method=m,**{k:float(np.mean([r[k] for r in v]))
                    for k in ('precision','axis_f1','thin')}))
            for kind in ('original','link'):
                v=[r for r in event if r['registration']==reg and r['mode']==m and r['kind']==kind]
                assert len(v)==15
                summary={k:sum(r[k] for r in v) for k in ('paths','trials','hits','control_trials','control_hits',
                                                        'once','persistent','control_persistent','exclusive')}
                if summary['trials']:
                    obs=summary['hits']/summary['trials']
                    ctrl=summary['control_hits']/summary['control_trials']
                    gap=obs-ctrl
                else:obs=ctrl=gap=None
                result.append(dict(registration=reg,mode=m,kind=kind,**summary,
                                   hit_rate=obs,control_rate=ctrl,net=gap))
    return result,metrics


def main():
    start=time.monotonic()
    folds=read(BASE/'protocol.json')['paired_folds']
    predictions=freeze(folds)
    event=[];rows=[]
    for q in folds:
        e,r=test(q,predictions[key(q)])
        event.extend(e);rows.extend(r)
        gc.collect()
    result,metrics=summarize(event,rows)
    write('counts.csv',event);write('summary.csv',result);write('folds.csv',rows);write('metrics.csv',metrics)
    save(OUT/'summary.json',dict(assisted=True,controls=result,metrics=metrics,peak_MiB=peak(),
        seconds=time.monotonic()-start,freeze_sha=sha(OUT/'freeze.json')))
    for r in result:
        if r['mode']=='union':print(r['registration'],r['kind'],*[r[k] for k in ('trials','hits','control_hits','persistent','control_persistent','exclusive')])
    print('seconds',time.monotonic()-start,'peak',peak())

if __name__=='__main__':main()
