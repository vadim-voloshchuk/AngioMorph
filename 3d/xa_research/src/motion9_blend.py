"""Prespecified blend replication of motion8_detail.

This extension is motivated by independent synthetic shape tests. Replays
the two preselected layouts, same motion models, no new fitting. All point
sets and displacements stay local. Keep separate from the best4 trial.
"""
import motion8_detail as m
from motion8_detail import (D,sm,s,r,np,sys,time,gc,Path,read,sha,SEEDS,RUNS,METHODS,
                            SETTINGS,LABELS,TOL,mapped,getset,fingerprint)
import motion8_local as prior_local
OUT=D.parent/'nine/motion_blend'
COMPACT=D.parent/'nine/compact_real'
MODEL='blend'
LAYOUTS=('blend37','blend61',MODEL)


def plan():
    return dict(code=sha(Path(__file__)),implementation=sha(m.__file__),
                reference=sha(prior_local.OUT/'freeze.json'),source=sha(sm.OUT/'freeze.json'),
                source_code=sha(sm.__file__),sampler=sha(s.__file__),seeds=list(SEEDS),
                runs=list(RUNS),model=MODEL,methods=list(METHODS),positions=sha(COMPACT/'freeze.json'),
                earlier=sha(r.FREEZE),renderer='native',count=7000,
                reason='Independent synthetic shape tests motivated this fixed follow-up.',
                primary='blend full vs same static layout. All 457: positive mean Dice, no loss of thin or axis precision and Dice wins in 4/5 studies.',
                interpolation='Exactly motion8_detail.mapped, two motion runs and zero temporal mean.',
                controls='Uniform phase expectation, cine_clock as in seven_motion, opposite half-cycle. Compare layout changes against prior runs independently of temporal change.')


def artifact(key,seed):return (OUT if seed==37 else OUT/'61')/(key+'.npz')


def create(key,saved,source):
    path=COMPACT/(key+'.npz')
    assert sha(path)==saved['files'][key]
    with np.load(path,allow_pickle=False) as data:points=data['pos']
    digest=s.digest(points)
    assert digest==saved['pos'][key] and points.shape==(8,4,7000,3)
    sets=getset(key,source)
    rec={'source':digest,'motion':source['hash']}
    for seed,tag in [(37,''),(61,'61')]:
        p=artifact(key,seed)
        idx=SEEDS.index(seed)
        xyz=points[idx,3]
        # The cube control on the exact same draw must also replay.
        previous=prior_local.artifact(key,seed)
        assert sha(previous)==read(prior_local.OUT/'freeze.json')[key]['sha'+tag]
        with np.load(previous,allow_pickle=False) as old:
            assert np.array_equal(old['xyz'],points[idx,0])
        v=mapped(xyz,sets)
        np.savez_compressed(p,**v)
        rec['sha'+tag]=sha(p)
        rec['content'+tag]=fingerprint(v)
    return rec


def freeze():
    m.test()
    (OUT/'61').mkdir(exist_ok=True,parents=True)
    sm.lock(OUT/'protocol.json',plan())
    if (OUT/'freeze.json').exists():
        assert len(read(OUT/'freeze.json'))==16
        return
    assert sm.protocol()==read(sm.OUT/'protocol.json')
    src=read(D/'pairs/freeze.json')
    saved=read(COMPACT/'freeze.json')
    assert sha(COMPACT/'protocol.json')==saved['protocol']
    assert saved['methods'][3]==MODEL and saved['methods'][0]==prior_local.MODEL
    assert tuple(saved['seeds'][:2])==SEEDS and set(saved['files'])==set(src)
    assert read(COMPACT/'protocol.json')['source']==sha(D/'pairs/freeze.json')
    old=read(sm.OUT/'freeze.json')
    reference=read(prior_local.OUT/'freeze.json')
    frozen={}
    t=time.monotonic()
    for i,key in enumerate(sorted(src)):
        assert old[key]['hash']==reference[key]['motion']
        frozen[key]=create(key,saved,old[key])
        gc.collect()
        print('frozen pair',i+1,round(time.monotonic()-t,1),'peak MiB',r.peak(),flush=True)
    assert len(frozen)==16
    sm.lock(OUT/'freeze.json',frozen)


def score_view(key,entry):
    from cal6_visibility import BASE,manifest,verified,describe,render,ARCH,ZipFile
    p=BASE/key/'fit.json'
    assert sha(p)==read(BASE.parent/'freeze.json')[key]
    meta=read(p)
    c,h=meta['case'],meta['held']
    if not h:return None
    P=np.asarray(meta['cameras'][h])
    idx=[];ratio=[];refs=[]
    with ZipFile(ARCH/(c+'.zip')) as z:
        records=manifest(z,c,h)
        maximum=max(r0[2] for r0 in records.values())
        for j,r0 in sorted(records.items()):
            mask=verified(z,c,r0)
            refs.append(sm.reference(mask,describe))
            idx.append(j)
            ratio.append(r0[2]/maximum)
    a=np.empty((len(idx),len(SEEDS),2,len(METHODS),12,len(LABELS)))
    for i,(seed,tag) in enumerate([(37,''),(61,'61')]):
        p=artifact(key,seed)
        assert sha(p)==entry['sha'+tag]
        with np.load(p,allow_pickle=False) as data:v=dict(data)
        assert fingerprint(v)==entry['content'+tag]
        x=v['xyz']
        s0=sm.scores(describe(render(P,x,len(mask))),refs)
        a[:,i,:,0]=s0[:,None,None,:]
        for j,suffix in enumerate(('','817')):
            for k,mode in enumerate(METHODS[1:],1):
                for b,d in enumerate(v[mode+suffix]):
                    a[:,i,j,k,b]=sm.scores(describe(render(P,x+d,len(mask))),refs)
    return c,meta['pair'][0],h,np.array(idx),np.array(ratio),a


def results(cube,timing,phase):
    out=[]
    for group,(g,_) in enumerate(SETTINGS):
        a=cube[group]
        A=np.concatenate([a,a.mean(1,keepdims=True)],axis=1)
        for run,j in [('body',0),('body817',1),('mean',2)]:
            v=A[:,:,j] if j<2 else A.mean(2)
            for i,layout in enumerate(LAYOUTS):
                still=v[:,i,0,phase]
                for b,mode in enumerate(METHODS):
                    x=v[:,i,b,phase]
                    d=x-still
                    row=dict(group=g,timing=timing,layout=layout,run=run,method=mode,
                             **dict(zip(LABELS,x.mean(0))))
                    for k0,metric in enumerate(LABELS):
                        delta=d[:,k0]
                        row['gain_'+metric]=delta.mean()
                        row['wins_'+metric]=int(sum(delta>TOL))
                        row['loo_min_'+metric]=(delta.sum()-delta.max())/4
                        row['loo_max_'+metric]=(delta.sum()-delta.min())/4
                    row.update(phase_gain='',phase_wins='',phase_tail='')
                    if timing=='cine_clock':
                        z=v[:,i,b,:,0]
                        diff=z[:,0]-z[:,1:].mean(1)
                        row['phase_gain']=float(diff.mean())
                        row['phase_wins']=int(sum(diff>TOL))
                        if run=='mean' and layout==MODEL:
                            null=np.zeros(1)
                            for seq in z:null=(null[:,None]+seq).ravel()
                            assert len(null)==12**5
                            row['phase_tail']=float((null>=z[:,0].sum()-TOL).mean())
                    out.append(row)
    return out


def verify(rows):
    from cal6_visibility import table
    target=COMPACT/'seeds.csv'
    if not target.exists():
        print('Separate static score file pending; rerun --verify',flush=True)
        return
    saved=table(target)
    errors=[]
    for row in rows:
        key=row['layout']
        if key in LAYOUTS[:2] and row['method']=='pair' and row['timing']=='cine_clock' and row['run']=='mean':
            a=next(x for x in saved if x['subset']==row['group'] and x['method']==MODEL and
                   x['render']=='native' and x['seed']==key[-2:])
            errors.extend(abs(row[k]-float(a[k])) for k in LABELS)
    print('replay',len(errors),'max error',max(errors),flush=True)
    assert max(errors)<1.e-8 and len(errors)==30


def compare(rows):
    from cal6_visibility import table
    prior=table(m.OUT/'summary.csv')+table(prior_local.OUT/'summary.csv')
    def aggregate(records,layout):
        return {(r['group'],r['method']):r for r in records
                if r['timing']=='cine_clock' and r['layout']==layout and r['run']=='mean'}
    new=aggregate(rows,MODEL)
    out=[]
    for name in ('uniform','best4',prior_local.MODEL):
        prev=aggregate(prior,name)
        for (g,k),pos in new.items():
            if k=='pair':continue
            for metric in LABELS:
                layout=new[g,'pair'][metric]-float(prev[g,'pair'][metric])
                effect=pos['gain_'+metric]-float(prev[g,k]['gain_'+metric])
                total=pos[metric]-float(prev[g,k][metric])
                assert abs(layout+effect-total)<1.e-9
                out.append(dict(group=g,reference=name,layout=MODEL,method=k,metric=metric,
                                static_difference=layout,moving_difference=total,interaction=effect))
    return out


def evaluate():
    from cal6_visibility import csvout
    assert read(OUT/'protocol.json')==plan()
    frozen=read(OUT/'freeze.json')
    assert len(frozen)==16
    data=[]
    t=time.monotonic()
    for key,entry in frozen.items():
        rec=score_view(key,entry)
        if rec is not None:data.append(rec)
        gc.collect()
        print('views',len(data),'seconds',round(time.monotonic()-t,1),'peak MiB',r.peak(),flush=True)
    assert len(data)==15
    a=results(m.collapse(data,None),'no_clock',0)
    csvout(OUT/'no_clock.csv',a)
    sm.lock(OUT/'no_clock_lock.json',dict(sha=sha(OUT/'no_clock.csv'),fields=sha(OUT/'freeze.json')))
    from seven_motion import clock
    aligned={(c,first,h):np.rint(clock(c,first,h)[idx]*12).astype('i')%12 for c,first,h,idx,_,_ in data}
    cube=m.collapse(data,aligned)
    a+=results(cube,'cine_clock',0)+results(cube,'opposite',6)
    verify(a)
    csvout(OUT/'summary.csv',a)
    csvout(OUT/'interaction.csv',compare(a))
    for row in a:
        if row['run']=='mean' and row['layout']==MODEL and row['timing']=='cine_clock':
            print(row['group'],row['method'],*[round(row[k],6) for k in ('dice','axis_f1','thin',
                'gain_dice','wins_dice','gain_axis_precision','phase_gain','phase_tail')],flush=True)


if __name__=='__main__':
    args=sys.argv[1:]
    if args==['--test']:m.test()
    elif args==['--verify']:
        from cal6_visibility import table
        assert (COMPACT/'seeds.csv').exists()
        rows=table(OUT/'summary.csv')
        for row in rows:
            for k in LABELS:row[k]=float(row[k])
        verify(rows)
    elif args==['--freeze']:freeze()
    elif args==['--evaluate']:evaluate()
    elif not args:
        freeze()
        evaluate()
    else:raise ValueError('Use --test, --freeze, --evaluate or no arguments')

