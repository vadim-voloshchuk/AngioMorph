"""Cross the frozen motion fields with static changes in the 7000-point layout.
Run --freeze followed by --evaluate. Local-only point clouds and fields.
"""
import os
for k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[k]='1'
from pathlib import Path
import numpy as np
import sys,time,gc
from scipy.spatial import cKDTree
from scipy.sparse import csr_matrix
import spread8 as s
import radius7_keys as r
import source8_motion as sm
from dc6_select import D,read,sha
OUT=D.parent/'eight/motion_detail'
SEEDS=(37,61)
RUNS=('body','body817')
METHODS=('pair','full','stable','source')
LAYOUTS=('original','original_smoothed','uniform37','uniform61','best37','best61')
SETTINGS=(('all457','all'),('selected173','selected'),('other284','excluded'))
LABELS=sm.METRICS
TOL=1.e-9


def plan():
    return dict(code=sha(Path(__file__)),source=sha(sm.OUT/'freeze.json'),
        motion_code=sha(sm.__file__),positions=sha(s.OUT/'sources.json'),
        sampler=sha(s.__file__),keys=sha(r.FREEZE),seeds=list(SEEDS),runs=list(RUNS),
        methods=list(METHODS),layouts=list(LAYOUTS),renderer='native',count=7000,
        interpolation='Eight nearest, 1/(distance^2+.5); attenuate beyond local support with Gaussian sigma 8. Subtract the temporal mean per point.',
        primary='best4 full against best4 static on all 457 using synchronized phases. Require positive mean Dice, no loss of thin or axis precision and Dice wins in 4/5 studies.',
        controls='Compare identical interpolation on matched PPS and on the original positions. Same rendering. Opposite and uniform unknown phase. No target information for layout or motion.')


def kernel(dst,old):
    d,j=cKDTree(old).query(dst,k=8,workers=1)
    w=1/(d*d+.5)
    w/=w.sum(1,keepdims=True)
    w*=np.exp(-.5*(d[:,:1]/8)**2)
    return csr_matrix((w.ravel(),j.ravel(),np.arange(0,8*(len(dst)+1),8)),shape=(len(dst),len(old)))


def mapped(dst,sets):
    anchor=sets[0][0]['pair'][0]
    W=kernel(dst,anchor)
    result=dict(xyz=dst,phase=np.arange(12)/12.)
    for (fields,_),suffix in zip(sets,('','817')):
        assert np.array_equal(anchor,fields['pair'][0])
        for method in METHODS[1:]:
            ac=fields[method]-anchor
            flat=ac.transpose(1,0,2).reshape(len(anchor),36)
            motion=(W@flat).reshape(len(dst),12,3).transpose(1,0,2)
            result[method+suffix]=np.ascontiguousarray(sm.center(motion),dtype='f')
            assert np.max(abs(result[method+suffix].mean(0)))<2.e-5
    return result


def raw(sets):
    v={'xyz':sets[0][0]['pair'][0],'phase':np.arange(12)/12.}
    for (fields,_),suffix in zip(sets,('','817')):
        for m in METHODS[1:]:v[m+suffix]=fields[m]-v['xyz']
    return v


def fingerprint(v):
    return {k:s.digest(a) for k,a in v.items()}


def test():
    # A common oscillation stays in phase and has exactly zero mean.
    x=np.arange(30,dtype=float).reshape(10,3)/10.
    dx=np.sin(np.arange(12)*np.pi/6)[:,None,None]
    fields={k:x[None]+(0. if k=='pair' else 1.)*dx for k in METHODS}
    p=mapped(x,[(fields,1)]*2)
    assert np.array_equal(p['xyz'],x)
    assert np.allclose(p['full'],dx,atol=1.e-6)
    assert np.allclose(p['source817'][6:],-p['source'][:6],atol=1.e-6)


def getset(key,rec):
    info,sets=sm.make(key,rec['source'])
    assert info==rec
    return sets


def artifact(key,seed):
    return (OUT if seed==37 else OUT/'61')/(key+'.npz')


def create(key,i,src,prev,content,source):
    pos,_,_=s.select(key,src,prev)
    assert s.digest(pos)==content
    sets=getset(key,source)
    rec={'source':content,'motion':source['hash']}
    old=sets[0][0]['pair'][0]
    rec['self']=fingerprint(mapped(old,sets))
    controls={}
    for seed in SEEDS:
        idx=s.SEEDS.index(seed)
        points=pos[idx,s.METHODS.index('best4')]
        p=artifact(key,seed)
        result=mapped(points,sets)
        np.savez_compressed(p,**result)
        tag='' if seed==37 else '61'
        rec['sha'+tag]=sha(p)
        rec['content'+tag]=fingerprint(result)
        controls[str(seed)]=pos[idx,s.METHODS.index('uniform_pps')]
        rec['pps'+str(seed)]=fingerprint(mapped(controls[str(seed)],sets))
    p=OUT/'control'/(key+'.npz')
    np.savez_compressed(p,**controls)
    rec['control']=sha(p)
    return rec


def freeze():
    test()
    OUT.mkdir(exist_ok=True,parents=True)
    for k in ('61','control'):(OUT/k).mkdir(exist_ok=True)
    sm.lock(OUT/'protocol.json',plan())
    if (OUT/'freeze.json').exists():
        assert len(read(OUT/'freeze.json'))==16
        return
    assert sm.protocol()==read(sm.OUT/'protocol.json')
    src=read(D/'pairs/freeze.json')
    prev=read(r.FREEZE)['pairs']
    saved=read(s.OUT/'sources.json')
    assert sha(s.OUT/'protocol.json')==saved['protocol']
    old=read(sm.OUT/'freeze.json')
    rec={}
    t=time.monotonic()
    for i,key in enumerate(sorted(src)):
        rec[key]=create(key,i,src[key],prev[key],saved['content'][i],old[key])
        gc.collect()
        print('frozen pair',i+1,round(time.monotonic()-t,1),'peak MiB',r.peak(),flush=True)
    assert len(rec)==16
    sm.lock(OUT/'freeze.json',rec)


def clouds(key,entry):
    sets=getset(key,read(sm.OUT/'freeze.json')[key])
    assert read(sm.OUT/'freeze.json')[key]['hash']==entry['motion']
    yield raw(sets)
    v=mapped(sets[0][0]['pair'][0],sets)
    assert fingerprint(v)==entry['self']
    yield v
    p=OUT/'control'/(key+'.npz')
    assert sha(p)==entry['control']
    with np.load(p,allow_pickle=False) as data:
        for seed in SEEDS:
            v=mapped(data[str(seed)],sets)
            assert fingerprint(v)==entry['pps'+str(seed)]
            yield v
    for seed in SEEDS:
        p=artifact(key,seed)
        tag='' if seed==37 else '61'
        assert sha(p)==entry['sha'+tag]
        with np.load(p,allow_pickle=False) as f:v=dict(f)
        assert fingerprint(v)==entry['content'+tag]
        yield v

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
        maximum=max(r[2] for r in records.values())
        for j,r0 in sorted(records.items()):
            m=verified(z,c,r0)
            refs.append(sm.reference(m,describe))
            idx.append(j)
            ratio.append(r0[2]/maximum)
    a=np.empty((len(idx),len(LAYOUTS),2,len(METHODS),12,len(LABELS)))
    for i,cloud in enumerate(clouds(key,entry)):
        x=cloud['xyz']
        s0=sm.scores(describe(render(P,x,len(m))),refs)
        a[:,i,:,0]=s0[:,None,None,:]
        for j,suffix in enumerate(('','817')):
            for k,mode in enumerate(METHODS[1:],1):
                for b,d in enumerate(cloud[mode+suffix]):
                    a[:,i,j,k,b]=sm.scores(describe(render(P,x+d,len(m))),refs)
    return c,meta['pair'][0],h,np.array(idx),np.array(ratio),a


def collapse(data,aligned):
    result=[]
    for label,idx in enumerate((0,1,2)):
        by={};total=0
        for c,first,h,j,ratio,a in data:
            if aligned is None:
                z=a.mean(axis=-2,keepdims=True)
            else:
                ids=(aligned[c,first,h][:,None]+np.arange(12))%12
                z=np.take_along_axis(a,ids[:,None,None,None,:,None],axis=-2)
            keep=(ratio>0,ratio>=.75,ratio<.75)[idx]
            total+=int(keep.sum())
            by.setdefault(c,[]).append(np.nanmedian(z[keep],axis=0))
        assert total==(457,173,284)[idx] and len(by)==5 and all(len(v)==3 for v in by.values())
        result.append(np.stack([np.mean(by[c],axis=0) for c in sorted(by)]))
    return np.stack(result)


def views(x):
    return [*LAYOUTS,'uniform','best4'],np.concatenate([x,x[:,2:4].mean(1,keepdims=True),
             x[:,4:6].mean(1,keepdims=True)],axis=1)


def results(cube,timing,phase):
    out=[]
    for k,(g,_) in enumerate(SETTINGS):
        layouts,A=views(cube[k])
        for run,j in [('body',0),('body817',1),('mean',2)]:
            v=A[:,:,j] if j<2 else A.mean(2)
            for i,layout in enumerate(layouts):
                still=v[:,i,0,phase]
                for b,mode in enumerate(METHODS):
                    a=v[:,i,b,phase]
                    d=a-still
                    row=dict(group=g,timing=timing,layout=layout,run=run,method=mode,
                             **dict(zip(LABELS,a.mean(0))))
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
                        if run=='mean' and layout in ('best4','uniform','original','original_smoothed'):
                            null=np.zeros(1)
                            for seq in z:null=(null[:,None]+seq).ravel()
                            assert len(null)==12**5
                            row['phase_tail']=float((null>=z[:,0].sum()-TOL).mean())
                    out.append(row)
    return out


def interaction(cube):
    out=[]
    for k,(g,_) in enumerate(SETTINGS):
        layouts,A=views(cube[k])
        v=A.mean(2)[:,:,:,0]
        for ref,alt in [('uniform','best4'),('original','best4'),('original','original_smoothed'),
                        ('original_smoothed','best4')]:
            left,right=[v[:,layouts.index(s)] for s in (ref,alt)]
            for j,name in enumerate(METHODS[1:],1):
                for i,metric in enumerate(LABELS):
                    change=(right[:,j,i]-right[:,0,i])-(left[:,j,i]-left[:,0,i])
                    layout=right[:,0,i]-left[:,0,i]
                    total=right[:,j,i]-left[:,j,i]
                    assert np.allclose(layout+change,total)
                    out.append(dict(group=g,reference=ref,layout=alt,method=name,metric=metric,
                         static_difference=layout.mean(),moving_difference=total.mean(),
                         interaction=change.mean(),wins=int((change>TOL).sum()),
                         drop_min=(change.sum()-change.max())/4,drop_max=(change.sum()-change.min())/4))
    return out


def verify(rows):
    from cal6_visibility import table
    saved=table(s.OUT/'seeds.csv')
    old=table(sm.OUT/'summary.csv')
    errors=[]
    for row in rows:
        key=row['layout']
        if key=='original':
            a=next(x for x in old if all(x[k]==row[k] for k in ('timing','run','method'))
                   and x['group']==dict(SETTINGS)[row['group']])
        elif key in LAYOUTS[2:] and row['method']=='pair' and row['timing']=='cine_clock' and row['run']=='mean':
            tag='best4' if key.startswith('best') else 'uniform_pps'
            a=next(x for x in saved if x['subset']==row['group'] and x['method']==tag and
                   x['render']=='native' and x['seed']==key[-2:])
        else:continue
        errors.extend(abs(row[k]-float(a[k])) for k in LABELS)
    print('replay',len(errors),'max error',max(errors),flush=True)
    assert max(errors)<1.e-8 and len(errors)==(3*3*3*4+12)*5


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
    a=results(collapse(data,None),'no_clock',0)
    csvout(OUT/'no_clock.csv',a)
    sm.lock(OUT/'no_clock_lock.json',dict(sha=sha(OUT/'no_clock.csv'),fields=sha(OUT/'freeze.json')))
    from seven_motion import clock
    aligned={(c,first,h):np.rint(clock(c,first,h)[idx]*12).astype('i')%12 for c,first,h,idx,_,_ in data}
    cube=collapse(data,aligned)
    a+=results(cube,'cine_clock',0)+results(cube,'opposite',6)
    verify(a)
    csvout(OUT/'summary.csv',a)
    csvout(OUT/'interaction.csv',interaction(cube))
    for row in a:
        if row['run']=='mean' and row['layout']=='best4' and row['timing']=='cine_clock':
            print(row['group'],row['method'],*[round(row[k],6) for k in ('dice','axis_f1','thin','gain_dice',
                'wins_dice','gain_axis_precision','phase_gain','phase_tail')],flush=True)


if __name__=='__main__':
    args=sys.argv[1:]
    if args==['--test']:test()
    elif args==['--freeze']:freeze()
    elif args==['--evaluate']:evaluate()
    elif not args:
        freeze()
        evaluate()
    else:raise ValueError('Use --test, --freeze, --evaluate or no arguments')

