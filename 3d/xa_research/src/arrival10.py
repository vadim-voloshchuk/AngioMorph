"""Descriptive pre-peak vs post-peak error in previously frozen 4D predictions.

The peak and the relative areas are derived from the manual label only
for retrospective diagnostics. No frame is used to tune motion parameters.
The inherited clock requires held cine features, never the held mask.
"""
import os
for k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[k]='1'
from itertools import product
from pathlib import Path
import numpy as np
from scipy.optimize import linear_sum_assignment
import time,sys,gc
from dc6_select import D,sha,read
import source8_motion as sm
import motion8_local as ml
from cal6_visibility import (BASE,ARCH,ZipFile,manifest,verified,describe,render,
                            peak,csvout,table,cv,CYCLE)
from seven_motion import clock

OUT=D.parent/'ten/arrival'
METHODS=('pair','full','opposite','negative','half')
METRICS=('dice','axis_f1','thin','axis_precision','coverage')
BANDS=(('all',0,2),('weak',0,.75),('high',.75,2),('lt25',0,.25),('25_50',.25,.50),('50_75',.50,.75))
MATCH=(('weak05',0,.75,.05,6),('weak025',0,.75,.025,6),('weak10',0,.75,.10,6),
       ('weak05_phase1',0,.75,.05,1),('weak05_samephase',0,.75,.05,0),
       ('high05',.75,2,.05,6),('lt25',0,.25,.05,6),('25_50',.25,.50,.05,6),
       ('50_75',.50,.75,.05,6))
TOL=1.e-9


def plan():
    return dict(code=sha(Path(__file__)),cube=sha(ml.OUT/'freeze.json'),
        scoring=sha(sm.__file__),clock=sha(Path(__file__).with_name('seven_motion.py')),
        methods=list(METHODS),bands=[list(z) for z in BANDS],matching=[list(z) for z in MATCH],
        primary='weak05. Within view fit maximum-cardinality disjoint pre/post matches, then minimum absolute area gap; normalized by maximum manual area. Absolute gap <=.05. Compare late minus early mean paired (full-static) Dice.',
        stage='First maximum time. All tied maximum frames analyzed as peak. Other frames strictly pre or post. No outcome-based exclusions.',
        precision='Identical frozen fields on two placement and two motion seeds. No fit. Native render. Clock uses target cine independently of masks. Area applied only to diagnostic grouping and matching.',
        controls='Opposite = +6 phase bins, negative = invert the displacement at same phase, half = half displacement at same phase. Same translation baseline.',
        decision='Direction reversal requires negative beating full AND static on paired frames, corroborated by the opposite phase. Overshoot requires half to beat both full and static. Study-level leave-one-out and matching sensitivity are diagnostic, not prospective validation.')


def matching(areas,stage,bins,lo,hi,limit,phase_gap):
    band=(areas>=lo)&(areas<hi)
    left=np.flatnonzero(band&(stage<0))
    right=np.flatnonzero(band&(stage>0))
    if not len(left) or not len(right):return np.empty((0,2),'i')
    cost=abs(areas[left,None]-areas[right])
    lag=abs((bins[left,None]-bins[right]+6)%12-6)
    valid=(cost<=limit+1.e-12)&(lag<=phase_gap)
    # A single missing valid edge costs more than any possible sum of
    # finite gaps. The dummy assignment then minimizes unmatched count.
    penalty=float(len(left)+len(right)+1)
    C=np.column_stack([np.where(valid,cost,3*penalty),np.full((len(left),len(left)),penalty)])
    i,j=linear_sum_assignment(C)
    a=j<len(right)
    i,j=i[a],j[a]
    assert np.all(valid[i,j])
    return np.column_stack([left[i],right[j]])


def test():
    area=np.array([.50,.54,1.,.51,.46])
    side=np.array([-1,-1,0,1,1])
    ids=np.array([11,0,0,1,0])
    x=matching(area,side,ids,0.,.75,.05,6)
    assert set(map(tuple,x))=={(0,4),(1,3)}
    assert len(matching(area,side,ids,0.,.75,.05,1))==2
    assert len(matching(area,side,ids,0.,.75,.05,0))==0
    assert len(matching(area,side,ids,0.,.75,.01,6))==1
    assert len(matching(area,side,ids,.75,2,.05,6))==0
    # Non-sinusoidal motion can differ from negation at opposite phase.
    t=np.arange(12)*np.pi/6
    f=np.sin(t)+.3*np.sin(2*t)
    assert not np.allclose(-f,np.roll(f,6))


def one(key,rec):
    path=BASE/key/'fit.json'
    assert sha(path)==read(BASE.parent/'freeze.json')[key]
    meta=read(path)
    c,h=meta['case'],meta['held']
    if not h:return None
    assert h not in meta['pair']
    P=np.asarray(meta['cameras'][h])
    bins_all=np.rint(clock(c,meta['pair'][0],h)*12).astype('i')%12
    with np.load(CYCLE.parent/'pulse'/(c+'_'+h+'.npz'),allow_pickle=False) as data:
        times=data['t']
    refs=[];frames=[];pixels=[]
    with ZipFile(ARCH/(c+'.zip')) as archive:
        manifest_rows=manifest(archive,c,h)
        for j,r in sorted(manifest_rows.items()):
            im=verified(archive,c,r)
            frames.append(j)
            pixels.append(r[2])
            refs.append(sm.reference(im,describe))
    bins=bins_all[frames]
    t=times[frames]
    assert np.all(np.diff(t)>0)
    area=np.asarray(pixels,dtype=float)
    rel=area/area.max()
    t=t-t[np.argmax(rel)]
    side=np.sign(t).astype('i')
    side[rel==1.]=0
    scores=np.empty((len(refs),2,2,len(METHODS),len(METRICS)+2))
    def score(p,ii):
        pred=describe(render(P,p,len(im)))
        metric=sm.scores(pred,[refs[q] for q in ii])
        B=cv.countNonZero(pred[0])
        hits=np.rint(metric[:,0]*(area[ii]+B)*.5)
        return np.column_stack([metric,hits,np.full(len(ii),B)])
    for i,(seed,tag) in enumerate([(37,''),(61,'61')]):
        p=ml.artifact(key,seed)
        assert sha(p)==rec['sha'+tag]
        with np.load(p,allow_pickle=False) as z:
            anchor=z['xyz']
            scores[:,i,:,0]=score(anchor,np.arange(len(refs)))[:,None,:]
            for j,suffix in enumerate(('','817')):
                f=z['full'+suffix]
                for b in np.unique(bins):
                    idx=np.flatnonzero(bins==b)
                    for k,dx in enumerate((f[b],f[(b+6)%12],-f[b],.5*f[b]),1):
                        scores[idx,i,j,k]=score(anchor+dx,idx)
    assert np.isfinite(scores[...,0]).all()
    # Exact decomposition for each frame and seed. Area of target A is
    # fixed. First replace intersection H, then replace predicted area B.
    hit=scores[...,-2];B=scores[...,-1]
    d_hit=2*(hit-hit[...,0:1])/(area[:,None,None,None]+B[...,0:1])
    d_size=scores[...,0]-scores[...,0:1,0]-d_hit
    assert np.allclose(d_size,2*hit*(1/(area[:,None,None,None]+B)-1/(area[:,None,None,None]+B[...,0:1])))
    components=np.stack([d_hit,d_size,B/area[:,None,None,None]],axis=-1).mean((1,2))
    return dict(c=c,side=side,area=rel,bins=bins,t=t,scores=scores[...,:5],parts=components)


def stats(v):
    a=np.asarray(v)
    a=a[np.isfinite(a)]
    if not len(a):return ['']*6
    lo=hi=''
    if len(a)>1:
        leave=(a.sum()-a)/(len(a)-1)
        lo=leave.min();hi=leave.max()
    signs=np.array(list(product([-1,1],repeat=len(a))))
    return [a.mean(),int(sum(a>TOL)),int(sum(a< -TOL)),lo,hi,np.mean(abs(signs@a)>=abs(a.sum())-TOL)]


def add(row,key,x):
    for k,v in zip(('','positive_','negative_','drop_min_','drop_max_','sign_tail_'),stats(x)):
        row[k+key]=v


def pooled(parts):
    grouped={}
    for c,v in parts:grouped.setdefault(c,[]).append(v)
    return np.stack([np.nanmean(grouped[c],axis=0) for c in sorted(grouped)])


def unpack(d,idx):
    # Frame means use exactly the same four draws as the conventional
    # median-by-view reporting. Keep the two estimands separate.
    q=d['scores'][idx].mean((1,2))
    parts=d['parts'][idx]
    return np.concatenate([q,parts],axis=-1)

def stages(data):
    out=[]
    for group,lo,hi in BANDS:
        for name,side in [('all',None),('pre',-1),('post',1),('peak',0)]:
            parts=[];med=[];frames=0;density=[]
            for d in data:
                m=(d['area']>=lo)&(d['area']<hi)
                if side is not None:m&=d['side']==side
                if not m.any():continue
                frames+=int(m.sum())
                med.append((d['c'],np.nanmedian(d['scores'][m],axis=0).mean((0,1))))
                parts.append((d['c'],np.nanmean(unpack(d,m),axis=0)))
                density.append((d['c'],np.mean(d['area'][m])))
            if not parts:continue
            u=pooled(med)
            z=pooled(parts)
            if name=='all' and group in ('all','weak','high'):
                assert frames=={'all':457,'weak':284,'high':173}[group] and len(z)==5 and len(parts)==15
            for i,method in enumerate(METHODS):
                row=dict(group=group,stage=name,method=method,frames=frames,views=len(parts),studies=len(z),
                         relative_area=float(pooled(density).mean()))
                for j,k in enumerate(METRICS):
                    row[k]=float(np.nanmean(u[:,i,j]))
                    row['median_gain_'+k]=float(np.nanmean(u[:,i,j]-u[:,0,j]))
                    row['mean_'+k]=float(np.nanmean(z[:,i,j]))
                    row['gain_'+k]=float(np.nanmean(z[:,i,j]-z[:,0,j]))
                add(row,'paired_dice',z[:,i,0]-z[:,0,0])
                add(row,'versus_full',z[:,i,0]-z[:,1,0])
                row['intersection_term']=float(z[:,i,5].mean())
                row['predicted_area_term']=float(z[:,i,6].mean())
                row['area_ratio']=float(z[:,i,7].mean())
                assert abs(row['gain_dice']-row['intersection_term']-row['predicted_area_term'])<TOL
                out.append(row)
    return out


def paired(data):
    out=[]
    for tag,lo,hi,limit,phase_gap in MATCH:
        parts=[];info=[];frame_pairs=0;individual=[]
        for d in data:
            ii=matching(d['area'],d['side'],d['bins'],lo,hi,limit,phase_gap)
            if not len(ii):continue
            frame_pairs+=len(ii)
            a,b=ii.T
            assert np.all(d['t'][a]<d['t'][b])
            q=np.stack([unpack(d,a),unpack(d,b)],axis=1)
            parts.append((d['c'],np.nanmean(q,axis=0)))
            ind=d['scores'][b,...,0]-d['scores'][a,...,0]
            individual.append((d['c'],np.mean(ind-ind[...,0:1],axis=0)))
            diag=np.column_stack([d['area'][a],d['area'][b],abs(d['area'][a]-d['area'][b]),
                     abs((d['bins'][a]-d['bins'][b]+6)%12-6),d['t'][b]-d['t'][a]])
            info.append((d['c'],diag.mean(0)))
        if not parts:continue
        before,after=pooled(parts).transpose(1,0,2,3)
        repeated=pooled(individual).mean(0)
        counts=[sum(k==c for k,_ in parts) for c in set(k for k,_ in parts)]
        detail=pooled(info).mean(0)
        for i,method in enumerate(METHODS):
            row=dict(match=tag,method=method,pairs=frame_pairs,views=len(parts),studies=len(counts),
                full_studies=counts.count(3),pre_area=detail[0],post_area=detail[1],
                abs_area_gap=detail[2],abs_phase_bins=detail[3],separation_s=detail[4])
            a=before[:,i]-before[:,0]
            b=after[:,i]-after[:,0]
            for j,k in enumerate(METRICS):
                row['pre_'+k]=float(np.nanmean(before[:,i,j]))
                row['post_'+k]=float(np.nanmean(after[:,i,j]))
                row['pre_gain_'+k]=float(np.nanmean(a[:,j]))
                row['post_gain_'+k]=float(np.nanmean(b[:,j]))
                row['interaction_'+k]=float(np.nanmean(b[:,j]-a[:,j]))
            add(row,'pre_gain',a[:,0])
            add(row,'post_gain',b[:,0])
            add(row,'change',b[:,0]-a[:,0])
            add(row,'pre_vs_full',before[:,i,0]-before[:,1,0])
            add(row,'post_vs_full',after[:,i,0]-after[:,1,0])
            for v,side in [(before,'pre'),(after,'post')]:
                row[side+'_wins_vs_both']=int(np.sum((v[:,i,0]>v[:,0,0]+TOL)&(v[:,i,0]>v[:,1,0]+TOL)))
                row[side+'_intersection_term']=float(v[:,i,5].mean())
                row[side+'_area_term']=float(v[:,i,6].mean())
            row['change_seed_min']=float(repeated[...,i].min())
            row['change_seed_max']=float(repeated[...,i].max())
            out.append(row)
    return out


def replay(rows):
    saved=table(ml.OUT/'summary.csv')
    err=[]
    for phase,mode in [('cine_clock','pair'),('cine_clock','full'),('opposite','opposite')]:
        for tag,label in [('all','all457'),('weak','other284'),('high','selected173')]:
            a=next(x for x in saved if x['timing']==phase and x['layout']==ml.MODEL and x['run']=='mean'
                and x['group']==label and x['method']==('full' if mode=='opposite' else mode))
            b=next(x for x in rows if x['group']==tag and x['stage']=='all' and x['method']==mode)
            err.extend(abs(b[k]-float(a[k])) for k in METRICS)
    print('replay',len(err),'max absolute error',max(err),flush=True)
    assert len(err)==45 and max(err)<1.e-8


def main():
    test()
    OUT.mkdir(exist_ok=True,parents=True)
    sm.lock(OUT/'protocol.json',plan())
    data=[];t=time.monotonic()
    frozen=read(ml.OUT/'freeze.json')
    assert len(frozen)==16
    for key,rec in frozen.items():
        v=one(key,rec)
        if v is not None:data.append(v)
        gc.collect()
        print('views',len(data),'seconds',round(time.monotonic()-t,1),'peak MiB',peak(),flush=True)
    assert len(data)==15
    groups=stages(data)
    replay(groups)
    controls=paired(data)
    csvout(OUT/'stages.csv',groups)
    csvout(OUT/'matched.csv',controls)
    for row in groups:
        if row['method']=='full' and row['group'] in ('high','weak','all'):
            print(row['group'],row['stage'],row['frames'],*[round(row[k],6) for k in ('median_gain_dice',
                'gain_dice','intersection_term','predicted_area_term','gain_axis_f1','gain_thin')])
    for row in controls:
        if row['method']=='full' or row['match']=='weak05':
            print(row['match'],row['method'],row['pairs'],row['views'],row['studies'],*[round(row[k],6)
                 if row[k]!='' else '' for k in ('pre_gain','post_gain','change','negative_change',
                 'drop_min_change','drop_max_change','sign_tail_change')])


if __name__=='__main__':
    if '--test' in sys.argv:test()
    else:main()

