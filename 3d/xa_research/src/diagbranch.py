"""Filter decomposition and negative controls for frozen branch forecasts.
No new path fitting. No candidate or threshold selection from held labels.
"""
import os
for k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS','VECLIB_MAXIMUM_THREADS'):
    os.environ[k]='1'

from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
import cv2 as cv
import branch as b
from branch_run import ARCH,ZipFile,mask,key,read,sha,lock,save,peak
import csv,gc,time
cv.setNumThreads(1)
cv.ocl.setUseOpenCL(False)
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'out'/'diagbranch'
SOURCE=ROOT/'out'/'branch'
ASSIST=SOURCE/'assisted'
CONDITIONS=('blind','far_nominal','local_nominal')
DIST=b.SPEC['native_tolerance']
COS=np.cos(np.deg2rad(b.SPEC['max_axis_angle_deg']))
CUTOFF=b.SPEC['fraction']
PERSIST=b.SPEC['frame_fraction']
SEARCH=np.array([[0,0],[2,0],[-2,0],[0,2],[0,-2],[2,2],[2,-2],[-2,2],[-2,-2]])
STAGES=('near2','near_thin','near_oriented','strict','no_width','no_angle','no_PCA',
        'nearest_eligible','soft_width','free_station_upper','shift_oracle','shift_crossfit')
PROTOCOL=dict(previous_results_known=True,strict_unchanged=b.SPEC,negative=b.OFFSETS.tolist(),
    search=SEARCH.tolist(),geometry=list(CONDITIONS),
    positive='Peak-area manual frame, straight tangent length 6 at width 512 centred at thin oriented nodes. One per 24x24 cell. Anchor-only and other frames separately.',
    crossfit='Choose one translation per path on opposite chronological half by mean soft width score minus .015 times length. Apply original strict criteria to the other half. Identical processing for displaced controls.',
    upper='Any thin oriented target within 2 native pixels plus sqrt(8)*N/512 of original station. Ignore angular disagreement. Independent station shifts provide a generous bound.',
    methods=list(STAGES),frame_hit=CUTOFF,persistent=PERSIST)


def write(name,rows):
    with open(OUT/name,'w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0]);writer.writeheader();writer.writerows(rows)


def real_curves(model,n):
    x,t,which,eligible,keep=b.projected(model,model['held_matrix'],n)
    assert np.array_equal(eligible,model['eligible'])
    idx=np.flatnonzero(eligible)
    use=keep&eligible[which]
    ids=np.searchsorted(idx,which[use])
    starts=np.r_[0,np.flatnonzero(np.diff(ids))+1]
    assert len(starts)==len(idx)
    # Replicate each eligibility gate on the original samples.
    p=b.uv(model['held_matrix'],model['xyz'])
    stats=[]
    active=np.flatnonzero(model['selected'].any(axis=0))
    for k in active:
        i,j=model['offsets'][k:k+2]
        q=p[i:j];arc=np.r_[0,np.cumsum(np.linalg.norm(np.diff(q,axis=0),axis=1))]
        u=np.linspace(0,arc[-1],max(3,1+int(np.ceil(arc[-1]/.75))))
        thin=np.interp(u,arc,model['thin'][i:j])>.5
        a=arc[-1]*512./n>=4.
        h=thin.mean()>=.6
        g=(thin&(u>=.08*arc[-1])&(u<=.92*arc[-1])).sum()>=4
        assert bool(a and h and g)==bool(eligible[k])
        stats.append([model['source'][k]>=0,a,h,g])
    return (x[use],t[use],starts),idx,np.asarray(stats,bool)


def refdata(m):
    tree,thin,tangent,oriented=b.reference(m)
    pts=tree.data
    relevant=np.flatnonzero(thin&oriented)
    eligible_tree=cKDTree(pts[relevant]) if len(relevant) else None
    edt=cv.distanceTransform(m.astype(np.uint8),cv.DIST_L2,cv.DIST_MASK_PRECISE)
    radii=(edt[tuple(pts[:,::-1].astype(int).T)]-.5)*512./len(m)
    return tree,thin,tangent,oriented,relevant,eligible_tree,radii


def positive(ref,n):
    tree,thin,tangent,oriented,relevant,_,_=ref
    pts=tree.data[relevant]
    # Stable deterministic subsampling, independent of validation frames.
    _,sel=np.unique(np.floor(pts*512./n/24.).astype(int),axis=0,return_index=True)
    ids=relevant[sel]
    assert len(ids)>0
    steps=np.linspace(-2.52,2.52,9)*n/512.
    x=tree.data[ids,None,:]+tangent[ids,None,:]*steps[None,:,None]
    return x.reshape(-1,2),np.repeat(tangent[ids],9,axis=0),np.arange(len(ids))*9


def compare(curves,ref,n,move,adaptive=True):
    x,t,starts=curves
    tree,thin,tangent,oriented,relevant,eligible_tree,radii=ref
    scale=n/512.
    points=(x+move)[None]+b.OFFSETS[:,None]*scale
    total=np.diff(np.r_[starts,len(x)])
    def avg(v):return np.add.reduceat(v,starts,axis=1,dtype=float)/total[None,:]
    stages={};numerators={}
    def add(name,v):
        stages[name]=avg(v)
        numerators[name]=float(v[0].sum())
    local=[];soft=[]
    for step,shift in enumerate(SEARCH if adaptive else SEARCH[:1]):
        p=points+shift*scale
        d,j=tree.query(p,workers=1)
        cosine=np.abs((tangent[j]*t[None]).sum(axis=2))
        angle=cosine>=COS
        near=d<=DIST
        strict=near&thin[j]&oriented[j]&angle
        width=radii[j]
        sigma=np.clip(width+.5,1.5,2.5)*scale
        graded=np.exp(-.5*((d/sigma)**2+(np.maximum(width-2.,0.)/.75)**2))*cosine**2*oriented[j]
        local.append(avg(strict));soft.append(avg(graded))
        if not step:
            add('near2',near);add('near_thin',near&thin[j])
            add('near_oriented',near&thin[j]&oriented[j]);add('strict',strict)
            add('no_width',near&oriented[j]&angle)
            add('no_angle',near&thin[j]&oriented[j])
            add('no_PCA',near&thin[j]&angle)
            add('soft_width',graded)
            if eligible_tree is not None:
                dist,k=eligible_tree.query(p,workers=1)
                good=np.abs((tangent[relevant[k]]*t[None]).sum(axis=2))>=COS
                add('nearest_eligible',(dist<=DIST)&good)
                add('free_station_upper',dist<=DIST+np.sqrt(8.)*scale+1.e-9)
            else:
                add('nearest_eligible',np.zeros_like(near))
                add('free_station_upper',np.zeros_like(near))
    stages['shift_oracle']=np.max(local,axis=0)
    assert np.all(stages['free_station_upper']+1.e-9>=stages['shift_oracle'])
    return stages,np.asarray(local),np.asarray(soft),numerators,len(x)


def crossfit(local,soft):
    A=np.array(local)
    B=np.array(soft)
    test=np.arange(len(A))>=len(A)//2
    out=np.zeros_like(A[:,0])
    penalty=.015*np.linalg.norm(SEARCH,axis=1)[:,None,None]
    for part in (test,~test):
        choice=(B[~part].mean(axis=0)-penalty).argmax(axis=0)
        out[part]=np.take_along_axis(A[part],choice[None,None],axis=1)[:,0]
    return out


def synthetic():
    n=512
    pts=np.column_stack([np.arange(150.,181.),np.full(31,200.)])
    tan=np.broadcast_to([1.,0.],pts.shape)
    m=np.zeros((n,n),np.uint8)
    cv.line(m,(140,200),(190,200),1,2)
    ref=refdata(m>0)
    results={}
    for name,offset,direction in [('exact',0,tan),('two_px',2,tan),('three_px',3,tan),
                                  ('wrong_angle',0,tan[:,::-1]),('remote',16,tan)]:
        stages,raw,soft,_,_=compare((pts,direction,np.array([0])),ref,n,[0,offset])
        cf=crossfit([raw]*4,[soft]*4)
        results[name]=[bool(stages['strict'][0,0]>=.6),bool((cf[:,0,0]>=.6).all())]
    assert results==dict(exact=[True,True],two_px=[True,True],three_px=[False,True],
                         wrong_angle=[False,False],remote=[False,False])
    cv.line(m,(140,200),(190,200),1,8)
    st,*_=compare((pts,tan,np.array([0])),refdata(m>0),n,[0,0])
    assert not st['strict'].any() and st['no_width'][0,0]==1
    results['thick_rejected']=True
    return results

def collect(label,role,methods,subset,total,frame_mask):
    results=[]
    for stage,values in methods.items():
        score=np.asarray(values)[frame_mask][:,:,subset]
        hits=score>=CUTOFF
        obs=hits[:,0];ctrl=hits[:,1:]
        active=hits.mean(axis=0)>=PERSIST
        stable=active[0];negative=active[1:]
        weight=total[subset]
        results.append(dict(condition=label,kind=role,method=stage,
            paths=int(subset.sum()),trials=int(obs.size),hits=int(obs.sum()),
            controls=int(ctrl.size),negative=int(ctrl.sum()),once=int(obs.any(axis=0).sum()),
            stable=int(stable.sum()),negative_stable=int(negative.sum()),
            unique=int((stable&~negative.any(axis=0)).sum()),
            stations=int(np.sum(weight)*len(score)),matched=float((score[:,0]*weight[None]).sum()),
            mean_score_sum=float(score[:,0].sum()),control_score_sum=float(score[:,1:].sum())))
    return results


def fold(q,assist):
    name=key(q);c=q['case'];h=q['held'];d=SOURCE/'pred'/name
    assert sha(d/'fit.json')==read(SOURCE/'freeze.json')[name]
    record=read(d/'fit.json')
    assert sha(d/'hypotheses.npz')==record['prediction']==assist['blind_prediction_sha']
    n=record['n']
    with np.load(d/'hypotheses.npz',allow_pickle=False) as f:model=dict(f)
    curves,idx,stats=real_curves(model,n)
    link=model['source'][idx]>=0
    lengths=np.diff(np.r_[curves[2],len(curves[0])])
    with np.load(d/'evaluation.npz',allow_pickle=False) as f:
        frames=f['frames'];original={'blind':f['flags'][:,:,idx]}
    with np.load(ASSIST/(name+'.npz'),allow_pickle=False) as f:
        assert np.array_equal(f['frames'],frames)
        for k in CONDITIONS[1:]:original[k]=f[k][:,:,idx]
    availability=[]
    for label,check in [('original',~stats[:,0]),('link',stats[:,0])]:
        a=stats[check]
        availability.append(dict(kind=label,chosen=len(a),long_enough=int(a[:,1].sum()),
            long_and_thin=int((a[:,1]&a[:,2]).sum()),eligible=int(a[:,1:].all(axis=1).sum())))
    raw={k:[] for k in (*CONDITIONS,'anchor')}
    info=[]
    with ZipFile(ARCH/(c+'.zip')) as z:
        prefix=c+'/'+h+'/masks/frame_'
        sizes={int(d[-8:-4]):int(mask(z,c,h,int(d[-8:-4])).sum()) for d in z.namelist() if d.startswith(prefix)}
        assert sorted(i for i,s in sizes.items() if s*4>=3*max(sizes.values()))==list(frames)
        anchor=min(sizes,key=lambda i:(-sizes[i],i))
        pos=positive(refdata(mask(z,c,h,anchor)),n)
        for j in frames:
            ref=refdata(mask(z,c,h,int(j)))
            info.append([len(ref[1]),int(ref[1].sum()),len(ref[4])])
            for k in CONDITIONS:
                move=[0,0] if k=='blind' else assist['shifts'][k][str(j)]
                raw[k].append(compare(curves,ref,n,move)[:3])
            raw['anchor'].append(compare(pos,ref,n,[0,0],False)[:3])
    records=[]
    for k,data in raw.items():
        vals={m:np.array([v[0][m] for v in data]) for m in data[0][0]}
        if k!='anchor':
            assert np.array_equal(vals['strict']>=CUTOFF,original[k]),'Strict replication failure'
            vals['shift_crossfit']=crossfit([v[1] for v in data],[v[2] for v in data])
            assert np.all(vals['shift_crossfit']<=vals['shift_oracle']+1.e-10)
            for role,subset in [('original',~link),('link',link)]:
                records+=collect(k,role,vals,subset,lengths,np.ones(len(frames),bool))
        else:
            del vals['shift_oracle']
            for title,keep in [('self',frames==anchor),('other',frames!=anchor)]:
                assert keep.any()
                records+=collect('anchor_'+title,'positive',vals,np.ones(len(pos[2]),bool),
                                 np.full(len(pos[2]),9),keep)
    refcounts=np.sum(info,axis=0)
    coverage=dict(labeled=len(sizes),used=len(frames),excluded=len(sizes)-len(frames),
        skeleton=int(refcounts[0]),thin=int(refcounts[1]),oriented_thin=int(refcounts[2]),
        positive=len(pos[2]),empty_thin=sum(v[1]==0 for v in info),
        empty_oriented=sum(v[2]==0 for v in info))
    return records,availability,coverage


def merge(rows,groups,operation=False):
    data={}
    for r in rows:
        key_=tuple(r[k] for k in groups)
        if key_ not in data:data[key_]={k:r[k] for k in groups}
        g=data[key_]
        for k,v in r.items():
            if k not in groups and k not in ('case','pair'):
                g[k]=g.get(k,0)+v
    output=list(data.values())
    if operation:
        for g in output:
            def div(a,b):return g[a]/g[b] if g[b] else None
            g.update(station_rate=div('matched','stations'),hit_rate=div('hits','trials'),
                     negative_rate=div('negative','controls'),stable_rate=div('stable','paths'),
                     mean_score=div('mean_score_sum','trials'),mean_negative_score=div('control_score_sum','controls'))
            g['excess']=g['hit_rate']-g['negative_rate'] if g['trials'] else None
    return output


def main():
    start=time.monotonic()
    OUT.mkdir(exist_ok=True,parents=True)
    spec=read(SOURCE/'protocol.json')
    assert spec['spec']==b.SPEC and sha(Path(b.__file__))==spec['sources']['branch.py']
    tests=synthetic()
    lock(OUT/'protocol.json',dict(**PROTOCOL,code=sha(Path(__file__)),baseline=sha(SOURCE/'freeze.json'),
         assist=sha(ASSIST/'freeze.json')))
    shifts=read(ASSIST/'freeze.json')
    rows=[];gates=[];coverage=[]
    for q in spec['paired_folds']:
        r,a,m=fold(q,shifts[key(q)])
        group=dict(case=q['case'],pair=q['pair'])
        rows.extend([dict(**group,**v) for v in r])
        gates.extend([dict(**group,**v) for v in a])
        coverage.append(dict(**group,**m))
        print(key(q),'verified',round(time.monotonic()-start,1),'peak MiB',peak(),flush=True)
        gc.collect()
    assert len(coverage)==15 and sum(v['used'] for v in coverage)==173
    groups=('condition','kind','method')
    summary=merge(rows,groups,True)
    cases=merge(rows,('case',)+groups,True)
    eligibility=merge(gates,('kind',))
    reference=merge(coverage,())[0]
    prior={}
    with open(ASSIST/'summary.csv',encoding='utf-8-sig',newline='') as f:
        for row in csv.DictReader(f):
            if row['mode']=='union':prior[row['registration'],row['kind']]=row
    for r in summary:
        if r['method']=='strict' and r['condition'] in CONDITIONS:
            old=prior[r['condition'],r['kind']]
            for k,src in [('paths','paths'),('hits','hits'),('negative','control_hits'),
                          ('stable','persistent'),('negative_stable','control_persistent')]:
                assert r[k]==int(old[src])
    for name,data in [('folds',rows),('cases',cases),('summary',summary),('eligibility',gates),('support',coverage)]:
        write(name+'.csv',data)
    report=dict(summary=summary,eligibility=eligibility,annotation=reference,tests=tests,
        protocol_sha=sha(OUT/'protocol.json'),seconds=time.monotonic()-start,peak_MiB=peak())
    save(OUT/'report.json',report)
    print(eligibility,reference,flush=True)
    for r in summary:
        if r['condition'] in ('blind','anchor_self','anchor_other') and r['method'] in (
                'near2','near_thin','strict','soft_width','shift_crossfit','shift_oracle','free_station_upper'):
            print(r['condition'],r['kind'],r['method'],r['hits'],r['negative'],r['stable'],r['negative_stable'])
    print('peak MiB',peak(),'elapsed',time.monotonic()-start)


if __name__=='__main__':main()
