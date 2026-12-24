"""Two noise draws per network held fixed across eight spatial draws.

Only within-cell sampling may change. The cell quotas and physical visual
hull are identical. Primary: agreement-weighted vs cube16_uniform, 457.
"""
import strata8 as st
import spread8 as sp
import radius7_keys as r
from dc6_select import D,sha,read,write
from pathlib import Path
import numpy as np
from scipy import ndimage as ndi
import sys,time,gc
D7=D.parent/'seven'
DST=D.parent/'eight'/'hybrid'
MODES=('uniform','axis','unet','diffusion','consensus','shifted','axis_consensus')
SEEDS=sp.SEEDS
METRICS=st.METRICS

def evidence(score,coords):
    y=ndi.map_coordinates(score,coords,order=1,mode='grid-constant')
    if not np.isfinite(y).all():raise ValueError('Nonfinite score')
    y=np.maximum(y,0)
    return (.14+.86*np.minimum(4,y/max(1e-8,y.mean()))).astype(float)
def norm(x):return x/x.mean()
def combine(x,y,z):
    # Agreement of two diffusion samples times supervised likelihood.
    # Mild influence within cells to avoid the systematic sampling tradeoff.
    return .75+.25*norm((norm(x)*norm(y)*norm(z))**(1./3))
def features(a,b,c,grid,axis):
    u=evidence(a,grid);v=evidence(b,grid);w=evidence(c,grid)
    joint=combine(u,v,w)
    wrong=[evidence(np.roll(net,15,axis=0),grid) for net in (a,b,c)]
    return [np.ones(len(axis)),axis,.75+.25*norm(u),.75+.25*norm(.5*(v+w)),
            joint,combine(*wrong),np.sqrt(axis*joint)]
def synthetic():
    a=np.ones((60,60,60),'f')
    a[15:30]=2.
    t=np.array([[19.,38.],[20.,23.],[26.,34.]])
    u=features(a,a,a,t,np.ones(2))
    assert np.allclose(u[2],u[3]) and np.allclose(u[2],u[4])
    assert u[4][0]>u[4][1] and u[5][0]<u[5][1]
    assert np.allclose(combine(u[0],u[2],u[3]),combine(u[2],u[3],u[0]))
def plan():
    return dict(code=sha(__file__),sampler=sha(st.__file__),pair_source=sha(D/'pairs/freeze.json'),
                geometry=sha(sp.OUT/'sources.json'),seeds=list(SEEDS),modes=list(MODES),
                primary='consensus vs uniform, all457',held='metrics only',repeats=[31,129],
                signs='increase Dice, axis F1 and thin without loss of precision')
def freeze():
    f=read(D/'pairs/freeze.json');old=read(r.FREEZE)['pairs']
    assert read(DST/'protocol.json')==plan() and len(f)==16
    for seed in ('31','129'):
        assert set(read(D7/('diff'+seed)/'freeze.json'))==set(f)
    rec={}
    for i,(k,h) in enumerate(sorted(f.items())):
        path=D/'pairs'/(k+'.npz')
        net=D7/'unet'/path.name
        src=D7/'repeat'/path.name
        diff=D7/'diff'/path.name
        assert h==sha(path)==old[k]['source'] and sha(net)==old[k]['unet'] and sha(src)==old[k]['repeat']
        with np.load(path,allow_pickle=False) as z:
            xyz=z['xyz'][z['ismain']].astype(float)
            x=z['x']
            loc=(xyz-z['center'])/float(z['size'])
        grid=(60*(loc*np.array([1.,-1.,1.])+.5)-.5).T
        rank=st.morton(np.rint(loc*400+199.5).astype('i'))
        order=np.argsort(rank,kind='stable')
        with np.load(src,allow_pickle=False) as z:
            axis=.5*(norm(z['paired'])+norm(z['share']))
            offset=z['translation']
            assert np.array_equal(x,z['x'])
        with np.load(net,allow_pickle=False) as u,np.load(diff,allow_pickle=False) as d:
            assert set(d.files)=={'31','129'} and np.array_equal(u['31'],u['129'])
            signals=features(u['31'],d['31'],d['129'],grid,axis)
        idx,_=st.stratify(order,rank,16,signals,seeds=SEEDS,k=7000)
        cloud=np.empty((len(SEEDS),len(MODES),7000,3),dtype=np.result_type(x.dtype,np.float32))
        for j in range(len(idx)):cloud[j]=x+(xyz[idx[j]]+offset-x.astype(float)).astype('f')
        assert np.isfinite(cloud).all()
        dest=DST/path.name
        np.savez_compressed(dest,pos=cloud)
        rec[k]=dict(sha=sha(dest),diffusion=sha(diff),unet=sha(net))
        print('frozen pair',i+1,flush=True)
        del signals,cloud,xyz,grid,idx
        gc.collect()
    write(DST/'freeze.json',rec)
def score():
    import cal6_visibility as ev
    rec=read(DST/'freeze.json')
    assert set(rec)==set(read(D/'pairs/freeze.json')) and read(DST/'protocol.json')==plan()
    chosen=[(a['key'],int(a['frame'])) for a in ev.table(ev.CYCLE/'frames.csv')
            if a['cut']=='largest' and a['offset']=='0']
    assert len(chosen)==len(set(chosen))==173
    cases={};counts=np.zeros(3,'i')
    for key in rec:
        selected={j for name,j in chosen if name==key}
        if not selected:continue
        p=DST/(key+'.npz')
        assert sha(p)==rec[key]['sha']
        with np.load(p,allow_pickle=False) as z:pos=z['pos'][:,None,:,:,:]
        c,v,n=st.fold_score(ev,key,pos,selected)
        cases.setdefault(c,[]).append(v[:,:,0])
        counts+=n
        print('frames',int(counts[0]),flush=True)
    assert tuple(counts)==(457,173,284) and len(cases)==5 and all(len(v)==3 for v in cases.values())
    a=np.stack([np.mean(cases[c],axis=0) for c in sorted(cases)])
    prior={(x['subset'],int(x['seed']),x['method']):np.array([float(x[m]) for m in METRICS])
           for x in ev.table(sp.OUT/'seeds.csv') if x['render']=='native'}
    rows=[];checked=0
    for group,subset in enumerate(st.SUBSETS):
        b=a[:,group]
        for j,seed in enumerate(SEEDS):
            for i,k in enumerate(['cube16_uniform','cube16_axis']):
                assert np.allclose(b[:,j,i].mean(0),prior[subset,seed,k],atol=1.e-10,rtol=0.)
                checked+=5
        for i,k in enumerate(MODES):
            by_study=b[:,:,i].mean(1)
            diff=b[:,:,i]-b[:,:,0]
            row=dict(subset=subset,method=k,seeds=len(SEEDS),views=15,frames=int(counts[group]))
            for t,metric in enumerate(METRICS):
                d=diff[:,:,t].mean(1)
                row[metric]=by_study[:,t].mean()
                row['gain_'+metric]=d.mean()
                row['wins_'+metric]=int((d>1.e-10).sum())
                row['seed_wins_'+metric]=int((diff[:,:,t].mean(0)>1.e-10).sum())
                row['loo_min_'+metric]=(d.sum()-max(d))/4
            rows.append(row)
    assert checked==240
    ev.csvout(DST/'summary.csv',rows)
    print('baseline checks',checked,flush=True)
if __name__=='__main__':
    synthetic()
    DST.mkdir(parents=True,exist_ok=True)
    p=DST/'protocol.json'
    if p.exists():assert plan()==read(p)
    else:write(p,plan())
    if '--plan' in sys.argv:print('plan and synthetic OK')
    else:
        if not (DST/'freeze.json').exists():freeze()
        score()
