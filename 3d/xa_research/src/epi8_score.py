"""Blind projections of independently calibrated hulls on the held detector.

Primary endpoint is the group mean of within-view frame medians. Five
independent studies, three views per study. Repeated voxel draws are not
independent cases. Only the aggregate table may be exported.
"""
from epi8_core import OUT,D,read,sha,SEEDS,METHODS,emit,np,cv,time,Path
from cal6_visibility import (ROOT,BASE,CYCLE,ARCH,ZipFile,render,describe,
                             verified,manifest,metric,KEYS,table,earlier)
from itertools import product

BANDS={'all_manual':(0.,2.,457),'selected_173':(.75,2.,173),'excluded':(0.,.75,284)}
def compare_views(OUT=OUT,METHODS=METHODS):
    rec=read(OUT/'freeze.json')
    protocol=read(OUT/'protocol.json')
    assert all(sha(Path(__file__).with_name(k))==v for k,v in protocol['digests'].items())
    assert len(rec)==16 and list(METHODS)==protocol['modes'] and list(SEEDS)==protocol['seeds']
    hashes=read(D/'pairs/freeze.json')
    assert sha(D/'pairs/freeze.json')==protocol['pairs'] and sha(D/'variance.json')==protocol['variance']
    for key,h in rec.items():
        assert h['src']==hashes[key] and sha(OUT/(key+'.npz'))==h['sha']
    old=earlier()
    controls=read(BASE.parent/'freeze.json')
    data={};count=0
    for key in rec:
        assert sha(BASE/key/'fit.json')==controls[key]
        a=read(BASE/key/'fit.json')
        c,h=a['case'],a['held']
        if not h:continue
        assert h not in a['pair']
        P=np.asarray(a['cameras'][h],float)
        with np.load(OUT/(key+'.npz'),allow_pickle=False) as z:
            fields=np.stack([z[k] for k in METHODS],axis=1)
            assert fields.shape==(len(SEEDS),len(METHODS),7000,3) and np.isfinite(fields).all()
        stack=[];pred=None
        with ZipFile(ARCH/(c+'.zip')) as z:
            frames=manifest(z,c,h)
            peak=max(v[2] for v in frames.values())
            for j,v in sorted(frames.items()):
                m=verified(z,c,v)
                ref=describe(m)
                if pred is None:pred=[[describe(render(P,x,len(m))) for x in group] for group in fields]
                dist=cv.distanceTransform(m,cv.DIST_L2,cv.DIST_MASK_PRECISE)
                thin=(ref[1]&((dist-.5)*512./len(m)<=2.)).astype('u1')
                scores=np.stack([[metric(ref,thin,q,v[2]/peak) for q in group] for group in pred])
                if v[2]/peak>=.75:
                    assert np.allclose(old[key,j,'pair'],scores[0,0,:5],atol=1.e-10,rtol=0.,equal_nan=True)
                    count+=5
                stack.append(scores)
        data[c,h]=np.stack(stack)
        print('views',len(data),'checked',count,flush=True)
    assert count==865 and len(data)==15
    return data

def summary(data,METHODS=METHODS):
    out=[]
    flips=np.array(list(product([-1,1],repeat=5)),float)
    for group,(lo,hi,total) in BANDS.items():
        rows={}
        for (c,h),v in data.items():
            ratio=v[:,0,0,KEYS.index('relative_mask_area')]
            f=v[(ratio>=lo)&(ratio<hi)]
            assert len(f)>0
            rows[c,h]=f
        frame=np.concatenate(list(rows.values()))
        assert len(frame)==total
        cases=sorted(set(k[0] for k in rows))
        assert len(cases)==5
        a=np.stack([np.mean([np.nanmedian(v,axis=0) for k,v in rows.items() if k[0]==c],axis=0) for c in cases])
        for seed,values in list(zip(SEEDS,a.transpose(1,0,2,3)))+[('mean',a.mean(1))]:
            for i,method in enumerate(METHODS):
                row=dict(subset=group,method=method,seed=seed,frames=len(frame),studies=5,views=15,
                         thin_frames=int(np.isfinite(frame[:,0,0,2]).sum()))
                for j,k in enumerate(KEYS[:8]):
                    d=values[:,i,j]-values[:,0,j]
                    row[k]=float(values[:,i,j].mean())
                    row['delta_'+k]=float(d.mean())
                    row['wins_'+k]=int((d>1.e-10).sum())
                    row['loo_min_'+k]=float((d.sum()-d.max())/4)
                    row['sign_p_'+k]=float(np.mean(abs(flips@d)>=abs(d.sum())-1.e-10))
                out.append(row)
                if seed=='mean':print(group,method,*np.round([row[k] for k in ('dice','axis_f1','thin','delta_dice','wins_dice')],5),flush=True)
    return out

if __name__=='__main__':emit('scores.csv',summary(compare_views()))
