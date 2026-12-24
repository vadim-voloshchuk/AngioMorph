"""Post-hoc phase substitution on the fixed matched sample, no re-fitting."""
from arrival10 import (np,cv,OUT,BASE,CYCLE,ARCH,ZipFile,read,sha,render,table,csvout,
                       ml,clock,manifest,verified,matching,pooled,add,plan)


def main():
    assert read(OUT/'protocol.json')==plan()
    observations=[]
    records=read(ml.OUT/'freeze.json')
    for key,entry in records.items():
        p=BASE/key/'fit.json'
        assert sha(p)==read(BASE.parent/'freeze.json')[key]
        meta=read(p)
        c,h=meta['case'],meta['held']
        if not h:continue
        P=np.asarray(meta['cameras'][h])
        phases=np.rint(clock(c,meta['pair'][0],h)*12).astype('i')%12
        with ZipFile(ARCH/(c+'.zip')) as archive:
            rows=manifest(archive,c,h)
            ids=np.array(sorted(rows))
            area=np.array([rows[i][2] for i in ids],float)
            area/=area.max()
            stage=np.sign(ids-ids[np.argmax(area)])
            stage[area==1]=0
            bins=phases[ids]
            pairs=matching(area,stage,bins,0.,.75,.05,6)
            if not len(pairs):continue
            early,late=pairs.T
            raw={i:verified(archive,c,rows[ids[i]]) for i in pairs.ravel()}
        # For each of the same matched frames evaluate every source phase.
        vals=np.zeros((len(ids),12))
        size=next(iter(raw.values())).shape[0]
        def dsc(a,b):
            return 2*cv.countNonZero(cv.bitwise_and(a,b))/(cv.countNonZero(a)+cv.countNonZero(b))
        for seed,tag in [(37,''),(61,'61')]:
            p=ml.artifact(key,seed)
            assert sha(p)==entry['sha'+tag]
            with np.load(p,allow_pickle=False) as data:
                x=data['xyz']
                st=render(P,x,size)
                base={i:dsc(st,mask) for i,mask in raw.items()}
                for suffix in ('','817'):
                    for j,v in enumerate(data['full'+suffix]):
                        pred=render(P,x+v,size)
                        for i,mask in raw.items():
                            vals[i,j]+=.25*(dsc(pred,mask)-base[i])
        aa=vals[early,bins[early]];ab=vals[early,bins[late]]
        ba=vals[late,bins[early]];bb=vals[late,bins[late]]
        observed=bb-aa
        same_phase=.5*((ba-aa)+(bb-ab))
        phase=.5*((bb-ba)+(ab-aa))
        assert np.allclose(observed,same_phase+phase)
        uniform=(vals[late]-vals[early]).mean(1)
        result=np.stack([observed,same_phase,phase,ba-ab,uniform],1)
        observations.append((c,result))
    a=pooled([(c,x.mean(0)) for c,x in observations])
    assert len(a)>1
    main_row=next(v for v in table(OUT/'matched.csv') if v['match']=='weak05' and v['method']=='full')
    assert int(main_row['pairs'])==sum(len(x) for c,x in observations)
    assert np.isclose(a[:,0].mean(),float(main_row['change']),atol=1.e-10,rtol=0.)
    out=[]
    for k,m in enumerate(['observed','fixed_phase','phase_term','swapped','uniform_12']):
        row=dict(contrast=m,pairs=int(main_row["pairs"]),views=len(observations),studies=len(a))
        add(row,'dice',a[:,k])
        out.append(row)
        print(m,a[:,k].mean(),row['drop_min_dice'],row['drop_max_dice'],row['positive_dice'])
    csvout(OUT/'phase_swap.csv',out)


if __name__=='__main__':main()

