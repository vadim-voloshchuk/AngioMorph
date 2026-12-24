"""Measure rasterised GLB silhouettes only after freezing all models.
Test whether coverage in the two source views predicts third-view foreground.
"""
from challenger import *
from mesh6 import DEST,reload_glb,render_mesh
import itertools
from scipy import ndimage as ndi

def main():
    frozen=read(DEST/'freeze.json');assert len(frozen)==16
    sel=objectives();data=[];scores=[];confidence=[]
    for i,q in enumerate(FOLDS[:-1]):
        k=K(q);base=DEST/k
        rec=frozen[k]
        for name,h in rec['files'].items():assert rot.sha(base/name)==h
        v,f,dx=reload_glb(base/'motion.glb')
        with np.load(base/'fields.npz',allow_pickle=False) as t:
            joint=t['support'][0];assert len(joint)==len(v)
        P=np.asarray(fold(q)['cameras'][q['held']])
        n=read(base/'cameras.json')['native_size']
        still=render_mesh(v,f,P,n)
        cache=[render_mesh(v+d,f,P,n) for d in dx]
        selected=[g for g in sel if g['key']==k]
        count=np.zeros(3);hits=np.zeros(3)
        with ZipFile(ARCH/(q['case']+'.zip')) as z:
            for g in selected:
                j=int(g['frame']);b=int(g['bin'])
                m=rot.mask(z,q['case'],q['held'],j);assert m.shape==(n,n)
                ref=rot.reference(m)
                x=de.project(P,v+dx[b])
                y=ndi.map_coordinates(m.astype('u1'),x.T[::-1],order=0,mode='constant',cval=0)>0
                for e,good in enumerate([joint<=4,(joint>4)&(joint<=8),joint>8]):
                    count[e]+=good.sum();hits[e]+=(y&good).sum()
                for label,pred in [('reference',still),('animated',cache[b]),('opposite',cache[(b+6)%12])]:
                    r=rot.compare(ref,pred,rot.axis(pred))
                    data.append(dict(**q,frame=j,method=label,**{j:r[j] for j in ('dice','axis_f1','axis_precision','coverage','thin')}))
        for idx in range(3):confidence.append(dict(**q,band=idx,total=int(count[idx]),hits=int(hits[idx]),rate=hits[idx]/max(1,count[idx])))
        print(i+1,rot.peak_mb(),flush=True)
    byfold=[];summary=[]
    assert len(data)==173*3
    for tag in ('reference','animated','opposite'):
        for q in FOLDS[:-1]:
            obs=[x for x in data if x['method']==tag and K(x)==K(q)]
            byfold.append(dict(**q,method=tag,**{j:np.nanmedian([r[j] for r in obs]) for j in ('dice','axis_f1','axis_precision','coverage','thin')}))
        curr=byfold[-15:]
        delta=np.array([v['dice']-s['dice'] for v,s in zip(curr,byfold[:15])]).reshape(5,3).mean(1)
        summary.append(dict(method=tag,**{j:np.mean([r[j] for r in curr]) for j in ('dice','axis_f1','axis_precision','coverage','thin')},
            delta=delta.mean(),better_cases=int(sum(delta>0)),min_loo=(delta.sum()-delta.max())/4))
    grouped=[]
    for idx,band in enumerate(('0-4','5-8','9-12')):
        obs=[r for r in confidence if r['band']==idx and r['total']]
        grouped.append(dict(band=band,folds=len(obs),mean_rate=np.mean([v['rate'] for v in obs]),
            min_rate=min(v['rate'] for v in obs),max_rate=max(v['rate'] for v in obs)))
    for k,g in [('frames',data),('folds',byfold),('summary',summary),('confidence',confidence),('bands',grouped)]:
        rot.writecsv(DEST/(k+'.csv'),g)
    print([(x['method'],round(x['dice'],6)) for x in summary],flush=True)

if __name__=='__main__':main()
