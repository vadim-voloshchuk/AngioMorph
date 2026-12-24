"""All 457 manual frames, 12 cyclic offsets, frozen motion only. No parameter fitting."""
from cal6_visibility import np,cv,OUT,BASE,CYCLE,SRC,ARCH,ZipFile,read,sha,render,csvout,table,peak,time,gc,describe,compare,manifest,verified,ROOT
from collections import defaultdict
import hashlib,json
DEST=ROOT.parent/'seven'/'motion'
labels=('pair','bulk','rigid','local','full')
G=np.arange(128)/128.
def wrap(a):return (a+.5)%1.-.5
def phase(series):
    name=series+'.npz'
    with np.load(CYCLE.parent/'motion'/name,allow_pickle=False) as m,np.load(CYCLE.parent/'pulse'/name,allow_pickle=False) as p:
        assert np.max(abs(m['t']-p['t']))<1e-5
        a=np.unwrap((m['phase']-m['peak_phase'])*(2*np.pi))/(2*np.pi)
        other=p['u']
        u=a+.45*(other+np.mean(a-other)-a)
        w=np.sqrt(p['visibility']*np.maximum(.05,m['frame_quality']))
        flow=p['flow']
        signals=[]
        for t,h,ys in [(u,w,[m['energy']]),(.5*(u[1:]+u[:-1]),np.sqrt(w[1:]*w[:-1]),[*flow[:,:3].T,np.linalg.norm(flow[:,3:5],axis=1)])]:
            K=np.exp(-.5*(wrap(t[:,None]-G)/.055)**2)*h[:,None]
            for y in ys:
                x=(K.T@y)/(1.e-5+K.sum(0))
                signals.append((x-x.mean())/(np.std(x)+1.e-6))
        return u,np.stack(signals)
def clock(case,a,h):
    _,va=phase(case+'_'+a)
    u,vb=phase(case+'_'+h)
    curve=np.stack([(va*np.roll(vb,i,axis=1)).mean(1) for i in range(len(G))]).T
    corr=np.array([.40,.15,.19,.19,.07])@curve
    return (u+wrap(G[np.argmax(corr)]))%1.
def one(key,frozen,legacy):
    f=read(BASE/key/'fit.json')
    assert sha(BASE/key/'fit.json')==read(BASE.parent/'freeze.json')[key]
    c,h=f['case'],f['held']
    p=np.asarray(f['cameras'][h])
    phases=clock(c,f['pair'][0],h)
    bins=np.rint(phases*12).astype('i')%12
    path=SRC/key/'motion.npz';assert sha(path)==read(path.parent/'fit.json')['sha']
    with np.load(path,allow_pickle=False) as z:x=z['xyz']
    path=ROOT/frozen/(key+'.npz')
    assert sha(path)==read(path.parent/'freeze.json')[key]['sha']
    with np.load(path,allow_pickle=False) as z:frames={k:z[k] for k in labels}
    data=defaultdict(list)
    with ZipFile(ARCH/(c+'.zip')) as archive:
        records=manifest(archive,c,h);top=max(v[-1] for v in records.values())
        cache={}
        for j,r in sorted(records.items()):
            y=verified(archive,c,r)
            if not cache:
                for k,dx in frames.items():
                    poses=dx[:1] if k=='pair' else dx
                    imgs=[describe(render(p,x+d,len(y))) for d in poses]
                    cache[k]=imgs if k!='pair' else imgs*12
            ref=describe(y);density=float(r[2])/top
            high=density>=.75
            for k,imgs in cache.items():
                scores=compare(ref,imgs[bins[j]])
                if high:
                    old=legacy[key,j,k]
                    assert max(abs(scores[t]-float(old[t])) for t in ('dice','axis_f1','axis_precision','coverage'))<1.e-8
                else:assert (key,j,k) not in legacy
                size=cv.countNonZero(y)
                offsets=[2*cv.countNonZero(cv.bitwise_and(y,a[0]))/(cv.countNonZero(a[0])+size) for a in imgs]
                shifted=np.roll(offsets,-bins[j])
                assert abs(shifted[0]-scores['dice'])<1e-9
                points=np.asarray([*shifted,scores['axis_f1'],scores['axis_precision'],scores['coverage']])
                for name in ['all','selected' if high else 'excluded']:data[name,k].append(points)
    return c,{q:(len(v),np.median(v,axis=0)) for q,v in data.items()}
def main():
    DEST.mkdir(exist_ok=True,parents=True)
    records={};summary=[];t=time.monotonic()
    keys=[key for key in read(ROOT/'pairs/freeze.json') if read(BASE/key/'fit.json')['held']]
    assert len(keys)==15
    for run in ('body','body817'):
        prior={(r['case']+'_'+r['pair'],int(r['frame']),r['method']):r for r in table(ROOT/run/'frames.csv') if r['method'] in labels}
        assert len(prior)==173*len(labels)
        for i,k in enumerate(keys):
            records[run,k]=one(k,run,prior)
            print(run,i+1,peak(),round(time.monotonic()-t,1),flush=True);gc.collect()
    for group,total in [('selected',173),('excluded',284),('all',457)]:
        for run in ('body','body817','mean'):
            subs=['body','body817'] if run=='mean' else [run]
            ref=None
            for mode in labels:
                cases=defaultdict(list);count=0
                for k in keys:
                    a=[records[u,k][1][group,mode] for u in subs]
                    assert len(set(m for m,v in a))==1
                    count+=a[0][0]
                    cases[records[subs[0],k][0]].append(np.mean([v for m,v in a],axis=0))
                assert count==total and len(cases)==5 and all(len(v)==3 for v in cases.values())
                d=np.stack([np.mean(cases[key],axis=0) for key in sorted(cases)])
                if mode=='pair':ref=d
                diff=d[:,0]-ref[:,0]
                phase_gain=d[:,0]-d[:,1:12].mean(1)
                m=d.mean(0)
                summary.append(dict(group=group,frames=count,run=run,method=mode,dice=m[0],axis_f1=m[12],
                    axis_precision=m[13],coverage=m[14],gain=diff.mean(),wins=int((diff>1.e-9).sum()),
                    min_loo=(diff.sum()-diff.max())/4,opposite=m[6],phase_gain=phase_gain.mean(),
                    phase_wins=int((phase_gain>1.e-9).sum())))
    csvout(DEST/'summary.csv',summary)
    for row in summary:
        if row['run']=='mean':print(row['group'],row['method'],round(row['gain'],6),row['wins'],round(row['phase_gain'],6))
if __name__=='__main__':main()
