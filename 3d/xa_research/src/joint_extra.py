"""Use the same frozen initial traces. Only the order of optimization changes."""
import joint_local as run
from joint_local import np,load,save,ZipFile,mask,points,digest,DATA,FITS,ROOT,Path
from joint_warm import warm


def second():
    base=run.OUT
    lock=load(base/'freeze.json')['records']
    folder=base/'warm'
    folder.mkdir(exist_ok=True,parents=True)
    modes=['warm','profile_warm']
    records={}
    for key,prev in lock.items():
        cid,pair=key.split('_')
        f=load(FITS/key/'fit.json')
        with ZipFile(DATA/(cid+'.zip')) as z:
            ms=[mask(z,cid,k,f['frames']['guarded'][k]) for k in pair]
        targets=[points(m) for m in ms]
        filename=key+'.npz'
        assert digest(base/filename)==prev['sha']
        with np.load(base/filename,allow_pickle=False) as d:
            payload={}
            rec={}
            for name,src in zip(modes,['initial','profile']):
                seed=f['cameras'] if src=='initial' else load(ROOT/'calibration/out/align'/(key+'.json'))['modes']['shift']
                cams=[np.array(seed[k]) for k in pair]
                off=d[src+'_offsets']
                x=d[src]
                paths=[x[i:j] for i,j in zip(off,off[1:])]
                if paths:
                    q=warm(paths,cams,targets,len(ms[0])/512.)
                    payload[name]=q['xyz']
                    payload[name+'_shift']=q['shift']
                    rec[name]={k:q[k] for k in ('before','after','tau','rms','max')}
                else:
                    payload[name]=x
                    rec[name]=None
                payload[name+'_offsets']=off
        np.savez_compressed(folder/filename,**payload)
        records[key]=dict(training=rec,sha=digest(folder/filename))
    save(folder/'freeze.json',dict(records=records,code={p.name:digest(p) for p in Path(__file__).parent.glob('joint*.py')}))
    run.OUT=folder
    run.METHODS=modes
    rows=[r for k in records if k[:3]!=('C%02d'%3) for r in run.evaluate(k,records[k])]
    assert len(rows)==346
    summary={}
    for name in modes:
        group={}
        for metric in ('f1','f1_5','precision','recall'):
            vals=[np.median([r[metric] for r in rows if r['method']==name and r['pair']==key])
                  for key in records if key[:3]!=('C%02d'%3)]
            group[metric]=float(np.mean(vals))
        for m in ('before','after','rms'):
            group[m]=float(np.mean([r['training'][name][m] for r in records.values() if r['training'][name]]))
        summary[name]=group
    save(folder/'summary.json',summary)
    print(summary,'peak',run.peak())


if __name__=='__main__':
    second()
