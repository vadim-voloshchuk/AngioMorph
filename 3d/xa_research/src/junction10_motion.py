"""Frozen cine motion at previously defined three-arm junctions, CPU only."""
import junction10 as j
from junction10 import (np,cv,Path,ZipFile,read,sha,check,immutable,ctypes,csv,
                        cKDTree,hashlib,argparse,json)
from collections import defaultdict
from dataclasses import replace
from scipy.sparse import csr_matrix
MOTION=j.HOME/'out/eight/motion_local'
OUT=j.HOME/'out/ten/junction_motion'
GROUPS=('all','thin','cube_majority','cube_majority_thin')
CONTROLS={'projected':slice(0,1),'shift8':slice(1,9),'rotate60':slice(9,11)}
METHODS=('static','full_clock','full_opposite','center_clock','center_opposite')
SUBSETS=('all457','visible173')
CONTROL_METRICS=('axis3','root3','degree3','strict','strict8','root_distance','trivalent_distance','three')
def kernel(dst,old):
    # Same frozen 8-neighbour rule as motion8_detail.kernel, applied only to existing landmarks.
    d,idx=cKDTree(old).query(dst,k=8,workers=1)
    w=1/(d*d+.5)
    w/=w.sum(1,keepdims=True)
    w*=np.exp(-.5*(d[:,:1]/8)**2)
    return csr_matrix((w.ravel(),idx.ravel(),np.arange(0,8*(len(dst)+1),8)),shape=(len(dst),len(old)))

def transfer(geometry,xyz,field):
    # Root and endpoints are fixed. No refit; sample the field at these four positions.
    pt=geometry.copy()
    pt[:,1:]=geometry[:,0,None]+5.*geometry[:,1:]
    W=kernel(pt.reshape(-1,3),xyz)
    m=field.transpose(1,0,2).reshape(len(xyz),36)
    local=(W@m).reshape(len(geometry),4,12,3).transpose(2,0,1,3)
    global_mean=field.mean(axis=1,dtype=float)[:,None,None,:]
    check(abs(field.mean(0)).max()<2.e-5,'Unexpected temporal bias')
    result=[]
    for dx in (local,global_mean):
        new=pt[None]+dx
        new[:,:,1:]=(new[:,:,1:]-new[:,:,0,None])/5.
        check(np.isfinite(new).all(),'Invalid transfer')
        result.append(immutable(new))
    return result

def freeze(pred):
    meta=read(MOTION/'protocol.json')
    check(meta['model']=='cube16_uniform' and meta['seeds']==[37,61] and meta['runs']==['body','body817'],
          'Unexpected frozen motion protocol')
    lock=read(MOTION/'freeze.json')
    check(set(lock)==set(pred),'Mismatched motion folds')
    layout=read(j.LAYOUT/'freeze.json')
    prior=read(MOTION.parent/'source_motion/freeze.json')
    check(sha(MOTION.parent/'source_motion/freeze.json')==meta['source'],'Motion source mismatch')
    moved={}
    for key,p in pred.items():
        check(prior[key]['hash']==lock[key]['motion'],'Motion fingerprint mismatch')
        path=j.LAYOUT/(key+'.npz')
        check(sha(path)==layout['files'][key],'Layout checksum mismatch')
        with np.load(path,allow_pickle=False) as z:base=z['pos'][:2,0]
        modes=[[],[]]
        for idx,tag in enumerate(('','61')):
            f=MOTION/tag/path.name
            check(sha(f)==lock[key]['sha'+tag],'Motion checksum mismatch')
            with np.load(f,allow_pickle=False) as z:
                hashes={k:hashlib.sha256(memoryview(np.ascontiguousarray(z[k]))).hexdigest() for k in z.files}
                check(hashes==lock[key]['content'+tag],'Motion array fingerprint mismatch')
                check(np.array_equal(z['xyz'],base[idx]) and np.array_equal(z['phase'],np.arange(12)/12.),
                      'Layout or phase mismatch')
                for name in ('full','full817'):
                    field=z[name]
                    check(field.shape==(12,7000,3),'Unexpected deformation shape')
                    for dest,t in zip(modes,transfer(p.geometry,base[idx],field)):
                        dest.append(t)
        moved[key]=tuple(immutable(np.stack(q)) for q in modes)
    print('Locked combinations',len(moved)*4,'peak',j.peak(),flush=True)
    return moved

def screens(pred,moved):
    views=j.omit_stage(pred)
    output={}
    for key,(case,h,ref) in views.items():
        path=j.CAMERAS/'pred'/key/'fit.json'
        check(sha(path)==read(j.CAMERAS/'freeze.json')[key],'Changed camera file')
        rec=read(path)
        H=np.asarray(rec['cameras'][h],float)
        blocks=[]
        for mode in moved[key]:
            check(not mode.flags.writeable,'Unexpected motion mutation')
            blocks.append(tuple(tuple(j.projection(replace(pred[key],geometry=g),H) for g in traj) for traj in mode))
        output[key]=(case,rec['pair'][0],h,ref,tuple(blocks))
    print('Fixed 12 phases before observing any omitted cine times',flush=True)
    return output

def clocks(views):
    # Only for evaluation. This function sees the target cine-derived timing, not its masks.
    from seven_motion import clock
    return {k:immutable(np.rint(clock(c,first,h)*12).astype('i')%12) for k,(c,first,h,_,_) in views.items()}

def analyze(archives,view,bins):
    c,_,h,base,blocks=view
    complete=[]
    with ZipFile(archives/(c+'.zip')) as z:
        records=j.manual(z,c,h)
        ids=np.array(sorted(records))
        area=np.array([records[i][2] for i in ids])
        for i in ids:
            label,checksum,expected=records[i]
            buf=z.read(c+'/'+label)
            check(hashlib.sha256(buf).hexdigest()==checksum,'Image checksum mismatch')
            mask=cv.imdecode(np.frombuffer(buf,np.uint8),cv.IMREAD_GRAYSCALE)>0
            check(mask.sum()==expected and len(mask)==mask.shape[-1],'Inconsistent mask')
            refs=j.junctions(mask)
            frames=[base]
            for group in blocks:
                for offset in (0,6):
                    frames.extend(row[(bins[i]+offset)%12] for row in group)
            complete.append(np.stack([j.compare(y,*refs) for y in frames]))
    return ids,area*4>=area.max()*3,np.stack(complete)

def pack(pool,case,v,ids,nodes):
    # observations, layout/run, negative-control direction, node, metric
    x=v.reshape(len(ids),-1,nodes,len(j.SCORES))
    values={k:x[:,:,:,n] for n,k in enumerate(j.SCORES)}
    values.update(j.repeat_score(ids,x))
    sums={k:(float(np.nansum(a)),int(np.isfinite(a).sum())) for k,a in values.items()}
    pool.append((case,nodes,len(ids),sums))

def collapse(bins,key,pred,views,clocks,archives):
    case=views[key][0]
    ids,chosen,raw=analyze(archives,views[key],clocks[key])
    check(raw.shape[1:3]==(17,11),'Model bank mismatch')
    m=pred[key]
    cube=m.support[3,:,:,2].mean(0)>=.5
    thin=m.measurements[:,0]>0
    for subset,selection in zip(SUBSETS,[np.ones_like(chosen),chosen]):
        v=raw[selection]
        for group,mask in zip(GROUPS,[np.ones_like(thin),thin,cube,thin&cube]):
            n=int(mask.sum())
            if not n:continue
            u=v[:,:,:,mask]
            for q,name in enumerate(METHODS):
                part=slice(0,1) if not q else slice(1+4*(q-1),1+4*q)
                for ctrl,sl in CONTROLS.items():
                    pack(bins[(subset,group,name,ctrl)],case,u[:,part,sl],ids[selection],n)

def table(rows,name):
    f=OUT/(name+'.csv')
    with f.open('w',newline='',encoding='utf-8') as stream:
        writer=csv.DictWriter(stream,fieldnames=rows[0].keys(),lineterminator='\n')
        writer.writeheader();writer.writerows(rows)

def stats(pools):
    with (j.OUT/'summary.csv').open(encoding='utf8') as f:
        baseline={(row['subset'],row['group'],row['control']):row for row in csv.DictReader(f)}
    agg={};bycase={}
    for spec,items in pools.items():
        subset,group,name,ctrl=spec
        cases=sorted(set(r[0] for r in items))
        record=dict(subset=subset,group=group,method=name,control=ctrl,studies=len(cases),pairs=len(items),
                    nodes=sum(v[1] for v in items),frames=sum(v[2] for v in items),
                    positions=sum(v[1]*v[2] for v in items),runs=1 if name=='static' else 4)
        bycase[spec]={}
        for metric in items[0][3]:
            nums=[v[3][metric] for v in items]
            cnt=sum(n for _,n in nums)
            record[metric]=sum(x for x,_ in nums)/cnt if cnt else ''
            if metric in CONTROL_METRICS:
                bycase[spec][metric]=np.array([np.mean([s/n for (c,_,_,_),(s,n) in zip(items,nums) if c==case and n])
                                               for case in cases])
        if name=='static':
            old=baseline[(subset,group,ctrl)]
            for k,v in record.items():
                if k not in ('method','runs','subset','group','control'):
                    check((v=='' and old[k]=='') or abs(float(old[k])-float(v))<1.e-10,'Static replay mismatch')
        agg[spec]=record
    table(list(agg.values()),'summary')
    pairs=[('full_clock','static'),('full_clock','full_opposite'),('full_clock','center_clock'),
           ('center_clock','center_opposite'),('center_clock','static')]
    compare=[]
    for sub in SUBSETS:
        for group in GROUPS:
            tests=[(a,b,'projected') for a,b in pairs]
            tests+=[(name,name,ctrl) for name in METHODS for ctrl in ('shift8','rotate60')]
            for a,b,ctrl in tests:
                for metric in CONTROL_METRICS:
                    true=bycase[sub,group,a,'projected'][metric]
                    null=bycase[sub,group,b,ctrl][metric]
                    d=true-null
                    loo=(d.sum()-d)/(len(d)-1)
                    sign=-1. if metric.endswith('distance') else 1.
                    compare.append(dict(subset=sub,group=group,method=a,reference=b,reference_control=ctrl,
                                        metric=metric,studies=len(d),value=true.mean(),baseline=null.mean(),
                                        delta=d.mean(),study_wins=int((sign*d>1.e-12).sum()),
                                        loo_min=loo.min(),loo_max=loo.max()))
    table(compare,'sensitivity')

def test():
    j.synthetic()
    rng=np.random.default_rng(2027)
    points=rng.normal(size=(64,3))
    model=np.array([[[0.,0.,0.],[1,0,0],[0,1,0],[0,0,1]]])
    field=np.sin(np.arange(12)*np.pi/6)[:,None,None]*np.ones((1,64,3))
    local,bulk=transfer(model,points,field)
    check(np.allclose(bulk[:,0,0],field[:,0]) and np.allclose(bulk[:,0,1:],model[:,1:]),'Translation')
    check(np.allclose(local[:6]+local[6:],2*model) and not local.flags.writeable,'Phase reversal')
    check(np.allclose(local[:,:,0].mean(0),model[:,0]),'Motion centering')
    print('Synthetic motion checks passed',flush=True)

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archives',type=Path,default=Path('../work/batch/archives'))
    parser.add_argument('--test',action='store_true')
    args=parser.parse_args()
    test()
    if args.test:return
    OUT.mkdir(exist_ok=True,parents=True)
    pred=j.input_stage()
    moved=freeze(pred)
    views=screens(pred,moved)
    phases=clocks(views)
    bins=defaultdict(list)
    for k in views:
        collapse(bins,k,pred,views,phases,args.archives)
    stats(bins)
    print('Checked 15 held projections, 457 and 173 frames, static replay passed. Peak MiB',j.peak())
if __name__=='__main__':main()
