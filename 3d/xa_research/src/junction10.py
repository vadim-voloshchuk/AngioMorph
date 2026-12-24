"""Retrospective two-view 3-D junction test. No fitting to any omitted-view pixels.
Execute from the archive workspace's outputs folder. See the accompanying README.
"""
from pathlib import Path
import os,sys,hashlib,time,csv,json,itertools,io,argparse,ctypes
for key in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS','BLIS_NUM_THREADS'):
    os.environ[key]='1'
from dataclasses import dataclass
from zipfile import ZipFile
import numpy as np
from scipy import ndimage as ndi
from scipy.spatial import cKDTree
import cv2 as cv
from skimage.morphology import skeletonize
from cal6 import resection,project
from dc6_select import displacement,sample_weights
from strata8 import morton,stratify
cv.setNumThreads(1)
cv.ocl.setUseOpenCL(False)
HOME=Path(__file__).resolve().parents[1]
OUT=HOME/'out/ten/junction'
SOURCE=HOME/'out/six/pairs'
LAYOUT=HOME/'out/nine/compact_real'
CAMERAS=HOME.parent/'sync/out/check3d'
SEEDS=(37,61,101,173,257,347,433,571)
PERM=np.array(list(itertools.permutations(range(3))))
SUPPORT=('input_hull','input_largest','uniform_pps','cube16_uniform')
RADIUS=1.5
MAX_ANGLE=35.
MAX_GAP=3.
SHIFT=8.
MIN_SEP=22.
SAMPLES=np.linspace(1.,5.,9)
DIRECTIONS=np.stack([np.cos(np.arange(8)*np.pi/4),np.sin(np.arange(8)*np.pi/4)],1)
OFFSETS=np.vstack([np.zeros((1,2)),SHIFT*DIRECTIONS])
def check(cond,msg):
    if not cond: raise ValueError(msg)
def read(p):
    return json.loads(p.read_bytes())
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def immutable(a):
    a=np.ascontiguousarray(a)
    return np.frombuffer(a.tobytes(),dtype=a.dtype).reshape(a.shape)
def unit(q):
    return q/np.maximum(np.linalg.norm(q,axis=-1,keepdims=True),1.e-12)
def angle(dot):
    return np.rad2deg(np.arccos(np.clip(dot,-1.,1.)))
def separation(rays):
    return angle((rays*np.roll(rays,1,axis=-2)).sum(-1)).min(-1)
def peak():
    if os.name=='nt':
        a=(ctypes.c_size_t*10)();a[0]=ctypes.sizeof(a)
        if ctypes.windll.psapi.GetProcessMemoryInfo(ctypes.c_void_p(-1),ctypes.byref(a),a[0]):
            return int(a[2]/2**20)
    return None

@dataclass(frozen=True)
class Junctions:
    xy:np.ndarray
    degree:np.ndarray
    arms:np.ndarray
    widths:np.ndarray
    @property
    def minradius(self):return self.widths.min(axis=1)
    quality:np.ndarray
    @property
    def good(self):
        return (self.degree==3)&self.quality
    def __len__(self):return len(self.xy)

def junctions(mask):
    """Normalise lengths to a detector of width 512. No merging of 4-arm crossings."""
    s=skeletonize(np.ascontiguousarray(mask>0))
    n=len(s)
    scale=n/512.
    ring=np.pad(s,1)
    offsets=[(-1,-1),(-1,0),(-1,1),(0,1),(1,1),(1,0),(1,-1),(0,-1)]
    around=[ring[1+i:1+i+n,1+j:1+j+n][s] for i,j in offsets]
    changes=sum((v & ~around[j-1]).astype('u1') for j,v in enumerate(around))
    axes=np.argwhere(s)[:,::-1]
    core=axes[changes>=3]
    if len(core)>0:
        lookup=cKDTree(core)
        done=np.zeros(len(core),bool)
        centers=[]
        for i,p in enumerate(core):
            if done[i]:continue
            block=lookup.query_ball_point(p,2.*scale)
            block=[v for v in block if not done[v]]
            centers.append(np.mean(core[block],axis=0))
            done[block]=True
        centers=np.array(centers)
    else:centers=np.empty((0,2))
    t=cv.distanceTransform(mask.astype('u1'),cv.DIST_L2,cv.DIST_MASK_PRECISE)
    rays=np.zeros((len(centers),3,2))
    degree=np.zeros(len(centers),int)
    width=np.full((len(centers),3),np.inf)
    ok=np.zeros(len(centers),bool)
    for k,point in enumerate(centers):
        u,v=np.rint(point).astype(int);rad=round(8*scale)+1
        x0,y0=max(0,u-rad),max(0,v-rad)
        part=s[y0:v+rad+1,x0:u+rad+1]
        xy=np.indices(part.shape)[::-1].transpose(1,2,0)+[x0,y0]
        delta=(xy-point)/scale
        dist=np.linalg.norm(delta,axis=2)
        # Disjoint incident paths after removing a small junction neighbourhood.
        total,c=cv.connectedComponents((part&(dist>=2.)&(dist<=7.5)).astype('u1'),connectivity=8)
        directions=[];radii=[];confidence=[]
        for j in range(1,total):
            one=c==j
            if dist[one].min()>2.+1.45/scale or dist[one].max()<5.5:continue
            tip=one&(dist>=4.5)
            d=unit(delta[tip]).mean(0)
            directions.append(unit(d));confidence.append(np.linalg.norm(d))
            px,py=xy[tip].T
            radii.append(np.median((t[py,px]-.5)/scale))
        degree[k]=len(directions)
        if len(directions)==3:
            rays[k]=directions
            ok[k]=min(confidence)>=.90 and separation(rays[k])>=MIN_SEP
            width[k]=radii
    return Junctions(centers/scale,degree,rays,width,ok),axes.astype(float)/scale

def beam(P,pos,direction):
    # A detector line backprojects to a plane through the X-ray source.
    normal=np.stack([-direction[:,1],direction[:,0]],1)
    return unit(normal@(P[:2,:3])-(normal@pos)[:,None]*P[2,:3])
def screen(P,x,r):
    y=project(P,x[None,:])[0]
    delta=project(P,x[None,:]+5.*r)-y
    return y,unit(delta),np.linalg.norm(delta,axis=1)
def reconstruct(ms,Ps,full):
    views=[junctions(m)[0] for m in ms]
    a,b=views
    P,Q=Ps
    scale=len(ms[0])/512.
    idx=np.argwhere(a.good[:,None]&b.good[None,:])
    count=dict(centers=len(a)+len(b),three=int((a.degree==3).sum()+(b.degree==3).sum()),
               qualified=int(a.good.sum()+b.good.sum()),thin=int((a.good&(a.minradius<=2)).sum()+(b.good&(b.minradius<=2)).sum()),
               root_pairs=0,directional_pairs=0)
    if not len(idx):return [],count
    ij,ik=idx.T
    xyz,gap=resection(P,Q,a.xy[ij]*scale,b.xy[ik]*scale)
    resid=np.maximum(np.linalg.norm(project(P,xyz)/scale-a.xy[ij],axis=1),
                     np.linalg.norm(project(Q,xyz)/scale-b.xy[ik],axis=1))
    candidates=[]
    for i in np.flatnonzero(resid<=MAX_GAP):
        count['root_pairs']+=1
        j,k=idx[i]
        x=xyz[i]
        distance=full.query(x,workers=1)[0]
        if distance>RADIUS:continue
        n=beam(P,a.xy[j]*scale,a.arms[j])
        m=beam(Q,b.xy[k]*scale,b.arms[k])
        best=None
        for perm in PERM:
            raw=np.cross(n,m[perm])
            if np.linalg.norm(raw,axis=1).min()<.08:continue
            r=unit(raw)
            _,first,_=screen(P,x,r)
            r*=np.where((first*a.arms[j]).sum(1)>=0,1.,-1.)[:,None]
            if separation(r)<15.:continue
            err=0.;lens=[]
            for M,obs in ((P,a.arms[j]),(Q,b.arms[k][perm])):
                _,e,l=screen(M,x,r)
                err=max(err,float(angle((e*obs).sum(1)).max()))
                lens.append(l.min()/scale)
            if err>MAX_ANGLE or min(lens)<3.:continue
            dst=full.query(x+SAMPLES[None,:,None]*r[:,None,:],workers=1)[0]
            # One hypothesis per root pair. Prefer support of all three arms.
            cost=resid[i]/MAX_GAP+err/MAX_ANGLE+distance/RADIUS+np.minimum(dst.max(1),5.).mean()/RADIUS
            thin=np.maximum(a.widths[j],b.widths[k][perm])<=2.
            item=(cost,int(j),int(k),np.vstack([x,r]),thin.any(),resid[i],gap[i],err,*thin)
            if best is None or cost<best[0]:best=item
        if best is not None:candidates.append(best)
    count['directional_pairs']=len(candidates)
    used=[set(),set()]
    matched=[]
    for item in sorted(candidates,key=lambda v:v[0]):
        j,k=item[1:3]
        if j in used[0] or k in used[1]:continue
        used[0].add(j);used[1].add(k);matched.append(item)
    return matched,count

def coverage(tree,model):
    """Does the volume or cloud support a 5-unit neighbourhood of all three arms?"""
    x=model[:,0];r=model[:,1:]
    roots=tree.query(x,workers=1)[0]
    distances=tree.query(x[:,None,None,:]+SAMPLES[None,None,:,None]*r[:,:,None,:],workers=1)[0]
    fractions=(distances<=RADIUS).mean(2)
    arms=fractions>=2/3.
    return np.column_stack([roots<=RADIUS,arms.mean(1),(roots<=RADIUS)&arms.all(1),
                            roots,fractions.min(1),np.quantile(distances,.90,axis=(1,2)),arms])

@dataclass(frozen=True)
class Prediction:
    geometry:np.ndarray
    measurements:np.ndarray
    support:np.ndarray
    count:dict
    n:int

def inputs(key,h,manifest,var):
    p=SOURCE/(key+'.npz')
    check(sha(p)==h,'Locked source changed')
    with np.load(p,allow_pickle=False) as z:
        a,b=z['masks'],z['P']
        check(len(a)==len(b)==2 and a.dtype==np.bool_,'Two binary inputs required')
        cloud=z['xyz']
        keep=z['ismain']
        x=z['x']
        c=z['center']
        side=float(z['size'])
    offset=displacement(dict(x=x,P=b),var)
    # No held-view fields enter the generator, including its camera.
    main=cloud[keep].astype(float)
    lattice=np.rint((main-c)*(400./side)+199.5).astype('i')
    rank=morton(lattice)
    order=np.argsort(rank,kind='stable')
    ids,diag=stratify(order,rank,16,[np.ones(len(main))],seeds=SEEDS,k=7000)
    check(diag['capped_cell_maps']==0,'Unexpected quota cap')
    path=LAYOUT/p.name
    check(sha(path)==manifest['files'][key],'Layout file changed')
    with np.load(path,allow_pickle=False) as z:
        locked=z['pos'][:,0]
    baseline=[]
    for j,s in enumerate(SEEDS):
        reference=x+(main[ids[j,0]]+offset-x.astype(float)).astype('f')
        check(np.array_equal(locked[j],reference),'Pair-only layout mismatch')
        choice=sample_weights(np.arange(len(main)),np.ones(len(main)),s)
        baseline.append(x+(main[choice]+offset-x.astype(float)).astype('f'))
    del lattice,order,rank,ids
    full=cKDTree(cloud)
    items,count=reconstruct(a,b,full)
    model=np.array([v[3] for v in items]).reshape(-1,4,3)
    records=np.array([v[4:] for v in items]).reshape(-1,7)
    support=np.empty((4,len(SEEDS),len(items),9))
    support[0]=coverage(full,model) if items else 0
    del full
    if items:
        support[1]=coverage(cKDTree(main),model)
        for group,arr in enumerate((baseline,locked),2):
            for j,points in enumerate(arr):
                support[group,j]=coverage(cKDTree(points.astype(float)-offset),model)
    # Position for independent evaluation. Translation leaves arm vectors unchanged.
    model[:,0]+=offset
    return Prediction(immutable(model),immutable(records),immutable(support),count,len(a[0]))

def input_stage():
    protocol=read(LAYOUT/'protocol.json')
    frozen=read(LAYOUT/'freeze.json')
    check(sha(LAYOUT/'protocol.json')==frozen['protocol'] and protocol['source']==sha(SOURCE/'freeze.json') and
          protocol['variance']==sha(SOURCE.parent/'variance.json'),'Mismatched sources')
    check(frozen['methods'][0]=='cube16_uniform' and frozen['seeds']==list(SEEDS),'Wrong layout')
    variance=read(SOURCE.parent/'variance.json')
    pairs=read(SOURCE/'freeze.json')
    check(len(pairs)==16 and set(pairs)==set(frozen['files']),'Expected complete paired support')
    pred={k:inputs(k,h,frozen,variance[k]) for k,h in sorted(pairs.items())}
    check(all(not x.geometry.flags.writeable and not x.support.flags.writeable for x in pred.values()),'Mutable geometry')
    print('Locked layouts',len(pred)*len(SEEDS),'candidates',sum(len(x.geometry) for x in pred.values()),'peak',peak(),flush=True)
    return pred

def diagnostic(pred):
    for k in next(iter(pred.values())).count:
        print(k,sum(x.count[k] for x in pred.values()))
    s=np.concatenate([x.support for x in pred.values()],axis=2)
    if s.size:print('input coverage',np.round(s.mean((1,2)),4).tolist())
    print('thin',sum(int(p.measurements[:,0].sum()) for p in pred.values()))


@dataclass(frozen=True)
class Screen:
    center:np.ndarray
    arms:np.ndarray
    span:np.ndarray
    resolvable:np.ndarray
    thin:np.ndarray

def projection(pred,H):
    m=pred.geometry
    center=project(H,m[:,0])*(512./pred.n)
    tips=m[:,0,None,:]+5.*m[:,1:]
    vectors=project(H,tips.reshape(-1,3)).reshape(-1,3,2)*(512./pred.n)-center[:,None,:]
    span=np.linalg.norm(vectors,axis=2)
    arms=unit(vectors)
    resolvable=(span.min(1)>=3.)&(separation(arms)>=MIN_SEP)
    return Screen(*[immutable(a) for a in (center,arms,span,resolvable,pred.measurements[:,4:].astype(bool))])

def omit_stage(pred):
    manifest=read(CAMERAS/'freeze.json')
    result={}
    for key,p in pred.items():
        path=CAMERAS/'pred'/key/'fit.json'
        check(sha(path)==manifest[key],'Camera file changed')
        rec=read(path)
        case,held=rec['case'],rec['held']
        check(held not in list(rec['pair']) and set(rec['frames']['guarded'])==set(rec['pair']),
              'Non-disjoint source and evaluation')
        with np.load(SOURCE/(key+'.npz'),allow_pickle=False) as z:
            check(np.array_equal(z['P'],np.stack([rec['cameras'][v] for v in rec['pair']])),'Unexpected input camera')
        if not held:continue
        H=np.asarray(rec['cameras'][held],float)
        result[key]=(case,held,projection(p,H))
    check(len(result)==15 and len(set(v[0] for v in result.values()))==5,'Expected 15 independent projections')
    print('Locked camera projections',len(result),flush=True)
    return result

def one_to_one(qual,distance,index):
    # At most one eligible predicted node per nearest observed centre.
    out=np.zeros_like(qual)
    for k,row in enumerate(qual):
        take=np.flatnonzero(row)
        order=take[np.argsort(distance[k,take],kind='stable')]
        _,first=np.unique(index[k,order],return_index=True)
        out[k,order[first]]=True
    return out

SCORES=('axis3','root3','degree3','directions3','strict','strict_thin','strict8',
        'axis_distance','root_distance','trivalent_distance','angle_max')
def compare(pred,reference,axes):
    # Positive projection, eight fixed shifted projections and two angle-only controls.
    offsets=np.vstack([OFFSETS,np.zeros((2,2))])
    center=pred.center[None,:,:]+offsets[:,None,:]
    rays=np.broadcast_to(pred.arms,(len(offsets),*pred.arms.shape)).copy()
    for j,a in enumerate((np.pi/3,-np.pi/3),-2):
        rot=np.array([[np.cos(a),-np.sin(a)],[np.sin(a),np.cos(a)]])
        rays[j]=rays[j]@rot
    shape=center.shape[:2]
    def distance(points):
        if not len(points):return np.full(shape,np.inf),np.zeros(shape,int)
        return cKDTree(points).query(center,workers=1)
    axis,_=distance(axes)
    root,_=distance(reference.xy)
    dist,ix=distance(reference.xy[reference.good])
    if reference.good.any():
        arm=reference.arms[reference.good][ix]
        # All six directed arm assignments. Keep the one minimizing the worst error.
        cos=(rays[:,: ,None,:,:]*arm[:,:,PERM,:]).sum(-1).min(-1)
        assignment=PERM[np.argmax(cos,axis=2)]
        err=angle(cos.max(2))
        radii=np.take_along_axis(reference.widths[reference.good][ix],assignment,axis=2)
        same_thin=((radii<=2.)&pred.thin[None,:,:]).any(2)
    else:
        err=np.full(shape,np.inf)
        same_thin=np.zeros(shape,bool)
    directions=(err<=MAX_ANGLE)&pred.resolvable[None,:]
    strict=one_to_one(directions&(dist<=MAX_GAP),dist,ix)
    loose=one_to_one(directions&(dist<=8.),dist,ix)
    def distance_or_nan(d):return np.where(np.isfinite(d),d,np.nan)
    return np.stack([axis<=3.,root<=3.,dist<=3.,directions&(dist<=3.),strict,
                     strict&same_thin,loose,distance_or_nan(axis),distance_or_nan(root),
                     distance_or_nan(dist),np.where(dist<=3.,err,np.nan)],axis=-1)

def manual(z,c,h):
    raw=z.read(c+'/frames.csv')
    digests={}
    for line in z.read(c+'/SHA256SUMS').decode('utf-8-sig').splitlines():
        val,name=line.split('  ',1)
        check(name not in digests,'Duplicate archive entry')
        digests[name]=val
    check(hashlib.sha256(raw).hexdigest()==digests['frames.csv'],'Frame manifest mismatch')
    frames={}
    for r in csv.DictReader(io.StringIO(raw.decode('utf-8-sig'))):
        if r['view']!=h or r['annotation']!='manual':continue
        j=int(r['frame_index_0']);label=r['mask'];area=int(r['area_px'])
        check(j not in frames and int(r['dicom_frame_1'])==j+1 and label==f'{h}/masks/frame_{j:04d}.png' and area>0,
              'Invalid annotation entry')
        frames[j]=(label,digests[label],area)
    return frames

def held_stage(views,archives):
    output={}
    for key,(c,h,pred) in views.items():
        with ZipFile(archives/(c+'.zip')) as z:
            frames=manual(z,c,h)
            ids=np.array(sorted(frames))
            area=np.array([frames[j][2] for j in ids])
            chosen=area*4>=area.max()*3
            results=[]
            for j in ids:
                filename,digest,count=frames[j]
                buf=z.read(c+'/'+filename)
                check(hashlib.sha256(buf).hexdigest()==digest,'Image checksum mismatch')
                mask=cv.imdecode(np.frombuffer(buf,np.uint8),cv.IMREAD_GRAYSCALE)>0
                check(mask.ndim==2 and mask.shape[0]==mask.shape[1] and np.count_nonzero(mask)==count,
                      'Inconsistent image size or area')
                ref,axes=junctions(mask)
                results.append(compare(pred,ref,axes))
            output[key]=(ids,chosen,np.asarray(results))
    check(sum(len(a) for a,_,_ in output.values())==457 and sum(b.sum() for _,b,_ in output.values())==173,
          'Expected prespecified frame counts')
    return output

def write_csv(name,records):
    p=OUT/(name+'.csv')
    tmp=p.with_suffix('.tmp')
    with tmp.open('w',encoding='utf-8',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=records[0].keys(),lineterminator='\n')
        writer.writeheader()
        writer.writerows(records)
    tmp.replace(p)

def mean_or_blank(a):
    a=np.asarray(a,float);a=a[np.isfinite(a)]
    return float(a.mean()) if len(a) else ''

def input_summary(data):
    all_nodes=list(data.values())
    info=np.concatenate([p.measurements for p in all_nodes])
    support=np.concatenate([p.support for p in all_nodes],axis=2)
    thin=info[:,0]>0
    arms=info[:,4:]>0
    table=[]
    for group,mask in [('all',np.ones(len(info),bool)),('thin',thin),('other',~thin)]:
        for i,name in enumerate(SUPPORT):
            v=support[i][:,mask]
            w=v[:,:,6:]
            has=v[:,:,2]>0
            freq=has.mean(0)
            forstat=dict(group=group,method=name,pairs=len(data),nodes=int(mask.sum()),
                placements=1 if i<2 else len(SEEDS),thin_arms=int(arms[mask].sum()),
                root=float(v[:,:,0].mean()),arms=float(v[:,:,1].mean()),complete=float(has.mean()),
                stable=int((freq>=.5).sum()),always=int((freq==1.).sum()),never=int((freq==0.).sum()),
                root_distance_u=float(v[:,:,3].mean()),arm_p90_u=float(v[:,:,5].mean()),
                thin_arm_fraction=mean_or_blank(w[:,arms[mask]]),other_arm_fraction=mean_or_blank(w[:,~arms[mask]]))
            table.append(forstat)
    write_csv('support',table)
    counts={k:sum(item.count[k] for item in all_nodes) for k in all_nodes[0].count}
    counts.update(pairs=len(data),nodes=len(info),matched_thin=int(thin.sum()),
                  max_reprojection_mean_px=info[:,1].mean(),ray_gap_mean_u=info[:,2].mean(),
                  worst_angle_mean_deg=info[:,3].mean())
    write_csv('input',[counts])

def repeat_score(ids,v):
    # v: observation, perturbation, candidate, measure
    f=v[:,:,:,SCORES.index('strict')]>0
    run=np.zeros(f.shape[1:],int);longest=run.copy()
    for i,mask in enumerate(f):
        if i and ids[i]!=ids[i-1]+1:run.fill(0)
        run=np.where(mask,run+1,0)
        longest=np.maximum(longest,run)
    return dict(any=f.any(0),three=f.sum(0)>=3,three_consecutive=longest>=3,
                repeat=(f.sum(0)>=3)&(f.mean(0)>=.50))

def report(pred,views,result):
    input_summary(pred)
    groups=('all','thin','uniform_majority','cube_majority','cube_majority_thin')
    records=[]
    stability=[]
    for subset in ('all457','visible173'):
        for group in groups:
            pools=[[],[],[]]
            for key,(c,h,p) in views.items():
                m=pred[key]
                ids,chosen,raw=result[key]
                if subset=='visible173':ids=ids[chosen];raw=raw[chosen]
                cube=m.support[3,:,:,2].mean(0)>=.5
                other=m.support[2,:,:,2].mean(0)>=.5
                thin=m.measurements[:,0]>0
                include={'all':np.ones_like(thin),'thin':thin,'cube_majority':cube,
                         'uniform_majority':other,'cube_majority_thin':cube&thin}[group]
                count=include.sum()
                if not count:continue
                repeated=repeat_score(ids,raw)
                for pool,s in zip(pools,[slice(0,1),slice(1,9),slice(9,11)]):
                    v=raw[:,s][:,:,include,:]
                    stats={k:v[:,:,:,j].ravel() for j,k in enumerate(SCORES)}
                    stats.update({k:w[s][:,include].ravel() for k,w in repeated.items()})
                    stats['resolvable']=p.resolvable[include]
                    pool.append((c,len(ids),int(count),stats))
            for control,data in zip(('projected','shift8','rotate60'),pools):
                if not data:continue
                cases=sorted(set(r[0] for r in data))
                row=dict(subset=subset,group=group,control=control,studies=len(cases),pairs=len(data),
                         nodes=sum(v[2] for v in data),frames=sum(v[1] for v in data),positions=sum(v[1]*v[2] for v in data))
                for metric in data[0][-1]:
                    scores=np.concatenate([r[-1][metric] for r in data])
                    row[metric]=mean_or_blank(scores)
                records.append(row)
            for metric in ('root3','degree3','strict','strict8','three','repeat'):
                for j,ctrl in [(1,'shift8'),(2,'rotate60')]:
                    if not pools[0]:continue
                    delta=[];true=[];false=[]
                    for case in sorted(set(r[0] for r in pools[0])):
                        a,b=([r[3][metric].mean() for r in pool if r[0]==case] for pool in (pools[0],pools[j]))
                        true.append(np.mean(a));false.append(np.mean(b));delta.append(np.mean(a)-np.mean(b))
                    d=np.array(delta)
                    loo=(d.sum()-d)/(len(d)-1) if len(d)>1 else np.array([np.nan])
                    stability.append(dict(subset=subset,group=group,metric=metric,control=ctrl,studies=len(d),
                        projected=float(np.mean(true)),negative=float(np.mean(false)),delta=float(d.mean()),
                        study_wins=int((d>1.e-12).sum()),loo_min=float(loo.min()),loo_max=float(loo.max())))
    write_csv('summary',records)
    write_csv('sensitivity',stability)
    print('Verified held projections',len(views),'frames',sum(len(q[0]) for q in result.values()),'peak',peak())

def synthetic():
    # Pixel-space thought experiment: exact Y, crossed lines and a shifted junction.
    c=np.array([256.,256.])
    rays=unit(np.array([[0.,-1.],[1.,.75],[-1.,.75]]))
    def example(ray):
        img=np.zeros((512,512),'u1')
        for d in ray:
            cv.line(img,tuple(c.astype(int)),tuple(np.rint(c+42*d).astype(int)),1,3)
        return img>0
    y=example(rays)
    node,axis=junctions(y)
    check(node.good.sum()==1,'Synthetic trivalent count')
    cross,_=junctions(example(np.array([[1.,0.],[-1.,0.],[0.,1.],[0.,-1.]])))
    check(not cross.good.any() and (cross.degree==4).any(),'Crossing should be excluded')
    p=Screen(c[None],rays[None],np.full((1,3),5.),np.array([True]),np.ones((1,3),bool))
    v=compare(p,node,axis)
    check(v[0,0,SCORES.index('strict')]==1 and not v[1:,:,SCORES.index('strict')].any(),'Shift or angle control')
    check(not compare(p,cross,axis)[:,:,SCORES.index('strict')].any(),'Crossing rejection')
    repeated=repeat_score(np.array([1,2,4,5]),np.stack([v]*4))
    check(repeated['repeat'][0,0] and not repeated['three_consecutive'][0,0],'Frame gaps')
    angle0=np.deg2rad(28.)
    P=np.array([[720.,0.,256.],[0.,720.,256.],[0.,0.,1.]])
    views=[P@np.column_stack([np.array([[np.cos(a),0,np.sin(a)],[0,1.,0],[-np.sin(a),0,np.cos(a)]]),[0,0,500.]])
           for a in (-angle0,angle0)]
    model=unit(np.column_stack([rays,[.1,.2,-.25]]))
    masks=[example(screen(M,np.zeros(3),model)[1]) for M in views]
    grid=model[:,None,:]*np.arange(0.,6.,.2)[None,:,None]
    tree=cKDTree(grid.reshape(-1,3))
    selected,_=reconstruct(masks,views,tree)
    check(len(selected)==1 and np.linalg.norm(selected[0][3][0])<2.,'Projected Y reconstruction')
    exact=np.vstack([np.zeros((1,3)),model])[None]
    check(coverage(tree,exact)[0,2]==1 and coverage(cKDTree(grid[:-1].reshape(-1,3)),exact)[0,2]==0,
          'Arm removal')
    print('Synthetic checks passed',flush=True)

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archives',type=Path,default=Path('../work/batch/archives'))
    parser.add_argument('--test',action='store_true')
    parser.add_argument('--inputs',action='store_true')
    args=parser.parse_args()
    synthetic()
    if args.test:return
    pred=input_stage()
    diagnostic(pred)
    if args.inputs:return
    OUT.mkdir(exist_ok=True,parents=True)
    spec=dict(version=1,frame_sets=['all457','visible173'],fit='two input skeletons only',angle=MAX_ANGLE,
              support_radius_u=RADIUS,max_root_px=MAX_GAP,translation_control_px=SHIFT,rotation_control_deg=60.,
              placements=len(SEEDS),min_separation=MIN_SEP,rule='center within 3 normalized px, trivalent, directed triplet within 35 deg')
    config=OUT/'protocol.json'
    if config.exists():check(read(config)==spec,'Cannot overwrite a different protocol')
    else:config.write_text(json.dumps(spec,indent=2),encoding='utf8')
    views=omit_stage(pred)
    report(pred,views,held_stage(views,args.archives))
if __name__=='__main__':main()
