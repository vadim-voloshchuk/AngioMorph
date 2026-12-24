"""Fixed, retrospective held-view point audit, with no change to any fitted model.

Primary outcome: projected point within the manual mask or within two detector
pixels after normalisation to width 512. Secondary: inside the mask. Points
off the detector count as misses. Round projections by floor(uv + .5).
For a given pair, keep the same 7000 cube16_uniform points as the inspector,
their 2-input axial depth spans, and the arithmetic mean of both frozen network
scores. Feature quartiles are defined separately within each pair. A tie block
crossing a quartile receives fractional membership equal to rank overlap, so
no arbitrary raster ordering or independent point test enters these estimates.
The 4x4 cross-table is the product of those memberships. Suppress this table
and its adjusted contrasts if any cell has fewer than 30 weighted points in
any pair. Positive depth gain = rate(Q1) - rate(Q4), positive score gain =
rate(Q4) - rate(Q1). Adjusted gains average the four contrasts at equal weight
within the quartiles of the other feature.
The statistical unit is a study. Average over frames per pair and condition,
then equally over three paired rotations per study and over five studies, with
leave-one-study-out ranges and study sign counts. Subsets are all 457 manual
views, 173 at least 75% of peak labelled area within a series, and 284 others.
These are observed 2-D agreements, not estimates of 3-D error or disease.
The local input package and archives must remain private. Export aggregates only.
"""
import junction10 as j
from inspect10_data import decode,unpack
from junction10 import np,cv,Path,ZipFile,read,sha,check,immutable,hashlib,csv,argparse
from collections import defaultdict
from dataclasses import dataclass

ROOT=j.HOME/'out/ten/inspector'
GROUPS=(('all457',457),('visible173',173),('other284',284))
ENDPOINTS=('within2','inside')
K=7000
MIN_CELL=30
THRESHOLD=2.
NQ=4

def membership(u):
    v=np.asarray(u,dtype=float)
    check(v.ndim==1 and len(v)%NQ==0 and np.isfinite(v).all(),'Invalid feature array')
    _,inverse,count=np.unique(v,return_inverse=True,return_counts=True)
    lo=(np.cumsum(count)-count)[:,None]
    hi=lo+count[:,None]
    boundary=np.arange(5)*(len(v)//NQ)
    cross=np.maximum(0,np.minimum(hi,boundary[1:])-np.maximum(lo,boundary[:-1]))
    a=(cross/count[:,None])[inverse]
    check(np.allclose(a.sum(1),1) and np.allclose(a.sum(0),len(v)/4),'Quartile weights')
    return a

@dataclass(frozen=True)
class Features:
    case:str
    omitted:str
    n:int
    xy:np.ndarray
    weights:np.ndarray
    frame:int
    confirm:str

def prepare(obj,lock):
    p=j.CAMERAS/'pred'/obj['key']/'fit.json'
    check(sha(p)==lock[obj['key']],'Camera changed')
    meta=read(p)
    held=[v for v in obj['views'] if v['held']]
    if not held:
        check(not meta['held'],'Missing omitted view')
        return None
    check(len(held)==1,'Ambiguous held view')
    v=held[0]
    h=v['name']
    check(h==meta['held'] and h not in meta['pair'] and list(meta['pair'])==[x['name'] for x in obj['views'] if not x['held']],
          'Mismatched paired rotation')
    xyz=decode(obj['xyz'],(K,3)).astype(float)
    P=np.asarray(v['P'],float).reshape(3,4)
    check(np.array_equal(P,meta['cameras'][h]),'Changed held camera')
    xy=np.floor(j.project(P,xyz)+.5).astype('i4')
    depth=decode(obj['depth'],(K,))
    score=decode(obj['score'],(K,2)).astype(float).mean(1)
    check(depth.min()>=0 and score.min()>=0 and score.max()<=1,'Score or depth out of range')
    d,s=membership(depth),membership(score)
    joint=(d[:,:,None]*s[:,None,:]).reshape(K,-1)
    w=np.column_stack([np.ones(K),d,s,joint])
    check(np.allclose(joint.sum(1),1),'Joint weighting')
    return Features(meta['case'],h,int(v['n']),immutable(xy),immutable(w),int(v['frame']),v['mask'])

def hits(mask,xy,check_dilation=False):
    n=len(mask)
    ok=((xy>=0)&(xy<n)).all(1)
    x,y=xy[ok].T
    # Pixel-centre distance to any foreground pixel; no detector-size clipping.
    dist=cv.distanceTransform((~mask).astype('u1'),cv.DIST_L2,cv.DIST_MASK_PRECISE)
    out=np.zeros((len(xy),2),dtype=bool)
    out[ok,0]=dist[y,x].astype(float)*512./n<=THRESHOLD
    out[ok,1]=mask[y,x]
    check(np.all(out[:,1]<=out[:,0]),'Nested target disagreement')
    if check_dilation:
        radius=THRESHOLD*n/512.
        r=int(np.ceil(radius))
        xx,yy=np.ogrid[-r:r+1,-r:r+1]
        kernel=((xx*xx+yy*yy)<=radius**2).astype('u1')
        dilated=cv.dilate(mask.astype('u1'),kernel)>0
        check(np.array_equal(dilated[y,x],out[ok,0]),'Euclidean distance agreement')
    return out

def evaluate(feat,archives):
    case=feat.case
    den=feat.weights.sum(0)
    with ZipFile(archives/(case+'.zip')) as z:
        records=j.manual(z,case,feat.omitted)
        ids=sorted(records)
        check(feat.frame in records,'Missing inspector mask')
        area=np.array([records[t][2] for t in ids])
        high=4*area>=3*area.max()
        check(records[feat.frame][2]*4>=area.max()*3 and high.any() and (~high).any(),'Visibility partition')
        scores=[]
        for t in ids:
            label,digest,count=records[t]
            raw=z.read(case+'/'+label)
            check(hashlib.sha256(raw).hexdigest()==digest,'Mask integrity mismatch')
            m=cv.imdecode(np.frombuffer(raw,'u1'),cv.IMREAD_GRAYSCALE)>0
            check(m.shape==(feat.n,feat.n) and int(m.sum())==count,'Mask layout mismatch')
            if t==feat.frame:check(np.array_equal(m,unpack(feat.confirm,feat.n)),'Displayed mask mismatch')
            a=hits(m,feat.xy,True)
            values=np.divide(feat.weights.T@a,den[:,None],out=np.zeros((25,2)),where=den[:,None]>0)
            check(np.allclose(values[0],a.mean(0)),'All points aggregation')
            scores.append(values)
    arr=np.array(scores)
    means=np.stack([arr.mean(0),arr[high].mean(0),arr[~high].mean(0)])
    check(np.allclose(means[0],means[1]*high.mean()+means[2]*(~high).mean()),'Frame reduction')
    return means,np.asarray([len(ids),high.sum(),(~high).sum()])

def pooled(values):
    # Input shape is study x pair x subset x cell x endpoint.
    return values.mean(axis=1)

def aggregate(label,values,contrast=False):
    check(values.shape==(5,) and np.isfinite(values).all(),'Five-study summary')
    loo=(values.sum()-values)/4
    fields=dict(mean=float(values.mean()),loo_min=float(loo.min()),loo_max=float(loo.max()),
                study_wins=int((values>1.e-12).sum()) if contrast else '',
                study_losses=int((values<-1.e-12).sum()) if contrast else '')
    if not contrast:check(values.min()>=-1.e-10 and values.max()<=1.+1.e-10,'Rate range')
    return fields

def summarize(A,mass,counts):
    check(A.shape==(5,3,3,25,2) and mass.shape==(15,25),'Nested design')
    check(np.array_equal(counts,np.asarray([k for _,k in GROUPS])),'Manual frame totals')
    means=pooled(A)
    use_grid=mass[:,9:].min()>=MIN_CELL
    out=[]
    for g,(subset,n) in enumerate(GROUPS):
        for e,endpoint in enumerate(ENDPOINTS):
            v=means[:,g,:,e]
            table=v[:,9:].reshape(5,NQ,NQ)
            def row(kind,a,d='',s='',column=None,adjusted=False):
                unit=mass[:,column].min() if column is not None else mass[:,9:].min() if adjusted else K/NQ
                out.append(dict(subset=subset,endpoint=endpoint,metric=kind,depth_q=d,score_q=s,studies=5,
                         pairs=15,frames=n,points_per_pair=K,min_points=float(unit),
                         **aggregate(kind,a,'gain' in kind)))
            row('all',v[:,0],column=0)
            for i in range(4):
                row('depth',v[:,1+i],d=i+1,column=1+i)
                row('score',v[:,5+i],s=i+1,column=5+i)
            row('depth_gain',v[:,1]-v[:,4])
            row('score_gain',v[:,8]-v[:,5])
            if use_grid:
                for i,k in np.ndindex(4,4):
                    row('joint',table[:,i,k],d=i+1,s=k+1,column=9+i*4+k)
                row('depth_gain_adjusted',(table[:,0,:]-table[:,3,:]).mean(1),adjusted=True)
                row('score_gain_adjusted',(table[:,:,3]-table[:,:,0]).mean(1),adjusted=True)
    return out

def synthetic():
    m=membership(np.repeat([0.,.2,.7],[3,3,2]))
    check(np.allclose(m[0],[2/3,1/3,0.,0.]) and np.allclose(m[5],[0.,1/3,2/3,0.]),'Tied boundaries')
    check(np.allclose(membership(np.zeros(16)),.25),'Constant covariate')
    for n in (512,800):
        mask=np.zeros((n,n),bool);mask[20,20]=True
        t=np.array([[20,20],[22,20],[23,20],[22,22],[-1,20],[n,20]])
        obs=hits(mask,t,True)
        check(np.array_equal(obs[:,1],[1,0,0,0,0,0]),'Inside mask')
        check(np.array_equal(obs[:,0],[1,1,int(n==800),int(n==800),0,0]),'Radius or detector boundary')
    toy=np.zeros((5,3,3,25,2))
    toy[0,0,:,1,:]=1.
    toy[:,:,:,8,:]=.25
    mass=np.ones((15,25))*100
    groups=np.array([457,173,284])
    rows=summarize(toy,mass,groups)
    val=next(r for r in rows if r['metric']=='depth_gain')
    check(np.isclose(val['mean'],1/15.) and val['study_wins']==1 and val['loo_min']==0,'Study averaging')
    mass[0,9]=29.
    check(not any(r['metric']=='joint' for r in summarize(toy,mass,groups)),'Sparse grid')
    print('Synthetic depth, tie, visibility, grouping and sparse-cell tests passed',flush=True)

def main():
    parser=argparse.ArgumentParser(description='Local audit of the frozen inspector maps')
    parser.add_argument('--archives',type=Path,default=Path('../work/batch/archives'))
    parser.add_argument('--test',action='store_true')
    parser.add_argument('--protocol',action='store_true')
    args=parser.parse_args()
    if args.protocol:print(__doc__);return
    synthetic()
    if args.test:return
    p=ROOT/'data.json'
    fingerprint=sha(p)
    data=read(p)
    lock=read(j.CAMERAS/'freeze.json')
    check(len(data)==16 and {q['key'] for q in data}==set(lock),'Inspector incomplete')
    features=[v for obj in data if (v:=prepare(obj,lock)) is not None]
    check(len(features)==15 and len(set((a.case,a.omitted) for a in features))==15,'Distinct held projections')
    mass=np.asarray([a.weights.sum(axis=0) for a in features])
    print('Fixed all quartile memberships before scoring. Minimum joint cell size',round(mass[:,9:].min(),3),flush=True)
    groups=defaultdict(list)
    counts=np.zeros(3,dtype=int)
    for feat in features:
        values,n=evaluate(feat,args.archives)
        counts+=n
        groups[feat.case].append(values)
    check(len(groups)==5 and all(len(q)==3 for q in groups.values()),'Unbalanced design')
    stats=summarize(np.asarray(list(groups.values())),mass,counts)
    check(sha(p)==fingerprint,'Inspector changed during scoring')
    target=ROOT/'summary.csv'
    with target.with_suffix('.tmp').open('w',encoding='utf-8',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=stats[0].keys(),lineterminator='\n')
        writer.writeheader();writer.writerows(stats)
    target.with_suffix('.tmp').replace(target)
    print('Verified all independent projections, frames',counts.tolist(),'aggregate rows',len(stats),'peak MiB',j.peak())

if __name__=='__main__':main()
