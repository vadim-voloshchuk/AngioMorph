"""CPU-only repeatability of paired 60-cube scores. No held data, no training or selection."""
from pathlib import Path
import os, argparse, csv, hashlib, json, time, re
for name in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','BLIS_NUM_THREADS'):
    os.environ[name]='1'
import numpy as np
from scipy import ndimage as ndi

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'out/eight/diff_repeat'
PAIR=ROOT/'out/six/pairs'
SEVEN=ROOT/'out/seven'
SEEDS=('31','129')
MODELS=('diff','unet')
LEVELS=(('direct',.995,5),('wide',.99,10))
ADJ=np.ones((3,3,3),dtype='u1')
AXIS=np.array([1.,-1.,1.])
NPOINT=7000

def check(ok,why):
    if not ok: raise RuntimeError(why)
def digest(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def read(p):
    return json.loads(p.read_bytes())

def score_metrics(a,b):
    x=a.astype('f8').ravel()
    y=b.astype('f8').ravel()
    mae=np.abs(x-y).mean()
    x-=x.mean()
    y-=y.mean()
    norm=np.sqrt((x@x)*(y@y))
    return dict(mae=mae,pearson=np.clip((x@y)/norm,-1,1) if norm>0 else np.nan)

def dice(a,b):
    total=a.sum()+b.sum()
    return 2.*(a&b).sum()/total if total else np.nan

def detect(a,q,k):
    raw=a>np.quantile(a,q)
    votes=ndi.convolve(raw.astype('u1'),ADJ,mode='constant')-raw
    return raw,raw&(votes>=k)

def parts(a,b):
    # A strictly greater than 1/2 IoU match is necessarily unique in both directions.
    A,na=ndi.label(a,structure=ADJ)
    B,nb=ndi.label(b,structure=ADJ)
    sa=np.bincount(A.ravel(),minlength=na+1)
    sb=np.bincount(B.ravel(),minlength=nb+1)
    inter=a&b
    u,v=np.unique(A[inter].astype('i8')*(nb+1)+B[inter],return_counts=True)
    i,j=np.divmod(u,nb+1)
    good=(3*v>sa[i]+sb[j])
    nm=int(good.sum())
    check(nm==len(np.unique(i[good]))==len(np.unique(j[good])),'Component matching error')
    n=int(a.sum()+b.sum())
    ni=int(inter.sum())
    if na and nb:
        largest=dice(A==1+sa[1:].argmax(),B==1+sb[1:].argmax())
    else:largest=0. if n else np.nan
    return dict(voxels_mean=.5*n,intersection_voxels=ni,union_voxels=n-ni,
                dice=dice(a,b),jaccard=ni/(n-ni) if n else np.nan,
                components_mean=.5*(na+nb),components_abs_diff=abs(na-nb),
                matched_components=nm,component_f1=2*nm/(na+nb) if na+nb else np.nan,
                matched_fraction=(sa[i[good]].sum()+sb[j[good]].sum())/n if n else np.nan,
                largest_dice=largest,empty_pair=int(not (na and nb)))

def support(score,xyz,center,size):
    # Same registered support, coordinates and interpolation as xra6_fit.coords
    # and xra7_fit.fieldweights. Retain the float32 reduction used upstream.
    p=np.empty(len(xyz),dtype=score.dtype)
    for start in range(0,len(xyz),32768):
        end=min(start+32768,len(xyz))
        grid=60*((xyz[start:end].astype(float)-center)*AXIS/size+.5)-.5
        p[start:end]=ndi.map_coordinates(score,grid.T,order=1,mode='grid-constant')
    return p

def weights(p):
    w=.14+.86*np.minimum(4,p/max(1e-8,p.mean()))
    return np.clip(w/w.mean(),.05,6)
def density(w):
    return w.astype(float)/w.sum(dtype=float)
def weight_metrics(wa,wb):
    a,b=density(wa),density(wb)
    uniform=1./len(a)
    return dict(overlap=np.minimum(a,b).sum(),tv=.5*np.abs(a-b).sum(),
                uniform_overlap=.5*(np.minimum(a,uniform).sum()+np.minimum(b,uniform).sum()),
                ess_fraction=.5/len(a)*(1/(a@a)+1/(b@b)),
                pearson=score_metrics(wa,wb)['pearson'])
def draw(w,seed):
    # For offline consistency checks only. These points never enter repeatability measures.
    c=np.cumsum(w,dtype=float)
    check(c[-1]/NPOINT>w.max(),'Inclusion weight saturation')
    return np.searchsorted(c,(np.arange(NPOINT)+np.random.default_rng(seed).random())*(c[-1]/NPOINT))
def replay_mask(m,center,width,seed):
    cells=np.argwhere(m)
    check(len(cells)>0,'Frozen direct support unexpectedly empty')
    rng=np.random.default_rng(seed)
    selected=np.floor((np.arange(NPOINT)+rng.random())*(len(cells)/NPOINT)).astype(int)
    index=cells[selected]+rng.uniform(-.5,.5,(NPOINT,3))
    return center+AXIS*((index+.5)/60-.5)*width

def evaluate(a,b,xyz,center,size,verify=None):
    vals=[support(s,xyz,center,size) for s in (a,b)]
    w=list(map(weights,vals))
    result=dict(grid=score_metrics(a,b),on_support=score_metrics(*vals),weights=weight_metrics(*w))
    result['grid']['identical']=int(np.array_equal(a,b))
    for label,q,k in LEVELS:
        aa,ma=detect(a,q,k)
        bb,mb=detect(b,q,k)
        result[label]=dict(raw_dice=dice(aa,bb),**parts(ma,mb))
        if verify:
            for j,m in enumerate((ma,mb)):
                verify(j,label,replay_mask(m,center,size,int(SEEDS[j])))
    if verify:
        for j,t in enumerate(w):
            verify(j,'weighted',xyz[draw(t,int(SEEDS[j]))].astype(float))
    return result

def log_status(log):
    if not log.is_file():return False
    data=log.read_bytes()
    text=data.decode('utf-8',errors='ignore').replace('\x00','')
    pattern=r'\b[A-Z][A-Za-z0-9_]*(?:Exception|Error):|Traceback \(most recent call last\)|\b(?:Runtime|Assertion|Value|FileNotFound|Key|Type|FloatingPoint|Memory|OS|CUDA|OutOfMemory|Import|ModuleNotFound|Attribute)Error\b|CUDA error|out of memory|Segmentation fault|fatal python error|^\s*FAILED\b|keyboardinterrupt'
    check(not re.search(pattern,text,re.I|re.M),'Failure marker in diffusion log')
    return bool(text.strip())
def ready():
    return (log_status(ROOT/'log/re7diff.log') and
            all((SEVEN/(name+s)/'freeze.json').is_file() for name in MODELS for s in SEEDS))

def locks(pairs):
    check(len(pairs)==16,'Expected 16 locked inputs')
    frozen={}
    for name in MODELS:
        protocol=read(SEVEN/name/'protocol.json')
        check(protocol['pair_sha']==digest(PAIR/'freeze.json') and
              protocol['seeds']==list(map(int,SEEDS)) and protocol['name']==name,'Input protocol mismatch')
        lock=[read(SEVEN/(name+s)/'freeze.json') for s in SEEDS]
        check(all(set(v)==set(pairs) for v in lock),'Different input sets')
        for key in pairs:
            check(Path(key).name==key and not key.startswith('.'),'Invalid input label')
            record=read(SEVEN/name/(key+'.json'))
            check(all(record[s]==lock[j][key] for j,s in enumerate(SEEDS)),'Missing or inconsistent record')
        frozen[name]=lock
    return frozen

def compare_one(name,key,records,xyz,center,width,x):
    with np.load(SEVEN/name/(key+'.npz'),allow_pickle=False) as fields:
        check(set(fields.files)==set(SEEDS),'Expected exactly two 3D score fields')
        maps=[fields[s] for s in SEEDS]
    for a in maps:
        check(a.shape==(60,60,60) and a.dtype==np.float32 and np.isfinite(a).all() and
              a.min()>=0 and a.max()<=1,'Invalid scores')
    if name=='unet':
        check(np.array_equal(*maps),'Expected one reused deterministic score map')
    paths=[SEVEN/(name+s)/(key+'.npz') for s in SEEDS]
    check(records[0][key]['d']==records[1][key]['d'],'Offset mismatch')
    for j,path in enumerate(paths):
        check(digest(path)==records[j][key]['sha'],'Frozen output mismatch')
    def verify(j,label,points):
        with np.load(paths[j],allow_pickle=False) as f:
            found=f[label][0]
        expected=(points+np.asarray(records[j][key]['d'])-x).astype('f')
        check(np.array_equal(found,expected),'Map-to-frozen-field consistency failed for '+label)
    return evaluate(*maps,xyz,center,width,verify)

def run():
    check(ready(),'Wait for both seed runs, both controls and a clean log')
    pairs=read(PAIR/'freeze.json')
    frozen=locks(pairs)
    values={name:[] for name in MODELS}
    for key,h in pairs.items():
        p=PAIR/(key+'.npz')
        check(digest(p)==h,'Frozen support mismatch')
        with np.load(p,allow_pickle=False) as z:
            xyz=z['xyz'][z['ismain']]
            center=z['center']
            width=float(z['size'])
            x=z['x'].astype(float)
        for name in MODELS:
            values[name].append(compare_one(name,key,frozen[name],xyz,center,width,x))
        del xyz
    rows=[]
    for name,blocks in values.items():
        for region,stats in blocks[0].items():
            for metric in stats:
                data=np.asarray([b[region][metric] for b in blocks],float)
                valid=data[np.isfinite(data)]
                row=dict(model=name,region=region,metric=metric,pairs=len(data),valid=len(valid))
                for label,fun in [('mean',np.mean),('median',np.median),('minimum',np.min),('maximum',np.max)]:
                    row[label]=f'{float(fun(valid)):.9g}' if len(valid) else ''
                rows.append(row)
    check(ready() and locks(pairs)==frozen,'Changed during assessment')
    OUT.mkdir(exist_ok=True,parents=True)
    tmp=OUT/'summary.tmp'
    with tmp.open('w',encoding='utf-8',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0],lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(OUT/'summary.csv')
    print('Evaluated paired maps',len(pairs),'models',len(MODELS),'matched frozen fields',len(pairs)*len(MODELS)*len(SEEDS)*3)

def synthetic():
    a=np.zeros((60,60,60),'f')
    a[5:10,8:13,20:25]=.8
    a[39:44,42:47,43:48]=.7
    a[12,12,12]=1.
    xyz=np.vstack([np.argwhere(a>0),np.argwhere(a==0)[:12000]]).astype(float)
    xyz=(xyz-29.5)*AXIS
    check(np.array_equal(support(a,xyz,np.zeros(3),60.),a[tuple(np.rint(xyz*AXIS+29.5).astype(int).T)]),'Coordinate convention')
    eq=evaluate(a,a,xyz,np.zeros(3),60.)
    check(np.isclose(eq['weights']['overlap'],1.) and eq['direct']['component_f1']==1. and
          eq['direct']['intersection_voxels']==250 and eq['direct']['components_mean']==2,'Identity and denoising')
    b=a.copy();b[39:44,42:47,43:48]=0
    hit=evaluate(a,b,xyz,np.zeros(3),60.)
    check(np.isclose(hit['direct']['dice'],2/3) and np.isclose(hit['direct']['component_f1'],2/3)
          and hit['direct']['intersection_voxels']==125 and hit['direct']['largest_dice']==1,'Branch removal')
    check(0<hit['weights']['overlap']<1 and np.isclose(hit['weights']['overlap']+hit['weights']['tv'],1),'Weights')
    c=np.roll(a,18,axis=0)
    dis=evaluate(a,c,xyz,np.zeros(3),60.)
    check(dis['wide']['dice']==0 and dis['wide']['component_f1']==0,'Disjoint volumes')
    empty=np.zeros_like(a,dtype=bool)
    check(np.isnan(parts(empty,empty)['dice']) and np.isnan(parts(empty,empty)['component_f1']),'Empty volumes')
    split=empty.copy()
    split[4:8,5:7,9:11]=True
    half=split.copy();half[6:8]=False
    check(parts(split,half)['matched_components']==0,'Strict half-overlap boundary')
    check(np.isclose(score_metrics(a,.5*a)['pearson'],1.),'Correlation')
    print('Synthetic repeatability checks passed')

if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--test',action='store_true')
    cli.add_argument('--wait',action='store_true')
    args=cli.parse_args()
    synthetic()
    if not args.test:
        if args.wait:
            while not ready():time.sleep(30)
        run()
