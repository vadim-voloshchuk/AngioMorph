"""Re-evaluate branch linking on the multiframe calibrated axes, with fixed rules."""
import branch_run as br
from branch_run import np,cv,Path,ZipFile,read,sha,ROOT,b,csv
from joint import shifted
W=ROOT/'research/out/joint/warm'
S=ROOT/'sync/out/check3d/pred'
Y=ROOT/'calibration/out/align'
OUT=ROOT/'research/out/combined'

def radius(x,P,m):
    """Use the distance at the nearest projected detector pixel as a width proxy."""
    uv=b.uv(P,x)
    i,j=np.floor(uv+.5).astype(int).T
    dist=cv.distanceTransform(m.astype('u1'),cv.DIST_L2,cv.DIST_MASK_PRECISE)
    ok=(i>=0)&(i<len(m))&(j>=0)&(j<len(m))
    r=np.zeros(len(x))
    r[ok]=dist[j[ok],i[ok]]
    f=np.linalg.norm(np.cross(P[0,:3],P[2,:3]))
    return np.maximum(.5,r-.5)*(x@P[2,:3]+P[2,3])/f

def inputs(q):
    key=br.key(q);c=q['case'];pair=q['pair']
    f=read(S/key/'fit.json')
    assert set(f['frames']['guarded'])==set(pair)
    with ZipFile(br.ARCH/(c+'.zip')) as z:
        masks=[br.mask(z,c,k,f['frames']['guarded'][k]) for k in pair]
    path=W/(key+'.npz')
    assert read(W/'freeze.json')['records'][key]['sha']==sha(path)
    with np.load(path,allow_pickle=False) as d:
        x=d['profile_warm'];off=d['profile_warm_offsets'];s=d['profile_warm_shift']
    seed=read(Y/(key+'.json'))['modes']['shift']
    cams=shifted([np.array(seed[k]) for k in pair],s)
    r=np.minimum(*[radius(x,P,m) for P,m in zip(cams,masks)])
    paths=[(x[i:j],r[i:j]) for i,j in zip(off,off[1:])]
    cameras=dict(zip(pair,cams))
    if q['held']:cameras[q['held']]=np.array(f['cameras'][q['held']])
    return masks,cameras,paths,sha(path)

def main():
    br.inputs=inputs
    br.OUT=OUT
    OUT.mkdir(exist_ok=True,parents=True)
    folds=read(br.BASE/'protocol.json')['folds']
    br.lock(OUT/'protocol.json',dict(spec=b.SPEC,code=[sha(Path(p)) for p in [__file__,br.__file__,b.__file__]],
        axes=sha(W/'freeze.json'),source='profile_warm, min of two apparent widths, no held shift',
        control='same 173 frames, retrospective'))
    for q in folds+[br.EXTRA]:br.fit(q)
    br.lock(OUT/'freeze.json',{br.key(q):sha(OUT/'pred'/br.key(q)/'fit.json') for q in folds+[br.EXTRA]})
    with open(br.BASE/'frames.csv',encoding='utf-8-sig',newline='') as f:
        old=[r for r in csv.DictReader(f) if r['method']=='epigate']
    assert len(old)==173
    rows=[];branches=[]
    for q in folds:
        previous={int(r['frame']):int(r['manual_pixels']) for r in old if br.key(q)==br.key(r)}
        f,bb=br.score(q,previous)
        rows.extend(f);branches.extend(bb)
    summary=[]
    for mode in b.MODES:
        group=[r for r in rows if r['method']==mode]
        assert len(group)==15 and sum(r['frames'] for r in group)==173
        ref=[r for r in rows if r['method']=='base']
        by_case=[np.mean([w['axis_f1']-z['axis_f1'] for w,z in zip(group,ref) if w['case']==c])
                 for c in sorted(set(r['case'] for r in ref))]
        summary.append(dict(method=mode,**br.aggregate(group),better=int(sum(a>0 for a in by_case))))
    for file,items in [('folds',rows),('branches',branches),('summary',summary)]:br.write(file+'.csv',items)
    unique={(br.key(t),t['index']):t for t in branches}
    print('unique',len(unique),'links',sum(v['bridge'] for v in unique.values()),'positive',sum(v['supported'] for v in unique.values()))
    print('peak',br.peak())
if __name__=='__main__':main()
