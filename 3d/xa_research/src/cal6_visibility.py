"""Retrospective selection audit on all verified manual control masks.
Study/view/frame identifiers never leave memory. No image fitting or phase estimation.
"""
from cal6_run import (np,cv,OUT,BASE,CYCLE,SRC,ARCH,ZipFile,read,sha,render,
                      csv,csvout,table,peak,time,gc,describe,compare,cldice,hashlib)
import io
from itertools import product

ROOT=OUT.parent
REG=ROOT/'reg'
MODES=('static','pair','anchor','local')
KEYS=('dice','axis_f1','thin','axis_precision','coverage','cldice','precision','recall',
      'centroid_gap','relative_mask_area','size_ceiling','size_gap','dice_over_ceiling')
STAT=('all_manual','selected_173','excluded','area_lt_25','area_25_50','area_50_75','area_75_100')
TOL=1.e-10


def manifest(z,c,h):
    """Positive manual declaration and agreement with the checksum manifest are both required."""
    path=c+'/frames.csv'
    raw=z.read(path)
    digests={}
    for line in z.read(c+'/SHA256SUMS').decode('utf-8-sig').splitlines():
        digest,name=line.split('  ',1)
        assert name not in digests
        digests[name]=digest
    assert hashlib.sha256(raw).hexdigest()==digests['frames.csv']
    frames={}
    for r in csv.DictReader(io.StringIO(raw.decode('utf-8-sig'))):
        if r['view']!=h or r['annotation']!='manual':
            continue
        j=int(r['frame_index_0'])
        assert j not in frames and int(r['dicom_frame_1'])==j+1
        label=r['mask']
        assert label==f'{h}/masks/frame_{j:04d}.png'
        assert int(r['area_px'])>0
        frames[j]=(label,digests[label],int(r['area_px']))
    assert frames
    return frames


def verified(z,c,details):
    label,digest,count=details
    raw=z.read(c+'/'+label)
    assert hashlib.sha256(raw).hexdigest()==digest
    a=cv.imdecode(np.frombuffer(raw,'u1'),0)
    assert a is not None and a.ndim==2 and len(a)==a.shape[1]
    result=(a>0).astype('u1')
    assert cv.countNonZero(result)==count
    return result


def affine_warp(m,p):
    scale,dx,dy=p
    k=(len(m)-1)*.5*(1.-scale)
    return cv.warpAffine(m,np.array([[scale,0.,k+dx],[0.,scale,k+dy]]),m.shape[::-1],
                         flags=cv.INTER_NEAREST)


def local_warp(m,u):
    """Three iterations of the original inverse, matching frozen dc6_regscore settings."""
    s=u.shape[0]
    assert u.shape==(s,s,2)
    y,x=np.indices((s,s),dtype='f')
    target=np.dstack([x,y])
    inverse=target
    for _ in range(3):
        inverse=target-cv.remap(u,inverse,None,cv.INTER_LINEAR,borderMode=cv.BORDER_REPLICATE)
    n=len(m)
    delta=cv.resize((inverse-target)*(n/s),(n,n),interpolation=cv.INTER_LINEAR)
    delta[:,:,0]+=np.arange(n,dtype='f')[None,:]
    delta[:,:,1]+=np.arange(n,dtype='f')[:,None]
    return cv.remap(m,delta,None,cv.INTER_NEAREST)


def metric(ref,thin,p,relative):
    score=compare(ref,p)
    a=cv.countNonZero(ref[0])
    b=cv.countNonZero(p[0])
    assert min(a,b)>0
    hit=cv.countNonZero(cv.bitwise_and(ref[0],p[0]))
    ceiling=2.*min(a,b)/(a+b)
    score.update(precision=hit/b,recall=hit/a,cldice=cldice(ref,p),
                 thin=(cv.countNonZero(cv.bitwise_and(thin,p[2]))/cv.countNonZero(thin)
                       if cv.countNonZero(thin) else np.nan),
                 relative_mask_area=relative,size_ceiling=ceiling,size_gap=1-ceiling,
                 dice_over_ceiling=score['dice']/ceiling)
    assert score['dice']<=ceiling+TOL
    return np.array([score[k] for k in KEYS])


def earlier():
    scores={}
    for d,methods in [('body',('static','pair')),('assisted_base',('anchor','local'))]:
        for r in table(ROOT/d/'frames.csv'):
            if r['method'] not in methods:
                continue
            key=(r['case']+'_'+r['pair'],int(r['frame']),r['method'])
            assert key not in scores
            scores[key]=np.asarray([float(r[k]) for k in KEYS[:5]])
    assert len(scores)==173*len(MODES)
    return scores


def analyze(key,selected,old):
    meta=read(BASE/key/'fit.json')
    assert sha(BASE/key/'fit.json')==read(BASE.parent/'freeze.json')[key]
    c,h=meta['case'],meta['held']
    assert h and h not in meta['pair']
    P=np.asarray(meta['cameras'][h],float)
    path=SRC/key/'motion.npz'
    assert sha(path)==read(path.parent/'fit.json')['sha']
    with np.load(path,allow_pickle=False) as d:
        x=d['xyz']
        assert x.shape==(7000,3) and np.all(d['static']==0)
    pair=None
    for folder in ('body','body817'):
        path=ROOT/folder/(key+'.npz')
        assert sha(path)==read(path.parent/'freeze.json')[key]['sha']
        with np.load(path,allow_pickle=False) as d:
            u=d['pair']
        assert u.shape==(12,7000,3) and np.all(u==u[0])
        assert pair is None or np.array_equal(pair,x+u[0])
        pair=x+u[0]
    path=REG/(key+'.npz')
    rec=read(REG/'freeze.json')[key]
    assert sha(path)==rec['sha'] and rec['negative']==0
    with np.load(path,allow_pickle=False) as d:
        params=d['params']
        flow=d['disp']
    assert len(params)==len(flow) and np.isfinite(params).all() and np.isfinite(flow).all()
    stats=[]
    with ZipFile(ARCH/(c+'.zip')) as z:
        frames=manifest(z,c,h)
        maximum=max(r[2] for r in frames.values())
        cutoff={j for j,r in frames.items() if 4*r[2]>=3*maximum}
        assert cutoff==selected and cutoff and len(cutoff)<len(frames)
        assert min(frames)>=0 and max(frames)<len(params)
        templates=None
        for j,r in sorted(frames.items()):
            m=verified(z,c,r)
            if templates is None:
                templates=[describe(render(P,pos,len(m))) for pos in (x,pair)]
            assert m.shape==templates[0][0].shape
            target=describe(m)
            dist=cv.distanceTransform(m,cv.DIST_L2,cv.DIST_MASK_PRECISE)
            thin=(target[1]&((dist-.5)*512./len(m)<=2.)).astype('u1')
            raw=affine_warp(templates[0][0],params[j])
            fine=local_warp(raw,flow[j])
            relative=r[2]/maximum
            row=np.stack([metric(target,thin,p,relative) for p in templates+[describe(raw),describe(fine)]])
            if j in cutoff:
                for i,method in enumerate(MODES):
                    assert np.allclose(old[key,j,method],row[i,:5],atol=TOL,rtol=0.,equal_nan=True)
            stats.append(row)
    result=np.stack(stats)
    return (c,h),result


def assemble(records):
    out=[]
    signs={}
    for tag in STAT:
        parts={}
        for match,v in records.items():
            ratio=v[:,0,KEYS.index('relative_mask_area')]
            band={'all_manual':np.ones_like(ratio,dtype=bool),'selected_173':ratio>=.75,
                  'excluded':ratio<.75,'area_lt_25':ratio<.25,'area_25_50':(ratio>=.25)&(ratio<.50),
                  'area_50_75':(ratio>=.50)&(ratio<.75),'area_75_100':ratio>=.75}[tag]
            if band.any():
                parts[match]=v[band]
        if not parts:
            continue
        frame=np.concatenate(list(parts.values()),axis=0)
        folds={key:np.nanmedian(v,axis=0) for key,v in parts.items()}
        cases=sorted(set(k[0] for k in folds))
        counts=[sum(k[0]==c for k in folds) for c in cases]
        study=np.stack([np.nanmean([r for k,r in folds.items() if c==k[0]],axis=0) for c in cases])
        val=np.nanmean(study,axis=0)
        allfold=np.stack(list(folds.values()))
        if tag in STAT[:3]:
            assert len(folds)==15 and len(cases)==5 and min(counts)==max(counts)==3
        for i,m in enumerate(MODES):
            j=2 if m=='local' else 0
            d=study[:,i]-study[:,j]
            delta=d[:,0]
            N=len(cases)
            flips=signs.setdefault(N,np.array(list(product([-1,1],repeat=N)),float))
            row=dict(subset=tag,method=m,reference=MODES[j],
                     assisted=int(m in ('anchor','local')),frames=len(frame),views=len(parts),studies=N,
                     complete_studies=sum(q==3 for q in counts),frames_min_view=min(map(len,parts.values())),
                     frames_max_view=max(map(len,parts.values())))
            for k,name in enumerate(KEYS):
                row[name]=val[i,k]
                if k<6:
                    row['delta_'+name]=np.nanmean(d[:,k])
            row.update(dice_view_mean=np.mean(allfold[:,i,0]),dice_frame_mean=frame[:,i,0].mean(),
                       dice_frame_median=np.median(frame[:,i,0]),delta_dice_frame_mean=(frame[:,i,0]-frame[:,j,0]).mean(),
                       winning_frames=int(np.sum(frame[:,i,0]-frame[:,j,0]>TOL)),
                       winning_views=int(np.sum(allfold[:,i,0]-allfold[:,j,0]>TOL)),
                       winning_studies=int(np.sum(delta>TOL)),
                       min_delta_excluding_one_study=(delta.sum()-delta.max())/(N-1) if N>1 else '',
                       max_delta_excluding_one_study=(delta.sum()-delta.min())/(N-1) if N>1 else '',
                       sign_tail=float(np.mean(flips@delta>=delta.sum()-TOL)))
            out.append(row)
    for m in MODES:
        baseline=next(r for r in out if r['subset']=='selected_173' and r['method']==m)
        for r in out:
            if r['method']==m:
                r['dice_minus_selected']=r['dice']-baseline['dice']
                r['gain_minus_selected']=r['delta_dice']-baseline['delta_dice']
    return out


def test():
    m=np.zeros((32,32),'u1')
    m[7:22,12]=1
    assert np.array_equal(m,local_warp(m,np.zeros((8,8,2),'f')))
    assert np.array_equal(np.roll(m,4,axis=1),local_warp(m,np.broadcast_to(np.array([1.,0.],'f'),(8,8,2))))
    b=m.copy()
    b[12:]=0
    assert abs(metric(describe(m),m,describe(b),1.)[-1]-1)<TOL


def main():
    start=time.monotonic()
    test()
    sel=[(a['key'],int(a['frame'])) for a in table(CYCLE/'frames.csv')
         if a['cut']=='largest' and a['offset']=='0']
    assert len(sel)==len(set(sel))==173
    old=earlier()
    records={}
    for key in sorted(set(k for k,i in sel)):
        k,stats=analyze(key,{i for name,i in sel if name==key},old)
        assert k not in records
        records[k]=stats
        print('views',len(records),'peak',peak(),'seconds',round(time.monotonic()-start,1),flush=True)
        gc.collect()
    assert len(records)==15
    results=assemble(records)
    for r in results:
        if r['subset'] in STAT[:3]:
            print(r['subset'],r['method'],r['frames'],np.round([r[k] for k in
                ('dice','axis_f1','thin','delta_dice','winning_studies')],6),flush=True)
    csvout(OUT/'visibility.csv',results)
    print('done',len(results),peak(),round(time.monotonic()-start,1),flush=True)


if __name__=='__main__':
    main()

