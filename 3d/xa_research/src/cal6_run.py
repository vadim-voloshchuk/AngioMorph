"""Header and paired-input audit, using no view-three pixels before predictions are frozen."""
import os
for k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[k]='1'
import logging, warnings, time, gc, csv, hashlib, json
from pathlib import Path
from zipfile import ZipFile
from collections import Counter
import cv2 as cv
import numpy as np
from cal6 import Sensor, project, resection, shift_world, posterior, test
from ceiling import read,sha,render,compare,describe,csvout,peak
from ac5_score import cldice

cv.setNumThreads(1)
cv.ocl.setUseOpenCL(False)
ROOT=Path(os.environ.get('ANGIOMORPH_HOME',Path(__file__).resolve().parents[2]))
SRC=ROOT/'research/out/four'
SYNC=ROOT/'sync/out'
BASE=SYNC/'check3d/pred'
CYCLE=SYNC/'cycle'
ARCH=Path(os.environ.get('ANGIOMORPH_ARCHIVES','../work/batch/archives'))
OUT=ROOT/'research/out/six/calibration'
TAGS="""SOPClassUID Modality Rows Columns PositionerMotion PositionerPrimaryAngle PositionerSecondaryAngle
PositionerPrimaryAngleIncrement PositionerSecondaryAngleIncrement DetectorPrimaryAngle DetectorSecondaryAngle
DistanceSourceToDetector DistanceSourceToPatient DistanceSourceToIsocenter DistanceSourceToEntrance
EstimatedRadiographicMagnificationFactor ImagerPixelSpacing PixelSpacing PixelSpacingCalibrationType
NominalScannedPixelSpacing PixelAspectRatio FieldOfViewOrigin FieldOfViewDimensions FieldOfViewShape
FieldOfViewRotation FieldOfViewHorizontalFlip PositionOfIsocenterProjection DetectorElementSpacing
DetectorActiveOrigin DetectorActiveDimensions DetectorBinning TableMotion TableAngle TableTopVerticalPosition
TableTopLongitudinalPosition TableTopLateralPosition TableLongitudinalIncrement TableLateralIncrement
TableVerticalIncrement TableHorizontalRotationAngle TableHeadTiltAngle TableCradleTiltAngle PatientPosition
PatientOrientation ImageOrientationPatient ImagePositionPatient FrameOfReferenceUID ShutterShape
ShutterLeftVerticalEdge ShutterRightVerticalEdge ShutterUpperHorizontalEdge ShutterLowerHorizontalEdge
PositionerIsocenterPrimaryAngle PositionerIsocenterSecondaryAngle PositionerIsocenterDetectorRotationAngle
TableXPositionToIsocenter TableYPositionToIsocenter TableZPositionToIsocenter XRayGeometrySequence
IsocenterReferenceSystemSequence CollimatorShape CollimatorLeftVerticalEdge CollimatorRightVerticalEdge
CollimatorUpperHorizontalEdge CollimatorLowerHorizontalEdge CenterOfCircularCollimator
RadiusOfCircularCollimator VerticesOfThePolygonalCollimator PositionerType""".split()
MODELS=['nominal','shortest','mechanical','less_roll','reverse_roll','mirror','half_pixel',
        'shutter','farther','nearer']
KEYS=['dice','axis_f1','coverage','axis_precision','thin','cldice','centroid_gap']


def table(p):
    with p.open(encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))


def header(z,c,k):
    import pydicom
    # Fixed allowlist and an early stop. No free text, no pixel arrays.
    log=logging.getLogger('pydicom')
    was=log.disabled
    try:
        log.disabled=True
        with z.open(f'{c}/{k}/cine.dcm') as stream,warnings.catch_warnings():
            warnings.simplefilter('ignore')
            d=pydicom.dcmread(stream,stop_before_pixels=True,specific_tags=TAGS)
    finally:
        log.disabled=was
    assert 'PixelData' not in d and d.Modality=='XA'
    assert str(d.SOPClassUID)=='1.2.840.10008.5.1.4.1.1.12.1'
    assert d.PositionerMotion=='STATIC' and d.TableMotion=='STATIC'
    present=[n for n in TAGS if d.get(n,None) is not None and str(d.get(n)).strip()]
    assert d.get('FieldOfViewHorizontalFlip','NO')=='NO'
    assert float(d.get('FieldOfViewRotation',0))==0. and float(d.get('TableAngle',0))==0.
    h,w=int(d.Rows),int(d.Columns)
    a,b=float(d.PositionerPrimaryAngle),float(d.PositionerSecondaryAngle)
    sid,sod=float(d.DistanceSourceToDetector),float(d.DistanceSourceToPatient)
    spacing=tuple(map(float,d.ImagerPixelSpacing))
    assert d.ShutterShape=='RECTANGULAR'
    cx=.5*(float(d.ShutterLeftVerticalEdge)+float(d.ShutterRightVerticalEdge)-w-1)
    cy=.5*(float(d.ShutterUpperHorizontalEdge)+float(d.ShutterLowerHorizontalEdge)-h-1)
    sensor=Sensor((a,b),sid,sod,spacing,(h,w),shutter=(cx,cy))
    if 'FieldOfViewDimensions' in present:
        assert d.FieldOfViewShape=='RECTANGLE'
        assert np.allclose(d.FieldOfViewDimensions,np.array(spacing)*[h,w],rtol=0,atol=.01)
    if 'EstimatedRadiographicMagnificationFactor' in present:
        assert abs(float(d.EstimatedRadiographicMagnificationFactor)-sid/sod)<1.e-5
    return sensor,present


def mask(z,c,k,i):
    data=z.read(f'{c}/{k}/masks/frame_{int(i):04d}.png')
    return (cv.imdecode(np.frombuffer(data,'u1'),0)>0).astype('u1')


def centroid(m):
    # Width weighting approximates the first moment of a cylindrical absorber.
    dist=cv.distanceTransform(m,cv.DIST_L2,cv.DIST_MASK_PRECISE)
    mom=cv.moments(dist,binaryImage=False)
    return np.array([mom['m10'],mom['m01']])/mom['m00']


def input_moments(z,c,pair,fr,ids,shape):
    choices=[tuple(fr[k] for k in pair)]+[tuple(row) for row in ids]
    cache={}
    for i,k in enumerate(pair):
        for j in sorted(set(int(row[i]) for row in choices)):
            m=mask(z,c,k,j)
            assert m.shape==shape and m.any()
            cache[k,j]=centroid(m)
    uv=np.array([[cache[k,int(j)] for k,j in zip(pair,row)] for row in choices])
    return uv[0],np.median(uv[1:],axis=0)


def baseline(key):
    a=read(SRC/key/'fit.json')
    assert a['sha']==sha(SRC/key/'motion.npz')
    meta=read(BASE/key/'fit.json')
    assert meta['frames']['guarded']==a['frames']
    with np.load(SRC/key/'motion.npz',allow_pickle=False) as d:
        x=d['xyz'].astype(float)
        assert x.shape==(7000,3)
        return a,meta,x,d['ids']


def predict(sensors,pair,h,x,centres):
    assert (not h or h not in pair) and len(pair)==2
    P,Q=[sensors[k].matrix() for k in pair]
    y,z=[project(M,x) for M in (P,Q)]
    preds={}
    diagnostic={}
    def add(name,a,A,B,H,gap):
        residuals=np.linalg.norm(np.stack([project(A,a)-y,project(B,a)-z]),axis=2)
        assert np.isfinite(a).all() and np.isfinite(residuals).all()
        diagnostic[name]=[float(np.mean(residuals)),float(np.percentile(residuals,95)),
                          float(np.median(gap)),float(np.median(np.linalg.norm(a-x,axis=1)))]
        if h:
            view=project(H,a)
            assert np.isfinite(view).all()
            view.setflags(write=False)
            preds[name]=view
    for m in MODELS:
        A,B=[sensors[k].matrix(m) for k in pair]
        H=sensors[h].matrix(m) if h else None
        a,gap=resection(A,B,y,z)
        if m=='nominal':
            assert np.max(abs(a-x))<1.e-7
            a=x
        add(m,a,A,B,H,gap)
    # This uncertainty is a gauge of the two-view system. Every variant preserves
    # the complete input pair exactly. Only the relationship to the held pose varies.
    center=x.mean(axis=0)
    rays=np.array([project(M,center)[0] for M in (P,Q)])
    weak=posterior([P,Q],rays,.25,True)-center
    deltas={'depth_prior':weak,'anti_depth':-weak,
            'center_prior':posterior([P,Q],rays,.25)-center,
            'tight_prior':posterior([P,Q],rays,1.)-center}
    for mode,c in zip(['frame','cycle'],centres):
        old=posterior([P,Q],c,0.)
        # Target based on matched moments, same unknown reference-frame offset.
        deltas[mode+'_depth']=posterior([P,Q],c,.25,True)-old
        deltas[mode+'_prior']=posterior([P,Q],c,.25)-old
    for label,delta in deltas.items():
        add(label,x+delta,shift_world(P,delta),shift_world(Q,delta),
            sensors[h].matrix() if h else None,np.zeros(len(x)))
        assert diagnostic[label][1]<1.e-8
    return preds,diagnostic


def fit_all():
    frozen={}
    stats=[]
    seen={}
    errors=[]
    lock=hashlib.sha256()
    for path in sorted(SRC.glob('*/motion.npz')):
        key=path.parent.name
        a,meta,x,ids=baseline(key)
        c,pair=key.split('_')
        h=a['held']
        assert len(a['frames'])==2 and set(a['frames'])==set(pair) and (not h or h not in pair)
        with ZipFile(ARCH/(c+'.zip')) as z:
            sensors={}
            for k in pair+(h or ''):
                if (c,k) not in seen:
                    seen[c,k]=header(z,c,k)
                s=sensors[k]=seen[c,k][0]
                P=s.matrix()
                errors.append([np.max(abs(P-meta['cameras'][k])),
                               np.max(abs(project(P,x)-s.plane_projection(x)))])
            assert len(set(m.size for m in sensors.values()))==1
            shape=sensors[pair[0]].size
            assert shape[0]==shape[1]
            centres=input_moments(z,c,pair,a['frames'],ids,shape)
        pred,diagnostics=predict(sensors,pair,h,x,centres)
        stats.append(diagnostics)
        if h:
            frozen[key]=(h,shape[0],pred)
            for view in pred.values():
                lock.update(view.tobytes())
        print('fit',len(stats),peak(),flush=True)
    assert len(seen)==17 and len(stats)==16 and len(frozen)==15
    assert np.max(errors)<1.e-8
    fields=Counter(k for s,present in seen.values() for k in present)
    info=dict(series=len(seen),pairs=len(stats),evaluated=len(frozen),header_count={k:fields[k] for k in TAGS},
              max_matrix_delta=float(np.max(errors,axis=0)[0]),max_plane_px=float(np.max(errors,axis=0)[1]),
              maximum_shutter_offset_px=float(max(np.linalg.norm(s.shutter) for s,present in seen.values())),
              frozen_digest=lock.hexdigest())
    print('frozen',len(frozen),'maxima',np.max(errors,axis=0),'digest',lock.hexdigest(),flush=True)
    return frozen,stats,info


def raster(uv,n):
    p=np.floor(uv+.5).astype('i4')
    p=p[((p>=0)&(p<n)).all(1)]
    m=np.zeros((n,n),'u1')
    m[p[:,1],p[:,0]]=1
    return cv.dilate(m,cv.getStructuringElement(cv.MORPH_ELLIPSE,(5,5)))


def score(frozen,stats,dense=False,references=None):
    selected=[(a['key'],int(a['frame'])) for a in table(CYCLE/'frames.csv')
              if a['cut']=='largest' and a['offset']=='0']
    assert len(selected)==173
    methods=list(stats[0])
    records=[]
    case=[]
    for key,(h,n,pred) in frozen.items():
        c=key.split('_')[0]
        case.append(c)
        ids=[j for k,j in selected if k==key]
        assert len(ids)==len(set(ids)) and len(ids)>0
        with ZipFile(ARCH/(c+'.zip')) as z:
            refs=[]
            for i in ids:
                m=mask(z,c,h,i)
                assert m.shape==(n,n)
                ref=describe(m)
                dist=cv.distanceTransform(m,cv.DIST_L2,cv.DIST_MASK_PRECISE)
                thin=(ref[1]&((dist-.5)*512./n<=2.)).astype('u1')
                refs.append((ref,thin))
        row=[]
        for name in methods:
            if dense:
                r=describe(np.unpackbits(pred[name],count=n*n).reshape(n,n))
            else:
                r=describe(raster(pred[name],n))
            frame=[]
            for ref,thin in refs:
                val=compare(ref,r)
                val['thin']=cv.countNonZero(cv.bitwise_and(r[2],thin))/max(1,cv.countNonZero(thin))
                val['cldice']=cldice(ref,r)
                frame.append([val[k] for k in KEYS])
            row.append(np.median(frame,axis=0))
        records.append(row)
        del refs
        gc.collect()
        print('score',len(records),peak(),flush=True)
    values=np.asarray(records)
    assert np.isfinite(values).all()
    if dense or 'nominal' in methods:
        old=SYNC/'check3d' if dense else SRC
        method='guarded_largest' if dense else 'static'
        base=next(r for r in table(old/'summary.csv') if r['method']==method)
        for j,k in enumerate(KEYS[:5]):
            assert abs(values[:,0,j].mean()-float(base[k]))<1.e-8
    case=np.array(case)
    cases=np.stack([values[case==c].mean(axis=0) for c in np.unique(case)])
    assert len(cases)==5 and all((case==c).sum()==3 for c in np.unique(case))
    output=[]
    for i,m in enumerate(methods):
        j0=methods.index((references or {}).get(m,methods[0]))
        v=values[:,i]
        d=v-values[:,j0]
        c=cases[:,i]-cases[:,j0]
        loo=(c.sum(axis=0)-c)/4
        diag=np.array([a[m] for a in stats])
        out=dict(method=m,reference=methods[j0],pairs=len(stats),evaluated=15,frames=len(selected),studies=5)
        for j,k in enumerate(KEYS):
            out[k]=float(v[:,j].mean())
            out['delta_'+k]=float(d[:,j].mean())
        out.update(fold_wins=int((d[:,0]>1.e-10).sum()),case_wins=int((c[:,0]>1.e-10).sum()),
            min_loo_delta=float(loo[:,0].min()),max_loo_delta=float(loo[:,0].max()),
            median_input_px=float(np.median(diag[:,0])),worst_input_p95_px=float(diag[:,1].max()),
            median_ray_gap_u=float(np.median(diag[:,2])),median_shift_u=float(np.median(diag[:,3])))
        output.append(out)
        print(m,np.round([out[k] for k in ('dice','axis_f1','thin','delta_dice','case_wins','min_loo_delta')],5),flush=True)
    return output


def main():
    start=time.monotonic()
    synthetic=test()
    frozen,stats,info=fit_all()
    rows=score(frozen,stats)
    OUT.mkdir(parents=True,exist_ok=True)
    csvout(OUT/'summary.csv',rows)
    info.update(synthetic=synthetic,elapsed_s=time.monotonic()-start,working_set_mib=peak())
    (OUT/'audit.json').write_text(json.dumps(info,indent=2,allow_nan=False),encoding='utf8')
    print('done',peak(),round(time.monotonic()-start,1),flush=True)


if __name__=='__main__':
    main()

