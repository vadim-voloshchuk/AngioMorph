"""Local adapters. Preserve each acquisition's native clock, keep traces in RAM."""
import os
for v in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[v]='1'
import csv, io, json, zipfile
from pathlib import Path
from collections import Counter, defaultdict
import numpy as np

BASE=Path(__file__).resolve().parents[1]
HOME=Path(os.environ.get('BOLUS6_HOME',str(BASE/'inputs')))
OUT=Path(os.environ.get('BOLUS6_OUT',str(BASE/'out/six/bolus')))


def read(path):
    with path.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))


def timebase(case,v,t):
    with np.load(HOME/'calibration/out/drift'/f'{case}_{v}.npz') as data:
        assert np.allclose(t,data['t'],atol=2e-5)
        assert np.allclose(np.diff(t),1/15,atol=.00002)
        phase=data['u'].astype(float)
        drift=data['shift'].astype(float)*512/float(data['size'])
    with np.load(HOME/'sync/out/motion'/f'{case}_{v}.npz') as data:
        energy=data['energy'].astype(float)
        assert len(t)==len(energy)
    return phase,np.column_stack([drift,energy])


def paired(folder=HOME/'out/dynflow_methods'):
    from bolus_control import observations,distractor
    result=[]
    for i,sub in enumerate(sorted(folder.glob('*/observations.csv'))):
        case=sub.parent.name
        raw,reject,edges=observations(sub.parent)
        t={};alt=defaultdict(list)
        for r in read(sub):
            v=r['view'];s=int(r['frame0'])
            t.setdefault(v,{})[s]=float(r['time_s'])
            alt[(v,r['id'])].append((s,float(r['flank_control'] or np.nan)))
        alt={k:np.asarray([x for s,x in sorted(rows)]) for k,rows in alt.items()}
        clocks={v:timebase(case,v,np.array([values[k] for k in range(len(values))]))
                for v,values in t.items()}
        for src,dst in edges:
            p,z=src[1],dst[1];v=src[0]
            phase,motion=clocks[v]
            _,substitute=distractor(raw,reject,src,dst)
            result.append(dict(group=i,view=v,edge=(i,p,z),x=raw[src],y=raw[dst],
                               flank=(alt[src],alt[dst]),phase=phase,motion=motion,
                               wrong=raw.get(substitute)))
    return result


def station_layout(p,v,size):
    """Same projected arc samples as cohort.timing._layout, in 512-grid units."""
    uv=np.asarray(p['uv'][v],float)
    s=np.r_[0,np.cumsum(np.linalg.norm(np.diff(uv[:,:2],axis=0),axis=1))]
    n=int(np.clip(np.ceil(s[-1]/(2.*size/512)),5,96))
    sample=(np.arange(n)+.5)*s[-1]/n
    xyz=np.asarray(p['xyz'],float)
    ell=np.r_[0,np.cumsum(np.linalg.norm(np.diff(xyz,axis=0),axis=1))]
    radii=np.asarray(p['radii'])
    vol=np.r_[0,np.cumsum(np.pi*.5*(radii[1:]**2+radii[:-1]**2)*np.diff(ell))]
    return s*512/size,sample*512/size,vol,np.interp(sample,s,vol),np.interp(sample,s,radii)


def stations(table,ix,n):
    if ix.sum()<3 or len(ix)!=table.shape[1]:return np.full(n,np.nan)
    obs=table[:,ix]
    keep=np.isfinite(obs).sum(1)>=max(3,int(np.ceil(.5*ix.sum())))
    signal=np.full(n,np.nan)
    if keep.any():signal[keep]=np.nanmedian(obs[keep],axis=1)
    return signal


def _station_backend():
    # Optional dependencies are needed only to remeasure XA junctions.
    import cv2 as cv
    import pydicom
    from scipy.spatial import cKDTree
    from skimage.morphology import skeletonize
    def _clock(ds, n):
        """Return seconds from first frame; reject ambiguous timebases."""
        ptr = int(ds.FrameIncrementPointer)
        if ptr == 1577061:
            dt = np.asarray(ds.FrameTimeVector, float)
            if dt.shape != (n,) or dt[0] != 0:
                raise ValueError('Bad FrameTimeVector')
            t = np.cumsum(dt) / 1000.0
        elif ptr == 1577059:
            t = np.arange(n) * float(ds.FrameTime) / 1000.0
        else:
            raise ValueError('Unsupported XA clock')
        if n < 2 or not np.isfinite(t).all() or np.any(np.diff(t) <= 0):
            raise ValueError('Bad XA clock')
        return t

    def _series(z, sid, view, labels):
        v, ref, size = (view['id'], int(view['frame']), int(view['size']))
        with z.open(f'{sid}/{v}/cine.dcm') as src:
            ds = pydicom.dcmread(src)
        frames = ds.pixel_array
        n = len(frames)
        t = _clock(ds, n)
        if ds.PhotometricInterpretation != 'MONOCHROME2' or frames.dtype != np.uint8 or frames.shape != (int(ds.NumberOfFrames), size, size):
            raise ValueError('Unsupported XA layout or polarity')
        masks = {}
        for row in labels:
            if row['view'] != v:
                continue
            k = int(row['frame_index_0'])
            if not (0 <= k < n and k not in masks and (int(row['dicom_frame_1']) == k + 1) and (abs(float(row['relative_ms']) - 1000.0 * t[k]) < 0.01) and (row['mask'] == f'{v}/masks/frame_{k:04d}.png') and (row['annotation'] == 'manual')):
                raise ValueError('Mask index, provenance or time mismatch')
            buf = np.frombuffer(z.read(f"{sid}/{row['mask']}"), np.uint8)
            m = cv.imdecode(buf, cv.IMREAD_GRAYSCALE)
            if m is None or m.shape != frames.shape[1:] or np.count_nonzero(m) != int(row['area_px']):
                raise ValueError('Bad XA mask')
            masks[k] = m
        if ref not in masks or not masks[ref].any():
            raise ValueError('Need a labelled projection anchor')
        return (frames, masks, t)

    def _layout(paths, v, mask):
        scale = mask.shape[0] / 512.0
        groups, samples, owners, normals = ({}, [], [], [])
        for j, path in enumerate(paths):
            q = np.asarray(path['uv'][v], float)
            if not q.size:
                continue
            if q.ndim != 2 or q.shape[1] != 3 or (not np.isfinite(q).all()) or (q[:, 2] <= 0).any():
                raise ValueError('Bad projected XYR path')
            s = np.r_[0.0, np.linalg.norm(np.diff(q[:, :2], axis=0), axis=1).cumsum()]
            if s[-1] < 5.0 * scale:
                continue
            m = int(np.clip(np.ceil(s[-1] / (2.0 * scale)), 5, 96))
            arc = s[-1] * (np.arange(m) + 0.5) / m
            loc = np.stack([np.interp(arc, s, a) for a in q.T], axis=1)
            tangent = np.gradient(loc[:, :2], axis=0)
            normal = np.column_stack((-tangent[:, 1], tangent[:, 0]))
            normal /= np.maximum(1e-06, np.linalg.norm(normal, axis=1, keepdims=True))
            groups[path['id']] = np.arange(len(samples), len(samples) + m)
            samples.extend(loc)
            normals.extend(normal)
            owners.extend([j] * m)
        if not groups:
            return None
        xyr = np.array(samples)
        p = xyr[:, :2]
        r = np.clip(xyr[:, 2], scale, 16.0 * scale)
        owner = np.array(owners)
        i, j = cKDTree(p).query_pairs(float(np.max(r) + 0.5), output_type='ndarray').T
        d = np.linalg.norm(p[i] - p[j], axis=1)
        overlap = np.zeros(len(p), bool)
        cross = owner[i] != owner[j]
        overlap[i[cross & (d < r[j] + 0.5)]] = True
        overlap[j[cross & (d < r[i] + 0.5)]] = True
        skel = np.argwhere(skeletonize(mask > 0))[:, ::-1]
        dist, nearest = cKDTree(skel).query(p)
        run = (dist <= np.minimum(r + scale, 5.0 * scale)) & ~overlap
        start = p + (0.6 * run)[:, None] * (skel[nearest] - p)
        start = np.ascontiguousarray(start, np.float32)
        near = cKDTree(start).query(start, k=min(9, len(start)))[1]
        return dict(p=start, n=np.asarray(normals), r=r, groups=groups, scale=scale, run=run, overlap=overlap, near=near)

    def _feature(im, scale, mask):
        src = im.astype(np.float32)
        high = cv.GaussianBlur(src, (0, 0), 6.0 * scale) - cv.GaussianBlur(src, (0, 0), 0.85 * scale)
        label = cv.GaussianBlur(mask, (0, 0), 1.2 * scale)
        return np.clip(80.0 + 1.8 * high + 0.24 * label, 0, 255).astype(np.uint8)

    def _tracks(frames, masks, ref, L):
        p, scale = (L['p'], L['scale'])
        win = int(round(12 * scale)) * 2 + 1
        options = dict(winSize=(win, win), maxLevel=3, flags=cv.OPTFLOW_USE_INITIAL_FLOW, criteria=(cv.TERM_CRITERIA_COUNT | cv.TERM_CRITERIA_EPS, 20, 0.02))
        anchor = _feature(frames[ref], scale, masks[ref])
        yield (ref, p, np.ones(len(p), bool), np.zeros(len(p)))
        for direction in (-1, 1):
            seed = p.copy()
            for k in sorted((k for k in masks if (k - ref) * direction > 0), reverse=direction < 0):
                im = _feature(frames[k], scale, masks[k])
                q, st, _ = cv.calcOpticalFlowPyrLK(anchor, im, p, seed.copy(), **options)
                back, sb, _ = cv.calcOpticalFlowPyrLK(im, anchor, q, p.copy(), **options)
                err = np.linalg.norm(back - p, axis=1)
                ok = (st[:, 0] > 0) & (sb[:, 0] > 0) & (err <= 3 * scale) & (np.linalg.norm(q - p, axis=1) < 85 * scale)
                robust = np.median((np.where(ok[:, None], q, seed) - p)[L['near']], axis=1)
                coherent = np.linalg.norm(q - p - robust, axis=1) < 7 * scale
                ok &= coherent
                seed = np.ascontiguousarray(np.where(ok[:, None], q, p + robust), np.float32)
                yield (k, seed, ok, np.where(ok, err, np.inf))

    def _layout_tracks(frames, masks, ref, paths, v):
        import cv2 as cv
        L = _layout(paths, v, masks[ref])
        n = len(frames)
        if L is None:
            return {}
        unknown = np.zeros_like(masks[ref])
        frames_only = dict.fromkeys(range(n), unknown)
        r = L['r']
        scale = L['scale']
        total = len(r)
        near, far = (1.65 * r + 2 * scale, 2.35 * r + 3 * scale)
        offsets = np.stack([r * 0, -0.32 * r, 0.32 * r, -near, near, -far, far], 1)
        raw = np.full((n, total), np.nan, np.float32)
        sides = np.full_like(raw, np.nan)
        errors = np.full_like(raw, np.nan)
        hits = np.full_like(raw, np.nan)
        shifts = np.full_like(raw, np.nan)
        for k, q, ok, err in _tracks(frames, frames_only, ref, L):
            x = np.ascontiguousarray(q[:, None, :] + L['n'][:, None, :] * offsets[:, :, None], np.float32)
            inside = ((x >= 1) & (x < np.array(frames[k].shape[::-1]) - 2)).all((1, 2))
            use = L['run'] & ok & inside
            image = cv.GaussianBlur(frames[k], (0, 0), 0.7 * scale)
            pix = cv.remap(image, x, None, cv.INTER_LINEAR).astype(float)
            left = pix[:, 3::2].mean(1)
            right = pix[:, 4::2].mean(1)
            centre = pix[:, :3].mean(1)
            bg = 0.5 * (left + right)
            conservative = np.minimum(left, right)
            raw[k, use] = ((bg - centre) / np.maximum(40.0, bg))[use]
            sides[k, use] = ((conservative - centre) / np.maximum(40.0, conservative))[use]
            errors[k, use] = err[use]
            shifts[k, use] = np.linalg.norm(q - L['p'], axis=1)[use]
            if k in masks:
                hits[k, use] = (cv.remap(masks[k], x[:, :1, :], None, cv.INTER_NEAREST)[:, 0] > 0)[use]
        return {path: (raw[:, ix], sides[:, ix], errors[:, ix], hits[:, ix], shifts[:, ix]) for path, ix in L['groups'].items()}
    return _series,_layout_tracks

def junctions(root=HOME/'models',archives=HOME/'archives'):
    """Sample three nonoverlapping local arms at the same proposed junction."""
    import cv2 as cv
    _series,_layout_tracks=_station_backend()
    cv.setNumThreads(1);cv.ocl.setUseOpenCL(False)
    result=[];seen=0;attempt=0
    for i,folder in enumerate(sorted(root.glob('C??/connected'))):
        case=folder.parent.name
        paths=json.loads((folder/'tree.json').read_text(encoding='utf-8'))['branches']
        views=json.loads((folder/'cameras.json').read_text(encoding='utf-8'))['views']
        table={p['id']:p for p in paths}
        sites=defaultdict(list)
        for p in paths:
            if p['parent'] is not None:sites[p['parent']].append(int(p['parent_index']))
        with zipfile.ZipFile(archives/(case+'.zip')) as z:
            labels=list(csv.DictReader(io.StringIO(z.read(f'{case}/frames.csv').decode('utf-8-sig'))))
            for v,meta in views.items():
                frames,masks,t=_series(z,case,dict(meta,id=v),labels)
                ref=int(meta['frame']);n=len(t)
                mask=cv.imdecode(np.frombuffer((folder/(v+'_mask.png')).read_bytes(),np.uint8),0)
                assert np.array_equal(mask>0,masks[ref]>0)
                data=_layout_tracks(frames,masks,ref,paths,v)
                del frames,masks
                phase,motion=timebase(case,v,t)
                layout={p['id']:station_layout(p,v,len(mask)) for p in paths if p['id'] in data}
                for child in paths:
                    u=child['parent'];d=child['id']
                    if u is None:continue
                    attempt+=1
                    if u not in data or d not in data:continue
                    j=int(child['parent_index'])
                    sp,ap,vp,mp,rp=layout[u]
                    sc,ac,vc,mc,rc=layout[d]
                    # Trim at the next inferred junction on each arm. The
                    # upstream and continuing arms are different parts of a
                    # single connected path. The lateral arm is the child.
                    left=max([sp[k] for k in sites[u] if k<j]+[0])
                    right=min([sp[k] for k in sites[u] if k>j]+[sp[-1]])
                    side=min([sc[k] for k in sites[d]]+[sc[-1]])
                    full=(sites[u].count(j)==1)
                    lo,hi=4.,32.
                    up=(sp[j]-ap>=lo)&(sp[j]-ap<=hi)&(ap>left+1.)
                    down=(ap-sp[j]>=lo)&(ap-sp[j]<=hi)&(ap<right-1.)
                    lat=(ac>=lo)&(ac<=hi)&(ac<side-1.)
                    if not full or min(up.sum(),down.sum(),lat.sum())<3:continue
                    seen+=1
                    assert len(ap)==data[u][0].shape[1] and len(ac)==data[d][0].shape[1]
                    series=[stations(data[a][0],ix,n) for a,ix in ((u,up),(u,down),(d,lat))]
                    if min(np.isfinite(s).sum() for s in series)<8:continue
                    volumes=np.array([vp[j]-np.median(mp[up]),np.median(mp[down])-vp[j],np.median(mc[lat])])
                    radii=np.array([np.median(rp[down]),np.median(rc[lat])])
                    if np.any(volumes<=0) or np.any(radii<=0):continue
                    result.append(dict(group=i,view=v,edge=(i,u,d),phase=phase,motion=motion,
                              x=series[0],y=series[1],z=series[2],volumes=volumes,radii=radii))
                del data
    return result,dict(junction_views=attempt,arm_sampling=seen,per_arm_observations=len(result))


if __name__=='__main__':
    import bolus_core as c
    print('pairs',len(paired()),flush=True)
    obs,counts=junctions()
    print(counts)
    for h in range(4):
        for rev in (False,True):
            elig=[]
            for q in obs:
                f=np.isfinite(c.bridge(q['x'],2))
                ok=np.isfinite(q['y'])&np.isfinite(q['z'])
                for k in range(h+1):
                    ok&=np.r_[np.zeros(k,bool),f[:len(f)-k]]
                    if rev:ok&=np.r_[f[k:],np.zeros(k,bool)]
                if ok.sum()>=10:elig.append((q['group'],q['view'],q['edge'],int(ok.sum())))
            print(h,rev,len(elig),len(set(k[0] for k in elig)),len(set(k[2] for k in elig)),
                  sum(k[3] for k in elig))
