"""Motion-assisted repetition on adjacent frames after a fixed connected hypothesis."""
from onto6_cases import *
S=352
SEP=Path(os.environ.get('ONTO6_MOTION',BASE/'out/separate'))
def iter_pixels(*args,**kwargs):
    # The optional decoder is only needed when the user runs the XA adapter.
    from pydicom.pixels import iter_pixels as decode
    return decode(*args,**kwargs)

class Reader:

    def __init__(self, f):
        self.f = f
        self.read = f.read
        self.tell = f.tell

    def seek(self, offset, whence=0):
        if whence == 2:
            return self.f.seek(offset, whence)
        end = offset if whence == 0 else self.tell() + offset
        if end < self.tell():
            return self.f.seek(end)
        while self.tell() < end:
            if not self.read(min(262144, end - self.tell())):
                break
        return self.tell()

def interp(field, xy):
    out = cv.remap(field, np.ascontiguousarray(xy.reshape(-1, 1, 2), dtype='f'), None, cv.INTER_LINEAR, borderMode=cv.BORDER_REPLICATE)
    return out.reshape(xy.shape)

def transform(x, t, n, forward, backward, d):
    scale = S / n
    X = (x + 0.5) * scale - 0.5
    delta = interp(forward, X)
    target = X + delta
    err = np.linalg.norm(delta + interp(backward, target), axis=-1)
    good = (err <= 1.5) & (np.linalg.norm(delta, axis=-1) <= 42.0) & np.all((target >= 0) & (target < S - 1) & (X >= 0) & (X < S - 1), axis=-1)
    u = 3.0 * t
    direction = o.unit(2 * u + interp(forward, X + u) - interp(forward, X - u))
    good &= np.linalg.norm(direction, axis=-1) > 0.9
    return ((x + np.where(good[..., None], delta / scale, d), np.where(good[..., None], direction, t)), good)

def xa(z, c, h, frames):
    images = {}
    score = {}
    with z.open(c + '/' + h + '/cine.dcm') as fp:
        for i, img in zip(frames, iter_pixels(Reader(fp), indices=frames.tolist()), strict=True):
            x = cv.resize(img, (S, S), interpolation=cv.INTER_AREA).astype('f')
            v = cv.GaussianBlur(x, (0, 0), 4.8) - cv.GaussianBlur(x, (0, 0), 0.7)
            v[:, :18] = v[:, -18:] = v[:18] = v[-18:] = 0
            score[i] = np.percentile(v, 99)
            images[i] = np.clip(v * (180 / max(score[i], 1.0)) - 14, 0, 255).astype('u1')
    return (images, max(frames, key=score.get))
def assess(mapped,ref,side,n):
    # mapped shape = translation controls, links, 4 arms x 13 stations plus node, xy.
    a,b=mapped.shape[:2]
    arms=mapped[:,:,:52].reshape(a,b,4,13,2)
    root=mapped[:,:,52]
    tree,tan,ori,w,fork,mask=ref
    d,j=tree.query(arms,workers=1)
    near=d<=2.
    t=o.unit(np.gradient(arms,axis=3))
    agreed=near&ori[j]&(np.abs((tan[j]*t).sum(-1))>=o.COS)
    px=np.rint(arms).astype('i4')
    on=np.all((px>=0)&(px<n),axis=-1)
    i,j=px.clip(0,n-1).transpose(4,0,1,2,3)
    visible=on&mask[j,i]
    span=np.linalg.norm(np.diff(arms,axis=3),axis=-1).sum(-1)*512/n
    ok=(agreed.mean(-1)>=.55)&(visible.mean(-1)>=.8)&(span>=3.)
    junction=np.zeros((a,b),bool) if fork is None else fork.query(root)[0]<=3.*n/512.
    match=ok[:,:,0]&ok[:,:,1]&(~side|(ok[:,:,2]&junction))
    valid=(near[:,:,3].mean(-1)>=.55)&(visible[:,:,3].mean(-1)>=.80)
    return match&valid
def evaluate(case):
    model=case['models']['connected'];c=case['id'];paths=model['paths']
    links=junctions(paths);side=np.array([v['side'] for v in links])
    selected={p['id']:p for p in paths if p['parent'] is not None}
    assert [v['child'] for v in links]==list(selected)
    pts=np.stack([np.vstack([v['arms'].reshape(-1,3),v['root']]) for v in links])
    results=[]
    with ZipFile(ARCH/(c+'.zip')) as z:
        for h,camera in model['cameras'].items():
            P=np.asarray(camera['P']);n=camera['size'];a=camera['frame']
            proj=o.uv(P,pts)
            positions=np.vstack([np.zeros((1,2)),o.NEG[[0,2,4,6]]*n/512])
            x=proj[None]+positions[:,None,None,:]
            ref=o.reference(mask(z,c,h,a))
            anchor=assess(x,ref,side,n)
            assert np.array_equal(anchor,o.links_eval(links,P,ref,positions)['hit'])
            prefix=c+'/'+h+'/masks/frame_'
            pool=sorted(int(v[-8:-4]) for v in z.namelist() if v.startswith(prefix))
            trials=sorted([j for j in pool if 0<abs(a-j)<=2])
            if not trials:continue
            base=SEP/(c+'_'+h+'.npz')
            assert sha(base)==read(SEP/'freeze.json')[base.name]
            with np.load(base,allow_pickle=False) as g:direct=g['direct']
            imgs,_=xa(z,c,h,np.array(sorted(trials+[a])))
            engine=cv.DISOpticalFlow_create(cv.DISOPTICAL_FLOW_PRESET_MEDIUM)
            scores={k:[] for k in ('static','direct','dis')}
            quality=[]
            for j in trials:
                m=mask(z,c,h,j)
                if m.sum()<25:continue
                try:ref=o.reference(m)
                except ValueError:continue
                shift=direct[j]-direct[a]
                ab=engine.calc(imgs[a],imgs[j],None);ba=engine.calc(imgs[j],imgs[a],None)
                (mapped,_),good=transform(x,np.broadcast_to(np.array([1.,0.]),x.shape),n,ab,ba,shift)
                # Tangents re-evaluated from the actual mapped arms in assess().
                quality.append(good[0].mean(-1))
                for k,xc in [('static',x),('direct',x+shift),('dis',mapped)]:
                    scores[k].append(assess(xc,ref,side,n))
            for k,frames in scores.items():
                if not frames:continue
                zsum=np.sum(frames,axis=0)
                acceptable=(zsum>=2)&(2*zsum>=len(frames))
                for idx,p in enumerate(selected.values()):
                    if k=='static':
                        assert p['views'][h]['joint_repeat_hits']==int(zsum[0,idx])
                        assert p['views'][h]['joint_repeat_max_shifted']==int(zsum[1:,idx].max())
                    results.append(dict(id=p['id'],view=h,method=k,trials=len(frames),
                       anchor=bool(anchor[0,idx]),stable_input=p['views'][h]['joint_jitter_hits']>=3,
                       hits=int(zsum[0,idx]),negative=int(zsum[1:,idx].sum()),
                       best_negative=int(zsum[1:,idx].max()),persistent=bool(acceptable[0,idx]),
                       max_control_persistent=bool(acceptable[1:,idx].any()),
                       mean_flow_ok=float(np.mean(quality,axis=0)[idx]),eligible_geometry=p['status']!='rejected'))
    save(OUT/'motion'/(c+'.json'),results)
    return [dict(case=c,**v) for v in results]
def main():
    start=time.monotonic();allrows=[]
    for f in sorted((OUT/'cases').glob('*.json')):
        allrows+=evaluate(read(f))
        print('processed',len(allrows),round(time.monotonic()-start,1),flush=True)
    summary=[]
    for k in ('static','direct','dis'):
        v=[r for r in allrows if r['method']==k]
        group={}
        for x in v:group.setdefault((x['case'],x['id']),[]).append(x)
        assert len(group)==164
        stats=dict(method=k,candidates=len(group),view_trials=len(v),frames=sum(r['trials'] for r in v),hits=sum(r['hits'] for r in v),
              shifted_trials=4*sum(r['trials'] for r in v),shifted_hits=sum(r['negative'] for r in v),
              stable_two=sum(sum(s['persistent'] for s in g)>=2 for g in group.values()),
              stable_two_specific=sum(sum(s['persistent'] and s['hits']>s['best_negative'] for s in g)>=2 for g in group.values()),
              anchor_repeat_two=sum(sum(s['anchor'] and s['stable_input'] and s['persistent'] and not s['max_control_persistent'] and s['eligible_geometry'] for s in g)>=2 for g in group.values()))
        print(stats);summary.append(stats)
    table(OUT/'motion.csv',summary)
if __name__=='__main__':main()

