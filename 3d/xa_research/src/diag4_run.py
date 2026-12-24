"""Fit entirely on input pairs, then score on fixed control frames."""
from diag4 import (np,cv,render,describe,compare,dice,fields,tune,variants,GAIN,
                   MODELS,test,motion_stats,cyclic_test)
from pathlib import Path
from zipfile import ZipFile
import gc,ctypes,hashlib,time,csv,json

ROOT=Path(__file__).resolve().parents[2]
SRC=ROOT/'research/out/four'
OUT=ROOT/'research/out/diag4'
SYNC=ROOT/'sync/out'
ARCH=Path('../work/batch/archives')


def read(p):
    return json.loads(p.read_text(encoding='utf-8-sig'))


def save(p,data):
    p.write_text(json.dumps(data,indent=2,allow_nan=False),encoding='utf8')


def csvout(p,rows):
    with p.open('w',encoding='utf8',newline='') as fp:
        wr=csv.DictWriter(fp,fieldnames=rows[0].keys());wr.writeheader();wr.writerows(rows)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def peak():
    if not hasattr(ctypes,'windll'):return None
    class Memory(ctypes.Structure):
        _fields_=[('size',ctypes.c_ulong),('faults',ctypes.c_ulong),
                  ('peak',ctypes.c_size_t),('other',ctypes.c_size_t*7)]
    m=Memory();m.size=ctypes.sizeof(m)
    if ctypes.windll.psapi.GetProcessMemoryInfo(ctypes.c_void_p(-1),ctypes.byref(m),m.size):
        return round(m.peak/2**20,2)


def mask(z,c,k,i):
    raw=z.read(f'{c}/{k}/masks/frame_{int(i):04d}.png')
    return (cv.imdecode(np.frombuffer(raw,'u1'),0)>0).astype('u1')


def source(key):
    d=SRC/key
    assert sha(d/'fit.json')==read(SRC/'freeze.json')[key]
    meta=read(d/'fit.json')
    assert sha(d/'motion.npz')==meta['sha']
    fit=SYNC/'check3d/pred'/key/'fit.json'
    assert sha(fit)==read(SYNC/'check3d/freeze.json')[key]
    with np.load(d/'motion.npz',allow_pickle=False) as f:
        motion={q:f[q] for q in ('xyz','ids','quality','local','periodic','cardiac','global')}
    return meta,read(fit)['cameras'],motion


def train(key):
    meta,cams,d=source(key)
    c,pair=key.split('_')
    x=d['xyz']
    b,ac,_,_=fields(x,d['local'])
    scores=np.empty((12,len(GAIN),2))
    with ZipFile(ARCH/(c+'.zip')) as z:
        for side,k in enumerate(pair):
            P=np.array(cams[k])
            for h,i in enumerate(d['ids'][:,side]):
                m=mask(z,c,k,i)
                for g,(a,v) in enumerate(GAIN):
                    scores[h,g,side]=dice(m,render(P,x+a*b+v*ac[h],len(m)))
        gain=tune(scores,d['ids'],d['quality'])
        values=np.empty((len(MODELS),12,2,9))
        for side,k in enumerate(pair):
            P=np.array(cams[k])
            ref=[describe(mask(z,c,k,i)) for i in d['ids'][:,side]]
            for j,(name,field) in enumerate(variants(x,d,gain)):
                assert name==MODELS[j]
                for h in range(12):
                    values[j,h,side]=compare(ref[h],describe(render(P,x+field[h],len(ref[h][0]))))
            del ref
    dest=OUT/(key+'.npz')
    np.savez_compressed(dest,inputs=values,gain=gain)
    return dict(sha=sha(dest),src=meta['sha'],held=bool(meta['held']))


def evaluate(key,rec,sel):
    assert sha(OUT/(key+'.npz'))==rec['sha']
    meta,cams,d=source(key)
    assert rec['src']==meta['sha']
    c=meta['case'];h=meta['held']
    assert h and h not in meta['pair']
    P=np.array(cams[h])
    x=d['xyz']
    with np.load(OUT/(key+'.npz'),allow_pickle=False) as f:
        gain=f['gain'];inputs=f['inputs']
    frames=np.array([i for k,i,j in sel if k==key])
    bins=np.array([j for k,i,j in sel if k==key])
    with ZipFile(ARCH/(c+'.zip')) as z:
        refs=[describe(mask(z,c,h,i)) for i in frames]
    control=np.empty((len(MODELS),len(frames),9))
    phases=np.empty((len(frames),12,9))
    for j,(name,field) in enumerate(variants(x,d,gain)):
        for i in range(12):
            where=np.flatnonzero(bins==i)
            if not len(where) and name!='local':continue
            pred=describe(render(P,x+field[i],len(refs[0][0])))
            if name=='local':
                for a,ref in enumerate(refs):
                    phases[a,(i-int(bins[a]))%12]=compare(ref,pred)
                control[j,where]=phases[where,0]
            else:
                for a in where:
                    control[j,a]=compare(refs[a],pred)
    assert np.allclose(control[MODELS.index('local')],phases[:,0])
    assert np.allclose(control[MODELS.index('shift6')],phases[:,6])
    np.savez_compressed(OUT/(key+'_held.npz'),control=control,phases=phases,bins=bins,frames=frames)
    return len(frames)


def main():
    start=time.monotonic()
    OUT.mkdir(exist_ok=True,parents=True)
    phantom=test()
    lock={}
    keys=sorted(read(SRC/'freeze.json'))
    assert len(keys)==16
    for i,k in enumerate(keys):
        lock[k]=train(k)
        gc.collect()
        print('fit',i+1,peak(),flush=True)
    save(OUT/'freeze.json',dict(records=lock,code=sha(Path(__file__)),
        lib=sha(Path(__file__).with_name('diag4.py')),methods=MODELS,synthetic=phantom))
    with (SYNC/'cycle/frames.csv').open(encoding='utf-8-sig') as fp:
        sel=[(r['key'],int(r['frame']),int(r['bin'])) for r in csv.DictReader(fp)
             if r['offset']=='0' and r['cut']=='largest']
    assert len(sel)==173
    total=0
    for i,k in enumerate([k for k in keys if lock[k]['held']]):
        total+=evaluate(k,lock[k],sel)
        gc.collect()
        print('test',i+1,peak(),flush=True)
    assert total==173
    save(OUT/'run.json',dict(seconds=time.monotonic()-start,peak=peak(),frames=total))


if __name__=='__main__':
    main()
