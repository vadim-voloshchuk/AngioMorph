"""Local-only rendering of frozen sample positions and repeat stability."""
import base64, json, os
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
import spread8 as s
import radius7_keys as r
from dc6_select import sha,read,write,D

R=D.parents[1]
OUT=D.parent/'eight'/'detail'
CODES=('linear','local','axis','best')
CHOICES=('uniform_pps','cube16_uniform','cube16_axis','best4')
def package(index,tag,points,out=OUT):
    x=points[0]
    assert x.shape==(7000,3) and np.isfinite(points).all()
    # Seven independent draws of the SAME geometry. Radius is three grid steps.
    seen=np.stack([cKDTree(y).query(x,workers=1)[0]<=1.08+1.e-5 for y in points[1:]]).sum(0)
    assert len(points)==8 and seen.min()>=0 and seen.max()<=7
    p=out/f'set_{index:02d}_{tag}.ply'
    header=('ply\nformat binary_little_endian 1.0\ncomment model units, sampling repeatability only\n'
            'element vertex 7000\nproperty float x\nproperty float y\nproperty float z\n'
            'property uchar repeat_count\nproperty uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n')
    a=np.empty(7000,dtype=[('xyz','<f4',(3,)),('hits','u1'),('rgb','u1',(3,))])
    a['xyz']=x;a['hits']=seen
    u=seen[:,None]/7
    a['rgb']=np.rint((1-u)*[252,166,90]+u*[81,224,204])
    path=p.relative_to(R).as_posix()
    p.write_bytes(header.encode('ascii')+a.tobytes())
    assert len(p.read_bytes())==len(header)+16*7000
    check=np.frombuffer(p.read_bytes()[len(header):],dtype=a.dtype)
    assert np.array_equal(check,a)
    buf=np.column_stack([x,seen]).astype('<f4')
    assert np.max(abs(buf[:,:3]-x))<2.e-5
    return dict(points=base64.b64encode(buf.tobytes()).decode('ascii'),path=path)
def main():
    OUT.mkdir(exist_ok=True,parents=True)
    records=read(s.OUT/'sources.json')
    assert records['protocol']==sha(s.OUT/'protocol.json')
    info=read(s.OUT/'protocol.json')
    assert info['code']==sha(s.__file__) and s.SEEDS[0]==37
    prior=read(r.FREEZE)['pairs']
    sources=read(D/'pairs/freeze.json')
    studies=sorted(set(k.split('_')[0] for k in sources))
    examples=[];stats={}
    for i,(key,h) in enumerate(sorted(sources.items())):
        case,pair=key.split('_')
        pos,n,spacing=s.select(key,h,prior[key])
        assert pos.shape==(8,5,7000,3) and s.digest(pos)==records['content'][i]
        samples={tag:package(i+1,tag,pos[:,s.METHODS.index(method)]) for tag,method in zip(CODES,CHOICES)}
        print('exported',i+1,flush=True)
        examples.append(dict(label=f'Исследование {1+studies.index(case):02d} · {pair}',samples=samples))
        for a in samples.values():stats[a['path']]=sha(R/a['path'])
    assert len(examples)==16 and len(stats)==64 and len(studies)==6
    template=(R/'src/detail8_view.html').read_text(encoding='utf8')
    assert template.count('/*DATA*/')==1
    page=template.replace('/*DATA*/',json.dumps(examples,separators=(',',':'),ensure_ascii=False))
    (R/'detail8.html').write_text(page,encoding='utf8')
    write(OUT/'freeze.json',dict(input=sha(s.OUT/'sources.json'),files=stats,html=sha(R/'detail8.html')))
    print('sets',len(examples),'PLY',len(stats),'points',7000*len(stats))
if __name__=='__main__':main()
