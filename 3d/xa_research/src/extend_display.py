"""Add new motion layers to private viewer assets in a new directory."""
from pathlib import Path
import numpy as np
import hashlib,json,base64
R=Path(__file__).resolve().parents[1]
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def load(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def build():
    dest=R/'out/follow_display';dest.mkdir(parents=True,exist_ok=True)
    records={}
    for p in sorted((R/'out/display').glob('*.js')):
        key=p.stem;s=p.read_text(encoding='utf8')
        assert s.startswith('loadModel(') and s.endswith(');')
        v=json.loads(s[10:-2])
        v['modes']={m:val for m,val in v['modes'].items() if m in ('local','cardiac')}
        for folder,names in [('dualclock',['dual','dual_motion','dual_still','single']),('rigidgraph',['arap','rank2'])]:
            d=R/'out'/folder;f=d/(key+'.npz')
            assert sha(f)==load(d/'freeze.json')[key]['sha']
            with np.load(f,allow_pickle=False) as data:
                for m in names:
                    src=data[m]
                    assert src.shape==(12,7000,3) and np.isfinite(src).all() and np.max(np.abs(src))<327
                    arr=np.round(src*100).astype('<i2')
                    assert np.max(abs(arr/100-src))<.0051
                    v['modes'][m]=base64.b64encode(arr.tobytes()).decode('ascii')
        f=dest/p.name
        f.write_text('loadModel('+json.dumps(v,separators=(',',':'))+');',encoding='utf8')
        records[key]=sha(f)
    assert len(records)==16
    (dest/'hashes.json').write_text(json.dumps(records),encoding='utf8')
    print('verified',len(records))
if __name__=='__main__':build()
