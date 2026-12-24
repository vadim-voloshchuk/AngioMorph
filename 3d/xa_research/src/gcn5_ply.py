"""Local binary PLY export of a frozen mesh. No source images or patient fields."""
from pathlib import Path
import numpy as np
import argparse,io,json,hashlib
ROOT=Path(__file__).resolve().parents[1]/'out'/'five'/'gcn'
def sha(p):
    d=hashlib.sha256()
    with p.open('rb') as f:
        for chunk in iter(lambda:f.read(262144),b''):d.update(chunk)
    return d.hexdigest()
def load(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def write(stream,mats,faces):
    n,v,xyz=mats.shape
    assert n>0 and xyz==3 and faces.shape[1]==3
    assert faces.min()==0 and faces.max()==v-1 and v*n<2**31
    header=f"""ply
format binary_little_endian 1.0
comment Local research only, unit u, disconnected surfaces
element vertex {n*v}
property float x
property float y
property float z
element face {n*len(faces)}
property list uchar int vertex_indices
end_header
""".encode('ascii')
    stream.write(header)
    for mesh in mats:
        assert np.isfinite(mesh).all()
        stream.write(mesh.astype('<f4',copy=False).tobytes())
    records=np.empty(len(faces),dtype=[('k','u1'),('v','<i4',3)])
    records['k']=3
    for i in range(n):
        records['v']=faces+i*v
        stream.write(records.tobytes())
    assert stream.tell()==len(header)+12*n*v+13*n*len(faces)
def export(name,mode='safe'):
    manifest=load(ROOT/'freeze.json');images=load(ROOT/'render_freeze.json')
    if name not in manifest or mode not in ('mesh','gcn','geometric','no_graph','safe'):raise ValueError('unknown pair or mode')
    d=ROOT/'pred'/name
    assert sha(d/'frozen.json')==manifest[name] and sha(d/'render.json')==images[name]
    values=d/(mode+'.npy')
    expected=load(d/'render.json')['safe_sha'] if mode=='safe' else load(d/'frozen.json')[mode]
    assert sha(values)==expected
    assert sha(ROOT/'faces.npy')==load(ROOT/'render_protocol.json')['faces']
    mats=np.load(values,mmap_mode='r',allow_pickle=False)
    faces=np.load(ROOT/'faces.npy',allow_pickle=False)
    out=ROOT/'ply';out.mkdir(exist_ok=True)
    file=out/(name+'_'+mode+'.ply')
    with file.open('xb') as f:write(f,mats,faces)
    return file
def test():
    # Two synthetic tetrahedra, second shell must not reference the first.
    v=np.array([[0,0,0],[1,0,0],[0,1,0],[0,0,1]],float)
    f=np.array([[0,2,1],[0,1,3],[1,2,3],[0,3,2]])
    stream=io.BytesIO()
    write(stream,np.array([v,2+v]),f)
    raw=stream.getvalue().split(b'end_header\n')[1]
    assert np.array_equal(np.frombuffer(raw[:96],'<f4').reshape(8,3),np.vstack([v,2+v]))
    faces=np.frombuffer(raw[96:],dtype=[('k','u1'),('v','<i4',3)])
    assert np.all(faces['k']==3) and np.array_equal(faces['v'][4:],f+4)
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--pair',default=None)
    p.add_argument('--mode',default='safe')
    a=p.parse_args()
    test()
    if a.pair:export(a.pair,a.mode)
    else:print('Synthetic binary PLY round-trip passed')

