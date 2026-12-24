"""Local-only animated surface derived from the biggest calibrated two-view hull.
Conditional unit coordinates, no inference of patient-space millimetres.
"""
from dc6_select import *
from gcn5_render import paint,normals
from skimage.measure import marching_cubes
import base64,struct,cv2 as cv,gc
cv.setNumThreads(1)
DEST=D/'surfaces'
def mesh(xyz,center,length):
    # Reduce 2x in each direction by exact occupancy fractions. Choose a
    # volume-preserving voxel rank before marching cubes. Keep disconnected parts.
    side=200
    step=length/side
    idx=np.floor((xyz.astype(float)-center)/step+side*.5).astype('i')
    assert idx.min()>=0 and idx.max()<side
    grid=np.zeros((side+2,)*3,'f')
    np.add.at(grid,tuple((idx+1).T),.125)
    y=ndi.gaussian_filter(grid,.58,mode='constant')
    del grid
    a=y[y>0]
    k=int(round(len(xyz)/8))
    threshold=np.partition(a,-k)[-k]
    z=float(threshold)*.999
    v,f,_,_=marching_cubes(y,level=z,allow_degenerate=False)
    v=(v.astype(float)-.5-.5*side)*step+center
    f=f.astype('<u4')
    tri=normals(v,f)
    if np.sum((v[f[:,0]]-center)*tri)<0:f=f[:,::-1].copy()
    return v,f,z
def surface_motion(v,x,dx):
    # Continuous local weighted averages, evaluated independently of any
    # hidden-view residual. Neighbour contributions smoothly taper to zero.
    results=[]
    tree=cKDTree(x)
    for i in range(0,len(v),4800):
        d,j=tree.query(v[i:i+4800],k=32)
        w=np.exp(-.5*(d/3.2)**2)*(1-d/d[:,-1:].clip(.01))**2
        w/=w.sum(1,keepdims=True).clip(1.e-7)
        w*=np.exp(-.5*(d[:,:1]/10.)**2)
        results.append(np.stack([np.einsum('ij,ijk->ik',w,t[j]) for t in dx]).astype('f'))
    return np.concatenate(results,axis=1)
def safe(v,f,dx):
    # No per-triangle normal reversals or area collapse at phases and midpoints.
    ref=normals(v,f)
    denom=(ref*ref).sum(-1)
    assert np.min(denom)>0
    # Dot with rest normal is quadratic in the interpolation parameter.
    # Check endpoints AND the internal minimizer over the full interval.
    def bounds(alpha):
        minimum=1.
        for i in range(len(dx)):
            a=v+alpha*dx[i]
            b=v+alpha*dx[(i+1)%len(dx)]
            e=a[f[:,1:]]-a[f[:,:1]]
            de=(b[f[:,1:]]-b[f[:,:1]])-e
            def evaldot(x):return np.sum(np.cross(x[:,0],x[:,1])*ref,1)/denom
            c=evaldot(e);q=evaldot(de);end=evaldot(e+de);l=end-c-q
            t=np.clip(-l/(2*np.maximum(q,1.e-15)),0.,1.)
            minimum=min(minimum,float(np.minimum(c,end).min()),float((c+t*(l+t*q)).min()))
            if minimum<.12:break
        return minimum
    for alpha in (1.,.75,.5,.25,.125,0.):
        a=bounds(alpha)
        if a>=.12:return dx*alpha,alpha,a
    raise AssertionError
def support(v,dx,P,t):
    # Fraction of phases whose projections lie within two 176-grid pixels
    # of each thresholded input mask, including its measured nuisance drift.
    hit=np.zeros((2,len(v)),int)
    both=np.zeros(len(v),int)
    for j,d in enumerate(dx):
        good=np.ones(len(v),bool)
        for k,M in enumerate(P):
            b=str(k)
            idx=t['sel'+b][j]
            y=project(M,v+d)+t['drift'+b][idx]
            mask=t['mask'+b][idx]>.25
            dist=cv.distanceTransform((~mask).astype('u1'),cv.DIST_L2,cv.DIST_MASK_PRECISE)
            sample=ndi.map_coordinates(dist,y.T[::-1],order=1,mode='constant',cval=999.)
            ok=sample<=2.
            hit[k]+=ok;good&=ok
        both+=good
    return np.vstack([both,hit]).astype('u1')
def align4(x,c=b'\0'):return x+c*((4-len(x)%4)%4)
def glb(p,v,f,dx,sup):
    # 1 display unit = 1 mm in GLB rendering space ONLY. No physical calibration.
    views=[];access=[];data=bytearray()
    def add(a,typ,comp=5126,target=None,normalized=False):
        a=np.ascontiguousarray(a)
        item=dict(buffer=0,byteOffset=len(data),byteLength=a.nbytes)
        if target:item.update(target=target)
        views.append(item);data.extend(align4(a.tobytes()))
        z=dict(bufferView=len(views)-1,componentType=comp,count=len(a),type=typ)
        if normalized:z.update(normalized=True)
        if comp==5126 and typ in ('VEC3','SCALAR'):
            z.update(min=a.reshape(len(a),-1).min(0).tolist(),max=a.reshape(len(a),-1).max(0).tolist())
        access.append(z)
        return len(access)-1
    pos=add((v*.001).astype('<f4'),'VEC3',target=34962)
    idx=add(f.ravel().astype('<u4'),'SCALAR',5125,34963)
    color=np.stack([np.interp(sup[0],[0,6,12],x) for x in ([200,255,42],[94,200,215],[108,100,191])],1).astype('u1')
    rgba=np.column_stack([color,np.full(len(color),255,dtype='u1')])
    rgb=add(rgba,'VEC4',5121,34962,True)
    def smooth(x):
        area=normals(x,f)
        vec=np.stack([sum(np.bincount(f[:,j],weights=a,minlength=len(x)) for j in range(3)) for a in area.T],1)
        length=np.linalg.norm(vec,axis=1)
        assert np.min(length)>0
        return (vec/length[:,None]).astype('<f4')
    norm=smooth(v)
    normal=add(norm,'VEC3',target=34962)
    targets=[{'POSITION':add((d*.001).astype('<f4'),'VEC3',target=34962),
              'NORMAL':add(smooth(v+d)-norm,'VEC3',target=34962)} for d in dx]
    ts=add((np.arange(13)/6).astype('<f4'),'SCALAR')
    weights=add(np.eye(12,dtype='<f4')[np.arange(13)%12].ravel(),'SCALAR')
    g=dict(asset=dict(version='2.0',generator='AngioMorph research',extras={'u_per_display_meter':1000,'calibrated_mm':False,
        'color':'joint two-view support over 12 input phases, not a probability','time':'loop duration for display only'}),
        scene=0,scenes=[{'nodes':[0]}],nodes=[{'mesh':0}],
        meshes=[dict(primitives=[dict(attributes={'POSITION':pos,'NORMAL':normal,'COLOR_0':rgb},indices=idx,material=0,targets=targets)],weights=[0.]*12)],
        materials=[dict(doubleSided=True,pbrMetallicRoughness={'metallicFactor':.08,'roughnessFactor':.5})],
        animations=[dict(samplers=[dict(input=ts,output=weights,interpolation='LINEAR')],channels=[dict(sampler=0,target=dict(node=0,path='weights'))])],
        buffers=[dict(byteLength=len(data))],bufferViews=views,accessors=access)
    meta=align4(json.dumps(g,separators=(',',':'),allow_nan=False).encode(),b' ')
    with p.open('wb') as out:
        out.write(struct.pack('<4sIIII4s',b'glTF',2,28+len(meta)+len(data),len(meta),int.from_bytes(b'JSON','little'),meta[:4]))
        out.write(meta[4:]);out.write(struct.pack('<I4s',len(data),b'BIN\0'));out.write(data)
    return color
def reload_glb(p):
    data=p.read_bytes()
    sig,ver,n,m,typ=struct.unpack_from('<4sIII4s',data)
    assert sig==b'glTF' and ver==2 and n==len(data) and typ==b'JSON'
    g=json.loads(data[20:20+m])
    size,tag=struct.unpack_from('<I4s',data,20+m)
    assert size==len(data)-m-28 and tag==b'BIN\0'
    def arr(i,t,n):
        acc=g['accessors'][i];b=g['bufferViews'][acc['bufferView']]
        assert b['byteOffset']%4==0 and b['byteLength']==n*np.dtype(t).itemsize*acc['count']
        return np.frombuffer(data,t,acc['count']*n,28+m+b['byteOffset']).reshape(-1,n)
    pr=g['meshes'][0]['primitives'][0]
    norm=arr(pr['attributes']['NORMAL'],'<f4',3)
    assert np.max(abs(np.linalg.norm(norm,axis=1)-1))<1.e-5
    color=arr(pr['attributes']['COLOR_0'],'u1',4)
    assert np.min(color[:,3])==255 and len(color)==len(norm)
    for r in pr['targets']:
        assert np.max(abs(np.linalg.norm(norm+arr(r['NORMAL'],'<f4',3),axis=1)-1))<1.e-5
    v=arr(pr['attributes']['POSITION'],'<f4',3).astype(float)*1000
    f=arr(pr['indices'],'<u4',1).reshape(-1,3)
    dx=np.stack([arr(a['POSITION'],'<f4',3)*1000 for a in pr['targets']])
    assert f.max()<len(v) and dx.shape==(12,len(v),3)
    sample=g['animations'][0]['samplers'][0]
    assert np.array_equal(arr(sample['output'],'<f4',1).reshape(13,12),np.eye(12)[np.arange(13)%12])
    assert np.allclose(arr(sample['input'],'<f4',1).ravel(),np.arange(13)/6)
    return v,f,dx
def ply(p,v,f,color):
    points=np.zeros(len(v),dtype=[('xyz','<f4',3),('rgb','u1',3)])
    points['xyz']=v;points['rgb']=color
    faces=np.zeros(len(f),dtype=[('n','u1'),('f','<i4',3)])
    faces['n']=3;faces['f']=f
    header=f"""ply
format binary_little_endian 1.0
comment AngioMorph conditional u scale
element vertex {len(v)}
property float x
property float y
property float z
property uchar red
property uchar green
property uchar blue
element face {len(f)}
property list uchar int vertex_indices
end_header
""".encode('ascii')
    with p.open('wb') as out:out.write(header);points.tofile(out);faces.tofile(out)
    with p.open('rb') as cin:
        assert cin.read(len(header))==header
        assert np.array_equal(np.fromfile(cin,dtype=points.dtype,count=len(v)),points)
        assert np.array_equal(np.fromfile(cin,dtype=faces.dtype,count=len(f)),faces) and cin.read()==b''
def render_mesh(v,f,P,n):
    buf=np.zeros((n,n+1),np.int32)
    for i in range(0,len(f),20000):paint(v,f[i:i+20000],P,buf)
    return buf.cumsum(axis=1)[:,:n]>0
def encode(x):return base64.b64encode(np.ascontiguousarray(x).tobytes()).decode()
def build(key,h,pose):
    src=D/'pairs'/(key+'.npz');assert sha(src)==h
    p=DEST/key;p.mkdir(parents=True,exist_ok=True)
    with np.load(src,allow_pickle=False) as z:
        o=z['center'];size=float(z['size']);P=z['P'];masks=z['masks'];x=z['x'].astype(float)
        v,f,th=mesh(z['xyz'][z['ismain']],o,size)
    shift=np.array(pose['d'])
    P=np.stack([shift_world(Q,shift) for Q in P])
    raw=OUT/'five/dyna'/(key+'.npz')
    dx=frozen_field('dyna',key,'dyna_prior_ac')
    v=v+shift
    disp,amp,minimum=safe(v,f,surface_motion(v,x+shift,dx))
    src=OUT/'dualclock'/(key+'-train.npz')
    assert sha(src)==read(OUT/'dualclock/inputs.json')[key]
    with np.load(src,allow_pickle=False) as z:
        t={k:z[k] for k in z if k.startswith(('sel','mask','drift','P'))}
        cams=[shift_world(t['P'+b].astype(float),shift) for b in '01']
    sup=support(v,disp,cams,t)
    del t
    g=p/'motion.glb'
    color=glb(g,v,f,disp,sup)
    ply(p/'base.ply',v,f,color)
    v1,f1,d1=reload_glb(g)
    assert np.array_equal(f1,f) and np.max(np.abs(v-v1))<2.e-5 and np.max(np.abs(d1-disp))<1.e-5
    info=dict(units='conditional u',original_from_export_translation=(-shift).tolist(),camera=P.tolist(),
              native_size=len(masks[0]),support='joint input mask proximity, 2 px on 176 raster')
    write(p/'cameras.json',info)
    np.savez_compressed(p/'fields.npz',v=v.astype('f'),triangles=f,displacement=disp,support=sup)
    # Verify both input projections after decoding the actual GLB.
    ds=[];images=[]
    for Q,m in zip(P,masks):
        a=render_mesh(v1,f1,Q,len(m))
        b=render_mesh(v,f,Q,len(m))
        assert np.count_nonzero(a^b)/max(1,a.sum())<.001
        ds.append(float(2*(a&m).sum()/(a.sum()+m.sum())))
        rgb=np.zeros(m.shape+(3,),np.uint8)
        rgb[:]=[34,25,15];rgb[a&m]=[182,207,54];rgb[a&~m]=[60,137,255];rgb[m&~a]=[220,114,208]
        images.append(encode(cv.imencode('.png',cv.resize(rgb,(384,384),interpolation=cv.INTER_AREA))[1]))
    qdisp=np.rint(disp*100)
    assert np.max(abs(qdisp))<32767
    payload=dict(key=key,v=encode(v1.astype('<f4')),f=encode(f.astype('<u4')),sup=encode(sup[0]),d=encode(qdisp.astype('<i2')),
                 n=len(v1),a=amp,images=images,input_dice=ds)
    (p/'view.js').write_text('showSurface('+json.dumps(payload,separators=(',',':'))+');',encoding='ascii')
    files={f.name:sha(f) for f in p.iterdir() if f.name in ['base.ply','motion.glb','fields.npz','view.js','cameras.json']}
    return dict(files=files,n=len(v1),faces=len(f),amp=amp,threshold=th,normal_margin=minimum,
                support=float(sup[0].mean()/12),input_dice=ds)
def main():
    DEST.mkdir(parents=True,exist_ok=True)
    src=read(D/'pairs/freeze.json');poses=read(D/'adaptive/freeze.json')
    protocol=dict(source=sha(__file__),inputs=sha(D/'pairs/freeze.json'),poses=sha(D/'adaptive/freeze.json'),fields=sha(OUT/'five/dyna/freeze.json'))
    cfg=DEST/'protocol.json'
    if cfg.exists():assert read(cfg)==protocol
    else:write(cfg,protocol)
    records={}
    for i,(key,h) in enumerate(src.items()):
        tic=time.perf_counter()
        rec=DEST/key/'done.json'
        if rec.exists():
            a=read(rec)
            assert all(sha(rec.parent/k)==v for k,v in a['files'].items())
        else:
            a=build(key,h,poses[key])
            write(rec,a)
        records[key]=a;gc.collect()
        print('models',i+1,round(time.perf_counter()-tic,1),'sec',flush=True)
    assert len(records)==16
    write(DEST/'freeze.json',records)
if __name__=='__main__':main()
