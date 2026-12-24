"""Local-only inspector package from binary annotations and locked two-view outputs.

The JSON contains case-local codes, derived geometric data and binary masks.
Keep it private. Only this Python source, without its output, is distributable.
No XA image reader, third-view registration, network or GPU is used here.
"""
import junction10 as j
from junction10 import Path,cv,np,csv,io,ZipFile,read,sha,check,hashlib,time,argparse
from cal6 import shift_world
from ceiling import render
import base64,json,os,math

BASE=j.HOME/'out/ten'
CLINICAL=BASE/'occupancy/clinical'
PRED=BASE/'occupancy/pred'
DEST=BASE/'inspector/data.json'
COUNT=7000

def encoded(values):
    a=np.asarray(values,dtype='<f4',order='C')
    check(np.isfinite(a).all(),'Nonfinite inspector values')
    return base64.b64encode(a.tobytes()).decode('ascii')
def decode(line,shape):
    a=np.frombuffer(base64.b64decode(line,validate=True),dtype='<f4').reshape(shape)
    check(np.isfinite(a).all(),'Invalid float array')
    return a
def png(a):
    mask=np.ascontiguousarray(a>0,dtype=np.uint8)*255
    ok,raw=cv.imencode('.png',mask,[cv.IMWRITE_PNG_COMPRESSION,6])
    check(ok and mask.ndim==2,'Binary PNG conversion failed')
    return base64.b64encode(raw).decode('ascii')
def unpack(s,n):
    raw=base64.b64decode(s,validate=True)
    check(raw.startswith(b'\x89PNG\r\n\x1a\n'),'Invalid PNG')
    p=8
    while p<len(raw):
        check(raw[p+4:p+8] in (b'IHDR',b'IDAT',b'IEND'),'Unexpected PNG metadata')
        p+=12+int.from_bytes(raw[p:p+4],'big')
    check(p==len(raw),'Corrupt PNG')
    a=cv.imdecode(np.frombuffer(raw,'u1'),cv.IMREAD_UNCHANGED)
    check(a.dtype==np.uint8 and a.shape==(n,n) and np.all((a==0)|(a==255)),'Invalid binary PNG')
    return a>0
def dice(a,b):
    return float(2*(a&b).sum()/(a.sum()+b.sum()))

def rays(P,x,n):
    # Camera third row is the optical axis. Keep the depth in world units.
    norm=np.linalg.norm(P[2,:3])
    check(np.isfinite(norm) and norm>1.e-10,'Bad camera')
    raw=x@P[:,:3].T+P[:,3]
    check(np.all(raw[:,2]>0),'Nonpositive depth')
    ij=np.floor(raw[:,:2]/raw[:,2:]+.5).astype('i4')
    check(np.all((ij>=0)&(ij<n)),'Outside input detector')
    return ij[:,0]+n*ij[:,1],raw[:,2]/norm

def depth_span(x,ids,cameras,n):
    # Full largest component, never the 7000-point sample, defines min/max.
    result=np.zeros(len(ids))
    for P in cameras:
        pixel,z=rays(P,x,n)
        low=np.full(n*n,np.inf)
        high=np.full(n*n,-np.inf)
        np.minimum.at(low,pixel,z)
        np.maximum.at(high,pixel,z)
        v=pixel[ids]
        reach=high[v]-low[v]
        check(np.all(np.isfinite(reach)&(reach>=0)),'Invalid depth span')
        # Deterministic independent spot check of the pixel extrema.
        for i in np.linspace(0,len(ids)-1,min(len(ids),9),dtype=int):
            check(np.isclose(np.ptp(z[pixel==v[i]]),reach[i],rtol=0.,atol=1.e-10),'Ray reduction error')
        result=np.maximum(result,reach)
    return result

def median_frame(frames,times):
    limit=max(r[2] for r in frames.values())
    allowed=sorted(i for i,row in frames.items() if 4*row[2]>=3*limit)
    values=np.asarray([times[i] for i in allowed],float)
    check(np.isfinite(values).all() and (np.diff(values)>0).all(),'Invalid acquisition order')
    return allowed[(len(allowed)-1)//2]  # earlier observed time for an even-size median tie

def manual_mask(z,c,k,i):
    records=j.manual(z,c,k)
    if i is None:
        raw=z.read(c+'/frames.csv')
        times={int(r['frame_index_0']):float(r['relative_ms']) for r in
               csv.DictReader(io.StringIO(raw.decode('utf-8-sig'))) if r['view']==k and r['annotation']=='manual'}
        i=median_frame(records,times)
    check(i in records,'Missing manual frame')
    filename,digest,count=records[i]
    payload=z.read(c+'/'+filename)
    check(hashlib.sha256(payload).hexdigest()==digest,'Mask integrity mismatch')
    m=cv.imdecode(np.frombuffer(payload,np.uint8),cv.IMREAD_GRAYSCALE)>0
    check(m.ndim==2 and len(m)==m.shape[1] and m.sum()==count,'Unexpected binary mask')
    return int(i),m

def node_list(pred):
    output=[]
    for i,model in enumerate(pred.geometry):
        x=model[0]
        tips=x+5.*model[1:]
        meta=pred.measurements[i]
        # Three-arm support in layout 37. The additional centre test is not part of this flag.
        check(np.allclose(np.linalg.norm(tips-x,axis=1),5.,atol=1.e-7),'Arm scale mismatch')
        output.append(dict(xyz=x.tolist(),arms=tips.tolist(),thin=bool(meta[0]),
                           support=bool(pred.support[3,0,i,6:].all()),gap=float(meta[2]),err=float(meta[1])))
    return output

def masks(meta,xyz,offset,mask0,P0,archives):
    pair=meta['pair']
    held=meta['held']
    check(meta['fit_views']==list(pair) and len(pair)==2 and held not in list(pair)
          and set(meta['frames']['guarded'])==set(pair),'View disjointness')
    case=meta['case']
    result=[]
    with ZipFile(archives/(case+'.zip')) as z:
        for i,name in enumerate([*pair]+([held] if held else [])):
            H=np.asarray(meta['cameras'][name],float)
            flag=name==held
            idx,truth=manual_mask(z,case,name,None if flag else int(meta['frames']['guarded'][name]))
            if not flag:
                check(np.array_equal(truth,mask0[i]) and np.array_equal(H,P0[i]),'Frozen input mismatch')
                H=shift_world(H,offset)
                expected=j.project(P0[i],xyz.astype(float)-offset)
                check(np.max(abs(expected-j.project(H,xyz)))<1.e-7,'Compensated camera mismatch')
            n=len(truth)
            model=render(H,xyz,n)>0
            result.append(dict(name=name,held=flag,n=n,frame=idx,P=H.ravel().tolist(),
                               mask=png(truth),render=png(model),dice=dice(truth,model)))
    return result

def build(key,pred,locks,archives):
    source=j.SOURCE/(key+'.npz')
    clinical=CLINICAL/source.name
    layout=j.LAYOUT/source.name
    prior=PRED/source.name
    meta=j.CAMERAS/'pred'/key/'fit.json'
    check(sha(source)==locks['pair'][key]==locks['prior'][key]['source'],'Input checksum')
    check(sha(clinical)==locks['states']['files'][key] and sha(prior)==locks['prior'][key]['sha'],'Learned field checksum')
    check(sha(layout)==locks['layouts']['files'][key] and sha(meta)==locks['cams'][key],'Geometry checksum')
    with np.load(source,allow_pickle=False) as g:
        x=g['xyz'][g['ismain']].astype(float)
        P,m,old=g['P'],g['masks'],g['x']
        d=j.displacement(dict(x=old,P=P),locks['variance'][key])
    with np.load(clinical,allow_pickle=False) as g:
        all_pos=g['pos']
        check(hashlib.sha256(memoryview(np.ascontiguousarray(all_pos))).hexdigest()==locks['states']['pos'][key],
              'Position fingerprint')
        xyz=all_pos[0,0].copy()
        ids=g['ids'][0].copy()
        score=g['score'][0].copy()
    check(xyz.shape==(COUNT,3) and score.shape==(COUNT,2) and ids.shape==(COUNT,) and np.issubdtype(ids.dtype,np.integer),
          'Unexpected tag layout')
    check(len(np.unique(ids))==COUNT and ids.min()>=0 and ids.max()<len(x),'Invalid support index')
    check(np.all((score>=0)&(score<=1)),'Score out of range')
    check(np.array_equal(xyz,old+(x[ids]+d-old.astype(float)).astype('f')),'Point provenance mismatch')
    with np.load(layout,allow_pickle=False) as g:
        check(np.array_equal(xyz,g['pos'][0,0]),'Layout replay failed')
    with np.load(prior,allow_pickle=False) as g:
        check(np.array_equal(score,g['score'][ids]),'Score provenance mismatch')
    depth=depth_span(x,ids,P,len(m[0]))
    xyz=np.ascontiguousarray(xyz,dtype='<f4')
    return dict(key=key,xyz=encoded(xyz),depth=encoded(depth),score=encoded(score),
                nodes=node_list(pred),views=masks(read(meta),xyz,d,m,P,archives))

def check_object(obj):
    check(set(obj)=={'key','xyz','depth','score','nodes','views'},'Unknown fields')
    x=decode(obj['xyz'],(COUNT,3))
    depth=decode(obj['depth'],(COUNT,))
    score=decode(obj['score'],(COUNT,2))
    check(depth.min()>=0 and score.min()>=0 and score.max()<=1,'Numeric range')
    for item in obj['nodes']:
        check(set(item)=={'xyz','arms','thin','support','gap','err'},'Junction fields')
        r=np.asarray(item['arms'])-item['xyz']
        check(r.shape==(3,3) and np.allclose(np.linalg.norm(r,axis=1),5.) and item['err']<=j.MAX_GAP and item['gap']>=0,
              'Junction dimensions')
    for i,v in enumerate(obj['views']):
        check(set(v)=={'name','held','n','frame','P','mask','render','dice'} and v['held']==(i==2),'View fields')
        n=v['n'];truth=unpack(v['mask'],n);projection=unpack(v['render'],n)
        check(np.array_equal(render(np.array(v['P']).reshape(3,4),x,n)>0,projection),'Render replay failed')
        check(abs(dice(truth,projection)-v['dice'])<1.e-12,'Overlap changed')
    return len(obj['nodes']),len(obj['views'])

def test():
    # Calibrated optical depth differs from Euclidean ray length off centre.
    P=np.array([[1.,0,4.,0.],[0,1.,4.,0.],[0,0,1.,0.]])
    Q=P.copy();Q[0,3]=3.
    a=np.array([[1.,0.,1.],[2.,0.,2.],[3.,0.,3.],[0.,0.,3.]])
    check(np.array_equal(depth_span(a,np.arange(4),[P],10),[2.,2.,2.,0.]),'Depth test')
    check(np.array_equal(depth_span(a,np.arange(4),[2.*P,Q],10),[2.,2.,2.,0.]),'Depth scale test')
    mask=np.eye(10,dtype=bool)
    check(np.array_equal(mask,unpack(png(mask),10)) and np.array_equal(a,decode(encoded(a),a.shape)),'Codec test')
    check(median_frame({1:(0,0,2),2:(0,0,8),3:(0,0,6)},{1:1,2:2,3:4})==2,'Median tie')
    print('Synthetic inspector checks passed',flush=True)

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archives',type=Path,default=Path('../work/batch/archives'))
    parser.add_argument('--wait',type=int,default=0,help='Maximum seconds to await a complete freeze')
    parser.add_argument('--test',action='store_true')
    args=parser.parse_args()
    test()
    if args.test:return
    deadline=time.monotonic()+args.wait
    while not (CLINICAL/'freeze.json').is_file():
        check(time.monotonic()<deadline,'Missing locked clinical layouts')
        time.sleep(10)
    spec=read(CLINICAL/'protocol.json')
    locks=dict(pair=read(j.SOURCE/'freeze.json'),variance=read(j.SOURCE.parent/'variance.json'),
               layouts=read(j.LAYOUT/'freeze.json'),cams=read(j.CAMERAS/'freeze.json'),
               states=read(CLINICAL/'freeze.json'),prior=read(PRED/'freeze.json'))
    check(len(locks['pair'])==16 and spec['modes'][0]=='cube16_uniform' and spec['seeds'][0]==37 and
          spec['pairs']==sha(j.SOURCE/'freeze.json') and locks['states']['source']==sha(PRED/'freeze.json') and
          set(locks['states']['files'])==set(locks['pair']),'Unmatched protocols')
    pred=j.input_stage()
    collection=[build(k,p,locks,args.archives) for k,p in pred.items()]
    DEST.parent.mkdir(parents=True,exist_ok=True)
    temp=DEST.with_suffix('.json.partial')
    with temp.open('w',encoding='utf-8',newline='') as f:
        json.dump(collection,f,separators=(',',':'),ensure_ascii=True,allow_nan=False)
    restored=read(temp)
    check(len(restored)==16 and len({r['key'] for r in restored})==16,'Package size')
    total=np.sum([check_object(obj) for obj in restored],axis=0)
    check(total[1]==47 and sum(len(g.geometry) for g in pred.values())==total[0],'Incomplete inspector data')
    temp.replace(DEST)
    print('Verified pairs',len(restored),'points',COUNT*len(restored),'nodes',total[0],'views',total[1],
          'bytes',DEST.stat().st_size,'peak MiB',j.peak(),flush=True)
if __name__=='__main__':main()
