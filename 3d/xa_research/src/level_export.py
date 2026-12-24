"""Streaming binary PLY export from little-endian octree terminal bytes.

No XA or external geometry required. Python >=3.10, NumPy and scikit-image.
Coordinates remain in the supplied object frame; physical scale is conditional.
"""
import os
for k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS','VECLIB_MAXIMUM_THREADS'):
    os.environ[k]='1'
from pathlib import Path
import numpy as np
from skimage.measure import marching_cubes
import argparse,hashlib,time,shutil,tempfile,json,gc,ctypes

COUNT=np.array([i.bit_count() for i in range(256)],dtype=np.uint8)
TRI=np.dtype([('count','u1'),('v','<i4',(3,))])


def read_packed(path):
    with np.load(path,allow_pickle=False) as d:
        ids=d['parents'];bits=d['bits'];n=int(d['side']);step=float(d['pitch'])
        center=np.asarray(d['center'],float)
    assert 1<n<20000 and center.shape==(3,) and np.all(np.isfinite(center)) and step>0.
    assert ids.dtype.kind in 'iu' and bits.dtype==np.uint8 and len(ids)>0
    assert ids.ndim==1 and bits.shape==ids.shape and ids[0]>=0 and int(ids[-1])<n**3
    assert np.all(ids[1:]>ids[:-1]) and np.all(bits!=0)
    return ids,bits,n,step,center


def unpack(ids,bits,n):
    """Integer child coordinates [x,y,z]. Bit number = 4*dx + 2*dy + dz."""
    i,j=np.nonzero(np.unpackbits(bits[:,None],axis=1,bitorder='little'))
    flat=ids[i]
    return np.column_stack([2*(flat//s%n)+(j>>k&1)
                           for s,k in ((1,2),(n,1),(n*n,0))]).astype(np.int32)


def surfaces(ids,bits,n,block):
    """Partition cubes by high sample location. Neighbours share one sample plane."""
    blocks=(n+block-1)//block
    for z in range(blocks):
        low=z*block
        i,j=np.searchsorted(ids,[max(0,low-1)*n*n,min(low+block,n)*n*n])
        if i==j:continue
        flat=ids[i:j]
        x=flat%n;y=flat//n%n
        keys=x//block+blocks*(y//block)
        idx=np.arange(len(flat),dtype=np.int32)
        nx=(x%block==block-1)&(x<n-1)
        ny=(y%block==block-1)&(y<n-1)
        group=np.concatenate([keys,keys[nx]+1,keys[ny]+blocks,keys[nx&ny]+blocks+1])
        ix=np.concatenate([idx,idx[nx],idx[ny],idx[nx&ny]])
        order=np.argsort(group,kind='stable')
        tag=group[order]
        cuts=np.r_[0,np.flatnonzero(np.diff(tag))+1,len(tag)]
        for a,b in zip(cuts[:-1],cuts[1:]):
            q=ix[order[a:b]]+i
            tile=int(tag[a])
            start=np.array([tile%blocks,tile//blocks,z],np.int32)*block
            end=np.minimum(start+block,n)
            lo=2*start-1
            hi=2*end-1+(end==n)
            xyz=unpack(ids[q],bits[q],n)
            valid=(xyz>=lo).all(axis=1)&(xyz<=hi).all(axis=1)
            xyz=xyz[valid]
            if not len(xyz):continue
            base=np.maximum(lo,xyz.min(0)-1)
            top=np.minimum(hi,xyz.max(0)+1)
            if np.any(top<=base):continue
            shape=tuple((top-base+1)[::-1])
            grid=np.zeros(shape,np.uint8)
            grid[tuple((xyz-base)[:,::-1].T)]=1
            if grid.all():continue
            v,f,_,_=marching_cubes(grid,level=.5001,method='lewiner',gradient_direction='descent')
            points=np.rint(v[:,::-1].astype(np.float64)*2)*.5+base
            shared=((points==lo)|(points==hi)).any(axis=1)
            yield points,f,shared


def header(nv,nf):
    return ('ply\nformat binary_little_endian 1.0\ncomment Object coordinates, conditional scale\n'
            f'element vertex {nv:<12d}\nproperty float x\nproperty float y\nproperty float z\n'
            f'element face {nf:<12d}\nproperty list uchar int vertex_indices\nend_header\n').encode('ascii')


def bind(points,shared,seams,n,first_id):
    refs=np.full(len(points),-1,np.int32)
    idx=np.flatnonzero(shared)
    lattice=points[idx]*2
    assert np.all(lattice==np.rint(lattice))
    stride=4*n+5
    k=(lattice.astype(np.int64)+2)@np.array([1,stride,stride**2],np.int64)
    assert len(np.unique(k))==len(k)
    for i,h in zip(idx,k.tolist()):refs[i]=seams.get(h,-1)
    new=refs<0
    count=int(new.sum())
    assert first_id+count<2**31
    refs[new]=np.arange(first_id,first_id+count,dtype=np.int32)
    for i,h in zip(idx,k.tolist()):
        if new[i]:seams[h]=int(refs[i])
    return refs,new


def check_edges(tri,open_edges):
    """Cancel oppositely directed half-edges inside the tile and across seams."""
    a=tri.ravel().astype(np.uint64)
    b=tri[:,[1,2,0]].ravel().astype(np.uint64)
    assert np.all(a!=b)
    keys=(np.minimum(a,b)<<32)|(np.maximum(a,b)<<1)|(a>b).astype(np.uint64)
    keys.sort()
    assert np.all(keys[1:]!=keys[:-1]),'Repeated directed edge'
    paired=(keys[1:]>>1)==(keys[:-1]>>1)
    assert not np.any(paired[:-1]&paired[1:])
    single=np.ones(len(keys),bool)
    single[1:]&=~paired;single[:-1]&=~paired
    for code in keys[single].tolist():
        other=code^1
        if other in open_edges:open_edges.remove(other)
        else:
            assert code not in open_edges
            open_edges.add(code)


def peak():
    if os.name=='nt':
        class Mem(ctypes.Structure):
            _fields_=[('size',ctypes.c_ulong),('faults',ctypes.c_ulong),('maximum',ctypes.c_size_t),
                      ('rest',ctypes.c_size_t*7)]
        m=Mem();m.size=ctypes.sizeof(m)
        if ctypes.windll.psapi.GetProcessMemoryInfo(ctypes.c_void_p(-1),ctypes.byref(m),m.size):
            return round(m.maximum/2**20,2)


def sha(file):
    digest=hashlib.sha256()
    with Path(file).open('rb') as f:
        for buf in iter(lambda:f.read(1<<20),b''):digest.update(buf)
    return digest.hexdigest()


def export(source,target,block=40):
    """Read packed child occupancy and save a welded 0.5 isosurface in binary PLY."""
    source=Path(source);target=Path(target)
    target.parent.mkdir(exist_ok=True,parents=True)
    start=time.monotonic()
    ids,bits,n,step,o=read_packed(source)
    count=int(COUNT[bits].sum());pitch=step/2
    left=o-(n-.5)*pitch
    nv=nf=tiles=touching=joined=0
    volume=area=0.
    seams={};open_edges=set()
    with tempfile.TemporaryFile(dir=target.parent) as spool,target.open('wb') as output:
        output.write(header(0,0))
        for p,f,shared in surfaces(ids,bits,n,block):
            refs,new=bind(p,shared,seams,n,nv)
            real=p*pitch+left
            verts=real.astype('<f4')
            assert np.isfinite(verts).all()
            touching+=int(np.sum(((p[new]==-.5)|(p[new]==2*n-.5)).any(axis=1)))
            verts[new].tofile(output)
            tri=refs[f]
            check_edges(tri,open_edges)
            for s in range(0,len(f),32768):
                a,b,c=(verts[f[s:s+32768]].astype(float)-o).transpose((1,0,2))
                norm=np.cross(b-a,c-a)
                sizes=np.linalg.norm(norm,axis=1)
                assert np.min(sizes)>0
                area+=float(sizes.sum()/2.)
                volume+=float((a*norm).sum()/6.)
            data=np.empty(len(tri),TRI)
            data['count']=3;data['v']=tri
            data.tofile(spool)
            nv+=int(new.sum());nf+=len(tri);tiles+=1;joined+=int((~new).sum())
        assert not open_edges, f'Open edges {len(open_edges)}'
        assert nv>3 and nf>=4 and nf%2==0 and volume>0
        spool.seek(0)
        shutil.copyfileobj(spool,output,1<<20)
        output.seek(0);output.write(header(nv,nf))
    assert target.stat().st_size==len(header(nv,nf))+12*nv+13*nf
    return dict(name=source.stem,side=n*2,pitch=pitch,parents=len(ids),children=count,
               vertices=nv,triangles=nf,edge_pairs=nf*3//2,open_edges=0,tiles=tiles,
               shared_vertex_references=joined,clipped_vertices=touching,
               surface_area_u2=area,volume_u3=volume,voxel_volume_u3=count*pitch**3,
               volume_ratio=volume/(count*pitch**3),bytes=target.stat().st_size,
               source_sha256=sha(source),sha256=sha(target),seconds=time.monotonic()-start,peak_MiB=peak())

def selftest(path):
    # All eight subvoxel offsets, outer corners, holes, seams and a random volume.
    expected=np.array([[i>>2,i>>1&1,i&1] for i in range(8)])
    assert np.array_equal(unpack(np.array([0]),np.array([255],np.uint8),8),expected)
    for k in range(8):
        assert np.array_equal(unpack(np.array([0]),np.array([1<<k],np.uint8),8)[0],expected[k])
    with tempfile.TemporaryDirectory(dir=path) as d:
        src=Path(d)/'toy.npz'
        n=8;step=.4
        ids=np.arange(n**3,dtype=np.int32)
        for bits in (np.full(len(ids),255,dtype=np.uint8),
                     np.random.default_rng(42).integers(1,256,len(ids),dtype=np.uint8)):
            np.savez(src,parents=ids,bits=bits,side=n,pitch=step,center=[1.,2.,-3.])
            a=export(src,Path(d)/'block.ply',3)
            b=export(src,Path(d)/'dense.ply',n)
            for k in ('vertices','triangles','clipped_vertices','children'):assert a[k]==b[k]
            assert abs(a['volume_u3']-b['volume_u3'])<1.e-6
            assert np.isclose(a['surface_area_u2'],b['surface_area_u2'])


def verify_ply(path,rec):
    """Second pass using only the actual PLY stream and its numeric manifest."""
    nv,nf=rec['vertices'],rec['triangles']
    with path.open('rb') as f:
        line=f.readline()
        assert line==b'ply\n'
        kinds=[]
        while True:
            s=f.readline().decode('ascii').strip()
            assert s
            if s.startswith('element '):kinds.append((s.split()[1],int(s.split()[2])))
            if s=='end_header':break
        assert kinds==[('vertex',nv),('face',nf)]
        xyz=np.fromfile(f,'<f4',count=nv*3).reshape(nv,3)
        seen=np.zeros(nv,bool);total=0.
        assert np.isfinite(xyz).all()
        origin=(xyz.min(axis=0).astype(float)+xyz.max(axis=0))*.5
        for start in range(0,nf,64000):
            n=min(64000,nf-start)
            data=np.fromfile(f,TRI,count=n)
            assert len(data)==n and np.all(data['count']==3)
            idx=data['v']
            assert idx.min()>=0 and idx.max()<nv
            seen[idx]=True
            a,b,c=(xyz[idx].astype(float)-origin).transpose(1,0,2)
            norm=np.cross(b-a,c-a)
            assert np.all(np.sum(norm**2,axis=1)>0)
            total+=float((a*norm).sum()/6.)
        assert not f.read(1) and seen.all()
    assert abs(total-rec['volume_u3'])<=max(1.e-6,rec['volume_u3']*1.e-8)
    return dict(name=rec['name'],vertices=nv,faces=nf,unused=0,degenerate=0,
                closed_edges=rec['open_edges']==0,volume_difference=abs(total-rec['volume_u3']))


def make_index(dest,items,checks):
    from html import escape
    from urllib.parse import quote
    def number(x):return f'{x:,}'.replace(',',' ')
    def decimal(x,n=2):return f'{x:.{n}f}'.replace('.',',')
    def link(r,suffix):return './'+quote(r['name']+suffix)
    total=sum(r['bytes'] for r in items)
    title='Поверхности тонкой воксельной сетки'
    grid=' · '.join(sorted(set(number(r['side'])+'³' for r in items)))
    pitch=' · '.join(sorted(set(decimal(r['pitch'],4).rstrip('0')+' u' for r in items)))
    description=f'{len(items)} моделей · сетка {grid} · шаг {pitch} · всего {decimal(total/1.e6,1)} МБ'
    lead='Поверхности представлены в исходной системе координат. Сохраняются все фрагменты, в том числе изолированные. Единица u условная. Шаг сетки не определяет физическое разрешение съёмки.'
    methods='Каждый байт задаёт восемь дочерних ячеек. Номер бита равен 4dx + 2dy + dz. Координата центра дочерней ячейки равна центру области плюс произведение шага на (индекс + 0,5 − половина размера сетки). Оси в PLY следуют в порядке x, y, z.'
    tiling='Блоки пересекаются по одной плоскости отсчётов. Для устранения неоднозначности диагональных контактов используется алгоритм Левинера с порогом 0,5001, координаты возвращаются на сетку с половинным шагом. Вершины на стыках имеют общие индексы. Сглаживание и удаление отдельных компонент не применяются.'
    warning='Пустой слой за границей куба замыкает срез. Столбец «На границе» показывает число вершин на этой искусственной границе. Нулевое значение означает, что поверхность не дошла до границы куба. Геометрическая замкнутость не проверяет достоверность сосудистых соединений.'
    validation='Проверены восемь смещений дочерних ячеек и совпадение блочного и цельного расчётов на двух тестовых объёмах. При экспорте проверены встречные направления рёбер. При повторном чтении проверены размеры, конечность координат, индексы и использование всех вершин, отсутствие вырожденных треугольников, знаковый объём и SHA-256. Самопересечения не исследованы.'
    run='Нужны Python, NumPy и scikit-image. Для повторения используйте level_export.py с параметрами --input для каталога NPZ и --output для отдельного каталога назначения. Ключ --test запускает только искусственные тесты, --index-only выполняет повторную проверку готовых PLY.'
    md=['# '+title,'',description,'',lead,'',
        '| Модель | Воксели | Вершины | Треугольники | На границе | Объём к вокселям | PLY, МБ |',
        '|---|---:|---:|---:|---:|---:|---:|']
    html=[]
    for r in items:
        label=escape(r['name']);a=link(r,'.ply');j=link(r,'.json')
        cells=[number(r[k]) for k in ('children','vertices','triangles','clipped_vertices')]
        cells.extend([decimal(100*r['volume_ratio'])+'%',decimal(r['bytes']/1.e6,1)])
        md.append('| ['+label+']('+a+') · [JSON]('+j+') | '+' | '.join(cells)+' |')
        html.append('<tr><th>'+label+'</th>'+''.join('<td>'+s+'</td>' for s in cells)+
                    '<td><a class="file" download href="'+a+'">↓ PLY</a> <a href="'+j+'">JSON</a></td></tr>')
    md+=['','## Как получена поверхность','',methods,'',tiling,'',warning,'',
         '## Проверки','',validation,'','[Сводка проверки](./audit.json) · [Индекс моделей](./index.html)','',run]
    (dest/'README.md').write_text('\n'.join(md)+'\n',encoding='utf8')
    source="""<!doctype html><html lang="ru"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>"""+title+"""</title><style>body{margin:0;background:#0b1522;color:#deebf5;font:16px/1.56 system-ui,sans-serif}
main{max-width:1220px;margin:auto;padding:5vw 4vw}header{color:#74e9cf;font-weight:700;letter-spacing:.13em;font-size:12px}
h1{font-size:clamp(25px,4vw,47px);line-height:1.13;letter-spacing:-.03em;margin:16px 0}
p{max-width:890px;color:#b1c6da}section{overflow:auto;margin:32px 0;border-radius:14px;background:#102234}
table{width:100%;border-collapse:collapse;white-space:nowrap;font-variant-numeric:tabular-nums}
th,td{text-align:right;padding:16px 13px;border-bottom:1px solid #24415b}th:first-child{text-align:left}
thead{font-size:13px;color:#99b2cd}a{color:#8ee9dc}a.file{display:inline-block;border-radius:7px;background:#8ee9dc;color:#0b2233;text-decoration:none;padding:6px 12px;font-weight:700;margin-right:8px}
tbody tr:hover{background:#18324a}details{margin-top:24px}summary{cursor:pointer;font-weight:650}footer{margin-top:32px}</style></head>
<body><main><header>ANGIOMORPH &nbsp; / &nbsp; ЛОКАЛЬНЫЙ ЭКСПОРТ</header><h1>"""+title+"""</h1><strong>"""+description+"""</strong>
<p>"""+lead+"""</p><section><table><thead><tr><th>Модель</th><th>Воксели</th><th>Вершины</th><th>Треугольники</th><th>На границе</th><th>Объём¹</th><th>МБ</th><th>Файлы</th></tr></thead>
<tbody>"""+''.join(html)+"""</tbody></table></section>
<p>¹ Объём замкнутой поверхности в процентах от объёма занятых вокселей. Двоичный формат PLY можно открыть в MeshLab или Blender.</p><p>"""+warning+"""</p><details><summary>Метод и проверка геометрии</summary>"""+''.join('<p>'+x+'</p>' for x in [methods,tiling,validation,run])+"""</details>
<footer><a href="./audit.json">Протокол проверки</a> &nbsp;·&nbsp; <a href="./README.md">Описание в Markdown</a></footer></main></body></html>"""
    (dest/'index.html').write_text(source,encoding='utf8')
    report=dict(checks=checks,total_bytes=total,models=len(items),peak_verify_MiB=peak(),code_sha256=sha(Path(__file__)))
    (dest/'audit.json').write_text(json.dumps(report,indent=2),encoding='utf8')


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--input',type=Path,default=Path(__file__).resolve().parents[1]/'out'/'level')
    parser.add_argument('--output',type=Path,default=Path(__file__).resolve().parents[1]/'out'/'level_export')
    parser.add_argument('--block',type=int,default=40)
    parser.add_argument('--test',action='store_true')
    parser.add_argument('--index-only',action='store_true')
    args=parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    selftest(args.output)
    print('Synthetic seam tests passed',flush=True)
    if args.test:return
    entries=[];checks=[]
    for src in sorted(args.input.glob('*.npz')):
        dest=args.output/(src.stem+'.ply');meta=dest.with_suffix('.json')
        if meta.exists():
            r=json.loads(meta.read_text(encoding='utf-8'))
            assert sha(src)==r['source_sha256'] and sha(dest)==r['sha256']
        else:
            if args.index_only:raise FileNotFoundError(meta)
            if dest.exists():raise FileExistsError(dest)
            r=export(src,dest,args.block)
            old=src.with_suffix('.json')
            if old.exists():
                extra=json.loads(old.read_text(encoding='utf-8-sig'))
                if 'child_count' in extra:assert extra['child_count']==r['children']
            meta.write_text(json.dumps(r,indent=2),encoding='utf8')
        checks.append(verify_ply(dest,r));entries.append(r)
        print(src.stem,r['vertices'],r['triangles'],r['bytes'],round(r['seconds'],1),r['peak_MiB'],flush=True)
        gc.collect()
    if not entries:raise FileNotFoundError('No source archives')
    make_index(args.output,entries,checks)


if __name__=='__main__':main()
