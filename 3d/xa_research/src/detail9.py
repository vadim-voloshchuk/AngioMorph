"""Local-only atlas for the four fixed compact selectors."""
from detail8 import R,package
from dc6_select import read,sha,write,D
import numpy as np
from pathlib import Path
import json,base64,hashlib
ROOT=D.parent/'nine'
OUT=ROOT/'detail'
SRC=ROOT/'compact_real'
TAGS=('linear','medoid','axis','blend')
def main():
    OUT.mkdir(exist_ok=True,parents=True)
    records=read(SRC/'freeze.json')
    assert records['methods']==['cube16_uniform','medoid','axis','blend']
    assert records['seeds']==[37,61,101,173,257,347,433,571]
    src=R/'detail8.html'
    assert sha(src)==read(D.parent/'eight/detail/freeze.json')['html']
    before,data=src.read_text(encoding='utf8').split('const data=',1)
    data,after=data.split(', el=id=>',1)
    content=json.loads(data)
    keys=sorted(read(D/'pairs/freeze.json'))
    assert len(keys)==len(content)==len(records['files'])==16
    stats={}
    for i,k in enumerate(keys):
        p=SRC/(k+'.npz')
        assert sha(p)==records['files'][k]
        with np.load(p,allow_pickle=False) as f:a=f['pos']
        assert a.shape==(8,4,7000,3) and np.isfinite(a).all()
        assert hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()==records['pos'][k]
        old=content[i]['samples']['local']['points']
        ref=np.frombuffer(base64.b64decode(old),dtype='<f4').reshape(-1,4)[:,:3]
        assert np.allclose(a[0,0],ref,rtol=0.,atol=2.e-5)
        new={tag:package(i+1,tag,a[:,j],out=OUT) for j,tag in enumerate(TAGS)}
        content[i]['samples']=new
        for d in new.values():stats[d['path']]=sha(R/d['path'])
    assert len(stats)==64
    before=before.replace('08 ·','09 ·').replace('Пространственная выборка','Отбор по осям')
    before=before.replace('Как распределены 7 000 точек','Выбор точек по форме сосуда')
    before=before.replace('В режиме выбора из четырёх предпочтение получает точка, расположенная дальше от своих соседей.', 'Слева показан равномерный отбор в кубах 16³. Справа можно выбрать наиболее центральную точку интервала, точку с лучшим согласованием осей и радиусов или их сочетание с мягким разнесением.')
    before=before.replace('Исходная выборка','Кубы 16³ · равномерно').replace('Систематический отбор','Опорная модель')
    before=before.replace('href="six.html">Атлас 3D / 4D','href="detail8_4d.html">Сравнение с 4D').replace('href="eight.html"','href="nine.html"')
    before=before.split('<select id="mode">')[0]+'''<select id="mode"><option value="blend">Смешанный критерий</option>
    <option value="medoid">Центральная точка</option><option value="axis">Согласование осей</option>'''+before.split('</select>',2)[2].replace('</label>','</select></label>',1)
    page=before+'const data='+json.dumps(content,separators=(',',':'),ensure_ascii=False)+', el=id=>'+after
    assert page.count('<select')==page.count('</select>')==3
    (R/'detail9.html').write_text(page,encoding='utf8')
    write(OUT/'freeze.json',dict(input=sha(SRC/'freeze.json'),files=stats,html=sha(R/'detail9.html')))
    print('local sets',len(content),'PLY files',len(stats))
if __name__=='__main__':main()
