"""Embed full-precision frozen displacements in the offline, local comparison."""
from pathlib import Path
import numpy as np
from dc6_select import D,sha,read,write
import base64,json
R=D.parents[1]
OUT=D.parent/'eight'
import sys
BEST='--best4' in sys.argv
SRC=OUT/('motion_detail' if BEST else 'motion_local')
HTML=R/'detail8.html'

def main():
    assert sha(HTML)==read(OUT/'detail/freeze.json')['html']
    data=HTML.read_text(encoding='utf8')
    prefix,tail=data.split('const data=',1)
    raw,tail=tail.split(', el=id=>',1)
    payload=json.loads(raw)
    frozen=read(SRC/'freeze.json')
    keys=sorted(read(D/'pairs/freeze.json'))
    assert len(keys)==len(payload)==len(frozen)==16
    for i,k in enumerate(keys):
        p=SRC/(k+'.npz')
        assert sha(p)==frozen[k]['sha']
        with np.load(p,allow_pickle=False) as z:
            static=payload[i]['samples']['best' if BEST else 'local']
            points=np.frombuffer(base64.b64decode(static['points']),dtype='<f4').reshape(-1,4)[:,:3]
            assert np.allclose(points,z['xyz'],atol=2.e-5,rtol=0.)
            assert np.allclose(z['phase'],np.arange(12)/12)
            flow={}
            for method in ('full','stable','source'):
                d=z[method].astype('<f4')
                assert d.shape==(12,7000,3) and np.isfinite(d).all()
                assert np.max(np.abs(d.mean(0)))<2.e-4
                flow[method]=base64.b64encode(d.tobytes()).decode('ascii')
            payload[i]['flow']=flow
    prefix=prefix.replace('<title>AngioMorph · Пространственная выборка</title>','<title>AngioMorph · Пространство и фаза</title>')
    insert='''<label>Сравнение справа<select id="mode">
    <optgroup label="Распределение точек">
    <option value="best">Кубы 16³ · выбор из четырёх</option>
    <option value="local" selected>Кубы 16³ · равномерно</option>
    <option value="axis">Кубы 16³ · с весом осей</option></optgroup>
    <optgroup label="Движение относительно статики">
    <option value="full">4D · полное движение</option>
    <option value="stable">4D · по устойчивости</option>
    <option value="source">4D · по двум входам</option></optgroup></select></label>'''
    prefix=prefix.split('<label>Сравнение справа')[0]+insert+prefix.split('</select></label>',2)[2]
    control='''<div class="legend" id="clock" style="display:none"><button id="play">Пуск</button>
    <label for="phase">Фаза модели</label><input id="phase" type="range" min="0" max="11" step="1" value="0">
    <output id="current"></output><small>12 фаз · скорость показа условная</small></div>'''
    prefix=prefix.replace('<div class="slots">',control+'<div class="slots">').replace('<h2>Исходная выборка</h2>','<h2 id="left">Исходная выборка</h2>')
    prefix=prefix.replace('Как распределены 7 000 точек','Статика и движение 7 000 точек')
    prefix=prefix.replace('<p>Оба облака','<p>Для сравнения с 4D выберите движение в меню справа. При этом слева появится статическая версия тех же точек. Фаза условная. Согласование с механикой сердца не установлено.</p><p>Оба облака')
    prefix=prefix.replace('Файлы PLY содержат','В режиме 4D показано первое из двух обучений на выборке 37. Цвет повторяемости относится к исходному отбору точек, доступна также глубина текущей фазы. Файлы PLY содержат статические')
    function=r"""
let fields=null,frameTimer=null;
function pause(){
 if(frameTimer!==null)clearInterval(frameTimer);
 frameTimer=null;el('play').textContent='Пуск'
}
function showPhase(){
 let phase=+el('phase').value;
 el('current').textContent=(phase+1)+' / 12';
 if(!fields)return;
 const x=clouds[0],y=clouds[1];
 for(let i=0;i<7000;i++)for(let j=0;j<3;j++)
 y[4*i+j]=x[4*i+j]+fields[(phase*7000+i)*3+j];
 draw()
}
el('phase').oninput=showPhase;
el('play').onclick=()=>{
 if(frameTimer!==null){pause();return}
 if(!fields)return;
 el('play').textContent='Пауза';
 frameTimer=setInterval(()=>{el('phase').value=(+el('phase').value+1)%12;showPhase()},175)
};
document.addEventListener('visibilitychange',()=>{if(document.hidden)pause()});
"""
    tail=tail.replace('function select(){',function+'\nfunction select(){\n pause();')
    tail=tail.replace(' let min=[Infinity',""" const motion=data[el('case').selectedIndex].flow[m.value];
 fields=motion?unpack({points:motion}):null;
 el('clock').style.display=fields?'flex':'none';
 el('left').textContent=fields?'Статика · выбор из четырёх':'Исходная выборка';
 el('link1').hidden=!!fields;el('phase').value='0';
 document.querySelectorAll('.slot .row small')[0].textContent=fields?'Опорное облако':'Систематический отбор';
 let min=[Infinity""")
    tail=tail.replace('clouds=[s.linear,s[m.value]]','clouds=(fields?[s.best,s.best]:[s.linear,s[m.value]])')
    tail=tail.replace(' draw()\n}\nconst colors=', ' if(fields)showPhase();else draw()\n}\nconst colors=')
    assert 'if(fields)showPhase()' in tail and 'fields?[s.best' in tail
    if BEST:
        prefix=prefix.replace('<nav>', '<nav><a href="detail8_4d.html">4D · равномерно</a>')
    else:
        prefix=prefix.replace('<nav>', '<nav><a href="detail8_best4.html">4D · разнесение</a>')
        tail=tail.replace('fields?[s.best,s.best]', 'fields?[s.local,s.local]').replace('Статика · выбор из четырёх','Статика · кубы 16³')
    prefix=prefix.replace('Для сравнения с 4D',('Проверка разнесения. В фантомах оно снижало объёмный Dice. ' if BEST else 'Для 4D использована равномерная выборка внутри кубов 16³. ')+'Для сравнения с 4D')
    page=prefix+'const data='+json.dumps(payload,separators=(',',':'),ensure_ascii=False)+', el=id=>'+tail
    target=R/('detail8_best4.html' if BEST else 'detail8_4d.html')
    target.write_text(page,encoding='utf-8')
    write(OUT/('detail/best4.json' if BEST else 'detail/motion.json'),dict(sha=sha(target),frozen=sha(SRC/'freeze.json'),static=sha(HTML)))
    print('motion sets',len(keys),'models',3,'phases',12)
if __name__=='__main__':main()
