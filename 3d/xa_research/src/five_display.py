"""Private interactive model and audit viewer. No clinical assets in public HTML."""
from pathlib import Path
import numpy as np
import hashlib,json,base64,re
from html import escape
R=Path(__file__).resolve().parents[1]
OUT=R/'out/five'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def load(p):return json.loads(p.read_bytes())
MODES=[
 ('strain','cautious','Ограниченное движение'),
 ('strain817','cautious','Движение · повтор'),
 ('dyna','dyna','Dyna3DGR · XA'),
 ('dyna817','dyna','Dyna3DGR · повтор'),
 ('dyna','dyna_prior','Dyna + поток'),
 ('dyna','dyna_prior_ac','Dyna + поток без среднего'),
 ('strain','no_bulk','Без переноса центра'),
 ('strain','strain','Мягкая жёсткость'),
 ('card','cardio','CardioGS · XA'),
 ('card817','cardio','CardioGS · повтор'),
 ('card','cardio_still','CardioGS · среднее'),
 ('card','cardio_ac','CardioGS · колебания'),
 ('card','card_linear','Линейные часы'),
 ('card','card_plain','Постоянный контраст'),
 ('card','card_nocycle','Без цикла'),
 ('card','card_anchor','Часы + поток'),
 ('card817','card_anchor','Часы + поток · повтор'),
 ('vote','vote','Среднее трёх моделей'),
 ('vote','agree','Согласованные частоты'),
 ('vote','agree_bulk','Частоты + перенос'),
]
def mode(folder,m):return m+('_817' if folder.endswith('817') else '')
def build():
    dest=OUT/'display'
    dest.mkdir(parents=True,exist_ok=True)
    records={}
    for p in sorted((R/'out/display').glob('*.js')):
        key=p.stem;s=p.read_text(encoding='utf8')
        assert s.startswith('loadModel(') and s.endswith(');')
        v=json.loads(s[10:-2])
        v['modes']={'cardiac':v['modes']['cardiac']}
        payload={}
        for folder in dict.fromkeys(k for k,_,_ in MODES):
            d=OUT/folder;f=d/(key+'.npz')
            assert sha(f)==load(d/'freeze.json')[key]['sha']
            with np.load(f,allow_pickle=False) as data:
                for k,m,_ in MODES:
                    if folder!=k:continue
                    src=data[m]
                    assert src.shape==(12,7000,3) and np.isfinite(src).all() and np.max(np.abs(src))<327
                    arr=np.round(src*100).astype('<i2')
                    assert np.max(abs(arr/100-src))<.0051
                    v['modes'][mode(k,m)]=base64.b64encode(arr.tobytes()).decode('ascii')
                    payload[mode(k,m)]=src
        assert len(v['modes'])==len(MODES)+1
        with np.load(R/'out/dualclock'/(key+'-train.npz'),allow_pickle=False) as z:
            xyz=z['xyz']
            assert np.allclose(xyz,np.frombuffer(base64.b64decode(v['xyz']),'<f4').reshape(-1,3))
            payload['cardiac']=z['cardiac']
        np.savez_compressed(dest/(key+'.npz'),xyz=xyz,**payload)
        f=dest/p.name
        f.write_text('loadModel('+json.dumps(v,separators=(',',':'))+');',encoding='utf8')
        records[key]=dict(js=sha(f),npz=sha(f.with_suffix('.npz')))
    assert len(records)==16
    (dest/'hashes.json').write_text(json.dumps(records),encoding='utf8')
    print('verified',len(records),len(MODES)+2)

audit='''
<section id="audit"><div class="kicker">Контроль · отложенный вид</div>
<h2>Две гипотезы под проверкой</h2>
<label>Гипотеза <select id="fragment"><option value="0">Сегмент · Dyna3DGR</option><option value="1">Связь · CardioGS с потоком</option></select></label>
<p>Линия показывает проекцию исходных опор поверх маски проверяемого кадра. Зелёная метка означает, что совпали не менее 60% опор с учётом тонкости, расстояния и касательной. Сравните, как меняется совпадение при отключении движения и смене фазы. Нумерация кадров внутри подборки.</p>
<div class="toolbar"><label>Режим <select id="contrast"><option value="first">Первое обучение</option><option value="repeat">Повтор</option><option value="corrected">От исходных кадров</option><option value="static">Статика</option><option value="opposite">Противофаза</option></select></label>
<button id="locate">Открыть пару в 3D</button><b id="passCount"></b></div>
<div id="film"></div><p class="hint">Фрагмент выбран по результатам проверки. Эта панель не служит новым независимым тестом. В 3D показано опорное облако, на панели отдельно проверяется гипотеза о ходе оси.</p></section>'''
audit_js='''
const film=$('film');let fragment=candidates[0];
function filmstrip(){
 fragment=candidates[Number($('fragment').value)];
 const m=$('contrast').value;film.replaceChildren();let n=0;
 for(let [i,f] of fragment.frames.entries()){
   const q=f[m],card=document.createElement('div'),c=document.createElement('canvas'),cap=document.createElement('div');
   c.width=c.height=256;card.append(c,cap);film.append(card);
   cap.textContent=(i+1)+' · фаза '+(1+f.bin)+' · '+(q.ok?'порог пройден':'ниже порога');
   if(q.ok){n++;card.className='hit'}
   let im=new Image();
   im.onload=()=>{
    const a=c.getContext('2d');a.imageSmoothingEnabled=false;a.drawImage(im,0,0,256,256);
    a.beginPath();q.xy.forEach(([x,y],j)=>a[j?'lineTo':'moveTo'](x*2+1,y*2+1));
    a.strokeStyle='#101922';a.lineWidth=5;a.stroke();a.strokeStyle='#ff8924';a.lineWidth=2.6;a.stroke();
    for(let [x,y] of [q.xy[0],q.xy[q.xy.length-1]]){a.fillStyle='#ff8924';a.beginPath();a.arc(x*2+1,y*2+1,4,0,Math.PI*2);a.fill()}
    c.dataset.done='1'
   };im.src='data:image/png;base64,'+f.png;
 }
 $('passCount').textContent=n+' из '+fragment.frames.length+' кадров';
}
$('fragment').onchange=$('contrast').onchange=filmstrip;filmstrip();
$('locate').onclick=()=>{let m=$('contrast').value;$('pairs').value=fragment.key;$('model').value=m==='static'?'static':fragment.method+(m==='repeat'?'_817':'');$('phase').value=(fragment.frames[0].bin+(m==='opposite'?6:0))%12;change();$('pairs').scrollIntoView({block:'center'})};
'''
style='''<style>
#film{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(150px,100%),1fr));gap:10px;margin:16px 0}
#film>div{background:white;border-radius:10px;overflow:hidden;font-size:12px}
#film>div>div{padding:9px}
#film .hit{background:#c9f0e2;color:#054a3a;font-weight:650}
#film canvas{width:100%;display:block}
#audit{margin-top:42px}
#results{scroll-margin:20px}
.table{max-width:100%;overflow:auto}
.tabnote{border-left:4px solid #00957c;padding:10px 15px;background:#edf9f7}
.toolbar label{min-width:0;max-width:100%}select{max-width:100%}
th,td{font-variant-numeric:tabular-nums}
th:first-child,td:first-child{position:sticky;left:0;background:#f3f8fa;color:#183748}
tr:hover td{background:#ddf0eb}
</style>'''
def pages(body,public):
    tpl=(R/'followup.html').read_text(encoding='utf8')
    tpl=re.sub(r'<title>.*?</title>','<title>AngioMorph · Проверка пяти методов</title>',tpl)
    tpl=tpl.replace('</head>',style+'</head>')
    tabs=tpl[tpl.index('const articles='):tpl.index('const pairs=')]
    links='<a href="#results">Сравнение</a><a href="#audit">Фрагмент</a><a href="FIVE.md">Описание</a><a href="followup.html">Предыдущий отчёт</a>'
    lead=tpl[:tpl.index('<nav>')]
    s=lead+'<nav>'+links+'</nav></div></header><main><div class="kicker">XA · 16 входных пар · 12 фаз</div><h1>Проверка движения и малых ветвей</h1>'
    s+='<p>Вращайте облако и сравнивайте его с двумя входными масками справа. Оранжевым показаны проекции точек. Фаза задаётся оценкой ритма. Поля смещений в NPZ отсчитываются от xyz. Альтернативные результаты показаны для исследования.</p>'
    s+=tpl[tpl.index('<div class="stage">'):tpl.index('<section id="results">')]
    opts=[('static','Статика')]+[(mode(k,m),n) for k,m,n in MODES]+[('cardiac','Прежняя модель потока')]
    options=''.join(f'<option value="{m}">{escape(n)}</option>' for m,n in opts)
    s=s[:s.index('<select id="model">')]+'<select id="model">'+options+s[s.index('</select>',s.index('<select id="model">')):]
    s=s.replace('Поля dual','Все поля NPZ')
    s=s.replace('value="cautious">','value="cautious" selected>')
    s+=body+audit+'<div class="bottom"><a href="FIVE_RULES.md">Критерии</a><a href="out/five/results/gate.csv">Сводная таблица</a><a href="out/five/gcn/README.md">3D GCN</a><a href="out/five/gimm/README.md">GIMM</a><a href="out/five/autocar/README.md">AutoCAR</a></div></main>'
    js=tpl[tpl.index('<script>'):]
    js=js.replace('out/follow_display/','out/five/display/').replace('out/dualclock/','out/five/display/')
    js=js.replace('window.onresize=draw;',audit_js+'window.onresize=draw;')
    s+='<script src="out/five/candidate.js"></script>'+js
    (R/'five.html').write_text(s,encoding='utf8')
    aggregate=lead+'<nav><a href="FIVE.md">Методы и источники</a><a href="diagnostics.html">Диагностика</a></nav></div></header>'
    aggregate+='<main><div class="kicker">Только групповые результаты</div><h1>Пять методов реконструкции</h1>'+public
    aggregate+='</main><script>const $=id=>document.getElementById(id);\n'+tabs+'</script></body></html>'
    (R/'five_public.html').write_text(aggregate,encoding='utf8')
if __name__=='__main__':build()
