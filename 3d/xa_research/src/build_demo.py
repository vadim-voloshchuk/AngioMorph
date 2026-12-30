"""Create an offline HTML demo & ZIP from synthetic data and public aggregate reports.

Run via run_eleven.py demo from a clean checkout. Only the nine named report
pages and the generated DEMO_AB phantom are embedded. No search of out/.
"""
from pathlib import Path
import re, json, zipfile

pub=Path(__file__).resolve().parents[1]
fm=pub/'AngioMorph_Demo.html'
dest='https://github.com/vadim-voloshchuk/AngioMorph/'
ref='codex/xa-research/3d/xa_research'
reports={'eleven':'Контраст, движение и развилки','index':'Обзор исследования','ten':'Глубина и тонкие ветви','nine':'Отбор точек для 3D','eight':'Сохранение тонких структур','seven':'Статическая модель и движение','six':'Форма сосудов и движение','five':'Сравнение пяти методов','diagnostics':'Проверка 4D и малых ветвей'}
pages={}; refs={}
for code in ['demo',*reports]:
    doc=(pub/(code+'.html')).read_text(encoding='utf8')
    if code=='demo':
        assert 'loadModel({"key":"DEMO_AB"' in doc and 'const pairs=["DEMO_AB"]' in doc
        payload=json.JSONDecoder().raw_decode(doc[doc.index('loadModel({"key":')+10:])[0]
        assert payload["key"]=="DEMO_AB" and payload["views"]==["A","B"] and payload["count"]==7140
        assert set(payload["masks"])=={v+str(t) for v in ("A","B") for t in range(12)}
    else:
        assert 'data:image/' not in doc and 'loadModel(' not in doc
    head=re.search('<header.*?</header>',doc,re.S)[0]
    doc=doc.replace(head,'')
    refs[code]=[(label,dest+'blob/'+ref+'/'+url) for url,label in re.findall(r'<a href="([A-Za-z0-9._]+)">(.*?)</a>',head) if url.endswith(('.md','.json'))]
    if code=='demo':
        doc=doc.replace('<label>Пара <select id="pairs">','<label hidden>Пара <select id="pairs">')
        doc=doc.replace('Выберите пару ракурсов и фазу. Слева одна и та же группа точек в 3D, справа её проекции <span style="color:#a75300">оранжевым</span> на входных масках. Обе маски участвуют в расчёте движения.','Нажмите <b>«Пуск»</b>. Вращайте дерево мышью, приближайте колёсиком. Оранжевые точки справа показывают проекции модели на две маски.')
        doc=doc.replace(" $('download').href='out/four/'+data.key+'/motion.npz'",'').replace(" $('ply').href='out/level_export/'+data.key.split('_')[0]+'.ply'",'')
        doc=doc.replace('zoom=1;draw()','zoom=1.19;draw()').replace("k+'  ·  кадр '+j+' (с 0)'","k+'  ·  фаза '+(Number(j)+1)")
        doc=doc.replace('Синтетический фантом · 12 фаз','Синтетическая модель · 12 фаз')
        doc=doc.replace('Поворот мышью, масштаб колесом. Показаны синтетические данные с заданной геометрией.','В демонстрации используется искусственное дерево с известной геометрией.')
        doc=doc.replace('</head>','''<style>
        [hidden]{display:none!important}.toolbar{padding-block:11px}main{padding-top:18px}h1{font-size:clamp(24px,3vw,34px);line-height:1.2;margin:8px 0 12px}.kicker{font-size:14px;letter-spacing:.04em}
        .stage{margin-top:14px}main>p{margin:8px 0 16px}.main canvas{touch-action:none}#play{background:#75e4c9;color:#0a2d37;min-width:110px;border:0;font-weight:700}
        @media(min-width:900px){.main{min-height:290px}.viz{min-height:290px}.side canvas{max-height:clamp(152px,calc((100vh - 373px) / 2),305px);width:auto;max-width:100%;margin:auto;display:block}.main canvas{max-height:clamp(338px,calc(100vh - 325px),648px)}}
        </style></head>''')
    assert not re.search(r'<script[^>]+src=|\bfetch\(|https?://[^" ]+\.js',doc)
    pages[code]=doc
def pack(x):return json.dumps(x,ensure_ascii=False,separators=(',',':')).replace('<','\\u003c')
page="""<!doctype html>
<html lang="ru"><head>
<meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; script-src 'unsafe-inline'; frame-src 'self' about:; img-src data:; style-src 'unsafe-inline'; base-uri 'none'; object-src 'none'">
<meta name="referrer" content="no-referrer">
<title>AngioMorph · Демо и результаты</title>
<style>
*{box-sizing:border-box}html,body{height:100%;margin:0}body{display:flex;flex-direction:column;background:#f0f5f5;color:#e5f1f3;font:15px/1.35 'Segoe UI',system-ui,sans-serif}
header{background:#0b2431;border-bottom:1px solid #163848}nav{max-width:1500px;margin:auto;padding:12px clamp(14px,4vw,60px);min-height:68px;display:flex;align-items:center;gap:14px;flex-wrap:wrap}
b{font-size:22px;letter-spacing:-.7px;margin-right:22px;color:white}b span{color:#68dfc2}button,select{font:inherit;border:1px solid #375464;border-radius:8px;background:#112f3e;color:white;cursor:pointer;padding:9px 14px}button:hover,select:hover{border-color:#76cfbc}button[aria-pressed=true]{background:#76e3c9;color:#0a2630;border-color:#76e3c9;font-weight:650}select{max-width:300px}a{color:#a4ecdd;font-size:14px;text-decoration:none}a:hover{text-decoration:underline}#repo{margin-left:auto}#refs{display:flex;gap:14px}iframe{display:block;width:100%;flex:1;min-height:0;border:0}button:focus-visible,select:focus-visible,a:focus-visible{outline:2px solid #e8c98d;outline-offset:3px}
@media(max-width:1120px){#refs{display:none}}@media(max-width:830px){nav{gap:7px;padding:10px 12px}nav b{margin-right:auto;font-size:19px}#repo{margin-left:7px}button,select{font-size:14px;padding:8px 10px}select{flex:1;min-width:160px;max-width:100%}}
@media(max-width:570px){#repo{order:-1}nav b{order:-2}button{flex:1;min-width:43%}select{width:100%;flex:auto}}
</style></head>
<body><header><nav aria-label="Разделы AngioMorph"><b>Angio<span>Morph</span></b>
<button id="demo">3D-демо</button><button id="results">Результаты</button>
<select aria-label="Выберите отчёт" id="list" hidden></select><div id="refs"></div>
<a id="repo" href="___URL___" target="_blank" rel="noopener noreferrer">GitHub ↗</a></nav></header>
<iframe id="panel" title="Интерактивная демонстрация и результаты"></iframe>
<noscript>Для просмотра откройте файл в браузере с включённым JavaScript.</noscript>
<script>
const reports=___LABELS___, pages=___PAGES___, refs=___REFS___;
const el=x=>document.getElementById(x),panel=el("panel"),list=el("list");
for(const [key,name] of Object.entries(reports))list.add(new Option(name,key));
function show(k){
 const d=k==="demo";
 el("demo").setAttribute("aria-pressed",String(d));
 el("results").setAttribute("aria-pressed",String(!d));
 list.hidden=d;
 if(!d)list.value=k;
 el("refs").replaceChildren();
 for(const [label,url] of refs[k]){const a=document.createElement("a");a.href=url;a.textContent=label+" ↗";a.target="_blank";a.rel="noopener noreferrer";el("refs").appendChild(a)}
 panel.title=d?"Синтетическая модель":reports[k];
 panel.srcdoc=pages[k];
}
el("demo").onclick=()=>show("demo");el("results").onclick=()=>show("eleven");
list.onchange=()=>show(list.value);show("demo");
</script></body></html>"""
page=page.replace('___URL___',dest+'tree/'+ref).replace('___PAGES___',pack(pages)).replace('___LABELS___',pack(reports)).replace('___REFS___',pack(refs))
assert 'D:/' not in page and 'C:/' not in page
fm.write_bytes(page.encode('utf8'))
with zipfile.ZipFile(fm.with_suffix('.zip'),'w') as archive:
    member=zipfile.ZipInfo(fm.name)
    member.create_system=3
    member.external_attr=0o100644 << 16
    archive.writestr(member,fm.read_bytes(),compress_type=zipfile.ZIP_DEFLATED,compresslevel=9)
print(fm.name,fm.stat().st_size)
