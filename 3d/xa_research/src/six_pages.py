"""Local data and aggregate-only release have disjoint HTML assembly paths."""
from pathlib import Path
import json
R=Path(__file__).resolve().parents[1]
D=R/'out/six'
def read(p):
    return json.loads(p.read_text(encoding='utf8'))
def trees():
    pairs=list(read(D/'surfaces/freeze.json'))
    graphs={}
    for path in sorted((D/'ontology/cases').glob('*.json')):
        obj=read(path)
        graphs[path.stem]={key:[dict(xyz=r['xyz'],cls=r['class_ru'],name=r['anatomy_ru'],diam=r['diameter_u'],length=r['length_u'],angle=r['attachment_angle_deg'],status=r['status'],reasons=r['reasons'],views=r['supported_views'],robust=r.get('motion_robust',False),repeat=r.get('motion_supported',False)) for r in mod['paths']] for key,mod in obj['models'].items()}
    assert len(pairs)==16 and len(graphs)==6 and all(p.split('_')[0] in graphs for p in pairs)
    data=dict(pairs=pairs,graphs=graphs,reasons=read(D/'ontology/legend.json')['reasons'])
    lock="if(location.protocol==='file:'||['localhost','127.0.0.1','[::1]'].includes(location.hostname))"
    (D/'trees.js').write_text(lock+'showTrees('+json.dumps(data,allow_nan=False,separators=(',',':'))+');',encoding='utf8')
def assemble(body,private=True):
    template=(R/'src/six_view.html').read_text(encoding='utf8')
    content='<section id="results" class="section"><div class="meta">Сводные результаты</div><h2>Проверка на третьем ракурсе и на фантомах</h2><div class="tabs" id="tabs"></div>'+body+'</section>'
    if private:
        trees()
        page=template.replace('<!--RESULTS-->',content).replace('href="SIX.md"', 'href="SIX_LOCAL.md"').replace('/*TREE*/',(R/'src/six_tree.js').read_text(encoding='utf8'))
        page=page.replace('out/six/calibration/README.md','six_tables/calibration_README.md')
        page=page.replace('out/six/bolus/README.md','six_tables/bolus_README.md')
        page=page.replace('out/six/ontology/README.md','six_tables/ontology_README.md')
        page=page.replace('</body>','<script src="out/six/trees.js"></script><script src="out/six/bolus/curves.js"></script></body>')
        (R/'six_local.html').write_text(page,encoding='utf8')
    page=template.split('<body>',1)[0]+"""<body><header><div><b>Angio<i>Morph</i> &nbsp; / &nbsp; XA</b>
    <nav><a href="SIX.md">Протокол и таблицы</a><a href="five.html">Пять методов</a></nav></div></header>
    <main><div class="meta">Исследовательская серия · 06</div><h1>Движение и форма сосудов</h1>
    <p>Шесть исследований, 16 пар ракурсов. Для пяти исследований доступна проверка на отложенной проекции. Здесь приведены только групповые оценки. Изображения, геометрия, временные ряды и просмотр моделей остаются локальными.</p>"""+content+'</main><script>'+template.split('<script>',1)[1].split('/*LOCAL*/',1)[0]+'</script></body></html>'
    assert all(t not in page for t in ('<canvas','<script src','<img ','showTrees','showSurface'))
    (R/'six_public.html').write_text(page,encoding='utf8')
