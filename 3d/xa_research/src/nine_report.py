"""Grouped, offline audit. Public mode consumes only aggregate CSV files."""
from pathlib import Path
import html,csv,sys
R=Path(__file__).resolve().parents[1]
PUBLIC='--public' in sys.argv
def read(n):
    p=R/'nine_tables'/(n.replace('/','_')+'.csv') if PUBLIC else R/'out/nine'/(n+'.csv')
    with p.open(encoding='utf-8-sig',newline='') as h:return list(csv.DictReader(h))
def fmt(x,n=5):return f'{float(x):.{n}f}'.replace('.',',')
def pct(x):return fmt(float(x)*100,2)+' %'
def vals(item):return [fmt(item['dice']),fmt(item['axis_f1']),pct(item['thin']),pct(item['axis_precision'])]
def one(d,**sel):
    a=[x for x in d if all(x[k]==v for k,v in sel.items())]
    assert len(a)==1,sel
    return a[0]
result=[]
md=['# AngioMorph · Согласование осей и проверка движения','[Предыдущая серия](EIGHT.md) · [Воспроизведение и ограничения](NINE_METHODS.md) · [Интерактивная сводка](nine.html)']
template=(R/'src/six_view.html').read_text(encoding='utf8')
head=template.split('<body>',1)[0].replace('Атлас XA','Контроль формы XA')
js=template.split('<script>',1)[1].split('/*LOCAL*/',1)[0]
esc=lambda s:html.escape(str(s))
def tab(name,title):
    if result:result.append('</article>')
    md.append('## '+title)
    result.append('<article data-tab="'+esc(name)+'"><h2>'+esc(title)+'</h2>')
def text(s):
    md.append(s);result.append('<p>'+esc(s)+'</p>')
def caption(s):
    md.append('### '+s);result.append('<h3>'+esc(s)+'</h3>')
def show(header,rows):
    assert rows and all(len(row)==len(header) for row in rows)
    def line(r):return '| '+' | '.join(map(str,r))+' |'
    md.append('\n'.join([line(header),line(['---']*len(header)),*map(line,rows)]))
    def tr(r,k):return '<tr>'+''.join('<'+k+'>'+esc(x)+'</'+k+'>' for x in r)+'</tr>'
    result.append('<div class="table" tabindex="0"><table><thead>'+tr(header,'th')+'</thead><tbody>'+''.join(tr(row,'td') for row in rows)+'</tbody></table></div>')
bands=[('all457','all_manual','all','Все 457 кадров'),('selected173','selected_173','selected','173 кадра с площадью разметки от 75 % максимума'),('other284','excluded','excluded','284 кадра с меньшей площадью разметки')]
metrics=['Dice','F1 осей','Тонкие оси','Точность осей']
ph=read('compact/summary')
results=read('compact_real/summary')
phase=read('phase_quality/summary')
names=[('cube16_uniform','Кубы 16³'),('medoid','Медоид'),('axis','Согласование осей'),('blend','Смешанный критерий')]
tab('Форма в 3D','Отбор на деревьях с известной геометрией')
text('Смешанный критерий улучшил геометрию на фантомах. На реальных данных при равной площади силуэта полнота тонких осей снизилась с 41,82 до 39,87 %, снизился и Dice. Основным остаётся равномерный отбор в кубах 16³. Новый вариант сохранён для локального сравнения.')
text('Объём, число точек и квота каждого куба зафиксированы. Внутри интервала последовательности Мортона остаётся один представитель. Медоид — воксель с минимальной суммой расстояний до остальных кандидатов. Вариант по осям учитывает близость к осям в обеих проекциях, перспективу, разницу радиусов и устойчивость пересечения плоскостей.')
text('В смешанном варианте половина веса отдана согласованию осей, 35 % близости к медоиду и 15 % расстоянию до соседей с ограничением влияния больших промежутков. Настройки одинаковы на двух синтетических сериях и на реальных данных.')
for split,title in [('initial','Первые три дерева'),('repeat','Три новых дерева и другие углы')]:
    caption(title)
    rows=[]
    for k,name in names:
        def score(t):return one(ph,split=split,method=k,metric=t)['mean']
        rows.append([name,pct(score('point_inside')),fmt(score('volume_dice')),pct(score('volume_recall')),pct(score('thin_inside_own_radius')),fmt(score('false_volume_relative'),3),fmt(score('false_area_relative'),3)])
    show(['Отбор','Точки в объёме','3D Dice','Полнота объёма','Тонкие оси в радиусе','Лишний объём','Лишняя тень'],rows)
text('Каждая серия включает три дерева, три пары камер на дерево и четыре повтора. Лишний объём отнесён к объёму эталона, лишняя тень к площади проекции эталона на отдельной камере. Обе величины могут быть больше единицы. В последней серии это всё ещё значительная неоднозначность глубины.')
tab('Контрольный ракурс','Как меняются показатели на реальных кадрах')
text('Для каждого варианта использована одна и та же оболочка с поправкой положения. Все точки получены по двум входным проекциям. Третья используется только для оценки. У всех вариантов одинаковые восемь повторов. Это 2D-сравнение с ручной разметкой. Известной 3D-формы у этой группы нет.')
for s,g,m,label in bands:
    caption(label)
    rows=[]
    for k,name in names:
        v=one(results,subset=s,method=k,render='native')
        rows.append([name,*vals(v),pct(v['area_ratio_to_pps']),fmt(v['false_area_relative'],3)])
    show(['Отбор',*metrics,'Площадь к исходной','Лишняя тень'],rows)
tab('Площадь','Одинаковое число пикселей в сравнении')
text('Число закрашенных пикселей задано площадью исходного систематического отбора. Контрольные маски для установки площади не используются. Сравнение отдельно от штатного рендера позволяет оценить, сколько изменений в проекции связано с размером её силуэта.')
for s,g,m,label in bands:
    caption(label)
    rows=[]
    for k,name in names:
        v=one(results,subset=s,method=k,render='fixed_area')
        rows.append([name,*vals(v),fmt(v['false_area_relative'],3)])
    show(['Отбор',*metrics,'Лишняя тень'],rows)
tab('Фаза','Уверенность привязки и видимость')
text('Здесь используются пиксели контрольной серии. Уверенность измеряется по устойчивости временного сдвига при исключении каждого канала и текущего сердечного цикла, локальному согласию двух часов и качеству отслеживания. Сравнение выполняется на равномерном облаке восьмой серии, отдельно от новых методов выбора точек.')
for s,g,m,label in bands:
    caption(label)
    rows=[]
    for k,name in [('pair','Статика'),('full','Полное движение'),('legacy','Видимость от 0,75'),('visibility','Три уровня видимости'),('confidence','Уверенность'),('joint','Совместный фильтр'),('permuted','Перемешивание')]:
        v=one(phase,group=s,layout='cube16_uniform',run='mean',method=k)
        rows.append([name,fmt(v['amplitude'],3),*vals(v),fmt(v['delta_dice_vs_pair']),fmt(v['opposite'])])
    show(['Фильтр','Амплитуда',*metrics,'Δ Dice','Полцикла'],rows)
text('Совместный фильтр меняет решение относительно одной видимости только на одном из 457 размеченных кадров. На группе 173 решения совпадают. Слабый сигнал объясняет часть потерь, но этот опыт не устанавливает причину рассогласования часов. Фильтр не обеспечивает одновременного прироста всех четырёх показателей на общем наборе.')
tab('Раскладка и 4D','Движение на облаке со смешанным критерием')
motion=read('motion_blend/summary')
text('Здесь статическая модель и движение используют одни и те же точки. Два начальных значения выборки и два обучения поля. Для расчёта фазы доступны пиксели контрольной серии. Поэтому отдельно показан результат при неизвестной фазе и при сдвиге на полцикла.')
for s,g,m,label in bands:
    caption(label)
    rows=[]
    for mode,name in [('pair','Статика'),('full','Полное движение'),('stable','По устойчивости'),('source','По двум входам')]:
        def get(t):return one(motion,group=s,layout='blend',run='mean',method=mode,timing=t)
        v=get('cine_clock')
        rows.append([name,*vals(v),fmt(v['gain_dice']),v['wins_dice']+' / 5' if mode!='pair' else '—',fmt(get('no_clock')['dice']),fmt(get('opposite')['dice'])])
    show(['Движение',*metrics,'Δ Dice','Рост Dice','Без фазы','Полцикла'],rows)
text('Результат характеризует перенос движения для выбранной формы. Фактическая траектория в глубину, скорость кровотока и точная фаза сердечного цикла не установлены.')
result.append('</article>')
page=head+"""<body><header><div><b>Angio<i>Morph</i> &nbsp; / &nbsp; XA</b>
<nav><a href="eight.html">Серия 08</a><a href="NINE_METHODS.md">Методика</a><a href="NINE.md">Таблицы</a></nav></div></header>
<main><div class="meta">Серия 09 · 15 контрольных ракурсов</div><h1>Какие точки лучше передают форму</h1>
<p class="status">457 кадров с ручной разметкой · 5 исследований с третьим ракурсом. Измеряется согласие проекций. Пороговые цели на 173 кадрах для одного метода пока не достигнуты.</p>
<div id="tabs" class="tabs"></div>"""+''.join(result)+'</main><script>'+js+'</script></body></html>'
for name,value in [('nine.html',page),('NINE.md','\n\n'.join(md)+'\n')]:
    if PUBLIC:
        assert value==(R/name).read_text(encoding='utf8'),name
    else:
        (R/name).write_text(value,encoding='utf8')
print('offline tabs',page.count('<article data-tab='))
