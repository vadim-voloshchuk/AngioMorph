"""Grouped, offline audit. Public mode consumes only aggregate CSV files."""
from pathlib import Path
import html,csv,sys
R=Path(__file__).resolve().parents[1]
PUBLIC='--public' in sys.argv
def read(n):
    p=R/'ten_tables'/(n.replace('/','_')+'.csv') if PUBLIC else R/'out/ten'/(n+'.csv')
    with p.open(encoding='utf-8-sig',newline='') as h:return list(csv.DictReader(h))
def fmt(x,n=5):return f'{float(x):.{n}f}'.replace('.',',')
def pct(x):return fmt(float(x)*100,2)+' %'
def vals(item):return [fmt(item['dice']),fmt(item['axis_f1']),pct(item['thin']),pct(item['axis_precision'])]
def one(d,**sel):
    a=[x for x in d if all(x[k]==v for k,v in sel.items())]
    assert len(a)==1,sel
    return a[0]
result=[]
md=['# AngioMorph · Как выбирать точки и проверять развилки','[Предыдущая серия](NINE.md) · [Воспроизведение и ограничения](TEN_METHODS.md) · [Интерактивная сводка](ten.html)']
template=(R/'src/six_view.html').read_text(encoding='utf8')
head=template.split('<body>',1)[0].replace('Атлас XA','Глубина и топология XA')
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
    def line(r):return '| '+' | '.join([str(a).replace('|',r'\|') for a in r])+' |'
    md.append('\n'.join([line(header),line(['---']*len(header)),*map(line,rows)]))
    def tr(r,k):return '<tr>'+''.join('<'+k+'>'+esc(x)+'</'+k+'>' for x in r)+'</tr>'
    result.append('<div class="table" tabindex="0"><table><thead>'+tr(header,'th')+'</thead><tbody>'+''.join(tr(row,'td') for row in rows)+'</tbody></table></div>')
bands=[('all457','all_manual','all','Все 457 кадров'),('selected173','selected_173','selected','173 кадра с площадью разметки от 75 % максимума'),('other284','excluded','excluded','284 кадра с меньшей площадью разметки')]
metrics=['Dice','F1 осей','Тонкие оси','Точность осей']

import ten_cal,ten_time,re
keys=('dice','axis_f1','thin','axis_precision')
root='occupancy/'
tab('Результат','Какой вариант оставить основным')
text('На контрольном ракурсе полезно различать две задачи. Первая — увидеть больше тонких сегментов. Вторая — подтвердить, что они расположены в правильном месте и соединены с правильными ветвями. Более плотный силуэт сам по себе вторую задачу не решает.')
text('Для просмотра сохраняем 7 000 точек из пространственных блоков 16³. Применён одинаковый сдвиг модели, рассчитанный по двум входным ракурсам. Для одного из шести исследований нет третьего вида. Оценка выполнена на остальных пяти, в каждом три ракурса по очереди исключались из построения.')
sources=['occupancy/clinical','occupancy/balance','depth']
sets=[read(src+'/summary') for src in sources]
seeds=[read(src+'/seeds') for src in sources]
def row(t,m,g='all457',r='native'):
    return one(sets[t],method=m,reference='cube16_uniform',subset=g,render=r)
def passed(t,m,ref='cube16_uniform',g='all457'):
    table=seeds[t]
    check=[]
    for r in ('native','fixed_area'):
        v=[one(table,subset=g,method=m,seed=s,render=r) for s in sorted({z['seed'] for z in table})]
        b=[one(table,subset=g,method=ref,seed=y['seed'],render=r) for y in v]
        assert len(v)==8
        for k in keys:
            assert abs(sum(float(y[k]) for y in v)/8-float(row(t,m,g,r)[k]))<1.e-9
        check.append([all(float(x[k])>float(y[k])+1e-10 for k in keys) for x,y in zip(v,b)])
    return sum(a and b for a,b in zip(*check))
def count(t,m,ref='cube16_uniform',g='all457'):
    return sum(float(row(t,m,g,r)[k])>float(row(t,ref,g,r)[k])+1.e-10 for k in keys for r in ('native','fixed_area'))
for i in [1,2]:
    for g,*_ in bands:
        for k in keys:
            for r in ['native','fixed_area']:
                assert abs(float(row(0,'cube16_uniform',g,r)[k])-float(row(i,'cube16_uniform',g,r)[k]))<1.e-10
names={'cube16_uniform':'Равномерно по блокам','local':'Сеть внутри блоков','permuted':'Перемешанные оценки','mass':'Сеть по всему дереву','half':'Верхние 50 %','agree':'Минимум двух оценок','likelihood':'Оценка сети','preserve':'Сохранить массу на лучах','flatten':'Выровнять без сети','balanced':'Сеть и выравнивание','scramble':'Перемешать и выровнять','depth_only':'Только глубина','combined':'Сеть и глубина','combined_shuffle':'Перемешать глубину'}
def comparison(methods,g='all457',r='native',full=False):
    a=[[names[m],*vals(row(t,m,g,r))]+([str(count(t,m,g=g))+' / 8',str(passed(t,m,g=g))+' / 8'] if full else []) for t,m in methods]
    show(['Отбор точек',*metrics]+(['Рост метрик','Успешные повторы'] if full else []),a)
primary=[(0,'cube16_uniform'),(0,'half'),(1,'flatten'),(1,'balanced'),(2,'depth_only'),(2,'combined')]
caption('Все 457 кадров · обычная отрисовка')
comparison(primary,full=True)
text('Предпоследний столбец считает, сколько из четырёх средних показателей выросло на обычном растре и при одинаковой площади силуэта. Всего восемь проверок. Последний показывает, в скольких повторах выполнены все восемь условий одновременно. Оба сравнения идут относительно равномерной выборки.')
caption('173 кадра с площадью разметки от 75 % максимальной')
comparison(primary,'selected173')
text('Пороги проекта для одной модели составляют 0,30 по Dice, 0,22 по F1 осей и 45 % по покрытию тонких осей. Здесь сравниваем пространственный отбор в статике. Эффект движения приведён отдельно, со своим способом усреднения.')
text('Для каждой выборки взяты медианы по кадрам ракурса. Затем вычислялись средние по ракурсам исследования, исследованиям и восьми повторам. Независимых исследований пять. Кадры и повторы внутри одного исследования зависимы.')
tab('Обучение','Какие признаки помогают сети')
text('Входной объём получен пересечением двух конусов, заданных силуэтами сосудов. Две поверхности могут породить ложный объём там, где пересеклись лучи от разных ветвей. Для каждой точки сеть сравнивает два локальных фрагмента масок в согласованных направлениях и оценивает длину занятого участка луча.')
held=read(root+'models/held')
curves=read(root+'models/curves')
caption('16 отложенных синтетических деревьев')
show(['Вход','AUC','Брайер','ECE','Точность верхних 20 %'],[[n,fmt(x['auc'],4),fmt(x['brier'],4),fmt(x['ece'],4),pct(x['top20_precision'])] for k,n in [('constant','Константа'),('one','Один фрагмент дважды'),('masks','Два фрагмента масок'),('pair','Полная сеть · 281'),('repeat','Полная сеть · 739'),('both','Среднее двух сетей')] for x in [one(held,condition='all',model=k)]])
text('AUC оценивает порядок истинных и ложных вокселей. Чем меньше ошибка Брайера и расхождение прогноза с частотами по десяти интервалам ECE, тем лучше. В варианте с одним фрагментом кандидаты и ориентация всё ещё получены по двум проекциям.')
caption('Динамика обучения · бинарная перекрёстная энтропия')
epochs=[1,3,6,9,12]
show(['Модель',*['Эпоха '+str(j) for j in epochs]],[[n,*[fmt(one(curves,model=k,epoch=str(j))['train_bce'],4) for j in epochs]] for k,n in [('one','Один фрагмент'),('masks','Маски'),('pair','Все признаки · 281'),('repeat','Все признаки · 739')]])
caption('Перенос между условиями')
show(['Вторая проекция','Деревьев','AUC','Доля сосуда','Оценка сети','Точность верхних 20 %'],[[n,v['trees'],fmt(v['auc'],4),pct(v['prevalence']),pct(v['prediction']),pct(v['top20_precision'])] for k,n in [('exact','Совмещена'),('shift','Сдвиг'),('partial','Движение и пропуски'),('blur','Дополнительно размытие обоих входов')] for v in [one(held,model='both',condition=k)]])
text('В каждой группе четыре разных дерева. Результаты групп описывают разные условия и формы. Они не изолируют эффект одного искажения.')
p=read(root+'clinical/profile')[0]
text('На 16 реальных парах среднее значение выхода сети составило '+pct(p['mean_score'])+'. На фантомах оно равно '+pct(one(held,model='both',condition='all')['prediction'])+'. Оценка на реальных данных не откалибрована. Выход сети не является вероятностью наличия сосуда в данной точке.')
tab('Объём','Почему сеть теряет тонкие ветви')
v=read(root+'volume')
caption('Все воксели · переменный размер объёма')
show(['Отбор','Оставлено','Точность','Полнота','3D Dice','Тонкие оси'],[[n,pct(x['retention']),pct(x['precision']),pct(x['recall']),fmt(x['dice']),pct(x['fine_inside'])] for k,n in [('hull','Исходная оболочка'),('half','Верхняя половина'),('threshold','Средняя оценка ≥ 0,35'),('both','Обе оценки ≥ 0,20')] for x in [one(v,method=k,group='all')]])
text('У строгих фильтров остаётся меньше ложных пересечений и меньше истинных окончаний. Полнота учитывает и те истинные воксели, которые изначально не попали в оболочку. Тонкая ось покрыта, если от неё до ближайшего центра выбранного вокселя не больше её радиуса.')
caption('По 7 000 точек · одинаковый радиус отрисовки 0,72 u')
b=read(root+'balance/synthetic')
show(['Способ','3D Dice','Тонкие оси','Расстояние до объёма, u','Оба показателя выросли'],[[names[x['method']],fmt(x['volume_dice']),pct(x['thin_inside_own_radius']),fmt(x['point_to_volume_u'],2),x['wins_joint']+' / 16'] for x in b if x['group']=='all'])
text('В этой таблице каждую точку расширяем до шара. Значения Dice двух таблиц напрямую несопоставимы. Победы считаем одновременно по Dice и покрытию в пределах собственного радиуса против равномерной выборки. Равномерный метод сохраняет квоты блоков, остальные методы используют общий бюджет.')
text('Для выравнивания делим каждый детектор на сетку 192 × 192. Повторно меняем веса вокселей так, чтобы распределение вдоль обоих наборов лучей приближалось к заданной плотности. Сравнение с выравниванием без сети и с перемешанной оценкой отделяет вклад сети от перераспределения точек.')
text('Этот вариант разрабатывался после оценки отбора на тех же 16 деревьях. Его результат здесь разведочный.')
tab('Перенос','Что меняется при переносе на снимки')
text('Маски третьего ракурса открываются после фиксации выбранных точек и обоих силуэтов. Повторная проверка разных решений на тех же исследованиях ограничивает независимость результатов.')
for t,title in enumerate(['Локальный и глобальный отбор','Распределение вдоль лучей','Размах глубины']):
    a=[(t,x['method']) for x in sets[t] if x['subset']=='all457' and x['render']=='native' and x['reference']=='cube16_uniform']
    assert len(a) in (5,6)
    caption(title+' · обычная площадь')
    comparison(a,full=True)
    caption('Та же выборка · площадь уравнена')
    comparison(a,r='fixed_area')
gate=read('depth/gate')
show(['Глубина и контроль','Рост относительно блоков','Рост относительно сети с выравниванием','Всего'],[[names[m],str(count(2,m))+' / 8',str(count(2,m,'balanced'))+' / 8',one(gate,subset='all457',method=m)['improved']+' / 16'] for m in ['depth_only','combined','combined_shuffle']])
for m in ['depth_only','combined','combined_shuffle']:
    assert count(2,m)+count(2,m,'balanced')==int(one(gate,subset='all457',method=m)['improved'])
text('Вариант с глубиной и сетью уступил перестановке глубины по семи из восьми средних показателей. Ценность карты размаха для проверки точки не означает, что отбор по ней улучшает всю модель.')
text('Вычисляем строгий критерий заново из восьми повторов. В старом диагностическом столбце joint проверены три метрики, поэтому его не используем в этих таблицах.')
text('Относительно выравнивания без сети метод с сетью улучшил '+str(count(1,'balanced','flatten'))+' из 8 средних показателей. Добавление глубины к сети улучшило '+str(count(2,'combined','balanced'))+' из 8 показателей относительно варианта без глубины. Обе проверки включают обычную и уравненную площадь.')
tab('Карта глубины','Где третья проекция чаще подтверждает точку')
d=read('inspector/summary')
def ins(g,k,**other):return one(d,subset=g,endpoint='within2',metric=k,**other)
text('Для каждого пикселя входной пары измеряем размах глубины всех совместимых вокселей главной компоненты. Из двух размахов берём больший. На третьем ракурсе проверяем, находится ли проекция точки не дальше двух пикселей от ручной маски при ширине 512.')
show(['Кадры','Все точки','Малый размах','Большой размах','Низкая оценка','Высокая оценка'],[[n,pct(ins(g,'all')['mean']),*[pct(ins(g,k,**{k+'_q':q})['mean']) for k in ('depth','score') for q in ('1','4')]] for g,n in [('all457','457'),('visible173','173'),('other284','284')]])
caption('Совпадение на 457 кадрах · четыре группы по каждому признаку')
show(['Размах глубины','Оценка Q1','Q2','Q3','Оценка Q4'],[['Q'+str(i),*[pct(ins('all457','joint',depth_q=str(i),score_q=str(j))['mean']) for j in range(1,5)]] for i in range(1,5)])
show(['Выровненный контраст','Разница, п. п.','При исключении одного исследования','Положительный эффект'],[[n,fmt(100*float(z['mean']),2),fmt(100*float(z['loo_min']),2)+' … '+fmt(100*float(z['loo_max']),2),z['study_wins']+' / 5'] for k,n in [('depth','Малый размах минус большой'),('score','Высокая оценка минус низкая')] for z in [ins('all457',k+'_gain_adjusted')]])
text('Квартили сформированы внутри каждой пары. Доля попаданий усреднена по кадрам, трём контрольным видам и пяти исследованиям. При выравнивании четыре группы второго признака имеют одинаковый вес. Размах глубины помогает находить сомнительные места для проверки. Измерить истинную ошибку координаты этим способом нельзя.')

tab('Повтор','Проверка на новых деревьях')
fresh=read('occupancy/fresh/summary')
again=read('replay/summary')
b2=[x for x in fresh if int(x['trees'])==16]
assert len(b2)==3
text('После выбора правил зафиксировали генератор, веса, число повторов и геометрические критерии. Для окончательной синтетической проверки создали ещё 16 деревьев с новыми случайными параметрами. В каждом случае использовано 7 000 точек и восемь повторов. Эталонный объём открывался после фиксации выборок.')
z=b2[0]
show(['Выборка','3D Dice','Тонкие оси в радиусе','Внутри сосуда'],[[names['balanced'],fmt(z['volume_dice']),pct(z['thin_inside_own_radius']),pct(z['point_inside'])]]+[[names[a['reference']],fmt(a['reference_volume_dice']),pct(a['reference_thin_inside_own_radius']),pct(a['reference_point_inside'])] for a in b2])
show(['Сеть с выравниванием против','Δ Dice','Δ тонких, п. п.','Лучше по Dice','Лучше по тонким','Лучше по обоим'],[[names[a['reference']],fmt(a['delta_volume_dice']),fmt(float(a['delta_thin_inside_own_radius'])*100,2),a['wins_dice']+' / 16',a['wins_fine']+' / 16',a['wins_joint']+' / 16'] for a in b2])
text('Новые объекты сгенерированы тем же семейством моделей. Такая проверка обнаруживает подгонку к конкретным деревьям, но не гарантирует перенос на другую анатомию или рентгеновскую систему.')
caption('Независимая генерация и повтор обучения на CPU')
show(['Вариант','AUC на GPU','AUC на CPU','Максимум |Δ| по 4 условиям'],[[n,fmt(z['cuda_auc'],6),fmt(z['cpu_auc'],6),fmt(z['max_abs_group_auc_delta'],6)] for k,n in [('one','Один фрагмент'),('masks','Маски'),('pair','Полная сеть · 281'),('repeat','Полная сеть · 739'),('both','Ансамбль')] for z in [one(again,model=k)]])
text('Проверка переносимости кода использует те же случайные параметры генератора. Результаты CPU и GPU не считаются дополнительными независимыми деревьями.')
# Include matching Russian narrative in the Markdown companion.
def md_copy(section):
    def plain(s):return html.unescape(re.sub(r'<[^>]+>','',s)).strip()
    for tag,s in re.findall(r'<(h2|h3|p|table)\b[^>]*>(.*?)</\1>',section,re.S):
        if tag!='table':
            md.append(dict(h2='## ',h3='### ',p='')[tag]+plain(s))
            continue
        cap=re.search('<caption>(.*?)</caption>',s,re.S)
        if cap:md.append('### '+plain(cap.group(1)))
        rows=[[plain(v).replace('|',r'\|') for v in re.findall(r'<t[dh][^>]*>(.*?)</t[dh]>',row,re.S)] for row in re.findall(r'<tr[^>]*>(.*?)</tr>',s,re.S)]
        assert len(rows)>1 and all(len(row)==len(rows[0]) for row in rows)
        rows.insert(1,['---']*len(rows[0]))
        md.append('\n'.join('| '+' | '.join(row)+' |' for row in rows))
for name,body in zip(('Калибровка','Синхронизация','Развилки'),re.findall(r'<section.*?</section>',ten_cal.sections()+ten_time.sections(),re.S),strict=True):
    result.append('</article><article data-tab="'+name+'">'+body.replace('class="scroll"','class="table" tabindex="0"'))
    md_copy(body)
result.append('</article>')
head=head.replace('</head>','<style>caption{text-align:left;color:#b8d2de;margin:10px 0;font-weight:650}th[scope=row]{white-space:normal;min-width:170px}article .table{overflow:auto}article{min-width:0}section{min-width:0}strong{color:#d6ebfb}</style></head>')
page=head+"""<body><header><div><b>Angio<i>Morph</i> &nbsp; / &nbsp; XA</b>
<nav><a href="nine.html">Серия 09</a><a href="TEN_METHODS.md">Методика</a><a href="TEN.md">Все таблицы</a></nav></div></header>
<main><div class="meta">Серия 10 · 16 пар ракурсов · 104 синтетических дерева</div>
<h1>Глубина и тонкие ветви</h1>
<p class="status">457 кадров с ручной разметкой · 5 исследований с контролем. Третий ракурс проверяет совпадение проекций. Точная глубина и новые анатомические соединения остаются неподтверждёнными.</p>
<div id="tabs" class="tabs"></div>"""+''.join(result)+'</main><script>'+js+'</script></body></html>'
for name,value in [('ten.html',page),('TEN.md','\n\n'.join(md)+'\n')]:
    if PUBLIC:
        assert value==(R/name).read_text(encoding='utf8'),name
    else:
        (R/name).write_text(value,encoding='utf8')
print('offline tabs',page.count('<article data-tab='),'tables',page.count('<table>'))
