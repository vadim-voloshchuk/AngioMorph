"""Static aggregate data with offline tabs, no clinical payloads."""
import html,csv,sys,statistics as st
from pathlib import Path
R=Path(__file__).resolve().parents[1]
D=R/'out/seven'
PUBLIC='--public' in sys.argv
def read(n):
    p=R/'seven_tables'/(n.replace('/','_')+'.csv') if PUBLIC else D/(n+'.csv')
    with p.open(encoding='utf-8-sig',newline='') as h:return list(csv.DictReader(h))
def fmt(x,n=5):return f'{float(x):.{n}f}'.replace('.',',')
def pct(x):return fmt(float(x)*100,2)+' %'
def vals(item):return [fmt(item['dice']),fmt(item['axis_f1']),pct(item['thin']),pct(item['axis_precision'])]
def one(d,**sel):
    a=[x for x in d if all(x[k]==v for k,v in sel.items())]
    assert len(a)==1,sel
    return a[0]
result=[]
md=['# AngioMorph · Проверка переноса движения и тонких осей','[Предыдущая серия](SIX.md) · [Протокол](SEVEN_RULES.md) · [Сводка с вкладками](seven.html)']
template=(R/'src/six_view.html').read_text(encoding='utf8')
head=template.split('<body>',1)[0].replace('Атлас XA','Анализ движения')
js=template.split('<script>',1)[1].split('/*LOCAL*/',1)[0]
esc=lambda s:html.escape(str(s))
def tab(name,title):
    if result:result.append('</article>')
    md.append('## '+title)
    result.append('<article data-tab="'+esc(name)+'"><h2>'+esc(title)+'</h2>')
def text(s):
    md.append(s);result.append('<p>'+esc(s)+'</p>')
def show(header,rows):
    assert rows and all(len(row)==len(header) for row in rows)
    def line(r):return '| '+' | '.join(map(str,r))+' |'
    md.append('\n'.join([line(header),line(['---']*len(header)),*map(line,rows)]))
    def tr(r,k):return '<tr>'+''.join('<'+k+'>'+esc(x)+'</'+k+'>' for x in r)+'</tr>'
    result.append('<div class="table" tabindex="0"><table><thead>'+tr(header,'th')+'</thead><tbody>'+''.join(tr(row,'td') for row in rows)+'</tbody></table></div>')
def caption(s):md.append('### '+s);result.append('<h3>'+esc(s)+'</h3>')
cols=['Dice','F1 осей','Тонкие оси','Точность осей']
groups=[('selected','173 · ≥ 75 %'),('excluded','284 · < 75 %'),('all','457 · все')]
tab('Движение','Почему 4D не всегда лучше')
motion=read('motion/summary')
text('На 284 кадрах со сравнительно малой площадью ручной маски полная деформация снижает Dice во всех пяти исследованиях. На 173 кадрах с большой площадью маски эффект меняет знак. Даже назначенная фаза на слабом сигнале проигрывает среднему по остальным 11 сдвигам. По этим наблюдениям нельзя разделить ошибки часов, перемещение и неполное заполнение сосудов.')
for group,name in groups:
    caption(name+' кадров')
    show(['Модель','Dice','F1 осей','Δ к статике','Побед из 5','Мин. Δ без одного','Δ к другим фазам'],[[label,fmt(r['dice']),fmt(r['axis_f1']),fmt(r['gain']),r['wins'] if k!='pair' else '—',fmt(r['min_loo']),fmt(r['phase_gain'])] for k,label in [('pair','Статика'),('bulk','Перенос'),('rigid','Перенос и вращение'),('local','Только деформация'),('full','Полное движение')] for r in [one(motion,group=group,run='mean',method=k)]])
text('Среднее двух запусков. Внутри ракурса сначала берётся медиана по кадрам. Каждое из пяти исследований вносит одинаковый вклад, шестое не имеет третьей проекции. Измеряется 2D-согласие с маской после проекции 7 000 точек. Временная привязка учитывает движение на контрольной серии. Площадь разметки используется только для оценки групп.')
tab('Видимость','Можно ли отключить движение вовремя')
gate=read('visibility_gate/summary')
text('Для этого опыта доступны пиксели контрольной серии. Порог 0,75 применяется к сигналу от локального затемнения в XA. В пределах одной и той же серии он сопоставляется с прежней площадью ручной разметки только после фиксации прогноза. Условное включение не подтверждает независимый выигрыш двухвидовой 4D-геометрии.')
for group,name in groups:
    caption(name+' кадров')
    show(['Метод',*cols,'Δ к статике','Побед из 5'],[[n,*vals(r),fmt(r['gain']),r['wins'] if k!='pair' else '—'] for k,n in [('pair','Статика'),('full','Полное поле'),('gate','Включение по сигналу'),('half','Два порога'),('rigid_gate','Жёсткое по сигналу'),('shift','Сдвиг сигнала'),('anti','Противофаза')] for r in [one(gate,group=group,run='mean',method=k)]])
text('При двух порогах между 0,25 и 0,75 применяется половина смещения. Временной контроль циклически сдвигает видимость на половину длины серии. При противофазе меняется индекс поля на шесть фаз. На всех 457 кадрах улучшение при включении по сигналу не выдерживает исключения одного исследования.')
tab('Тонкие оси','Какие изменения видны вне исходного отбора')
coverage=read('pose/coverage')
text('Для каждого вокселя по двум входным маскам оцениваются локальный радиус, направление оси и согласованность лучей. Первый вариант резервирует часть точек для малых согласованных радиусов. Второй распределяет их между участками скелета с разной плотностью. В обоих случаях 88 % исходного равномерного веса сохранены.')
for group,name in groups:
    caption(name+' кадров')
    show(['Выбор опор',*cols,'Δ тонких к повторному отбору'],[[label,*vals(r),pct(r['delta_thin_vs_resample'])] for k,label in [('pair','Исходная статика'),('resample','Повторный отбор'),('paired_thin','Парный радиус'),('axis_share','По участкам осей')] for r in [one(coverage,subset={'selected':'selected_173','excluded':'excluded','all':'all_manual'}[group],method=k,seed='mean')]])
text('У 455 из 457 кадров есть измеримые тонкие оси. На 284 кадрах с меньшей площадью разметки выигрыш парного радиуса не воспроизводится. Распределение по осям повышает их покрытие, но снижает точность. Покрытие оси само по себе не подтверждает наличие новой ветви.')
caption('Контроль случайной выборки · восемь дополнительных повторов')
repeat=read('repeat/summary')
show(['Метод','Критерий','Среднее','Δ к отбору','Разброс Δ','Выигрыш из 8'],[[label,m,fmt(r['value']),fmt(r['delta']),fmt(r['paired_seed_sd']),r['positive_seeds']] for k,label in [('paired_thin','Парный радиус'),('axis_share','По участкам осей')] for q,m in [('dice','Dice'),('axis_f1','F1 осей'),('coverage','Полнота'),('thin','Тонкие оси'),('axis_precision','Точность')] for r in [one(repeat,group='new8',method=k,metric=q)]])
text('Добавление восьми выборок проверяет устойчивость к дискретизации. Это повторная работа с теми же 173 кадрами. Для парного радиуса общий охват осей растёт в семи из восьми повторов, а малый прирост покрытия тонких осей теряется на фоне разброса.')
tab('Положение','Можно ли перенести поправку от других исследований')
pose=read('review/pose')
show(['Геометрия',*cols,'Δ Dice','Побед из 5'],[[label,*vals(r),fmt(r['gain_dice']),r['wins_dice'] if k!='pair' else '—'] for k,label in [('pair','Своя пара'),('zero','Центр в нуле'),('loo_cov','Анизотропный разброс'),('loo_angle','С учётом углов')] for r in [one(pose,method=k)]])
text('При обучении поправки целиком исключается исследование, на котором она проверяется. Анизотропная модель повысила средний Dice, но потеряла часть тонких осей и выиграла только в трёх исследованиях. Общая система координат по этим опытам не установлена.')
tab('Генератор','Как использовать оценку объёмной сети')
for method,title in [('gan','Генератор DeepCA из gan-both'),('unet','U-Net из unet-both'),('diff','Условная диффузия из diffusion-both')]:
    try:net=read('review/'+method)
    except FileNotFoundError:
        text(title+' пока не имеет полной оценки для двух запусков.');continue
    caption(title)
    show(['Метод',*cols,'Δ Dice','Побед из 5'],[[label,*vals(r),fmt(r['gain_dice']),r['wins_dice']] for k,label in [('central','Статика'),('resample','Повторный отбор'),('direct','Объём по квантилю 0,995'),('wide','По квантилю 0,99'),('weighted','Вес сети'),('radius','Глубина в маске'),('soft','Комбинация'),('mild','25 % веса сети')] for r in [one(net,run='mean',method=k,reference='pair')]])
text('Семейство XRA-Diff использует сетку 60³. Здесь обратные проекции по матрицам XA адаптированы к локальной калибровке. Различные файлы весов соответствуют разным моделям. Прямой отбор исключает изолированные ячейки. Взвешивание сохраняет опоры внутри исходной оболочки. Цели относятся к одному варианту на 173 кадрах с большой площадью маски.')
tab('Устойчивость','Одинаковая сеть и разные точки')
cells=read('review/cells')
show(['Представление','Точки в пределах 0,01 u','Dice ячеек','Средняя дистанция, u','Среднее P95, u'],[[lab,pct(r['mean_common_001']),fmt(r['mean_same_cell']),fmt(r['mean_average_u']),fmt(r['mean_p95_u'])] for k,lab in [('direct','Прямой порог'),('wide','Второй порог'),('weighted','Вес сети')] for r in [one(cells,method=k)]])
text('У одной пары три обычных прохода GPU различались максимум на 0,000007704. При детерминированных операциях с отключённым TF32 выходы повторились точно. Таблица сравнивает исходный и повторный расчёты на 16 парах и двух инициализациях. Количество изменённых позиций выборки может быть большим даже при близких наборах занятых ячеек. На результат влияют и изменение вычислительного режима, и чувствительность систематической выборки.')
checks=read('repeat/stability')
caption('Сколько из 7 000 точек меняется при возмущении весов')
show(['Возмущение','Метод','±0,001 %','±0,01 %','±0,1 %'],[[name,label,*[fmt(one(checks,perturbation=p,sampler=k,relative_bound=w)['replaced_mean'],2) for w in ('1e-05','0.0001','0.001')]] for p,name in [('iid_sign','Случайные знаки'),('spatial_ramp','Градиент по глубине')] for k,label in [('systematic','Систематический отбор'),('exponential','Экспоненциальные ключи')]])
text('У систематического отбора изменение веса влияет на положение всех последующих границ накопленной суммы. В альтернативном варианте случайный ключ закреплён за вокселем. Различие в числе замен показывает чувствительность к малым возмущениям. Сохранение выбранных точек само по себе не доказывает правильность их положения.')
try:again=read('review/repeat')
except FileNotFoundError:again=[]
if again:
    caption('Изменение оценок при повторном расчёте')
    show(['Метод','Запуск','Δ Dice','Δ F1','Δ покрытия тонких осей'],[[lab,r['run'],fmt(r['gain_dice']),fmt(r['gain_axis_f1']),pct(r['gain_thin'])] for k,lab in [('direct','Прямой порог'),('wide','Второй порог'),('weighted','Вес сети')] for r in again if r['method']==k])
tab('Фантомы','Почему важны направления осей')
phant=read('scale/phantom')
data=[]
for name,ax,method in [('Обратная проекция','world','input'),('Старая ориентация','x_neg_y_z','network'),('По осям детектора','x_z_neg_y','network'),('Масштаб по трубкам','x_z_neg_y','tube_scale'),('Масштаб и сдвиг','x_z_neg_y','tube_scale_bias'),('Теоретический масштаб','x_z_neg_y','prior_scale')]:
    entries=[r for r in phant if r['axes']==ax and r['method']==method]
    assert len(entries)==48
    data.append([name,*[fmt(st.mean(float(r[k]) for r in entries)) for k in ('dice','main_axis','side_axes','fine_axes')]])
show(['Вариант','3D Dice','Основная ось','Боковые оси','Мелкие оси'],data)
text('Для камеры фантома с горизонталью X, вертикалью Y вниз и глубиной Z порядок сетки соответствует X, Z, −Y. Это соглашение отличается от геометрии реальной установки. Масштаб оценён на 12 отдельных трубках и проверен на трёх деревьях при двух ориентациях, двух размерах, двух углах и двух способах построения входа. Условия одного дерева зависимы. Единая поправка масштаба не подтвердилась.')
text('Атлас остаётся исследовательским. Проверка не устанавливает физическую скорость, точный диаметр или клиническую достоверность связей.')
result.append('</article>')
page=head+"""<body><header><div><b>Angio<i>Morph</i> &nbsp; / &nbsp; XA</b>
<nav><a href="six.html">Предыдущая серия</a><a href="SEVEN_RULES.md">Протокол</a><a href="SEVEN.md">Таблицы</a></nav></div></header>
<main><div class="meta">Серия 07 · 15 контрольных ракурсов</div><h1>Где движение помогает восстановить форму</h1>
<p class="status">457 кадров с ручной разметкой · 5 исследований с проверкой на третьем ракурсе · 2 повтора. Δ показывает изменение относительно своей статической модели, если не указано иное.</p>
<div id="tabs" class="tabs"></div>"""+''.join(result)+'</main><script>'+js+'</script></body></html>'
for name,value in [('seven.html',page),('SEVEN.md','\n\n'.join(md)+'\n')]:
    if PUBLIC:
        assert value==(R/name).read_text(encoding='utf8'),name
    else:
        (R/name).write_text(value,encoding='utf8')
