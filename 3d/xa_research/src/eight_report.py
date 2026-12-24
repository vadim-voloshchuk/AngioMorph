"""Grouped, offline audit. Public mode consumes only aggregate CSV files."""
from pathlib import Path
import html,csv,sys
R=Path(__file__).resolve().parents[1]
PUBLIC='--public' in sys.argv
def read(n):
    if not PUBLIC and n in ('review/diff','diff/phantom'):
        with (R/'out/seven'/(n+'.csv')).open(encoding='utf-8-sig',newline='') as h:return list(csv.DictReader(h))
    p=R/'eight_tables'/(n.replace('/','_')+'.csv') if PUBLIC else R/'out/eight'/(n+'.csv')
    with p.open(encoding='utf-8-sig',newline='') as h:return list(csv.DictReader(h))
def fmt(x,n=5):return f'{float(x):.{n}f}'.replace('.',',')
def pct(x):return fmt(float(x)*100,2)+' %'
def vals(item):return [fmt(item['dice']),fmt(item['axis_f1']),pct(item['thin']),pct(item['axis_precision'])]
def one(d,**sel):
    a=[x for x in d if all(x[k]==v for k,v in sel.items())]
    assert len(a)==1,sel
    return a[0]
result=[]
md=['# AngioMorph · Как сохранить тонкие структуры','[Предыдущая серия](SEVEN.md) · [Воспроизведение и ограничения](EIGHT_METHODS.md) · [Интерактивная сводка](eight.html)']
template=(R/'src/six_view.html').read_text(encoding='utf8')
head=template.split('<body>',1)[0].replace('Атлас XA','Детализация XA')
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
strata=read('strata/summary')
def sample(s,a,b):
    return one(strata,subset=s,sampler=a,weight=b,reference='systematic_uniform')
tab('Результат','Что меняет распределение точек')
text('Для основной 3D-визуализации выбран равномерный отбор внутри кубов 16³. Проверка на трёх синтетических деревьях показала прирост покрытия тонких осей в пространстве с 62,17 до 66,48 % при допуске 0,72 единицы модели. Разнесение точек дало больше совпадений на проекциях, но ухудшило объёмный Dice на всех девяти парах углов. Подробности на вкладках «Расстояние» и «Проверка 3D».')
text('Объём во всех трёх вариантах один и тот же. Каждый получает 7 000 точек. При локальном отборе число точек в кубе пропорционально числу занятых вокселей. Внутри куба сравниваются равномерный отбор и предпочтение осей с поддержкой в обоих ракурсах.')
for s,g,m,label in bands:
    caption(label)
    rows=[]
    for a,b,name in [('systematic','uniform','Исходный'),('cube16','uniform','Кубы 16³'),('cube16','axis','Кубы 16³ с весом осей')]:
        v=sample(s,a,b)
        rows.append([name,*vals(v),v['wins_studies_thin']+' / 5' if a!='systematic' else '—'])
    show(['Отбор',*metrics,'Рост покрытия'],rows)
text('Восемь повторов на каждом ракурсе. Прирост покрытия тонких осей означает больше попаданий в окрестность размеченной линии. Правильность глубины, родительского сосуда и бифуркации этим не подтверждается. Дополнительные ветви в анатомический граф не включены.')
text('Для оценки использованы пять исследований с тремя ракурсами. Шестое исследование имеет только пару входов. Медианы по кадрам усреднены по ракурсам внутри исследования и затем по исследованиям. Для двух кадров без тонких осей соответствующая метрика не определена.')
tab('Выборка','Локальные квоты и веса')
for s,g,m,label in bands:
    caption(label)
    rows=[]
    for a,layout in [('systematic','По порядку вокселей'),('cube8','Кубы 8³'),('cube16','Кубы 16³')]:
        for b,name in [('uniform','Равномерно'),('soft','U-Net'),('axis','Оси'),('mix','Смесь')]:
            v=sample(s,a,b)
            rows.append([layout,name,*vals(v),fmt(v['delta_thin']),v['wins_seeds_thin']+' / 8'])
    show(['Группировка','Веса',*metrics,'Δ покрытия','Рост по повторам'],rows)
text('Все разности на этой вкладке отсчитаны от равномерного систематического отбора. Положительные изменения по восьми повторам показывают устойчивость к случайному выбору точек на тех же исследованиях. Число независимых исследований остаётся равным пяти.')
tab('Расстояние','Что остаётся при одинаковой площади силуэта')
spread=read('spread/summary')
area=read('spread/area')
choices=[('uniform_pps','Исходный'),('morton','Кривая Мортона'),('cube16_uniform','Кубы 16³'),('cube16_axis','Кубы с весом осей'),('best4','Выбор из четырёх')]
text('Второй опыт использует восемь новых случайных выборок. В пределах квоты одного куба алгоритм сравнивает до четырёх доступных вокселей и предпочитает наиболее удалённый от соседей. Каждая точка остаётся в исходной оболочке. Обозначение 16³ относится к размеру локального куба в вокселях.')
for s,g,m,label in bands:
    caption(label)
    rows=[]
    for a,name in choices:
        for renderer,p in [('native','Штатный'),('fixed_area','Равная площадь')]:
            v=one(spread,subset=s,method=a,render=renderer,reference='uniform_pps')
            if a=='uniform_pps' and renderer=='fixed_area':continue
            rows.append([name,p,*vals(v),pct(v['area_ratio_to_pps']),v['study_wins_thin']+' / 5' if a!='uniform_pps' else '—'])
    show(['Отбор','Растр',*metrics,'Площадь','Рост покрытия'],rows)
    f=one(area,subset=s,method='best4',metric='dice')
    text('После выравнивания площади изменение Dice у выбора из четырёх составляет '+fmt(f['equal_area_delta'],6)+' против '+fmt(f['native_delta'],6)+' при штатном рендере.')
text('Для контроля число закрашенных пикселей задано площадью исходной проекции на том же детекторе. Ближайшие к центрам точки растра выбираются без разметки контрольного изображения. Этот тест отдельно оценивает способ отображения. Для сопоставления с прежними сериями используйте штатный растр.')
tab('Проверка 3D','Где рост покрытия скрывает ошибку в глубине')
sp3=read('spread/phantom')
text('Три независимых синтетических дерева, по три пары перспективных ракурсов на каждое, восемь повторов. Для всех методов одна и та же оболочка. Оценивается расстояние в пространстве до известных осей и объёма. Числа нельзя переносить на реальную анатомию.')
def result3(k,metric):
    return one(sp3,method=k,metric=metric)
rows=[]
for k,name in [choices[0],choices[2],choices[-1]]:
    def score3(t):return result3(k,t)['mean']
    rows.append([name,pct(score3('point_inside')),fmt(score3('volume_dice')),pct(score3('volume_precision')),pct(score3('volume_recall')),pct(score3('thin_recall_072')),pct(score3('thin_inside_own_radius')),fmt(score3('thin_to_point_p95_u'),3)])
show(['Вариант','Точки внутри дерева','3D Dice','Точность объёма','Полнота объёма','Тонкие оси ≤ 0,72','В своём радиусе','P95 расстояния'],rows)
text('Равномерный отбор в кубах 16³ повысил полноту тонких осей при допуске 0,72 на девяти из девяти пар. Разнесение с выбором из четырёх снизило объёмный Dice и долю точек внутри дерева на девяти из девяти пар. Поэтому первым в локальном просмотрщике открывается равномерный вариант. Режим с разнесением сохранён для сравнения.')
text('Расстояния в единицах модели. При расчёте объёмных показателей точки расширяются на 0,72. Проверка в собственном радиусе требует, чтобы расстояние до ближайшей точки не превышало заданный радиус соответствующего места тонкой оси.')
tab('Калибровка','Пересборка объёма с поправкой ракурса')
epi=read('epipolar/scores')
support=read('epipolar/support')
e_methods=[('pair','Исходная пара'),('edge','Края и площадь'),('gradient','Градиенты'),('bounded','Ограниченный сдвиг'),('reverse','Обратный знак'),('contrast','С контрастом')]
text('Направление нормали взято из геометрии пары. Смещение второй проекции оценивается по изменению заполнения вдоль эпиполярных плоскостей на нескольких масштабах. Продольное смещение остаётся неизвестным. Каждый объём заново вычислен на сетке 400³. Для проверки выбрана поправка с ограничением больших смещений.')
for s,g,m,label in bands:
    caption(label)
    rows=[]
    for k,name in e_methods:
        v=one(epi,subset=g,method=k,seed='mean')
        rows.append([name,*vals(v),fmt(v['delta_dice']),v['wins_dice']+' / 5' if k!='pair' else '—'])
    show(['Сдвиг',*metrics,'Δ Dice','Рост Dice'],rows)
caption('Изменение опорной области на 16 парах')
show(['Сдвиг','Средний модуль, пикс.','Объём к исходному','Возврат к исходному'],[[name,fmt(v['abs_px'],2),pct(v['size_ratio']),v['fallbacks']] for k,name in e_methods for v in [one(support,method=k)]])
text('Победа обратного знака в среднем не доказывает ошибку в ориентации камеры. Обратный знак был отрицательным контролем и неверно восстанавливает внесённый сдвиг на фантомах. Разные маски и неполное заполнение нарушают предпосылки сопоставления.')
tab('Центр','Изменение формы и перенос центра')
gauge=read('gauge/scores')
text('Дополнительный разбор выполнен после получения результатов по калибровке. В варианте «Форма» новая выборка заново центрирована относительно прежнего облака. В варианте «Центр» старые точки перенесены без изменения внутренней геометрии. Вариант «Повторная оценка» пересчитывает поправку положения по новому центру.')
for s,g,m,label in bands:
    caption(label)
    rows=[]
    for k,name in [('bounded','Ограничение'),('contrast','С контрастом'),('reverse','Обратный знак')]:
        for suffix,variant in [('','Вместе'),('_shape','Форма'),('_centre','Центр'),('_refit','Повторная оценка')]:
            v=one(gauge,subset=g,method=k+suffix,seed='mean')
            rows.append([name,variant,*vals(v),fmt(v['delta_dice']),v['wins_dice']+' / 5'])
    show(['Поправка','Компонент',*metrics,'Δ Dice','Рост Dice'],rows)
text('На 173 кадрах форма с контрастом при сохранении центра улучшает Dice, F1 и покрытие. На 457 кадрах средний Dice снижается. У варианта с обратным знаком часть преимущества остаётся при фиксированном центре, при этом на 173 кадрах теряется покрытие тонких осей. Ни один знак не принят как универсальная поправка.')
tab('Движение','Насколько полезна информация о фазе')
mot=read('source_motion/summary')
text('Входные серии определяют амплитуду перемещения каждой точки. Для проверки с часами также используется сигнал контрольной серии, без её ручных масок. При неизвестной фазе рассчитан средний результат по возможным положениям цикла. Это разные условия наблюдения.')
for s,g,m,label in bands:
    caption(label)
    rows=[]
    for k,name in [('pair','Статика'),('full','Полное движение'),('stable','Устойчивость'),('source','Оба входа'),('uniform','Равная энергия'),('misweighted','Перемешанные веса')]:
        def get(t):return one(mot,group=m,run='mean',method=k,timing=t)
        v=get('cine_clock')
        rows.append([name,fmt(get('no_clock')['dice']),fmt(get('opposite')['dice']),*vals(v),v['wins_pair']+' / 5' if k!='pair' else '—'])
    show(['Вариант','Без фазы · Dice','Полцикла · Dice','По часам · Dice',*metrics[1:],'Рост Dice'],rows)
text('У полного движения назначенная фаза убедительнее случайного циклического сдвига на 173 кадрах. На 284 кадрах признак исчезает. Уменьшение амплитуды по двум входам снимает часть потерь, но не обеспечивает устойчивого превосходства над статикой.')
caption('Доля циклических сдвигов с результатом не хуже назначенной фазы')
show(['Условие','Полное движение','Устойчивость','Оба входа'],[[label,*[fmt(one(mot,group=m,run='mean',timing='cine_clock',method=k)['phase_tail'],5) for k in ('full','stable','source')]] for s,g,m,label in bands])
text('Перебраны все 248 832 набора сдвигов при общем сдвиге ракурсов внутри исследования. Это проверка привязки фазы для данной модели. Она не доказывает превосходства 4D над статикой и не учитывает весь предыдущий поиск методов.')
tab('Раскладка и 4D','Сравнение в движении на тех же точках')
dt=read('motion_detail/summary')
loc=read('motion_local/summary')
text('Два начальных значения 37 и 61 задают отбор точек, два обучения дают поля перемещений. Различия относительно неподвижной версии рассчитаны для одной и той же выборки и камеры. При синхронизации используется сигнал контрольной серии. Площадь рендера в этой проверке не выравнивается.')
for s,g,m,label in bands:
    caption(label)
    rows=[]
    for src,layout,layout_name in [(dt,'uniform','Исходный'),(loc,'cube16_uniform','Кубы 16³'),(dt,'best4','Разнесение')]:
        for model,name in [('pair','Статика'),('full','Полное'),('stable','Устойчивость'),('source','Оба входа')]:
            def rec(t):return one(src,group=s,timing=t,layout=layout,run='mean',method=model)
            v=rec('cine_clock')
            rows.append([layout_name,name,*vals(v),fmt(v['gain_dice']),v['wins_dice']+' / 5' if model!='pair' else '—',fmt(rec('no_clock')['dice']),fmt(rec('opposite')['dice'])])
    show(['Отбор','Движение',*metrics,'Δ Dice','Рост Dice','Без фазы','Полцикла'],rows)
text('У равномерной выборки внутри кубов 16³ на 173 кадрах полное движение улучшает средний Dice во всех пяти исследованиях. На 284 кадрах выигрыш остаётся у одного из пяти. На общем наборе растёт Dice, но снижаются F1, точность осей и покрытие тонких осей.')
text('На варианте с разнесением движение улучшает средний Dice на всех пяти исследованиях в группе 173 и снижает на всех пяти в группе 284. Рост при замене статической выборки сам по себе не является эффектом движения. Критерий устойчивого превосходства над статикой не выполнен.')
tab('Повторяемость','Помогает ли отбор по двенадцати фазам')
pers=read('persist/summary')
text('Для оценки постоянства точки используются только маски входных проекций. Четыре одинаковых для всех методов начальных значения выборки. Веса меняют 12 % распределения вероятности. Проверяется статический результат.')
for s,g,m,label in bands:
    caption(label)
    rows=[]
    for k,name in [('resample','Повторный отбор'),('unwarped','Без движения'),('local','С движением'),('opposite','Сдвиг на полцикла'),('thin_local','С приоритетом тонких осей')]:
        v=one(pers,subset=s,seed='mean',method=k)
        rows.append([name,*vals(v),fmt(v['delta_dice_vs_resample'])])
    show(['Поддержка',*metrics,'Δ Dice'],rows)
text('На всех 457 кадрах сдвиг на полцикла даёт больший Dice, чем согласованное движение, во всех четырёх повторах. Повторяемость на входных сериях сама по себе не подтверждает геометрию.')
tab('Диффузия','Что добавила условная модель XRA-Diff')
diff=read('review/diff')
ph=read('diff/phantom')
rep=read('diff_repeat/summary')
text('Проверены авторские веса diffusion-both, 811,6 млн параметров. На вход поданы маски двух проекций и адаптированная к камерам обратная проекция. Десять шагов DDIM, два запуска с разным начальным шумом. Оба запуска используют одни и те же входные данные.')
caption('Фантом · 3D Dice до отбора точек')
rows=[]
for angle in ('28','55'):
    for seed in ('31','129'):
        rows.append([angle+'°',seed,*[fmt(one(ph,angle=angle,seed=seed,quantile=q,model=k)['dice']) for q in ('0.995','0.99') for k in ('control','diff')]])
show(['Угол','Запуск','Проекция 0,995','Сеть 0,995','Проекция 0,99','Сеть 0,99'],rows)
caption('173 кадра с площадью разметки от 75 % максимума')
rows=[]
for k,name in [('central','Статика'),('resample','Повторный отбор'),('direct','Объём 0,995'),('wide','Объём 0,99'),('weighted','Вес сети'),('radius','Глубина в маске'),('soft','Комбинация'),('mild','25 % веса сети')]:
    v=one(diff,run='mean',method=k,reference='pair')
    rows.append([name,*vals(v),fmt(v['gain_dice']),v['wins_dice']+' / 5' if k!='central' else '—'])
show(['Вариант',*metrics,'Δ Dice','Рост Dice'],rows)
caption('Два запуска · воспроизводимость по 16 входным парам')
rows=[]
for k,name in [('unet','U-Net · контроль'),('diff','Условная диффузия')]:
    def get(region,metric):
        v=one(rep,model=k,region=region,metric=metric)
        return fmt(v['mean'],4) if v['mean'] else '—'
    rows.append([name,get('grid','pearson'),get('weights','overlap'),get('direct','dice'),get('wide','dice'),get('direct','component_f1')])
show(['Сеть','Корреляция карт','Перекрытие весов','Dice 0,995','Dice 0,99','F1 компонент 0,995'],rows)
text('В 11 из 16 входных пар при прямом пороге 0,995 у двух реализаций диффузии нет ни одной пары компонент с IoU выше 0,5. Строить окончательную топологию по единственному шумовому запуску рискованно.')
text('В таблице повторяемости сравниваются две карты одной пары до отбора точек. Здесь нет разметки третьего ракурса. У U-Net для двух вариантов отбора сохранена одна и та же карта, что служит контролем расчёта. У диффузии начальный шум меняется. Строгое сопоставление компонент требует пересечения к объединению больше 0,5.')
tab('Гибрид','Когда сети меняют только отбор внутри куба')
hy=read('hybrid/summary')
text('Восемь случайных выборок одинаковы по схеме и квотам. Проверяется, улучшают ли две диффузионные карты и U-Net распределение точек внутри заданного объёма. Основной опыт использует геометрическое среднее нормированных весов трёх карт. В контроле карты сдвинуты на четверть сетки по первой оси.')
for s,g,m,label in bands:
    caption(label)
    rows=[]
    for model,name in [('uniform','Кубы 16³'),('axis','Оси'),('unet','U-Net'),('diffusion','Две диффузионные карты'),('consensus','Три карты'),('shifted','Сдвинутые карты'),('axis_consensus','Три карты и оси')]:
        v=one(hy,subset=s,method=model)
        rows.append([name,*vals(v),fmt(v['gain_dice']),fmt(v['gain_thin']),v['wins_dice']+' / 5' if model!='uniform' else '—'])
    show(['Приоритет',*metrics,'Δ Dice','Δ тонких осей','Рост Dice'],rows)
text('По всем 457 кадрам у трёх совмещённых карт ниже Dice, F1, покрытие и точность осей, чем у тех же карт с намеренным сдвигом. Преимущество геометрического согласования сетей не подтверждено. Сравнение относится к уже построенной оболочке. Любая ветвь, целиком отсутствующая в ней, недоступна для такого перевзвешивания. Выигрыш по одной метрике не позволяет считать связь подтверждённой.')
tab('Фантомы','Если видны разные концы дерева')
phantom=read('epipolar/phantom')
for split,label in [('replay','96 деревьев прежней проверки'),('repeat','192 новых дерева')]:
    caption(label+' · средний модуль ошибки, пикс.')
    rows=[]
    for t,name in [('full','Всё дерево'),('branches','Не видны ветви'),('one_end','Один край обрезан'),('opposed','Противоположные края')]:
        rows.append([name,*[fmt(one(phantom,split=split,test=t,method=k)['mae'],2) for k,x in e_methods[:5]]])
    show(['Видимость',*[x for k,x in e_methods[:5]]],rows)
text('Величина в первом числовом столбце равна модулю внесённого смещения по нормали без коррекции. Проверяются одинаковые деревья в четырёх режимах видимости. Эти результаты относятся к сдвигам проекций, а не к погрешности положения сосудов в пространстве.')
caption('Внесённое смещение реальных масок по нормали · по 32 опыта')
inc=read('epipolar/increment')
show(['Метод','MAE при 4 пикс.','Доля ошибок до 2 пикс.','MAE при 12 пикс.','Доля ошибок до 2 пикс.'],[[name,*[v for t in ('normal4','normal12') for r in [one(inc,test=t,method=k)] for v in (fmt(r['mae'],2),pct(r['within2']))]] for k,name in e_methods])
text('В исходных данных истинное положение неизвестно. Здесь оценивается приращение относительно оценки до внесения сдвига. Редкие переключения между максимумами могут резко увеличить среднюю ошибку.')
result.append('</article>')
page=head+"""<body><header><div><b>Angio<i>Morph</i> &nbsp; / &nbsp; XA</b>
<nav><a href="seven.html">Серия 07</a><a href="EIGHT_METHODS.md">Методика</a><a href="EIGHT.md">Таблицы</a></nav></div></header>
<main><div class="meta">Серия 08 · 15 контрольных ракурсов</div><h1>Как сохранить тонкие структуры</h1>
<p class="status">457 кадров с ручной разметкой · 5 исследований с третьим ракурсом. Измеряется согласие проекций. Пороговые цели на 173 кадрах для одного метода пока не достигнуты.</p>
<div id="tabs" class="tabs"></div>"""+''.join(result)+'</main><script>'+js+'</script></body></html>'
for name,value in [('eight.html',page),('EIGHT.md','\n\n'.join(md)+'\n')]:
    if PUBLIC:
        assert value==(R/name).read_text(encoding='utf8'),name
    else:
        (R/name).write_text(value,encoding='utf8')
print('offline tabs',page.count('<article data-tab='))
