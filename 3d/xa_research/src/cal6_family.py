"""Paired, case-blocked analysis. Displacements are fixed before any scoring.
No per-study values, masks or geometry are saved.
"""
from cal6_run import (np,OUT,SRC,CYCLE,BASE,ARCH,ZipFile,mask,render,read,sha,
                      csvout,table,peak,time,gc,hashlib)
from itertools import product
from pathlib import Path
import sys
ROOT=OUT.parent
EPS=1.e-12
BLOCKS={
    'adaptive':(('adaptive','adaptive817'),
                dict.fromkeys(('pair_cautious','pair_agree','pair_flow','pair_mean'),'pair')),
    'body':(('body','body817'),
            dict.fromkeys(('bulk','rigid','local','shrink','small','full'),'pair')),
    'fields':(('fields31','fields129'),dict(central4='central',central_agree='central',mix4='mix')),
}


def available():
    found={}
    for group,(folders,mapping) in BLOCKS.items():
        ready=True
        for d in folders:
            f=ROOT/d/'freeze.json'
            if not f.exists() or len(read(f))!=16:
                ready=False
                break
        if ready:
            found[group]=(folders,mapping)
    if not {'adaptive','body'}<=set(found):
        raise RuntimeError('Await both initializations of the two base families')
    if '--require-all' in sys.argv and len(found)!=3:
        raise RuntimeError('Both fields runs must be frozen')
    return found


def roster(groups):
    candidates={('control','cardiac','common'):('control','cardiac','static')}
    for group,(folders,mapping) in groups.items():
        for d,tag in zip(folders,('first','second')):
            for m,ref in mapping.items():
                candidates[(group,m,tag)]=(d,m,ref)
    return candidates


def grouped(record):
    data={}
    for (study,ab),v in record.items():
        data.setdefault(study,{})[ab]=v
    output=[]
    for study in sorted(data):
        block=data[study]
        assert set(block)=={'AB','AC','BC'}
        ordered=np.stack([block[p] for p in sorted(block)])
        output.append(ordered.mean(0))
    return np.stack(output)


def score_pair(key,choices,candidates,archives,old):
    info=read(BASE/key/'fit.json')
    c,h=info['case'],info['held']
    assert h and h not in info['pair']
    P=np.asarray(info['cameras'][h])
    p=SRC/key/'motion.npz'
    assert read(p.parent/'fit.json')['sha']==sha(p)
    with np.load(p,allow_pickle=False) as d:
        x=d['xyz']
        control={'cardiac':d['cardiac'],'static':d['static']}
    with ZipFile(ARCH/(c+'.zip')) as z:
        true=np.stack([mask(z,c,h,j) for j,t in choices])
    n=true.shape[-1]
    true=true.reshape(len(true),-1)
    sizes=true.sum(1)
    phases=np.array([t for j,t in choices])[:,None]+np.arange(12)[None,:]
    per_folder={}
    for folder,m,ref in candidates.values():
        per_folder.setdefault(folder,set()).update((m,ref))
    cache={}
    scores={}
    checked=0
    for folder,targets in per_folder.items():
        if folder=='control':
            fields=control
        else:
            p=ROOT/folder/(key+'.npz')
            assert sha(p)==archives[folder][key]['sha']
            with np.load(p,allow_pickle=False) as d:
                fields={m:d[m] for m in targets}
                # Guard against new time-varying labels missed by the fixed roster.
                for name in set(d.files)-targets:
                    a=d[name]
                    assert np.array_equal(a,np.broadcast_to(a[:1],a.shape))
        for m,a in fields.items():
            assert a.shape==(12,7000,3) and np.isfinite(a).all()
            sig=hashlib.sha256(a.tobytes()).digest()
            if sig not in cache:
                fixed=np.array_equal(a,np.broadcast_to(a[:1],a.shape))
                predictions=[]
                for dx in (a[:1] if fixed else a):
                    ids=np.flatnonzero(render(P,x+dx,n))
                    predictions.append(2.*true[:,ids].sum(1)/(sizes+len(ids)))
                q=np.stack(predictions,axis=1)
                values=q[np.arange(len(choices))[:,None],phases%q.shape[1]]
                cache[sig]=np.median(values,axis=0)
            s=scores[folder,m]=cache[sig]
            if (folder,c,info['pair'],m) in old:
                assert np.max(abs(old[folder,c,info['pair'],m]-s))<EPS
                checked+=12
        del fields
    result={}
    for label,(folder,m,ref) in candidates.items():
        anchor=scores[folder,ref]
        assert np.ptp(anchor)<EPS
        result[label]=np.stack([scores[folder,m],anchor])
    return (c,info['pair']),result,checked


def values(y):
    # Enumerate in identical Cartesian order so that every estimator receives
    # precisely the same shift of all its paired views within each study.
    options=np.array([0.])
    for row in y:
        options=np.add.outer(options,row).ravel()
    return options/len(y)


def enumerate_null(curve):
    n=curve.shape[-1]
    contrasts=(curve-curve.mean(1,keepdims=True))*n/(n-1)
    scale=np.sqrt(np.sum((contrasts**2).mean(1)))/len(contrasts)
    null=values(contrasts)
    return null,null/max(scale,EPS)


def tail(v,t):
    return float(np.mean(v>=t-EPS))


def test():
    # The reference implementation is deliberately independent of the vectorized sum.
    a=np.array([[3.,5.,4.],[1.,2.,3.],[7.,5.,0.]])
    u,z=enumerate_null(a)
    true=np.array([np.mean([a[i,s]-np.delete(a[i],s).mean() for i,s in enumerate(q)])
                   for q in product(range(3),repeat=3)])
    assert np.max(abs(u-true))<EPS and abs(np.std(z)-1)<EPS
    b={(s,k):np.array([j+f,j-f]) for f,k in enumerate(('CA'[::-1],'BC','AB')) for s,j in [('y',5),('x',2)]}
    assert np.array_equal(grouped(b),[[3,1],[6,4]])
    b=enumerate_null(a[:,::-1])[0]
    assert tail(np.maximum(u,b),u[0])>=tail(u,u[0])
    return True


def analyze(data):
    folds={m:np.stack([r[k] for k in sorted(r)]) for m,r in data.items()}
    curves={m:grouped(r) for m,r in data.items()}
    for group,m,run in list(curves):
        if run!='first':
            continue
        a,b=(group,m,'first'),(group,m,'second')
        for d in (curves,folds):
            d[group,m,'mean']=(d[a]+d[b])*.5
    maxraw=np.full(12**5,-np.inf)
    maxz=maxraw.copy()
    maxrawall=maxraw.copy()
    maxzall=maxraw.copy()
    new_only=maxraw.copy()
    new_z=maxraw.copy()
    new_all=maxraw.copy()
    new_all_z=maxraw.copy()
    signs=np.array(list(product([-1,1],repeat=5)))
    maxsign=np.full(len(signs),-np.inf)
    records=[]
    for label,both in curves.items():
        name,m,run=label
        assert both.shape==(5,2,12)
        curve=both[:,0]
        anchor=both[:,1,0]
        null,z=enumerate_null(curve)
        assert np.isfinite(null).all() and len(null)==12**5
        diff=curve[:,0]-anchor
        sign=signs@diff/5
        phase=curve[:,0]-curve[:,1:].mean(1)
        if run!='mean':
            np.maximum(maxraw,null,out=maxraw)
            np.maximum(maxz,z,out=maxz)
            if name!='control':
                np.maximum(new_only,null,out=new_only)
                np.maximum(new_z,z,out=new_z)
        if name!='control':
            np.maximum(new_all,null,out=new_all)
            np.maximum(new_all_z,z,out=new_all_z)
        np.maximum(maxrawall,null,out=maxrawall)
        np.maximum(maxzall,z,out=maxzall)
        np.maximum(maxsign,sign,out=maxsign)
        fd=folds[label]
        matched='static' if name=='control' else BLOCKS[name][1][m]
        row=dict(family=name,method=m,run=run,matched_static=matched,studies=5,folds=15,frames=173,
                 dice=curve[:,0].mean(),static_dice=anchor.mean(),gain=diff.mean(),
                 gain_folds=int((fd[:,0,0]>fd[:,1,0]+EPS).sum()),gain_studies=int((diff>EPS).sum()),
                 gain_min_loo=(diff.sum()-diff.max())/4,gain_max_loo=(diff.sum()-diff.min())/4,
                 sign_tail=tail(sign,diff.mean()),wrong_dice=curve[:,1:].mean(),opposite=curve[:,6].mean(),
                 phase_gain=phase.mean(),phase_studies=int((phase>EPS).sum()),
                 phase_top=int((curve[:,0]>=curve.max(1)-EPS).sum()),
                 phase_min_loo=(phase.sum()-phase.max())/4,phase_z=z[0],
                 raw_tail=tail(null,null[0]),permutations=len(null))
        records.append(row)
    for r in records:
        raw,z=r['phase_gain'],r['phase_z']
        r.update(single_runs=sum(s['run']!='mean' for s in records),total_rows=len(records),
                 max_raw_runs=tail(maxraw,raw) if r['run']!='mean' else '',
                 max_z_runs=tail(maxz,z) if r['run']!='mean' else '',
                 max_raw_all=tail(maxrawall,raw),max_z_all=tail(maxzall,z),
                 new_raw_runs=tail(new_only,raw) if r['run'] not in ('mean','common') else '',
                 new_z_runs=tail(new_z,z) if r['run'] not in ('mean','common') else '',
                 new_raw_all=tail(new_all,raw) if r['run']!='common' else '',
                 new_z_all=tail(new_all_z,z) if r['run']!='common' else '',
                 sign_tail_all=tail(maxsign,r['gain']))
        assert r['max_z_all']+EPS>=r['raw_tail'] and r['max_raw_all']+EPS>=r['raw_tail']
        assert r['sign_tail_all']+EPS>=r['sign_tail']
    return records


def notes(records,groups,checked):
    means=sorted([r for r in records if r['run']=='mean'],key=lambda x:-x['gain'])
    raw=lambda v:f'{v:.5f}'.replace('.',',')
    flow=next(r for r in means if r['method']=='pair_flow')
    bulk=next(r for r in means if r['method']=='bulk')
    indiv=[r for r in records if r['run'] in ('first','second')]
    repeat=[r for r in indiv if r['method']=='bulk']
    lowest=min(r['max_raw_all'] for r in records)
    zbest=min(records,key=lambda r:r['max_z_all'])
    small=[r for r in indiv if r['method']=='small']
    n=records[0]['single_runs']
    lines=['# Общая проверка фазы движения','',
           'Оба повтора проверены для семейств '+', '.join(groups)+'. Предварительные наборы early и опыты с регистрацией по третьему изображению не включены.',
           '',f'Для каждого из 173 кадров заново рассчитан Dice из зафиксированных полей. По доступным исходным таблицам сверены {checked} значений для разбиений и сдвигов. Сначала берётся медиана кадров внутри каждой пары. Три пары объединяются по ключу исследования с проверкой состава, затем пять исследований получают равный вес.',
           '','## Выигрыш относительно собственной неподвижной опоры','',
           'Ниже приведено среднее оценок двух запусков. В каждой строке проверяется та же опора точек без движения и с той же постоянной поправкой положения. Все значения в столбцах с долями относятся к односторонним проверкам.','',
           '| Семейство и вариант | Dice | Опора | Разница | Выигрыш, исследований | Мин. разница при исключении одного | Фаза минус 11 сдвигов | Доля до поправки | Максимум Δ | Максимум Z |',
           '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for r in means:
        k=' / '.join([r['family'],r['method']])
        lines.append('| '+' | '.join([k,raw(r['dice']),raw(r['static_dice']),raw(r['gain']),
            str(r['gain_studies'])+'/5',raw(r['gain_min_loo']),raw(r['phase_gain']),raw(r['raw_tail']),
            raw(r['max_raw_all']),raw(r['max_z_all'])])+' |')
    lines+=['','## Устойчивость вывода','',
        f'У полного поля pair_flow доля перестановок не хуже заданной фазы составила {raw(flow["raw_tail"])} до поправки и {raw(flow["max_raw_all"])} после общего максимума Δ. Для переноса центра bulk доли составили {raw(bulk["raw_tail"])} и {raw(bulk["max_raw_all"])}. Минимальная доля по всему семейству после максимума Δ равна {raw(lowest)}.',
        '',
        f'У переноса центра bulk средний прирост Dice относительно той же неподвижной опоры равен {raw(bulk["gain"])}. Он положителен в {bulk["gain_studies"]} из пяти исследований в среднем по повторам, отдельно в {repeat[0]["gain_studies"]} и {repeat[1]["gain_studies"]}. Наименьший выигрыш после исключения одного исследования равен {raw(bulk["gain_min_loo"])}. После одновременного учёта всех вариантов в знаковой проверке доля для этого сравнения составляет {raw(bulk["sign_tail_all"])}.',
        '',
        f'Дополнительная стандартизация меняет порядок моделей. Наименьшая доля для максимума Z равна {raw(zbest["max_z_all"])}. Для половинного переноса центра small в двух запусках она составляет {raw(small[0]["max_z_all"])} и {raw(small[1]["max_z_all"])}. Результат одного запуска нельзя переносить на оба. Для проверки чувствительности столбцы new исключают прежнюю cardiac из максимума. У среднего pair_flow это даёт {raw(flow["new_raw_all"])} вместо {raw(flow["max_raw_all"])}. Основное сравнение сохраняет полное семейство и исходную шкалу Dice.',
        '','## Как читать результаты','',
        'Первая и вторая инициализации обозначены first и second. Для adaptive и body это исходный запуск и повтор с суффиксом 817, для fields — варианты 31 и 129. Среднее оценок обозначено mean. Для adaptive и body неподвижная опора называется pair. У central4 и central_agree опора central, у mix4 — mix. Контроль cardiac сопоставляется с исходной неподвижной опорой. Компоненты, которые остаются постоянными во всех двенадцати фазах, не участвуют в проверке временной связи как отдельные кандидаты.',
        '',
        f'Проверена семья из {n} строк отдельных запусков, включая прежнюю cardiac один раз. После добавления средних оценок запусков проверены {len(records)} строк. Совпадающие прогнозы сохраняются под исходными обозначениями, они не дают дополнительных независимых подтверждений. Максимум по дубликатам не меняется.',
        '', 'Для каждого исследования один и тот же сдвиг применяется ко всем трём парам, методам и инициализациям. Для разных исследований сдвиги независимы. Перебраны 12⁵ = 248 832 комбинации, включая исходную. Статистика Δ — средний по исследованиям выигрыш заданного сдвига над средним остальных 11. Z — эта же величина, разделённая на её стандартное отклонение по полному набору перестановок. Нормировка устраняет различие масштаба колебаний разных моделей.',
        '', 'Доля до поправки показывает, как часто перестановка данного метода давала как минимум наблюдаемую разность. Максимум Δ и максимум Z — доли, для которых на той же перестановке лучший результат любого метода, повтора или среднего не ниже наблюдаемого результата текущей строки. Столбцы с окончанием runs в таблице CSV охватывают только отдельные запуски и общую cardiac. Для средних они оставлены пустыми.',
        '', 'Дополнительная знаковая проверка сравнивает движение с неподвижной опорой. Перебраны 32 общих для всех вариантов смены знака пяти парных разностей. Знаковая симметрия не проверялась. Эти доли описательные. Перестановка фаз не измеряет выигрыш от введения движения относительно статики.',
        '', 'Обе инициализации и все разбиения используют одни и те же пять исследований. Методики разрабатывались при известной оценке этой выборки. Модель нулевой гипотезы предполагает обменность круговых сдвигов и единую ошибку фазы внутри исследования. Эти допущения могут нарушаться из-за неполных циклов, изменения контраста и разных соглашений о начале фазы. Поправка охватывает только перечисленное семейство. Ни результат теста, ни групповой выигрыш Dice не доказывают локальную анатомическую достоверность или перенос на новых пациентов.']
    return '\n'.join(lines)+'\n'


def main():
    t0=time.monotonic()
    test()
    groups=available()
    candidates=roster(groups)
    folders=sorted(set(d for d,m,r in candidates.values() if d!='control'))
    print('families',list(groups),len(candidates),flush=True)
    archives={d:read(ROOT/d/'freeze.json') for d in folders}
    old={}
    for d in folders:
        p=ROOT/d/'permutation.csv'
        if not p.exists():
            continue
        for r in table(p):
            k=(d,r['case'],r['pair'],r['method'])
            a=old.setdefault(k,np.full(12,np.nan))
            j=int(r['shift'])
            assert np.isnan(a[j])
            a[j]=float(r['dice'])
    selected=[(a['key'],int(a['frame']),int(a['bin'])) for a in table(CYCLE/'frames.csv')
              if a['cut']=='largest' and a['offset']=='0']
    assert len(selected)==173
    keys=sorted(set(k for k,j,t in selected))
    assert len(keys)==15
    results={k:{} for k in candidates}
    checked=0
    for i,key in enumerate(keys):
        choices=[(j,t) for l,j,t in selected if key==l]
        k,data,n=score_pair(key,choices,candidates,archives,old)
        checked+=n
        for label,v in data.items():
            assert k not in results[label]
            results[label][k]=v
        print('folds',i+1,peak(),round(time.monotonic()-t0,1),flush=True)
        gc.collect()
    records=analyze(results)
    csvout(OUT/'family.csv',records)
    (OUT/'family_notes.md').write_text(notes(records,groups,checked),encoding='utf8')
    print('done',len(records),peak(),round(time.monotonic()-t0,1),flush=True)


if __name__=='__main__':
    main()

