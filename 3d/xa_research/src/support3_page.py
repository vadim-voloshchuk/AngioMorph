"""Mask-only review of the shortlisted assisted segments."""
from support3 import *
from support3 import OUT
import base64,collections,json,re
from html.parser import HTMLParser
def csv_rows(name):
    with (OUT/name).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))

def tile(m,p0,p1,tag,strength,extra=''):
    n=len(m)
    both=np.vstack([p0,p1])
    center=(both.min(axis=0)+both.max(axis=0))/2
    side=int(np.ceil(max(42*n/512,np.ptp(both,axis=0).max()+20*n/512)))
    x,y=np.floor(center-side/2).astype(int)
    patch=np.zeros((side,side),'u1')
    x0=max(x,0);y0=max(y,0);x1=min(n,x+side);y1=min(n,y+side)
    if x0<x1 and y0<y1:patch[y0-y:y1-y,x0-x:x1-x]=m[y0:y1,x0:x1]
    assert set(np.unique(patch)).issubset({0,1})
    rgba=np.where(patch[...,None],np.array([137,113,88]),np.array([43,29,18])).astype('u1')
    ok,data=cv.imencode('.png',rgba)
    assert ok and np.array_equal(cv.imdecode(data,1),rgba)
    src=base64.b64encode(data).decode('ascii')
    def coords(p):return (p+.5-[x,y])*240./side
    def path(p,cl):
        s=' '.join('%.2f,%.2f'%(a,b) for a,b in coords(p))
        circles=''.join(f'<circle cx="{a:.2f}" cy="{b:.2f}" r="2.85"/>' for a,b in coords(p))
        return f'<g class="{cl}"><polyline points="{s}"/>{circles}</g>'
    mark=path(p0,'before') if np.linalg.norm(p0-p1)>.05 else ''
    passed='ok' if strength>=.6 else 'miss'
    count=int(round(strength*9))
    return f"""<figure class="{passed}"><figcaption>{tag} <b>{count}/9</b></figcaption><div class="pic">
<img alt="Бинарная маска, локальная область" src="data:image/png;base64,{src}"><svg viewBox="0 0 240 240" aria-hidden="true">{mark}{path(p1,'after')}</svg></div>
<small>{extra} · {side} px</small></figure>"""

def coords3d(r,m,n):
    k=int(r['path']);w=int(r['window']);num=int(r['parts'])
    i,j=m['offsets'][k:k+2]
    u=b.uv(m['held_matrix'],m['xyz'][i:j])
    arc=np.r_[0,np.cumsum(np.linalg.norm(np.diff(u,axis=0),axis=-1))]*512/n
    a=np.linspace(w,w+1,N)*arc[-1]/num
    return np.stack([np.interp(a,arc,v) for v in m['xyz'][i:j].T],axis=-1)

def section(number,group):
    r=group[0];c=r['case'];pair=r['pair']
    q=next(v for v in read(SOURCE/'protocol.json')['paired_folds'] if v['case']==c and v['pair']==pair)
    h=q['held'];name=key(q);record=check(q);n=record['n'];d=SOURCE/'pred'/name
    with np.load(d/'hypotheses.npz',allow_pickle=False) as ff:m=dict(ff)
    with np.load(d/'evaluation.npz',allow_pickle=False) as ff:frames=ff['frames']
    with np.load(SEP/(c+'_'+h+'.npz'),allow_pickle=False) as ff:direct=ff['direct']
    fixed=read(OUT/(name+'.json'))
    masks,cams,_,_=inputs(q)
    xyz=coords3d(r,m,n)
    inputs_html=''
    for i,(ma,k) in enumerate(zip(masks,pair)):
        p=b.uv(cams[k],xyz)
        score=metric(p,tangent(p),b.reference(ma))[0]
        assert abs(score-float(r['input'+str(i+1)]))<1e-8
        inputs_html+=tile(ma,p,p,'Вход '+k,score,'Исходный')
    title=f'Фрагмент {number:02d}'
    html=f"""<section id="f{number}"><h2>{title} <em>{c} · {pair} → {h}</em></h2>
<p>Индекс пути {r['path']} · участок {1+int(r['window'])} из {r['parts']} вдоль проекции · прошло режимов отбора — {len(group)}</p>"""
    with ZipFile(ARCH/(c+'.zip')) as z:
        images,a=xa(z,c,h,frames)
        assert a==fixed['anchor']
        anchor=mask(z,c,h,a)
        ref=b.reference(anchor)
        raw=b.uv(m['held_matrix'],xyz)
        s=fixed['scale'];delta=np.array(fixed['translation'])
        x,hit,choice=align(raw[None],ref,s,delta,n)
        pred=[];tests=[];ticks=[]
        dis=cv.DISOpticalFlow_create(cv.DISOPTICAL_FLOW_PRESET_MEDIUM)
        ids=[SPEC['modes'].index(v['mode']) for v in group]
        xx=x[ids,0,0];tt=tangent(xx)
        for j in fixed['frames']:
            ab=dis.calc(images[a],images[j],None);ba=dis.calc(images[j],images[a],None)
            pts,ok=transform(xx,tt,n,ab,ba,direct[j]-direct[a])
            ma=mask(z,c,h,j);v=metric(*pts,b.reference(ma))[0]
            tests.append((ma,pts[0],v,j,ok));ticks.append(v)
        for i,k in enumerate(ids):
            row=group[i]
            assert abs(float(row['anchor_score'])-hit[k,0,0])<1e-8
            ngood=int((np.array(ticks)[:,i]>=CUTOFF).sum())
            assert ngood==int(row['hits'])
            mode=['Без поправки','Общий сдвиг и масштаб','Общий и локальный сдвиг с масштабом'][k]
            settings='Координаты проекции сохранены.'
            if k:
                settings=f'Масштаб {s:.2f} · Δ ({delta[0]}, {delta[1]})'
                if k==2:
                    v=SEARCH[choice[0,0]]
                    settings+=f' · локально ({v[0]}, {v[1]})'
                settings+=' при ширине поля 512.'
            start=tile(anchor,raw,xx[i],'Опора '+h+' · '+str(a),hit[k,0,0],'Отбор')
            body=''.join(tile(ma,xx[i],pts[i],f'{h} · {j}',scores[i],f'Поток {int(ok[i].sum())}/9') for ma,pts,scores,j,ok in tests)
            html+=f"""<article><h3>{mode}</h3>
<p>{settings}</p><p><strong>{ngood}/{len(tests)} кадров</strong> после переноса. Максимум в одной из 16 смещённых копий <strong>{row['negative_max']}/{len(tests)}</strong>. Из 16 копий опору прошли {row['negative_anchor']}.</p>
<div class="three">{inputs_html}{start}</div><h4>Остальные кадры вида {h} по времени</h4><div class="views">{body}</div></article>"""
    return html+'</section>',dict(fragment=number,case=c,pair=pair,held=h,path=int(r['path']),window=int(r['window']),parts=int(r['parts']),modes=[g['mode'] for g in group],xyz=xyz,unit='u',status='assisted exploratory only')

CSS="""
:root{color-scheme:dark;--a:#65ead1;--grey:#abc2d7}*{box-sizing:border-box}body{background:#09141f;color:#e5edf6;font:16px/1.53 system-ui,Arial,sans-serif;margin:0 auto;padding:24px;max-width:1180px}header{padding:10px 0}main{margin:auto}h1,h2,h3,h4,p{margin:0 0 .7em}h1{font-size:clamp(28px,4vw,48px);line-height:1.13;letter-spacing:-.03em}p{color:var(--grey);max-width:90ch}strong,h3{color:var(--a)}em,small{font-style:normal;color:var(--grey);font-size:.8em}small{padding:5px 8px;display:block;font-variant-numeric:tabular-nums}a{color:var(--a);text-decoration:none}a:hover{text-decoration:underline}nav{display:flex;flex-wrap:wrap;gap:14px;align-items:center;padding:14px;background:#142b40;position:sticky;top:0;z-index:5;border-radius:10px;border:1px solid #2d4559}nav a{font-weight:bold}nav label{font-size:.87rem;cursor:pointer}section{padding:21px 0;scroll-margin-top:100px;border-top:1px solid #294258;margin-top:24px}article{padding:18px;border:1px solid #20384b;border-radius:16px;background:#101f2e;margin:20px auto}.three,.views{display:grid;grid-template-columns:repeat(3,1fr);gap:12px;margin:12px 0 24px}.views{grid-template-columns:repeat(auto-fit,minmax(158px,1fr))}figure{background:#162b40;margin:0;overflow:hidden;border-radius:10px;max-width:350px}.pic{position:relative;line-height:0}img{width:100%;image-rendering:pixelated}.pic svg{position:absolute;inset:0;width:100%;height:100%}figcaption{padding:6px 8px;display:flex;justify-content:space-between;font-size:.88rem}.ok b{color:#6beabb}.miss b{color:#ebb7a4}.before{fill:#ffb64c;stroke:#27190b;stroke-width:.7}.after{fill:#50ffeb;stroke:#042b31;stroke-width:.7}polyline{stroke-width:2;fill:none;stroke:inherit}.before polyline{stroke:#ffb64c}.after polyline{stroke:#50ffeb}body:has(#pre:not(:checked)) .before,body:has(#post:not(:checked)) .after{visibility:hidden}.note{border-left:3px solid #ffa94d;padding:8px 14px;color:#ffda99}summary{cursor:pointer;color:var(--a)}@media(max-width:610px){body{padding:10px}article{padding:10px}.three,.views{grid-template-columns:repeat(2,1fr);gap:6px}nav{position:static}section{scroll-margin:10px}}
"""
def run():
    groups=collections.defaultdict(list)
    for row in csv_rows('candidates.csv'):
        if int(row['unique']):
            groups[tuple(row[k] for k in ('case','pair','path','window'))].append(row)
    assert len(groups)==4
    body='';data=[]
    for i,g in enumerate(groups.values(),1):
        block,row=section(i,g);body+=block;data.append(row);gc.collect()
    h=f"""<!doctype html><html lang="ru"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><meta http-equiv="Content-Security-Policy" content="default-src 'none';img-src data:;style-src 'unsafe-inline'">
<title>Три проекции · локальная проверка</title><style>{CSS}</style><body><main>
<header><p>ANGIOMORPH &nbsp; / &nbsp; ИССЛЕДОВАТЕЛЬСКАЯ ПРОВЕРКА · ASSISTED</p>
<h1>Четыре локальных совпадения<br>в трёх проекциях</h1>
<p class="note">Каждый участок выбран с помощью одной маски третьего вида. Отбор по 1707 проверкам при 16 смещённых копиях на каждую. Даже лучший ранг 1/17 не достигает 5% до поправки на множественность. Ни одна новая связь не подтверждена. Для клинического применения эти данные не предназначены.</p>
<p>Показаны только фрагменты бинарных масок. Светло-синяя полоса обозначает размеченный просвет. Число справа показывает, сколько из девяти точек прошло проверку расстояния, толщины и угла. Зелёная оценка означает как минимум шесть. Размер области дан в исходных пикселях. Номера кадров и индексы путей начинаются с нуля.</p>
<details open><summary>Как читать наложение</summary><p>Для двух входов бирюзовые точки показывают проекцию исходной 3D-оси. На опоре оранжевые точки показывают исходную проекцию, бирюзовые учитывают выбранную поправку. В остальных кадрах оранжевым показана позиция на опоре, бирюзовым — после компенсации движения. Когда позиции одинаковы, виден один цвет. «Поток» показывает число точек, прошедших прямую и обратную проверку движения. Для остальных применяется общий перенос.</p></details>
<p><a href="README.md">Методика</a> · <a href="summary.csv">Все сравнения</a> · <a href="candidates.csv">Результаты по участкам</a> · <a href="shortlist.json">Исходные координаты 3D</a></p></header>
<nav><strong>Участок</strong>{''.join(f'<a href="#f{i}">0{i}</a>' for i in range(1,5))}
<label style="color:#ffb64c"><input id="pre" type="checkbox" checked> До</label><label style="color:#50ffeb"><input id="post" type="checkbox" checked> После</label></nav>
{body}</main></body></html>"""
    assert h.count('<figure')==h.count('<img')==h.count('<svg')==56
    assert 'http:' not in h and 'https:' not in h and 'cine.dcm' not in h
    HTMLParser().feed(h)
    save(OUT/'shortlist.json',data)
    (OUT/'index.html').write_text(h,encoding='utf-8')
    print(len(groups),h.count('<figure'),len(h),peak())
if __name__=='__main__':run()
