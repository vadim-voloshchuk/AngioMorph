"""Reproducible, entirely synthetic 4D demo with three projective cameras."""
from pathlib import Path
import numpy as np
import cv2 as cv
import json,base64,sys
from branch_test import camera
import deform as de
from display import pack
from four_run import render
def model():
    rng=np.random.default_rng(42)
    # Segment endpoints and radii in arbitrary coordinates.
    nodes=np.array([[-36,-15,48],[-18,1,25],[-3,0,9],[5,-12,-15],[29,-18,-46],
       [29,16,6],[46,12,-16],[7,28,-27],[-16,22,-42],[-21,13,-8],[-46,27,-19],
       [20,-29,-29],[37,-29,-21],[34,39,-15],[-18,-20,-28],[-39,-13,-43]],float)
    line=[(0,1,2.2),(1,2,2.),(2,3,1.8),(3,4,1.35),(2,5,1.85),(5,6,1.1),(5,7,1.3),(7,8,.95),
          (1,9,1.35),(9,10,.88),(3,11,1.),(11,12,.62),(5,13,.83),(3,14,1.1),(14,15,.7)]
    clouds=[]
    for i,j,r in line:
        t=rng.random((620 if r>=1.35 else 380,1))
        x=(1.-t)*nodes[i]+t*nodes[j]
        v=nodes[j]-nodes[i];v/=np.linalg.norm(v)
        w=np.cross(v,[0.,0.,1.]);w/=np.linalg.norm(w)
        x+=np.sin(np.pi*t)*(w*2.7+np.cross(v,w)*1.3)
        theta=rng.uniform(-np.pi,np.pi,t.shape)
        clouds.append(x+r*np.sqrt(rng.random(t.shape))*(1.-.2*t)*(np.cos(theta)*w+np.sin(theta)*np.cross(v,w)))
    x=np.vstack(clouds)
    cams=np.stack([camera(i) for i in [0.,83.,42.]])
    u=np.arange(12)*np.pi/6.
    d=np.c_[3*np.sin(u),2*np.sin(2*u),4*(np.cos(u)-1.)]
    true=d[:,None]+.047*np.sin(u[:,None,None])*x[None]*[1.,-.6,1.]
    masks=[[render(P,x+q,512) for P in cams[:2]] for q in true]
    shift=np.array([[de.project(P,x+q).mean(0)-de.project(P,x).mean(0) for P in cams[:2]] for q in true])
    shift+=rng.normal(0,.35,shift.shape)
    result=de.reconstruct(x,cams[:2],masks,masks[0],shift,np.zeros_like(shift),np.ones(12))
    stats={}
    for m,dx in result.items():
        scores=[]
        for a,b in zip(true,dx):
            ref=render(cams[2],x+a,512);p=render(cams[2],x+b,512)
            scores.append(float(2*(ref&p).sum()/(ref.sum()+p.sum())))
        stats[m]=dict(dice=float(np.mean(scores)),rmse=float(np.sqrt(((true-dx)**2).sum(axis=2).mean())))
    assert stats['periodic']['rmse']<stats['static']['rmse'] and stats['periodic']['dice']>stats['static']['dice']
    obj=dict(key='DEMO_AB',count=len(x),xyz=pack(x,'<f4'),center=[0,0,0],radius=72.,
        cameras=cams[:2].tolist(),views=['A','B'],ids=[[i,i] for i in range(12)],masks={},modes={},size=512)
    for k,dx in result.items():
        if k!='static':obj['modes'][k]=pack(np.rint(dx*100.),'<i2')
    for t,ms in enumerate(masks):
        for v,m in zip('AB',ms):
            ok,b=cv.imencode('.png',m.astype('u1')*255)
            assert ok
            obj['masks'][v+str(t)]=base64.b64encode(b).decode()
    return obj,stats
def main():
    obj,stats=model()
    print(json.dumps(stats))
    if '--test' in sys.argv:return
    root=Path(__file__).resolve().parents[1]
    s=(root/'src/dashboard.html').read_text(encoding='utf8')
    s=s[:s.index('<nav>')]+'</div></header><main><div class="kicker">Синтетический фантом · 12 фаз</div>'+s[s.index('<h1>'):]
    s=s[:s.index('<p class="hint">')]+'<p>Поворот мышью, масштаб колесом. Показаны синтетические данные с заданной геометрией. Начальное движение оценено с добавлением шума к известным средним смещениям. Положение точек уточнено оптическим потоком. Расчёт с известной формой упрощает задачу.</p></main>'+s[s.index('<script>'):]
    s=s.replace('/*KEYS*/[]','["DEMO_AB"]').replace('select(0)','')
    s=s[:s.index('const s=document.createElement')]+'loadModel('+json.dumps(obj,separators=(',',':'))+')\n}\n'+s[s.index('function draw(){'):]
    s=s.replace('<option value="integrated">Накопленный сдвиг</option>','').replace('<option value="cardiac">Периодическое без дрейфа</option>','')
    s=s.replace('<a id="download"','<a hidden id="download"').replace('<a id="ply"','<a hidden id="ply"')
    (root/'demo.html').write_text(s,encoding='utf8')
if __name__=='__main__':main()
