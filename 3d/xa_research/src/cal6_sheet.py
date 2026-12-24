"""Private, local overview of 16 triangular surfaces. No source frames are opened."""
import os
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[key]='1'

import argparse
import gc
import hashlib
import json
from pathlib import Path
import re
import time
import cv2 as cv
import numpy as np
from PIL import Image,ImageDraw,ImageFont

cv.setNumThreads(1)
cv.ocl.setUseOpenCL(False)
D=Path(__file__).resolve().parents[1]/'out/six'
RAMP=np.array([[200,94,108],[255,200,100],[42,215,191]],'f')
BG=(7,16,25)
INK=(237,246,248)
MUTED=(157,184,201)
TEAL=(63,223,203)
MARGIN,GAP=58,20
CW,CH=756,628
TOP,BOTTOM=300,152
W,H=2*MARGIN+4*CW+3*GAP,TOP+4*CH+3*GAP+BOTTOM
IW,IH=CW-32,CH-77


def unit(x):
    return x/np.maximum(np.linalg.norm(x,axis=-1,keepdims=True),1.e-9)


def palette(level):
    x=np.asarray(level,'f')
    return np.stack([np.interp(x,[0,6,12],a) for a in RAMP.T],axis=-1).astype('f')


def choose(v,P):
    # Approximate visible footprint and use of screen area, keeping the superior axis up.
    points=v[::max(1,len(v)//26000)]
    candidates=[-unit(m[2,:3]) for m in P]
    candidates.append(unit(candidates[0]+candidates[1]))
    for a in np.arange(-82,90,17):
        for b in (-35.,-12.,13.,36.):
            x,y=np.deg2rad([a,b])
            candidates.append(np.array([np.sin(x)*np.cos(y),np.cos(x)*np.cos(y),np.sin(y)]))
    rank=[]
    for z in candidates:
        x=unit(np.cross(z,[0.,0.,1.]))
        y=np.cross(z,x)
        R=np.stack([x,y,z]).astype('f')
        q=points@R[:2].T
        a=np.min(q,axis=0)
        b=np.max(q,axis=0)
        zoom=np.min([152.,117.]/(b-a))
        pix=((q-a)*zoom).astype('i4')
        stamp=np.zeros((124,160),'u1')
        stamp[pix[:,1]+2,pix[:,0]+2]=1
        area=int(cv.dilate(stamp,np.ones((3,3),'u1')).sum())
        # Mild preference for angles near the input, without fixing their orientation.
        rank.append((area*(1+.10*max(np.dot(z,k) for k in candidates[:2])),R))
    return max(rank,key=lambda q:q[0])[1]


def normals(v,f):
    tri=np.cross(v[f[:,1]]-v[f[:,0]],v[f[:,2]]-v[f[:,0]])
    if np.sum((v[f[:,0]]-v.mean(0))*tri)<0:
        tri=-tri
    weighted=np.stack([sum(np.bincount(f[:,j],weights=a,minlength=len(v)) for j in range(3)) for a in tri.T],axis=1)
    ns=unit(weighted)
    # Smooth only normals. Vertex coordinates and topology are unchanged.
    idx=f.ravel()
    for _ in range(2):
        triN=ns[f].mean(axis=1)
        adj=np.stack([np.bincount(idx,weights=np.repeat(a,3),minlength=len(v)) for a in triN.T],axis=1)
        ns=unit(.33*ns+.67*unit(adj))
    return ns.astype('f'),tri[:,2]>0


def bary(v,t,x,y):
    a,b,c=(v[t[:,j],:2] for j in range(3))
    u=b-a
    w=c-a
    dx=x-a[:,0]
    dy=y-a[:,1]
    d=u[:,0]*w[:,1]-u[:,1]*w[:,0]
    s=(dx*w[:,1]-dy*w[:,0])/d
    t=(dy*u[:,0]-dx*u[:,1])/d
    return np.column_stack([1-s-t,s,t]).astype('f')


def raster(v,faces,w,h):
    zbuf=np.full(w*h,-np.inf,'f')
    tri=np.full(w*h,-1,'i4')
    for start in range(0,len(faces),3072):
        f=faces[start:start+3072]
        p=v[f,:2]
        lo=np.ceil(p.min(1)).astype('i4')
        hi=np.floor(p.max(1)).astype('i4')
        size=hi-lo+1
        length=size[:,0]*size[:,1]
        if not length.sum():
            continue
        ii=np.repeat(np.arange(len(f)),length)
        flat=np.arange(len(ii))+np.repeat(length-length.cumsum(),length)
        x=lo[ii,0]+flat%size[ii,0]
        y=lo[ii,1]+flat//size[ii,0]
        weights=bary(v,f[ii],x,y)
        ok=np.all(weights>=-1.e-5,axis=1)
        ids=ii[ok]
        j=y[ok]*w+x[ok]
        depth=(v[f[ids],2]*weights[ok]).sum(axis=1)
        np.maximum.at(zbuf,j,depth)
        take=depth==zbuf[j]
        tri[j[take]]=ids[take]+start
    return tri,zbuf


def occ(x,y,z,n,w,h,ss):
    # Estimate contact darkening only from visible surface samples, with distance falloff.
    ao=np.zeros(len(x),'f')
    for k in range(21):
        a=k*2.39996323
        r=ss*(3.5+2.0*k)
        dx,dy=round(r*np.cos(a)),round(r*np.sin(a))
        j=np.clip(x+dx,0,w-1)+w*np.clip(y+dy,0,h-1)
        zz=z[j]
        dz=np.where(np.isfinite(zz),zz-z[x+w*y],0.)
        dot=dx*n[:,0]+dy*n[:,1]+dz*n[:,2]
        dist=np.sqrt(r*r+dz*dz)
        ao+=np.isfinite(zz)*np.maximum(0,dot/dist-.08)/(1+(dist/(56*ss))**2)
    return np.clip(1.-ao*.101,.48,1.)


def paint(v,f,support,P,ss=2):
    w,h=IW*ss,IH*ss
    v=v-v.mean(0)
    v=v@choose(v,P).T
    scale=min((w-1)/np.ptp(v[:,0]),(h-1)/np.ptp(v[:,1]))*.96
    v*=scale
    v[:,:2]+=([w-1,h-1]-v[:,:2].max(0)-v[:,:2].min(0))*.5
    assert np.all(v[:,:2]>1) and np.all(v[:,:2]<[w-2,h-2])
    ns,front=normals(v,f)
    f=f[front]
    tri,z=raster(v,f,w,h)
    pix=np.flatnonzero(tri>=0)
    fraction=len(pix)/(w*h)
    assert .009<fraction<.94
    out=np.zeros((w*h,4),'u1')
    key=unit(np.array([-.57,-.73,.65],'f'))
    fill=unit(np.array([.88,.18,.4],'f'))
    half=unit(key+[0,0,1.]).astype('f')
    depth=np.percentile(z[pix],[3,98])
    for start in range(0,len(pix),64000):
        j=pix[start:start+64000]
        t=f[tri[j]]
        x,y=j%w,j//w
        barycentric=bary(v,t,x,y)
        n=unit((ns[t]*barycentric[:,:,None]).sum(1))
        base=palette((support[t]*barycentric).sum(1))
        ao=occ(x,y,z,n,w,h,ss)
        k=np.maximum(0.,n@key)
        a=np.maximum(0.,n@fill)
        fresnel=(1.-np.maximum(0.,n[:,2]))**2
        spec=np.maximum(0.,n@half)**25
        depth_light=.79+.21*np.clip((z[j]-depth[0])/(depth[1]-depth[0]+1.e-6),0.,1.)
        lum=depth_light*(.38+.74*k+.22*a+.09*fresnel)*ao
        rgb=base*lum[:,None]
        rgb+=(spec*(.7+.3*ao))[:,None]*[102,105,109]
        rgb+=(fresnel*(.32+.68*a))[:,None]*[48,68,82]
        out[j,:3]=np.clip(rgb+.5,0,255).astype('u1')
        out[j,3]=255
    tile=cv.resize(out.reshape(h,w,4),(IW,IH),interpolation=cv.INTER_AREA)
    # RGBA is premultiplied here, so compositing remains free of black fringes.
    return tile,float(fraction)


def font(pt,bold=False):
    candidates=['segoeuib.ttf','DejaVuSans-Bold.ttf'] if bold else ['segoeui.ttf','DejaVuSans.ttf']
    for f in candidates:
        try:
            return ImageFont.truetype(f,pt)
        except OSError:
            pass
    raise RuntimeError('A font with Cyrillic glyphs is required')


def label(draw,xy,s,pt,color=INK,bold=False,limit=None):
    f=font(pt,bold)
    if limit is not None:
        assert draw.textlength(s,font=f)<=limit
    draw.text(xy,s,font=f,anchor='lt',fill=color)


def card_bg():
    y,x=np.ogrid[-1:1:complex(CH),-1:1:complex(CW)]
    g=np.exp(-1.3*(x*x+(y-.05)**2))
    texture=np.uint8(np.array([12,25,37])+g[...,None]*np.array([9,16,20]))
    return texture


def compose(src,dest):
    start=time.monotonic()
    files=sorted(p for p in src.glob('*/fields.npz') if re.fullmatch(r'C\d{2}_[A-Z]{2}',p.parent.name))
    assert len(files)==16 and len({p.parent.name.split('_')[0] for p in files})==6
    board=Image.new('RGB',(W,H),BG)
    ink=ImageDraw.Draw(board)
    label(ink,(MARGIN,52),'ANGIOMORPH     /     XA',28,TEAL,True)
    label(ink,(MARGIN,104),'Сосудистые поверхности',73,INK,True,1500)
    label(ink,(MARGIN+1,214),'6 исследований    ·    16 пар проекций    ·    Опорная форма',32,MUTED,False,1500)
    left=1720
    bar=W-MARGIN-left
    label(ink,(left,54),'В скольких фазах совпали обе проекции',38,INK,True,bar)
    label(ink,(left,117),'Допуск до каждой входной маски — 2 пикселя на сетке 176 × 176.',28,MUTED,False,bar)
    strip=palette(np.linspace(0,12,bar))
    board.paste(Image.fromarray(np.repeat(strip[None],20,axis=0).astype('u1')),(left,180))
    for k in (0,3,6,9,12):
        xpos=left+int((bar-1)*k/12)
        ink.line((xpos,201,xpos,212),fill=(92,125,147),width=2)
        text='12 фаз' if k==12 else str(k)
        label(ink,(xpos-(94 if k==12 else 0 if not k else 9),220),text,27,INK,True)
    radius=Image.new('L',(CW,CH),0)
    ImageDraw.Draw(radius).rounded_rectangle((0,0,CW-1,CH-1),radius=17,fill=255)
    texture=card_bg()
    checks=[]
    for i,p in enumerate(files):
        signature=json.loads((p.parent/'done.json').read_bytes())['files']['fields.npz']
        assert hashlib.sha256(p.read_bytes()).hexdigest()==signature
        P=np.array(json.loads((p.parent/'cameras.json').read_bytes())['camera'])
        with np.load(p,allow_pickle=False) as data:
            v=data['v'].astype('f')
            f=data['triangles'].astype('i4')
            sup=data['support'][0].astype('f')
        assert len(v)==len(sup) and sup.min()>=0 and sup.max()<=12
        assert np.isfinite(v).all() and f.max()<len(v) and f.min()>=0
        tile,fill=paint(v,f,sup,P)
        card=texture.copy()
        region=card[58:58+IH,16:16+IW]
        region[:]=np.minimum(255,tile[:,:,:3].astype('f')+region*(1-tile[:,:,3:]/255.)).astype('u1')
        pos=(MARGIN+(CW+GAP)*(i%4),TOP+(CH+GAP)*(i//4))
        board.paste(Image.fromarray(card),pos,radius)
        x,y=pos
        ink.rounded_rectangle((x,y,x+CW-1,y+CH-1),radius=17,outline=(35,56,71),width=2)
        label(ink,(x+29,y+22),p.parent.name,32,INK,True)
        checks.append((pos,fill))
        print('rendered',i+1,round(time.monotonic()-start,1),flush=True)
        del v,f,tile,card,region
        gc.collect()
    h=H-BOTTOM
    label(ink,(MARGIN,h+39),'Ракурс и увеличение подобраны отдельно для каждой пары. Масштаб условный.',30,INK,False,W-2*MARGIN)
    label(ink,(MARGIN,h+92),'Цвет отражает согласие двух входных масок по фазам. Точность анатомии независимо не подтверждена.',27,MUTED,False,W-2*MARGIN)
    label(ink,(W-MARGIN-396,h+48),'Для исследования',35,TEAL,True,396)
    dest.parent.mkdir(parents=True,exist_ok=True)
    board.save(dest,compress_level=4)
    board.close()
    with Image.open(dest) as readback:
        assert readback.size==(W,H)
        for (x,y),fill in checks:
            crop=np.asarray(readback.crop((x+16,y+58,x+16+IW,y+58+IH)))
            visible=np.max(crop,axis=2)>78
            yy,xx=np.nonzero(visible)
            assert visible.mean()>max(.006,.45*fill) and np.ptp(xx)>.24*IW and np.ptp(yy)>.24*IH
    print('verified',len(checks),'occupancy range',np.round([min(x[1] for x in checks),max(x[1] for x in checks)],4),
          'canvas',W,H,'elapsed',round(time.monotonic()-start,1),flush=True)


if __name__=='__main__':
    args=argparse.ArgumentParser()
    args.add_argument('--source',type=Path,default=D/'surfaces')
    args.add_argument('--output',type=Path,default=D/'sheet.png')
    cfg=args.parse_args()
    compose(cfg.source,cfg.output)

