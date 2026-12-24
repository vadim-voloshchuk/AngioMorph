"""Evaluation only. Keep third-view-assisted scores separate from blind transfer."""
from challenger import *
from dc6_register import OUT as REG,warp,S
from dc6_select import D as R6,frozen_field
import sys
def corrected(m,grid,a,amplitude):
    n=len(m)
    y=warp(m.astype('u1'),*a)
    if not amplitude:return y>0
    # Invert the dense displacement map by three fixed-point steps on the small grid.
    pos=np.indices((S,S))[::-1].transpose(1,2,0).copy().astype('f')
    p=pos.copy()
    for _ in range(3):p=pos-amplitude*cv.remap(grid,p,None,cv.INTER_LINEAR,borderMode=cv.BORDER_REPLICATE)
    u=cv.resize((p-pos)*(n/S),(n,n),interpolation=cv.INTER_LINEAR)
    u[...,0]+=np.arange(n,dtype='f')[None]
    u[...,1]+=np.arange(n,dtype='f')[:,None]
    return cv.remap(y,u,None,cv.INTER_NEAREST)>0

def fit(q,selected,mode):
    key=K(q);h=q['held']
    f=fold(q);x=inp(q)['xyz']
    P=np.asarray(f['cameras'][h])
    p=REG/(key+'.npz')
    rec=read(REG/'freeze.json')[key]
    assert rot.sha(p)==rec['sha'] and rec['negative']==0
    with np.load(p,allow_pickle=False) as z:params=z['params'];disp=z['disp']
    if mode=='base':
        modes={k:np.zeros((12,7000,3),'f') for k in ['anchor','half','local']}
        for suffix in ('','817'):
            modes['cautious'+suffix]=frozen_field('strain'+suffix,key,'cautious')
            modes['agree'+suffix]=frozen_field('vote'+suffix,key,'agree')
    else:
        modes={}
        for seed in [31,129]:
            d=R6/('fields'+str(seed))
            p=d/(key+'.npz');r=read(d/'freeze.json')[key]
            assert rot.sha(p)==r['sha']
            offset=np.array(r['d'])
            with np.load(p,allow_pickle=False) as z:
                for k in ['resample','rays','guided','deep','mix','mix4']:
                    modes[k+str(seed)]=z[k]-offset
    out=[]
    with ZipFile(ARCH/(q['case']+'.zip')) as z:
        for j,t in selected:
            m=rot.mask(z,q['case'],h,j)
            ref=rot.reference(m)
            for label,dx in modes.items():
                amp=0. if label=='anchor' else (.5 if label=='half' else 1.)
                y=corrected(render(P,x+dx[t],len(m)),disp[j],params[j],amp)
                metrics=rot.compare(ref,y,rot.axis(y))
                if label.startswith(('cautious','agree','mix4')):
                    y1=corrected(render(P,x+dx[(t+6)%12],len(m)),disp[j],params[j],amp)
                    opposite=float(2*(y1&m).sum()/(m.sum()+y1.sum()))
                else:opposite=metrics['dice']
                out.append(dict(**q,method=label,frame=j,opposite=opposite,**{k:metrics[k] for k in ['dice','axis_f1','thin','axis_precision','coverage']}))
    return out
def main(mode):
    dst=R6/('assisted_'+mode);dst.mkdir(exist_ok=True,parents=True)
    sel=objectives();data=[]
    for i,q in enumerate(FOLDS[:-1]):
        items=[(int(v['frame']),int(v['bin'])) for v in sel if v['key']==K(q)]
        data+=fit(q,items,mode)
        print(i+1,rot.peak_mb(),flush=True)
    methods=list(dict.fromkeys(r['method'] for r in data))
    assert len(data)==len(methods)*173
    table=[];summary=[]
    for label in methods:
        for q in FOLDS[:-1]:
            obs=[v for v in data if v['method']==label and K(v)==K(q)]
            table.append(dict(**q,method=label,**{k:float(np.nanmedian([r[k] for r in obs])) for k in ('dice','axis_f1','thin','axis_precision','coverage','opposite')}))
    if mode=='base':base=[x for x in table if x['method']=='anchor']
    else:base=[x for x in rows(R6/'assisted_base/folds.csv') if x['method']=='anchor']
    for label in methods:
        v=[r for r in table if r['method']==label]
        delta=np.array([r['dice']-float(s['dice']) for r,s in zip(v,base,strict=True)]).reshape(5,3).mean(1)
        summary.append(dict(method=label,**{k:np.mean([r[k] for r in v]) for k in ('dice','axis_f1','thin','axis_precision','coverage','opposite')},
                      delta=delta.mean(),better_cases=int(sum(delta>0)),min_loo=float((delta.sum()-delta.max())/4)))
        if label=='anchor':
            prior=next(x for x in rows(ROOT/'out/scaledense/summary.csv') if x['support']=='points' and x['method']=='static')
            assert abs(summary[-1]['dice']-float(prior['dice']))<1e-8
        print(label,*[round(summary[-1][k],6) for k in ('dice','axis_f1','thin')],flush=True)
    rot.writecsv(dst/'frames.csv',data);rot.writecsv(dst/'folds.csv',table);rot.writecsv(dst/'summary.csv',summary)
if __name__=='__main__':main(sys.argv[1])
