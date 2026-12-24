"""Private, local-only filmstrip data for the retrospective segment audit."""
from five_paths import *
import base64

def make(folder,kind,method):
    d=fields.base/folder
    items=[v for v in rows(d/'folds.csv') if v['kind']==kind and v['model']=='combined'
           and v['method']==method and v['delta']=='0' and int(v['stable'])]
    assert len(items)==1
    v=items[0]
    q=next(q for q in FOLDS[:-1] if q['case']==v['case'] and str(q['pair'])==v['pair'])
    name=K(q);key='combined_'+name
    p=d/(key+'.npz')
    assert rot.sha(p)==read(d/'freeze.json')[key]['sha']
    a=load(p)
    frames=[g for g in objectives() if g['key']==name]
    with ZipFile(ARCH/(q['case']+'.zip')) as z:
        masks=[rot.mask(z,q['case'],q['held'],int(g['frame'])) for g in frames]
    refs=[b.reference(m) for m in masks]
    flags=np.stack([check(a[method][int(g['bin'])],ref,np.zeros(2),a) for g,ref in zip(frames,refs)])
    keep=np.flatnonzero(a['eligible']&(a['bridge']==(kind=='link'))&(flags[:,0].mean(0)>=.5))
    assert len(keep)==1
    idx=a['which']==keep[0]
    models=dict(static=a['static'],first=a[method],opposite=np.roll(a[method],6,0))
    corrected=fields.base/'anchored'/(key+'.npz')
    assert rot.sha(corrected)==read(corrected.parent/'freeze.json')[key]['sha']
    alt=load(corrected)
    assert np.array_equal(alt['which'],a['which'])
    models['corrected']=alt[method]
    second=fields.base/(folder+'817')/(key+'.npz')
    if second.is_file():
        f=load(second)
        assert np.array_equal(f['which'],a['which'])
        models['repeat']=f[method]
    data=[]
    for g,ref,m in zip(frames,refs,masks):
        k=int(g['bin'])
        center=models['static'][k,idx,:2].mean(0)
        side=128
        x,y=np.clip(np.round(center-side*.5).astype(int),0,len(m)-side)
        ok,png=cv.imencode('.png',m[y:y+side,x:x+side].astype('u1')*255)
        assert ok
        item=dict(bin=k,png=base64.b64encode(png.tobytes()).decode())
        for label,field in models.items():
            support=check(field[k],ref,np.zeros(2),a)[0,keep[0]]
            item[label]=dict(xy=np.round(field[k,idx,:2]-[x,y],2).tolist(),ok=bool(support))
        data.append(item)
    return dict(key=name,frames=data,method=method)
def export():
    payload=[make('dynpaths','segment','dyna'),make('cardpaths','link','card_anchor')]
    target=fields.base/'candidate.js'
    target.write_text('const candidates='+json.dumps(payload,separators=(',',':'))+';',encoding='ascii')
    print('Local audit payload OK',len(payload))
if __name__=='__main__':export()
