"""Private data adapter to the frozen six-case exports. Results remain local."""
import os
for k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='1'
from pathlib import Path
import cv2 as cv
import json,csv,hashlib,time,gc
from zipfile import ZipFile
from collections import Counter
import onto6 as o
from onto6 import np
from onto6_test import phantom
cv.setNumThreads(1)
cv.ocl.setUseOpenCL(False)
ROOT=Path(__file__).resolve().parents[2]
BASE=Path(__file__).resolve().parents[1]
OUT=BASE/'out/six/ontology'
OLD=Path(os.environ.get('ONTO6_BRANCH',BASE/'out/branch'))
ROT=Path(os.environ.get('ONTO6_ROT',ROOT/'out/rot'))
SIX=Path(os.environ.get('ONTO6_MODELS',ROOT/'outputs/runs/six'))
ARCH=Path(os.environ.get('ONTO6_ARCHIVES',ROOT/'work/batch/archives'))
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(p,r):
    p.parent.mkdir(parents=True,exist_ok=True)
    p.write_text(json.dumps(r,ensure_ascii=False,allow_nan=False,default=lambda v:v.tolist(),separators=(',',':')),encoding='utf-8')
def table(p,rows):
    with p.open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0]);writer.writeheader();writer.writerows(rows)
def csvread(p):
    with p.open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def mask(z,c,h,i):
    data=z.read(f'{c}/{h}/masks/frame_{int(i):04d}.png')
    return cv.imdecode(np.frombuffer(data,'u1'),0)>0
def lock(p,r):
    if p.exists():assert read(p)==json.loads(json.dumps(r,default=lambda v:v.tolist()))
    else:save(p,r)
def spec():
    return dict(previous_outcomes_known=True,rules=o.RULES,source=sha(OLD/'freeze.json'),baseline=sha(ROT/'freeze.json'),
       gate='Original pair predictions, all directed proposed connections and exact original thin-fragment indices. All held labels excluded from predictions.',
       geometry='Only exact declared vertices form a graph. No snapping. Root orientation unverified. Unknown anatomy by default.',
       candidate='Three arms for lateral junctions, two arms for continuation. Input axis, direction, mask and jitter, then competitive parent margin and cycle avoidance.',
       independent='All frozen control frames, strict majority threshold inclusive 50%, at least three. Eight displaced counterfactuals, any stable copy disqualifies.',
       files={k.name:sha(k) for k in Path(__file__).parent.glob('onto6*.py') if k.name in ('onto6.py','onto6_test.py','onto6_run.py')})
def pair_data(q):
    c=q['case'];h=q['held'];name=c+'_'+q['pair'];d=OLD/'pred'/name
    assert sha(d/'fit.json')==read(OLD/'freeze.json')[name]
    meta=read(d/'fit.json')
    assert sha(d/'hypotheses.npz')==meta['prediction']
    with np.load(d/'hypotheses.npz',allow_pickle=False) as g:data=dict(g)
    if h:
        f=ROT/'pred'/name/'fit.json'
        assert sha(f)==read(ROT/'freeze.json')[name]
        fit=read(f);r=fit['models']['epigate']
        assert r['sha256']==meta['source_sha']
        cams={k:dict(P=p,size=meta['n'],frame=None,role='control' if k==h else 'fit') for k,p in fit['cameras'].items()}
        with ZipFile(ARCH/(c+'.zip')) as z:
            views=[]
            for k,i in zip(q['pair'],r['frames']):
                assert k!=h
                cams[k]['frame']=int(i)
                views.append((np.asarray(cams[k]['P']),mask(z,c,k,i)))
    else:
        folder=SIX/c/'pair'
        cams=read(folder/'cameras.json')['views']
        views=[(np.asarray(cams[k]['P']),cv.imread(str(folder/(k+'_mask.png')),0)>0) for k in q['pair']]
    return data,views,cams
def links(data):
    n=int(data['base']);offsets=data['offsets'];x=data['xyz'];r=data['radii']
    def points(k):return x[offsets[k]:offsets[k+1]],r[offsets[k]:offsets[k+1]]
    result=[]
    for k in range(n,len(data['source'])):
        i=int(data['source'][k]);j=int(data['target'][k])
        gap,_=points(k);xx,rr=points(i);pp,pr=points(j)
        side=0 if np.linalg.norm(gap[0]-xx[0])<np.linalg.norm(gap[0]-xx[-1]) else 1
        index=int(np.argmin(np.linalg.norm(pp-gap[-1],axis=1)))
        if side:xx=xx[::-1];rr=rr[::-1]
        assert max(np.linalg.norm(xx[0]-gap[0]),np.linalg.norm(pp[index]-gap[-1]))<1e-5
        a=o.form_link(pp,index,xx,rr[0],pr[index])
        a.update(source=i,target=j,side_index=side,station=index,idx=k,
                 chosen_prior=bool(data['selected'][:,k].any()))
        result.append(a)
    return result
def predict(q):
    d,inputs,cams=pair_data(q)
    name=q['case']+'_'+q['pair']
    ids=np.arange(int(d['base']));off=d['offsets'];xyz=d['xyz'];r=d['radii']
    items=links(d)
    states=[]
    for P,m in inputs:
        z=o.links_eval(items,P,o.reference(m),np.vstack([o.JITTER,o.NEG*len(m)/512.]))
        states.append(z)
    central=np.logical_and.reduce([s['hit'][0] for s in states])
    stable=np.logical_and.reduce([s['hit'][:5].sum(0)>=3 for s in states])
    occupied=np.logical_and.reduce([s['gap'][0] for s in states])
    thin=np.logical_and.reduce([s['thin'] for s in states])
    strict=np.logical_and.reduce([s['thin_hit'][0] for s in states])
    displaced=np.logical_and.reduce([s['hit'][5:] for s in states]).sum(0)
    cost=.25*central+.2*stable+.35*np.min([z['score'][0] for z in states],axis=0)+.20*(1-np.array([v['gap'] for v in items])/4.8)
    group={}
    for i,v in enumerate(items):
        if not v['issues'] and central[i] and stable[i] and not displaced[i]:
            group.setdefault((v['source'],v['side_index']),[]).append(i)
    eligible=np.zeros(len(items),bool);alternatives=np.zeros(len(items),bool)
    for k,competing in group.items():
        rank=sorted(competing,key=lambda i:-cost[i])
        alternatives[rank]=True
        if len(rank)==1 or cost[rank[0]]-cost[rank[1]]>=.075:
            eligible[rank[0]]=True;alternatives[rank[0]]=False
    parent=np.arange(len(ids))
    def root(k):
        while parent[k]!=k:k=parent[k]
        return k
    selected=np.zeros(len(items),bool);used=set()
    for i in np.argsort(-cost,kind='stable'):
        if not eligible[i]:continue
        v=items[i];a,b=v['source'],v['target']
        ends=[(a,v['side_index'])]
        if not v['side']:ends.append((b,int(v['station']>=(off[b+1]-off[b])*.5)))
        if not used.intersection(ends) and root(a)!=root(b):
            selected[i]=True;parent[root(a)]=root(b);used.update(ends)
    frag=[dict(id='F%03d'%int(i),xyz=xyz[off[i]:off[i+1]],radii=r[off[i]:off[i+1]]) for i in ids]
    output=[]
    for i,v in enumerate(items):
        reasons=v['issues'].copy()
        if not central[i]:reasons.append('weak_joint')
        elif not stable[i]:reasons.append('unstable')
        if displaced[i]:reasons.append('null')
        if alternatives[i]:reasons.append('ambiguous')
        if eligible[i] and not selected[i]:reasons.append('cycle')
        if not thin[i]:reasons.append('wide')
        elif not strict[i]:reasons.append('no_thin')
        output.append(dict(id='E%04d'%v['idx'],parent=frag[v['target']]['id'],parent_index=v['station'],
            child=frag[v['source']]['id'],child_end=v['side_index'],xyz=v['arms'][3],gap_u=v['gap'],angle_deg=v['angle_deg'],
            caliber_ratio=v['ratio'],type='lateral' if v['side'] else 'continuation',geometry_ok=not bool(v['issues']),
            prior=v['chosen_prior'],mask_corridor=occupied[i],central=central[i],jitter=stable[i],thin=thin[i],
            input_thin=strict[i],shifted_matches=displaced[i],score=cost[i],selected=selected[i],reasons=reasons))
    rec=dict(id=name,case=q['case'],pair=q['pair'],held=q['held'],frame_id='nominal_'+q['case'] if q['held'] else 'pair_'+q['case'],
             units='u',cameras=cams,paths=frag,links=output)
    lock(OUT/'locked'/(name+'.json'),rec)
    return sha(OUT/'locked'/(name+'.json'))
def score(q):
    name=q['case']+'_'+q['pair'];f=OUT/'locked'/(name+'.json')
    assert sha(f)==read(OUT/'freeze.json')[name]
    rec=read(f);c=q['case'];h=q['held'];edges=rec['links']
    vals=[];hits=[];thits=[];refcount=0
    d,_,_=pair_data(q);items=links(d)
    if h:
        P=np.asarray(rec['cameras'][h]['P'])
        with np.load(OLD/'pred'/name/'evaluation.npz',allow_pickle=False) as z:
            frames=z['frames']
            flags=z['flags'][:,:,:int(d['base'])]
        with ZipFile(ARCH/(c+'.zip')) as z:
            prefix=c+'/'+h+'/masks/frame_'
            counts={int(k[-8:-4]):int(mask(z,c,h,int(k[-8:-4])).sum()) for k in z.namelist() if k.startswith(prefix)}
            assert sorted(j for j,v in counts.items() if 4*v>=3*max(counts.values()))==list(frames)
            for i in frames:
                m=mask(z,c,h,i);ref=o.reference(m)
                val=o.links_eval(items,P,ref,np.vstack([np.zeros((1,2)),o.NEG*len(m)/512.]))
                hits.append(val['hit']);thits.append(val['thin_hit']);refcount+=1
        hits=np.asarray(hits);thits=np.asarray(thits)
        persist=o.repeated(hits);tpersist=o.repeated(thits)
        assert np.all(tpersist<=persist)
    for i,x in enumerate(rec['paths']):
        pts=np.asarray(x['xyz'])
        eligible=bool(h and d['eligible'][i]);hold=int(flags[:,0,i].sum()) if eligible else None
        x.update(parent=None,parent_index=None,class_ru='Отдельная ось',anatomy='UNK',status='uncertain',
                 length_u=o.arc(pts)[-1],diameter_u=2*np.median(x['radii']),attachment_angle_deg=None,
                 reasons=['unlinked','no_origin','no_landmark']+(['no_control'] if not h else []),
                 strict_eligible=eligible,held_hits=hold,held_frames=refcount)
    for i,e in enumerate(edges):
        issues=e['reasons']
        if not h:issues.append('no_control')
        else:
            c0=bool(persist[0,i]);ctrl=bool(persist[1:,i].any());thin_ok=bool(tpersist[0,i])
            e.update(held_hits=int(hits[:,0,i].sum()),held_thin_hits=int(thits[:,0,i].sum()),
                 held_stable=c0,held_thin_stable=thin_ok,controls=hits[:,1:,i].sum(0).tolist(),
                 controls_stable=int(persist[1:,i].sum()))
            if not c0:issues.append('no_repeat')
            if ctrl and 'null' not in issues:issues.append('null')
            if e['thin'] and not thin_ok and 'no_thin' not in issues:issues.append('no_thin')
        if not e['geometry_ok'] or 'cycle' in issues or not e['mask_corridor']:status='rejected'
        elif not e['selected'] or not h or 'no_repeat' in issues or 'null' in issues or 'no_thin' in issues:status='uncertain'
        else:status='accepted';issues.append('geometry_supported')
        e['status']=status
    rec['held_frames']=refcount
    save(OUT/'rotations'/(name+'.json'),rec)
    return rec
def main():
    start=time.monotonic();tests=phantom()
    lock(OUT/'protocol.json',spec());save(OUT/'synthetic.json',tests)
    d=read(OLD/'protocol.json');qs=d['paired_folds']+[d['extra']]
    hashes={q['case']+'_'+q['pair']:predict(q) for q in qs}
    lock(OUT/'freeze.json',hashes)
    print('Locked',len(hashes),'predictions',round(time.monotonic()-start,1),flush=True)
    data=[]
    for q in qs:
        rec=score(q)
        data.append(dict(links=rec['links'],frames=rec['held_frames'],paths=len(rec['paths']),
                   thin=sum(p['strict_eligible'] for p in rec['paths']),
                   hits=sum(p['held_hits'] or 0 for p in rec['paths'])))
        gc.collect()
    for label,subset in [('controlled',data[:-1]),('uncontrolled',data[-1:])]:
        links=[e for v in subset for e in v['links']]
        print(label,len(links),Counter(e['status'] for e in links),Counter(e['type'] for e in links),
              {k:sum(e.get(k,0) for e in links) for k in ['geometry_ok','central','jitter','selected','held_stable','controls_stable']},flush=True)
    assert sum(v['frames'] for v in data)==173
    assert sum(v['thin'] for v in data)==257 and sum(v['hits'] for v in data)==29
    print('Verified 173 frames, 257 thin fragments, 29 transient matches',round(time.monotonic()-start,1))
if __name__=='__main__':main()

