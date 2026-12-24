"""Audit of the three pre-existing reconstructions per study. Geometry is read-only."""
from onto6_run import *
from scipy.spatial import cKDTree
def attribute(p):
    xyz=np.asarray(p['xyz'],float);r=np.asarray(p['radii'],float)
    length=o.arc(xyz)[-1]
    direct=float(np.linalg.norm(xyz[0]-xyz[-1]))
    return dict(id=p['id'],parent=p.get('parent'),parent_index=p.get('parent_index'),xyz=p['xyz'],radii=p['radii'],
                length_u=float(length),diameter_u=float(2*np.median(r)),diameter_p10_u=float(2*np.percentile(r,10)),
                diameter_p90_u=float(2*np.percentile(r,90)),tortuosity=float(length/direct) if direct>1e-7 else None,
                attachment_angle_deg=None,anatomy='UNK',anatomy_ru='Ветвь не идентифицирована по анатомическим ориентирам')
def time_map(path):
    f=path/'timing_summary.csv'
    if not f.exists():return {}
    return {(r['id'],r['view']):float(r['t50_s']) for r in csvread(f) if r.get('t50_status')=='local_crossing' and r.get('t50_s')}
def nominal(c):
    records=[read(f/'fit.json')['cameras'] for f in (ROT/'pred').glob(c+'_*')]
    if not records:return {}
    for r in records[1:]:
        assert all(np.allclose(records[0][k],v) for k,v in r.items())
    return records[0]
def relative(P,nom):
    if nom is None:return None
    Q=np.asarray(nom)
    assert np.allclose(Q[2],P[2],rtol=0,atol=1.e-9)
    shift=(P[:2]-Q[:2])@Q[2]/np.dot(Q[2],Q[2])
    if not np.allclose(P[:2]-Q[:2],shift[:,None]*Q[2],atol=1.e-6,rtol=0):
        raise ValueError('Camera differs beyond screen translation')
    return shift
def near_others(xyz):
    n=len(xyz);flat=xyz.reshape(-1,3)
    tree=cKDTree(flat);d,idx=tree.query(flat,k=33)
    same=np.arange(len(flat))[:,None]//31==idx//31
    dist=np.min(np.where(same,np.inf,d),axis=-1).reshape(n,31)
    return np.mean(dist[:,5:26]<.65,axis=1)
def junctions(paths):
    by={p['id']:p for p in paths}
    co=set();out=[]
    for p in paths:
        if p['parent'] is None:continue
        parent=by[p['parent']];j=p['parent_index']
        a=np.array(parent['xyz']);b=np.array(p['xyz'])
        v=o.form_link(a,j,b,np.median(p['radii'][:4]),parent['radii'][j],True)
        v['child']=p['id']
        out.append(v);co.add(p['id'])
    assert len(out)==len(co)
    return out
def probe(x,links,P,ref,offsets):
    res=o.evaluate(x,P,ref,offsets)
    joints=o.links_eval(links,P,ref,offsets) if links else None
    return res,joints
def evaluation(path,c,mode):
    orig=read(path/'tree.json')['branches'];graph=o.validate(orig)
    paths=[attribute(p) for p in orig];cams=read(path/'cameras.json')['views']
    times=time_map(path);nom=nominal(c)
    x=np.stack([o.sample(np.array(p['xyz']),31) for p in paths])
    links=junctions(paths)
    ist={v['child']:k for k,v in enumerate(links)}
    adj=near_others(x)
    fitviews=[k for k,v in cams.items() if v['role']=='fit']
    extra=[k for k,v in cams.items() if v['role']!='fit']
    raw={};joints={};timeinfo={};arm_time={};used_counts={}
    err=[]
    with ZipFile(ARCH/(c+'.zip')) as z:
        for k in cams:
            data=cams[k];P=np.asarray(data['P'])
            data['relative_to_nominal_px']=relative(P,nom.get(k))
            n=data['size'];a=data['frame']
            source=cv.imread(str(path/(k+'_mask.png')),0)>0
            assert np.array_equal(mask(z,c,k,a),source)
            actual=np.vstack([np.asarray(p['uv'][k])[:,:2] for p in orig])
            pts=np.vstack([np.asarray(p['xyz']) for p in orig])
            err.append(float(np.max(np.linalg.norm(actual-o.uv(P,pts),axis=1))))
            ref=o.reference(source)
            offsets=np.vstack([o.JITTER,o.NEG*n/512])
            raw[k],joints[k]=probe(x,links,P,ref,offsets)
            # Stress test on other labelled frames of this same view, without re-fitting.
            prefix=c+'/'+k+'/masks/frame_'
            pool=sorted(int(v[-8:-4]) for v in z.namelist() if v.startswith(prefix))
            if k in extra:
                eligible={j:mask(z,c,k,j).sum() for j in pool}
                trials=[j for j in pool if eligible[j]*4>=max(eligible.values())*3]
            else:trials=sorted([j for j in pool if 0<abs(a-j)<=2])
            vt=[];jt=[]
            for j in trials:
                m=mask(z,c,k,j)
                if m.sum()<25:continue
                try:ref=o.reference(m)
                except ValueError:continue
                hit,link=probe(x,links,P,ref,offsets[[0,5,7,9,11]])
                vt.append(hit['hit'])
                if link is not None:jt.append(link['hit'])
            used_counts[k]=len(vt)
            if vt:timeinfo[k]=np.sum(vt,axis=0)
            if jt:arm_time[k]=np.sum(jt,axis=0)
    assert max(err)<.001
    for i,p in enumerate(paths):
        id_=p['id'];parent=p['parent']
        reasons=['no_origin','no_landmark']
        p['class_ru']='Отдельная ось'
        p['depth']=graph['depth'][id_]
        p['attachment_degree']=graph['degree'].get(id_)
        p['near_other_fraction']=float(adj[i])
        if adj[i]>=.5:reasons.append('near_others')
        p['views']={}
        p['status']='uncertain'
        supported=0;stable=0
        for k,v in raw.items():
            entry={s:float(v[s][0,i]) for s in ('mask','near','axis','thin')}
            entry.update(hit=v['hit'][0,i],jitter_hits=int(v['hit'][:5,i].sum()),shifted_hits=int(v['hit'][5:,i].sum()),
                         projected_length_512=v['span'][i],other_frames=used_counts[k],
                         repeat_hits=int(timeinfo[k][0,i]) if k in timeinfo else None,
                         repeat_max_shifted=int(timeinfo[k][1:,i].max()) if k in timeinfo else None)
            p['views'][k]=entry
            if k in fitviews:
                supported+=int(entry['hit']);stable+=int(entry['hit'] and entry['jitter_hits']>=3)
        p['supported_views']=supported;p['stable_views']=stable
        if supported<2:reasons.append('weak_axis')
        elif stable<2:reasons.append('unstable')
        if not extra:reasons.append('fit_only' if len(cams)>=3 else 'no_control')
        if parent is None:
            if mode=='connected':
                p['class_ru']='Исходный путь графа';reasons.append('seed')
            else:reasons.append('unlinked')
        else:
            idx=ist[id_];link=links[idx];degree=p['attachment_degree']
            reasons+=link['issues']
            p['attachment_angle_deg']=link['angle_deg']
            p['attachment_radius_ratio']=link['ratio']
            p['class_ru']='Кандидат в боковую ветвь' if degree==3 else 'Присоединённое продолжение'
            if degree>=4:
                p['class_ru']='Участок многолучевого узла';reasons.append('multi')
            jt=st=rt=0;compare=[]
            for k,v in joints.items():
                hold=int(arm_time[k][0,idx]) if k in arm_time else None
                ctrl=int(arm_time[k][1:,idx].max()) if k in arm_time else None
                p['views'][k].update(joint_hit=v['hit'][0,idx],joint_jitter_hits=int(v['hit'][:5,idx].sum()),
                    joint_shifted_hits=int(v['hit'][5:,idx].sum()),joint_repeat_hits=hold,joint_repeat_max_shifted=ctrl)
                if k in fitviews:
                    jt+=int(v['hit'][0,idx]);st+=int(v['hit'][0,idx] and v['hit'][:5,idx].sum()>=3)
                    rt+=int(hold is not None and hold>=2 and 2*hold>=used_counts[k] and hold>ctrl)
                if (id_,k) in times and (parent,k) in times:compare.append(times[id_,k]-times[parent,k])
            p.update(joint_supported_views=jt,joint_stable_views=st,joint_repeated_views=rt,
                     paired_t50_views=len(compare),t50_delta_s=float(np.median(compare)) if compare else None)
            if not compare:reasons.append('time_sparse')
            if jt<2:reasons.append('weak_joint')
            elif st<2:reasons.append('unstable')
            if rt<2:reasons.append('no_repeat_fit')
            if link['issues'] or (jt==0 and supported<2):p['status']='rejected'
        p['reasons']=list(dict.fromkeys(reasons))
    counters=Counter(p['status'] for p in paths)
    counts=dict(paths=len(paths),edges=graph['edges'],nodes=graph['nodes'],components=len(graph['roots']),
       explicit=sum(p['parent'] is not None for p in paths),degree3=sum(k['degree']==3 for k in graph['junctions']),
       degree4plus=sum(k['degree']>=4 for k in graph['junctions']),fit_supported=sum(p['supported_views']>=2 for p in paths),
       fit_stable=sum(p['stable_views']>=2 for p in paths),
       joint_supported=sum(p.get('joint_supported_views',0)>=2 for p in paths),
       joint_stable=sum(p.get('joint_stable_views',0)>=2 for p in paths),
       joint_temporal=sum(p.get('joint_repeated_views',0)>=2 for p in paths),
       joint_all=sum(min(p.get(field,0) for field in ('joint_stable_views','joint_repeated_views'))>=2 for p in paths),
       timed=sum(p.get('paired_t50_views',0)>0 for p in paths),names=0,
       other_frames=sum(used_counts.values()),uv_error_max=max(err),
       **{k:counters[k] for k in o.STATUS})
    return dict(frame_id=mode+'_'+c,cameras=cams,unit='u',paths=paths,topology=graph,
         summary=counts,controls=extra,repeat_frames=used_counts,source_sha=sha(path/'tree.json'))
def main():
    start=time.monotonic();spec=read(OLD/'protocol.json');qs=spec['paired_folds']+[spec['extra']]
    cids=sorted(set(q['case'] for q in qs))
    bymode={'all':[],'pair':[],'connected':[]}
    legend=dict(status=o.STATUS,reasons=dict(o.REASONS,no_repeat_fit='Недостаточно повторных попаданий на соседних кадрах входных серий.'),
         terms={k:dict(name_ru=v[0],typical_parents=v[1],landmark=o.LANDMARKS[v[2]]) for k,v in o.TERMS.items()},
         units='u',normalization='pixel centres from zero, angles in degrees, no validated physical scale')
    save(OUT/'legend.json',legend)
    for c in cids:
        models={}
        for mode in bymode:
            d=SIX/c if mode=='all' else SIX/c/mode
            models[mode]=evaluation(d,c,mode)
            bymode[mode].append(models[mode]['summary'])
        controls=[]
        for q in qs:
            if q['case']!=c:continue
            f=q['case']+'_'+q['pair'];v=read(OUT/'rotations'/(f+'.json'))
            controls.append(dict(id=f,path='../rotations/'+f+'.json',held=q['held'],frames=v['held_frames'],
                candidates=len(v['links']),accepted=sum(e['status']=='accepted' for e in v['links'])))
        save(OUT/'cases'/(c+'.json'),dict(id=c,models=models,controls=controls))
        print(len(bymode['all']),round(time.monotonic()-start,1),flush=True);gc.collect()
    rows=[]
    for k,data in bymode.items():
        rec={key:(max if key=='uv_error_max' else sum)(v[key] for v in data) for key in data[0]}
        rows.append(dict(mode=k,models=len(data),**rec))
        print(k,rec)
    table(OUT/'models.csv',rows)
if __name__=='__main__':main()

