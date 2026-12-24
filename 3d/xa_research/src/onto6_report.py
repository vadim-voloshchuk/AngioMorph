"""Aggregate independent topology audit and local evidence index."""
from onto6_run import *
def main():
    rows=[];reasons=[]
    freeze=read(OUT/'freeze.json')
    assert read(OUT/'protocol.json')==spec()
    allcases=[read(f) for f in sorted((OUT/'cases').glob('*.json'))]
    assert len(allcases)==6
    models=csvread(OUT/'models.csv')
    data=[read(OUT/'rotations'/(k+'.json')) for k in sorted(freeze)]
    for v in data:
        file=OUT/'locked'/(v['id']+'.json')
        assert sha(file)==freeze[v['id']]
        old=read(file)
        for a,b in zip(v['links'],old['links'],strict=True):
            for k in ('xyz','selected','geometry_ok','central','jitter','thin','input_thin','parent','parent_index','child'):
                assert a[k]==b[k]
    def collect(name,group,filter_):
        cover=bool(group[0]['held'])
        edges=[e for v in group for e in v['links'] if filter_(e)]
        trials=sum(v['held_frames']*sum(filter_(e) for e in v['links']) for v in group)
        def n(k):return sum(e.get(k,0) for e in edges)
        a=dict(group=name,rotations=len(group),frames=sum(v['held_frames'] for v in group),
             proposals=len(edges),thin=n('thin'),geometry_ok=n('geometry_ok'),mask_corridor=n('mask_corridor'),
             input_joint=n('central'),input_jitter=n('jitter'),selected=n('selected'),
             selected_thin=sum(e['selected'] and e['thin'] and e['input_thin'] for e in edges),
             trials=trials,hits=n('held_hits') if cover else None,control_trials=trials*8,
             shifted_hits=sum(sum(e['controls']) for e in edges) if cover else None,
             persistent=n('held_stable') if cover else None,persistent_shifted=n('controls_stable') if cover else None,
             **{k:sum(e['status']==k for e in edges) for k in o.STATUS})
        assert sum(a[k] for k in o.STATUS)==len(edges)
        rows.append(a)
    for prefix,value in [('blind',True),('no_control',False)]:
        group=[v for v in data if bool(v['held'])==value]
        collect(prefix,group,lambda e:True)
        collect(prefix+'_lateral',group,lambda e:e['type']=='lateral')
        collect(prefix+'_continuation',group,lambda e:e['type']=='continuation')
        collect(prefix+'_selected',group,lambda e:e['selected'])
        collect(prefix+'_thin',group,lambda e:e['thin'])
        collect(prefix+'_selected_thin',group,lambda e:e['selected'] and e['thin'] and e['input_thin'])
        rr=Counter(k for x in group for z in x['links'] for k in z['reasons'])
        reasons.extend(dict(group=prefix,reason=k,count=v) for k,v in sorted(rr.items()))
    table(OUT/'summary.csv',rows)
    legend=read(OUT/'legend.json')
    legend['reasons']['no_repeat_fit']='Без компенсации движения нет повторной поддержки в двух ракурсах.'
    save(OUT/'legend.json',legend)
    audit={}
    for mode in ('all','pair','connected'):
        paths=[];gates=[];shifts=[]
        for c in allcases:
            v=c['models'][mode];a=v['paths'];d=SIX/c['id']/(mode if mode!='all' else '')
            assert sha(d/'tree.json')==v['source_sha']
            old=read(d/'tree.json')['branches']
            assert all(p['id']==q['id'] and p['xyz']==q['xyz'] and p['radii']==q['radii'] for p,q in zip(a,old,strict=True))
            assert o.validate(a)['edges']==v['summary']['edges']
            assert all(p['anatomy']=='UNK' and p['status'] in legend['status'] for p in a)
            shifts.extend(np.linalg.norm(cam['relative_to_nominal_px']) for cam in v['cameras'].values() if cam['relative_to_nominal_px'] is not None)
            for e in c['controls']:assert (OUT/'cases'/e['path']).exists()
            paths.extend(a)
        rr=Counter(k for p in paths for k in p['reasons'])
        assert set(rr).issubset(legend['reasons'])
        reasons.extend(dict(group=mode,reason=k,count=v) for k,v in sorted(rr.items()))
        audit[mode]=dict(paths=len(paths),camera_delta_max_px=max(shifts),motion_supported=sum(p.get('motion_supported',False) for p in paths),
            motion_robust=sum(p.get('motion_robust',False) for p in paths),motion_thin=sum(p.get('motion_thin',False) for p in paths))
    table(OUT/'reasons.csv',reasons)
    assert rows[0]['frames']==173 and rows[0]['proposals']==620 and rows[6]['proposals']==82
    assert sum(a['paths'] for a in audit.values())==801
    save(OUT/'audit.json',dict(models=audit,overlay_geometry_unchanged=True,source_hashes=True,
                          rotations=len(data),cases=len(allcases),motion=read(OUT/'detail.json'),missing_anatomical_assignment=True))
    print(rows[0],rows[3],rows[5],audit)
if __name__=='__main__':main()

