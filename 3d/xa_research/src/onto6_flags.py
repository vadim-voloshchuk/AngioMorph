"""Attach local evidence to the existing node IDs without touching the 3D source."""
from onto6_run import *
def annotate():
    counts=Counter()
    for f in sorted((OUT/'cases').glob('*.json')):
        data=read(f);model=data['models']['connected']
        records=read(OUT/'motion'/f.name)
        details=read(OUT/'detail'/f.name) if (OUT/'detail'/f.name).exists() else []
        robust=0;thin=0
        for p in model['paths']:
            rows=[r for r in records if r['method']=='dis' and r['id']==p['id']]
            views=[r['view'] for r in rows if r['anchor'] and r['stable_input'] and r['persistent'] and not r['max_control_persistent'] and r['eligible_geometry']]
            record=[r for r in details if r['id']==p['id']]
            flag=len(views)>=2
            if flag:
                counts['supported']+=1
                counts['degree_'+str(p['attachment_degree'])]+=1
                assert p['status']=='uncertain'
            p.update(motion_supported=flag,motion_views=views,
                     motion_by_view={r['view']:dict(hits=r['hits'],tested=r['trials'],best_shifted=r['best_negative']) for r in rows})
            if record:
                stronger=[v['view'] for v in record if v['strict']]
                narrow=[v['view'] for v in record if v['strict_thin']]
                p.update(motion_robust=len(stronger)>=2,motion_thin=len(narrow)>=2,
                         motion_robust_views=stronger,motion_thin_views=narrow)
                robust+=int(p['motion_robust']);thin+=int(p['motion_thin'])
        model['summary']['motion_supported']=sum(v['motion_supported'] for v in model['paths'])
        if details:model['summary'].update(motion_robust=robust,motion_thin=thin)
        save(f,data)
    print(dict(counts))
if __name__=='__main__':annotate()

