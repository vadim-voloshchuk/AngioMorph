"""Reduce only numeric summaries. Never copy individual observations to the report."""
from pathlib import Path
import csv,json,statistics as st
R=Path(__file__).resolve().parents[1]
OUT=R/'out'
def rows(path):
    with (OUT/(path+'.csv')).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def read(path):return json.loads(Path(path).read_text(encoding='utf-8-sig'))
def filtered(path,keys,where=lambda r:True):
    def val(x):
        if not x:return None
        try:return int(x)
        except ValueError:
            try:return float(x)
            except ValueError:
                assert x.replace('_','').isalnum() and len(x)<=30
                return x
    return [{k:val(r[k]) for k in keys.split()} for r in rows(path) if where(r)]
def group():
    z={}
    j=read(OUT/'joint/combined.json')['methods']
    z['joint']=[dict(method=name,**{k:j[name][k]for k in 'after f1 f1_5 precision recall better_folds better_cases'.split()})
       for name in ['initial','camera','points','joint','warm','profile','profile_joint','profile_warm']]
    z['bolus']=filtered('bolus/summary','variant method cases edges blocks frames macro_mae pooled_mae')
    z['controls']=filtered('bolus_control/group','protocol gap control method studies edge_views blocks samples proposed_mae control_mae proposed_wins proposed_losses loo_delta_min loo_delta_max')
    for test in ('branch','combined'):
        z[test]=filtered(test+'/summary','method retained links eligible supported eligible_links supported_links precision axis_f1 thin')
        bb={(r['case'],r['pair'],r['index']):r for r in rows(test+'/branches')}
        z[test+'_unique']=dict(original=sum(r['bridge']=='False' for r in bb.values()),links=sum(r['bridge']=='True' for r in bb.values()),supported=sum(r['supported']=='True' for r in bb.values()))
    z['registration']=filtered('branch/assisted/metrics','registration method precision axis_f1 thin')
    z['null']=filtered('branch/assisted/summary','registration kind paths trials hits control_trials control_hits persistent hit_rate control_rate',lambda r:r['mode']=='union')
    z['four']=filtered('four/summary','method dice axis_f1 thin accel p95_stretch short_fraction')
    z['phase']=filtered('four_refine/summary','subset method n_frames n_folds dice axis_f1 delta_dice improved_dice improved_axis')
    z['drift']=filtered('separate/summary','group mode n_series intervals median mean improved delta')
    for t in z['drift']:
        if t['group']=='quarter':t['group']='two_frames'
    levels=rows('level/summary')
    mesh=[read(p) for p in (OUT/'level_export').glob('C??.json')]
    assert len(mesh)==len(levels)==6
    m={k:sum(t[k] for t in mesh) for k in ('vertices','triangles','open_edges','bytes','children','clipped_vertices')}
    assert m['children']==sum(int(r['child_count']) for r in levels)
    z['mesh']=m
    z['levels']=[]
    for k in ('volume_ratio','dice_hard','dice_half','dice_any','margin'):
        a=[float(r[k]) for r in levels]
        z['levels'].append(dict(metric=k,mean=st.mean(a),min=min(a),max=max(a)))
    assert z['combined_unique']==dict(original=409,links=99,supported=0)
    assert z['branch_unique']==dict(original=257,links=65,supported=0)
    assert len(z['drift'])==27 and m['open_edges']==0
    return z
if __name__=='__main__':
    d=group()
    (R/'metrics.json').write_text(json.dumps(d,allow_nan=False,indent=2)+'\n',encoding='utf8')
    print(d['mesh'],d['branch_unique'],d['combined_unique'])
