"""Exhaustive study-level cyclic null. No phase fit or selection on the third view."""
from five_gate import *

def permutation(folder,perms,method):
    curves={}
    for row in perms:
        if row['method']!=method:continue
        views=curves.setdefault(row['case'],{})
        values=views.setdefault(row['held'],np.full(12,np.nan))
        idx=int(row['shift'])
        assert np.isnan(values[idx])
        values[idx]=float(row['dice'])
    assert len(curves)==5 and all(len(q)==3 for q in curves.values())
    a=np.stack([np.mean(list(curves[k].values()),axis=0) for k in sorted(curves)])
    assert np.isfinite(a).all()
    # Same shift for three held projections from one study. All 12**5 shifts.
    centered=a-a.mean(1,keepdims=True)
    dist=np.array([0.])
    for v in centered:dist=(dist[:,None]+v).reshape(-1)
    assert len(dist)==248832
    return dist/5,dict(folder=folder,method=method,mean_delta=float(a[:,0].mean()-a.mean()),
        phase_top=int(np.sum(a[:,0]>=a.max(1)-1e-10)),raw_tail=float((dist>=dist[0]-1.e-10).mean()))
def main():
    report=[]
    for suffix in ('','817'):
        envelope=np.full(248832,-np.inf)
        current=[]
        for name in ('strain','dyna','card','vote'):
            folder=name+suffix
            p=rows(folder,'permutation')
            for r in rows(folder):
                m=r['method']
                if m in ('static','cardiac') or m.endswith('_still'):continue
                dist,item=permutation(folder,p,m)
                assert abs(item['mean_delta']*12/11-float(r['phase_vs_mean']))<1e-8
                np.maximum(envelope,dist,out=envelope)
                current.append(item)
        for r in current:
            r.update(variants=len(current),max_tail=float((envelope>=r['mean_delta']-1.e-10).mean()))
            assert r['max_tail']>=r['raw_tail']
            if r['method']=='cautious':print(r)
        report.extend(current)
    write('cyclic',report)
if __name__=='__main__':main()
