"""Synthetic-only known topology, wrong-parent and nomenclature tests."""
from onto6 import *
import cv2 as cv
def camera(deg):
    a=np.deg2rad(deg)
    x=np.array([np.cos(a),np.sin(a),0])
    z=np.array([-np.sin(a),np.cos(a),0])
    K=np.array([[1500.,0,255.5],[0,1500.,255.5],[0,0,1.]])
    return K@np.column_stack([np.stack([x,np.cross(z,x),z]),[0.,0.,500.]])
def phantom():
    # Projected intersections of two different segments imitate a third branch.
    p=np.array([[-10.,0.,0.],[0,0,0],[10,0,0]])
    child=np.array([[0.,0,1.],[0,0,9.]])
    separate=np.array([[0.,6,0.],[0.,6.,8.]])
    wrong=np.array([[0.,3,0.],[0.,3.,7.]])
    branches=[dict(id='parent',xyz=p.tolist(),radii=[.55]*3),
        dict(id='child',xyz=[[0.,0.,0.],[0.,0.,9.]],radii=[.4]*2,parent='parent',parent_index=1)]
    graph=validate(branches)
    assert graph['degree']['child']==3 and abs(min(graph['junctions'][0]['angles_deg'])-90)<1.e-6
    bad=0
    for changes in [dict(parent='ghost'),dict(parent_index=7),dict(radii=[0.,.5]),dict(parent='child',parent_index=0),
                    dict(xyz=[[0.,0.,.001],[0,0,9.]])]:
        try:validate([branches[0],dict(branches[1],**changes)])
        except ValueError:bad+=1
    assert bad==5
    assert not nomenclature('LM',('between_lad_lcx',),True,True,2)
    assert nomenclature('LM',('between_lad_lcx',),True,True,3)==['RI']
    assert not nomenclature('LM',('anterior_groove',),False,True)
    assert not nomenclature('RCA',('lateral_wall',),True,True)
    assert nomenclature('LCX',('posterior_groove',),True,True)==['PDA']
    true=form_link(p,1,child,.4,.55)
    false=form_link(p,1,separate,.4,.55)
    assert not true['issues'] and false['issues']
    rng=np.random.default_rng(413)
    counts=np.zeros((3,4),int)
    for k,ang in enumerate([0,31,-43]):
        P=camera(ang)
        for t in range(12):
            m=np.zeros((512,512),np.uint8)
            offset=rng.uniform(-.35,.35,size=2)
            for x in [p,np.array(branches[1]['xyz']),separate]:
                cv.polylines(m,[np.rint(uv(P,x)+offset).astype('i4')],False,1,2)
            v=links_eval([true,false],P,reference(m>0),np.vstack([JITTER,NEG]))
            counts[k]+=np.array([v['thin_hit'][0,0],v['thin_hit'][0,1],int(v['thin_hit'][:5,0].sum()>=3),v['thin_hit'][5:,0].sum()])
    assert np.min(counts[:,0])>=6 and counts[:,1].sum()==36 and false['issues']
    # More difficult: two actual thin continuations and a false aligned gap.
    bits=[]
    fragments=[np.array(t,float) for t in [[[0,0,-8],[0,0,0]],[[0,0,4],[0,0,12]],
        [[0,5,-8],[0,5,0]],[[0,5,3],[0,5,12]],[[5,0,-8],[5,0,0]],[[5,0,3],[5,0,12]]]]
    links=[form_link(fragments[i],1,fragments[i+1],.5,.5) for i in [0,2,4]]
    for a in (0,90,45):
        P=camera(a);m=np.zeros((512,512),np.uint8)
        for x in fragments+[np.array([fragments[i][-1],fragments[i+1][0]]) for i in [2,4]]:
            cv.polylines(m,[np.rint(uv(P,x)).astype('i4')],False,1,2)
        bits.append(links_eval(links,P,reference(m>0),np.vstack([JITTER,NEG]))['thin_hit'][0].tolist())
    assert bits==[[True,True,True],[True,True,True],[False,True,True]]
    return dict(invalid_rejected=bad,naming_tests=5,known_side_arm=dict(trials=36,observed=int(counts[:,0].sum()),
        jitter_stable=int(counts[:,2].sum()),shifted_hits=int(counts[:,3].sum()),shifted_trials=288,
        nonattached_hits=int(counts[:,1].sum()),nonattached_accepted=0),aligned_gap=dict(prediction_by_view=bits,truth=[False,True,True]))
if __name__=='__main__':print(phantom())

