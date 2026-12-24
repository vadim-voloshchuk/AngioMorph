"""Synthetic-only branch test. Does not read data or depend on a workstation."""
import numpy as np
import cv2 as cv
import branch

def camera(angle):
    a=np.deg2rad(angle)
    e=np.array([np.cos(a),np.sin(a),0.])
    n=np.array([-np.sin(a),np.cos(a),0.])
    K=np.array([[1500.,0.,255.5],[0.,1500.,255.5],[0.,0.,1.]])
    return K@np.column_stack([np.stack([e,np.cross(n,e),n]),[0.,0.,500.]])


def phantom():
    # The detached vertical tube is aligned in BOTH candidate views with two
    # lateral daughters, creating a false continuous corridor in projection.
    fragments=[
        [[-14,0,-8],[-9,0,-6],[-6,0,-3],[-4,0,-1],[0,0,0]],
        [[0,0,4],[0,0,14]],
        [[-6,0,-3],[-2,5,-5],[0,5,-3],[0,5,6]],
        [[0,5,9],[0,5,14]],
        [[-9,0,-6],[5,0,-5],[5,0,6]],
        [[5,0,9],[5,0,14]]]
    # Two real missing intervals have known endpoints. Tube 1 must remain separate.
    truth=fragments+[[fragments[i][-1],fragments[j][0]] for i,j in [(2,3),(4,5)]]
    paths=[(np.array(p,float),.5) for p in fragments]
    cams=[camera(a) for a in [0.,90.,45.]]
    masks=[]
    for P in cams:
        m=np.zeros((512,512),np.uint8)
        for q in truth:
            p=np.rint(branch.uv(P,np.array(q,float))).astype(np.int32)
            cv.polylines(m,[p],False,1,2)
        masks.append(m>0)
    data=branch.reconstruct(paths,masks[:2],cams[:2])
    proj=branch.projected(data,cams[2],512)
    confirmation,_=branch.evaluate(data,proj,branch.reference(masks[2]),512)
    result=[]
    for mode,selected in zip(branch.MODES,data['selected']):
        edges=np.flatnonzero(selected&(data['source']>=0))
        pairs=[tuple(sorted((int(data['source'][k]),int(data['target'][k])))) for k in edges]
        false=[i for i,p in zip(edges,pairs) if 1 in p]
        true=[i for i,p in zip(edges,pairs) if p in [(2,3),(4,5)]]
        result.append(dict(method=mode,retained=int(selected[:len(paths)].sum()),
            edges=len(edges),true_bridges=len(true),false_bridge=bool(false),
            false_held=int(sum(confirmation[0,i] for i in false)),
            true_held=int(sum(confirmation[0,i] for i in true))))
    assert result[1]['false_bridge'] and result[2]['false_bridge']
    assert not result[3]['false_bridge'] and result[3]['true_bridges']==2
    assert result[2]['false_held']==0 and result[2]['true_held']==2
    return result


if __name__=='__main__':
    cv.setNumThreads(1)
    print(phantom())
