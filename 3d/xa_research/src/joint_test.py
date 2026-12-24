"""Reproducible, generated paired-curve test with no private data."""
import numpy as np
from joint import directions,project,refine,shifted,penalties


def run():
    K=np.array([[1100.,0.,255.5],[0.,1100.,255.5],[0.,0.,1.]])
    cams=[]
    for angle in (-29.,26.):
        a=np.deg2rad(angle)
        c,s=np.cos(a),np.sin(a)
        cams.append(K@np.array([[c,0,s,0],[0,1,0,0],[-s,0,c,540.]]))
    t=np.linspace(-1.,1.,90)
    paths=[np.stack([25*t,5*np.sin(7*t)+z,7*np.cos(5*t)],1) for z in (-12,12)]
    truth=np.vstack(paths)
    offset=3.
    shifted_cam=shifted(cams,offset*directions(cams))
    targets=[project(P,truth) for P in shifted_cam]
    start=[p+np.column_stack([np.zeros((len(t),2)),1.25+.4*np.sin(4*t)]) for p in paths]
    L,K=penalties(np.array([0,len(t),2*len(t)]))
    assert not L[:len(t),len(t):].nnz and not K[:len(t),len(t):].nnz
    result={}
    for mode,move,rig,matched in [('base',False,False,False),('points',True,False,False),
                                 ('camera',False,True,False),('joint',True,True,False),
                                 ('labelled',True,True,True)]:
        r=refine(start,cams,targets,move=move,rig=rig,matched=matched,steps=12)
        result[mode]=dict(depth_mae=float(np.mean(abs(r['xyz'][:,2]-truth[:,2]))),
                          xyz_rmse=float(np.sqrt(((r['xyz']-truth)**2).sum()/len(truth))),
                          tau=r['tau'],shift_error=abs(offset-r['tau']),reprojection=r['after'])
    assert result['joint']['depth_mae']<result['base']['depth_mae']
    assert result['joint']['shift_error']<result['base']['shift_error']
    assert result['labelled']['shift_error']<.2 and result['labelled']['depth_mae']<.2
    return result


if __name__=='__main__':
    print(run())
