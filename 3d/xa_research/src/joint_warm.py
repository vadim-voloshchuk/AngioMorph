"""Second iteration: estimate a global relative offset before admitting depth changes."""
from joint import refine, shifted


def warm(paths,cameras,targets,scale=1.):
    pre=refine(paths,cameras,targets,scale=scale,move=False,rig=True,steps=9)
    calibrated=shifted(cameras,pre['shift'])
    limit=min(2.,6.-abs(pre['tau']))
    fit=refine(paths,calibrated,targets,scale=scale,max_rig=limit,steps=9)
    fit['shift']+=pre['shift']
    fit['tau']+=pre['tau']
    fit['before']=pre['before']
    fit['history']=pre['history']+fit['history']
    return fit
