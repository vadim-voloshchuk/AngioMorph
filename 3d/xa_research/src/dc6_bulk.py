"""Separate dynamic translation, rotation and deformation on the same calibrated support."""
from dc6_select import *
def split(x,motion):
    x=x-x.mean(0)
    bulk=motion.mean(1,keepdims=True)
    loc=motion-bulk
    U,_,V=np.linalg.svd(x.T@(x+loc))
    r=U@V
    assert np.min(np.linalg.det(r))>.999
    rigid=x@r-x
    rigid-=rigid.mean(0)
    return dict(bulk=bulk,rigid=bulk+rigid,local=loc,shrink=bulk+.4*loc,small=.5*bulk,full=motion)
def main():
    for suffix in ('','817'):
        rec={}
        dst=D/('body'+suffix)
        dst.mkdir(parents=True,exist_ok=True)
        for key,r in read(D/('adaptive'+suffix)/'freeze.json').items():
            src=D/'pairs'/(key+'.npz')
            assert sha(src)==read(D/'pairs/freeze.json')[key]
            with np.load(src,allow_pickle=False) as data:x=data['x'].astype(float)
            d=np.array(r['d'])
            motion=frozen_field('dyna'+suffix,key,'dyna_prior_ac').astype(float)
            fields=split(x,motion)
            fields['pair']=np.zeros_like(motion)
            result={k:np.broadcast_to(dx+d,motion.shape).astype('f') for k,dx in fields.items()}
            out=dst/(key+'.npz')
            np.savez_compressed(out,**result)
            rec[key]=dict(sha=sha(out),methods=list(result))
        assert len(rec)==16
        write(dst/'freeze.json',rec)
if __name__=='__main__':main()
