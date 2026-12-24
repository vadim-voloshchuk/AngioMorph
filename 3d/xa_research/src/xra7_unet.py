"""Audit inter-run U-Net stability before making local deterministic predictions."""
import os
os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
import xra7_fit as fit
from xra7_fit import T,np,D,dst,read,sha,write,backprojection,detect,sys,Path,model,getscore
def main():
    name='unet'
    records=read(D/'pairs/freeze.json')
    key=next(iter(records))
    p=D/'pairs'/(key+'.npz')
    assert sha(p)==records[key]
    with np.load(p,allow_pickle=False) as z:v=dict(z)
    bp=backprojection(v,v['center'],float(v['size']))
    device='cpu' if '--cpu' in sys.argv else 'cuda'
    mod=model(name)
    net=mod.load(device)
    print('loaded',device,flush=True)
    stats=[]
    def use_determinism():
        T.backends.cudnn.benchmark=False
        T.backends.cudnn.deterministic=True
        T.backends.cudnn.allow_tf32=False
        T.backends.cuda.matmul.allow_tf32=False
        T.use_deterministic_algorithms(True)
    with T.inference_mode():
        for label in ('default','deterministic'):
            if label=='deterministic':use_determinism()
            out=[getscore(net,name,bp,v['masks'],31,device) for j in range(3)]
            diff=np.abs(np.stack(out[1:])-out[0])
            rec=dict(mode=label,device=device,exact=int(np.count_nonzero(diff)==0),
                worst=float(np.max(diff)),mean=float(np.mean(diff)),nonzero=int((diff>0).sum()),
                mask_change=sum(int(np.sum(detect(x)^detect(out[0]))) for x in out[1:]))
            print(rec,flush=True)
            stats.append(rec)
        root=dst/'unet';root.mkdir(parents=True,exist_ok=True)
        write(root/('determinism_'+device+'.json'),stats)
        assert not stats[-1]['nonzero']
    # Preserve the loaded network, under the same deterministic configuration.
    def reuse(device):
        if device!=next(net.parameters()).device.type:raise ValueError('Wrong device')
        return net
    mod.load=reuse
    fit.main('unet')
if __name__=='__main__':main()
