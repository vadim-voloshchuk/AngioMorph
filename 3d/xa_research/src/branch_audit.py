"""Audit locked per-frame binary decisions, no mask access and no threshold changes."""
import os
for k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='1'
from pathlib import Path
import numpy as np
import csv,json,hashlib
D=Path(__file__).resolve().parents[1]/'out'/'branch'


def read(path):return json.loads(path.read_text(encoding='utf-8-sig'))
def digest(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    frozen=read(D/'freeze.json')
    spec=read(D/'protocol.json')['spec']
    labels=spec['modes']
    counts={}
    for key,hash_ in frozen.items():
        root=D/'pred'/key;fit=root/'fit.json';pred=root/'hypotheses.npz'
        assert digest(fit)==hash_ and digest(pred)==read(fit)['prediction']
        if not read(fit)['held']:continue
        with np.load(pred,allow_pickle=False) as d:
            selected=d['selected'];eligible=d['eligible'];bridge=d['source']>=0
        with np.load(root/'evaluation.npz',allow_pickle=False) as d:
            flags=d['flags']
            assert np.array_equal(d['pass_rate'],flags.mean(axis=0))
        assert not flags[:,:,~eligible].any()
        for mode,mask in zip(labels+['union'],list(selected)+[selected.any(axis=0)]):
            for kind,subset in [('original',~bridge),('link',bridge)]:
                idx=eligible&mask&subset
                match=flags[:,:,idx]
                stats=counts.setdefault((mode,kind),np.zeros(9,int))
                obs=match[:,0];ctrl=match[:,1:]
                stats+=np.array([idx.sum(),obs.size,obs.sum(),ctrl.size,ctrl.sum(),
                    obs.any(axis=0).sum(),ctrl.any(axis=0).sum(),
                    (obs.mean(axis=0)>=spec['frame_fraction']).sum(),
                    (ctrl.mean(axis=0)>=spec['frame_fraction']).sum()])
    rows=[]
    for (mode,kind),s in counts.items():
        data=dict(zip(('paths','trials','hits','control_trials','control_hits','once','control_once',
                       'persistent','control_persistent'),s.tolist()))
        rows.append(dict(mode=mode,kind=kind,**data))
        if mode=='union':print(kind,data)
    with open(D/'transient.csv','w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0]);writer.writeheader();writer.writerows(rows)

if __name__=='__main__':main()
