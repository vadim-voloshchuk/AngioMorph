"""Synthetic-only inference. No input pair or held clinical record is read."""
import sys
from ray10_predict import T,device,MODEL,load,read,sha,held,write,OUT
import ray10_balance as transport
from ray10_data import SYN

def run():
    T.set_num_threads(1)
    dev=device()
    rec=read(MODEL/'freeze.json')
    net=[]
    for k in ('pair','repeat'):
        p=MODEL/(k+'.npz')
        assert sha(p)==rec[k]
        net.append(load(p,k,dev))
    transport.DST.mkdir(parents=True,exist_ok=True)
    spec=dict(model=sha(MODEL/'freeze.json'),inputs=sha(SYN/'freeze.json'),
              engine=sha(transport.__file__),version=sha(__file__),device=dev)
    f=transport.DST/'synthetic_protocol.json'
    if f.exists():assert read(f)==spec
    else:write(f,spec)
    if '--test' in sys.argv:
        print('synthetic model loaded on',dev)
        return
    held(net,dev)
    transport.simulate()
if __name__=='__main__':run()
