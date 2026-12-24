"""Volume misspecification under unchanged phantom curves (NumPy only)."""
import csv, sys
import numpy as np
import bolus6_core as b
from bolus6_test import sample


def calibrate(r,volumes):
    matrices,tau,frac,_,prior,_=b.forkbank(r['x'],r['phase'],volumes,r['radii'],5)
    tr=np.arange(5,len(r['x'])-5)
    C=b.covariance(r['phase'],r['motion'])
    l=sum(b.fit(B,y,tr,[],C)[1] for B,y in zip(matrices,(r['y'],r['z'])))
    w=b.weights(l,prior)
    return w@frac,w@tau


def run():
    rows=[]
    for mode in ('clean','motion'):
        values={k:[] for k in ('known','global_scale','left_bias','right_bias')}
        for i in range(12):
            for j in (0,1):
                r,p,_=sample(i,mode,j)
                V=r['volumes']
                truth=V[0]+V[1:]/np.array([p,1.-p])
                for tag,scales in [('known',[1.,1.,1.]),('global_scale',[1.5,1.5,1.5]),
                                   ('left_bias',[1.,1.3,.7]),('right_bias',[1.,.7,1.3])]:
                    est,lag=calibrate(r,V*scales)
                    values[tag].append([abs(est-p),est-p,np.mean(abs(lag-truth))])
        assert np.allclose(values['known'],values['global_scale'],rtol=0.,atol=1.e-10)
        for key,z in values.items():
            a,b0,c=np.mean(z,axis=0)
            rows.append(dict(mode=mode,geometry=key,examples=len(z),fraction_mae=a,
                             fraction_bias=b0,time_mae=c))
    return rows


if __name__=='__main__':
    if len(sys.argv)>1 and sys.argv[1:]!=['--save']:
        raise SystemExit('Usage: bolus6_stress.py [--save]')
    rows=run()
    if sys.argv[1:]==['--save']:
        from bolus6_data import OUT
        OUT.mkdir(exist_ok=True,parents=True)
        with (OUT/'stress.csv').open('w',encoding='utf-8',newline='') as stream:
            dest=csv.DictWriter(stream,fieldnames=rows[0],lineterminator='\n')
            dest.writeheader()
            dest.writerows(rows)
        raise SystemExit(0)
    out=csv.DictWriter(sys.stdout,fieldnames=rows[0],lineterminator='\n')
    out.writeheader();out.writerows(rows)
