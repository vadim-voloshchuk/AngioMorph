"""Explore the empirically regularized pose on fixed and moving support.
Only 2-view statistics are used to estimate the nuisance variance.
"""
from dc6_select import *
from cal6_cv import ratio,case_inputs
def corrected(v,lam):
    x=v['x'].astype(float);c=x.mean(0)
    P=v['P']
    d=posterior(P,[project(p,c)[0] for p in P],lam)-c if lam>0 else np.zeros(3)
    for p in P:assert np.max(abs(project(shift_world(p,d),x+d)-project(p,x)))<1.e-7
    return d
def main():
    pairs=read(D/'pairs/freeze.json')
    lams={key:ratio([case_inputs(key)[1]]) for key in pairs}
    write(D/'variance.json',lams)
    for suffix in ('','817'):
        rec={}
        dst=D/('adaptive'+suffix)
        dst.mkdir(exist_ok=True,parents=True)
        for key,h in pairs.items():
            src=D/'pairs'/(key+'.npz')
            assert sha(src)==h
            with np.load(src,allow_pickle=False) as data:
                inputs={k:data[k] for k in ('x','P')}
            d=corrected(inputs,lams[key])
            ac=frozen_field('strain'+suffix,key,'cautious')
            vote=frozen_field('vote'+suffix,key,'agree')
            movement=frozen_field('dyna'+suffix,key,'dyna_prior_ac')
            modes=dict(pair=np.zeros_like(ac),pair_cautious=ac,pair_agree=vote,pair_flow=movement,
                pair_mean=.5*(ac+vote))
            modes={k:(dx+d).astype('f') for k,dx in modes.items()}
            out=dst/(key+'.npz')
            np.savez_compressed(out,**modes)
            rec[key]=dict(sha=sha(out),methods=list(modes),d=d.tolist())
        assert len(rec)==16
        write(dst/'freeze.json',rec)
        print('frozen',len(rec),flush=True)
if __name__=='__main__':main()
