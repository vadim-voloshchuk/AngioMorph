"""Follow-up, after observing the reverse control. Does the shape or the centre matter?"""
from epi8_core import OUT,D,np,read,sha,write,Path,SEEDS
from epi8_score import compare_views,summary
from dc6_select import displacement
from ceiling import csvout
import sys
TARGET=OUT.parent/'gauge'
NAMES=('pair',)+tuple(k+suffix for k in ('bounded','reverse','contrast')
            for suffix in ('','_shape','_centre','_refit'))

def fit():
    TARGET.mkdir(exist_ok=True,parents=True)
    records=read(OUT/'freeze.json')
    ratios=read(D/'variance.json')
    files=('epi8_core.py','epi8_score.py','epi8_gauge.py','dc6_select.py')
    protocol=dict(seeds=list(SEEDS),modes=list(NAMES),primary='exploratory',
                  digests={s:sha(Path(__file__).with_name(s)) for s in files},
                  pairs=sha(D/'pairs/freeze.json'),variance=sha(D/'variance.json'),
                  source=sha(OUT/'freeze.json'))
    file=TARGET/'protocol.json'
    if file.exists():assert read(file)==protocol
    else:write(file,protocol)
    rec={}
    for key,r in records.items():
        path=OUT/(key+'.npz')
        raw=D/'pairs'/(key+'.npz')
        assert sha(path)==r['sha'] and sha(raw)==r['src']
        with np.load(raw,allow_pickle=False) as z:
            p=z['P']
            d=displacement({'P':p,'x':z['x']},ratios[key]).astype('f')
        with np.load(path,allow_pickle=False) as z:
            original=z['pair'].astype(float)
            vals={'pair':original}
            for k in ('bounded','reverse','contrast'):
                new=z[k].astype(float)
                dc=(new-original).mean(1,keepdims=True)
                vals[k]=new
                vals[k+'_shape']=new-dc
                vals[k+'_centre']=original+dc
                vals[k+'_refit']=np.stack([v-d+displacement({'P':p,'x':v-d},ratios[key]) for v in new])
                assert np.max(abs(vals[k+'_shape'].mean(1)-original.mean(1)))<1.e-8
                assert np.max(abs(vals[k+'_centre'].mean(1)-new.mean(1)))<1.e-8
        dest=TARGET/path.name
        np.savez_compressed(dest,**vals)
        rec[key]=dict(sha=sha(dest),src=r['src'])
    assert len(rec)==16
    write(TARGET/'freeze.json',rec)
    print('frozen',len(rec),flush=True)

if __name__=='__main__':
    if '--score' not in sys.argv:fit()
    if '--fit' not in sys.argv:
        rows=summary(compare_views(TARGET,NAMES),NAMES)
        csvout(TARGET/'scores.csv',rows)
