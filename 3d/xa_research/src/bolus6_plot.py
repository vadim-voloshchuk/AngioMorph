"""Local numerical display for the two eligible junctions. Never publish curves.js.

The script recomputes measurements in memory. All plots report the same
out-of-fold predictions that generated forks.csv, with equal support.
"""
import os
for v in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[v]='1'
import json
import numpy as np
import bolus6_data as d
import bolus6_core as b
import bolus6_validation as validation

H=2
METHODS={'motion':'gp_motion','transport':'forward','local':'local','reverse':'reverse'}
START='/* LOCAL ONLY. Derived observations. Exclude from every public distribution. */'
GUARD="""if (typeof location !== "undefined" && (location.protocol === "file:" ||
    (["http:", "https:"].includes(location.protocol) &&
     ["localhost","127.0.0.1","[::1]"].includes(location.hostname))) &&
    typeof showBolus === "function") {"""


def build(r,folds,number):
    observed=np.stack((r['y'],r['z']))
    valid=np.isfinite(observed).all(0)
    for sign in (-1,1):
        valid&=np.isfinite(b.window(r['x'],H,sign)).all(1)
    ix=np.flatnonzero(valid)
    pred={k:observed[:,ix].copy() for k in METHODS}
    covariance=b.covariance(r['phase'],r['motion'])
    blocks=[]
    for te,scores,width in folds:
        idx=np.searchsorted(ix,te)
        assert np.array_equal(ix[idx],te)
        blocks.append(idx.tolist())
        # Independently solve the unbiased kriging system for the lowest
        # aggregate error. Recalculate the interpolation baseline directly.
        tr=np.setdiff1d(ix,te)
        gram=np.ones((len(tr)+1,len(tr)+1));gram[-1,-1]=0.
        gram[:-1,:-1]=covariance[np.ix_(tr,tr)]
        rhs=np.vstack([covariance[np.ix_(tr,te)],np.ones(len(te))])
        weights=np.linalg.solve(gram,rhs)[:-1]
        assert np.allclose(weights.sum(0),1.,atol=1.e-10,rtol=0.)
        plain=np.stack([np.interp(te,tr,signal[tr]) for signal in observed])
        assert np.allclose(plain,scores['local'],atol=1.e-10,rtol=0.)
        assert np.allclose(observed[:,tr]@weights,scores['gp_motion'],atol=1.e-10,rtol=0.)
        # A second pass with both actual withheld signals replaced by arbitrary
        # values must reproduce every predicted coordinate of this block.
        changed=observed.copy()
        changed[0,te]+=8.;changed[1,te]-=9.
        alternate=dict(r,y=changed[0],z=changed[1])
        chk=next(p for q,p,w in validation.fork_blocks(alternate,H) if np.array_equal(te,q))
        for key,source in METHODS.items():
            assert np.array_equal(chk[source],scores[source])
            pred[key][:,idx]=scores[source]
    hidden=[i for block in blocks for i in block]
    assert hidden==sorted(set(hidden))
    for col,name in enumerate(('продолжение','боковая ветвь')):
        out=dict(label=f'Развилка {number} · {name}',xUnit='с',yUnit='относительное затемнение',
                 x=np.round((ix-ix[0])/15.,10).tolist(),observed=observed[col,ix].tolist(),
                 hidden=hidden,blocks=blocks,
                 breaks=(1+np.flatnonzero(np.diff(ix)>1)).tolist(),
                 note='Время от первой пригодной точки. На каждом шаге скрывали три кадра обеих ветвей. '
                      'В отмеченных точках показаны прогнозы из разных разбиений. '
                      'В остальных точках линии повторяют измерения. Пропуски не заполнялись. '
                      'Отрицательное значение возможно из-за выбора фона. Это не скорость кровотока.')
        out['mae']={}
        for key,values in pred.items():
            out[key]=values[col].tolist()
            out['mae'][key]=float(np.mean(np.abs(observed[col,ix[hidden]]-values[col,hidden])))
        yield out


def verify(curves,reference):
    assert len(curves)==4
    expected={r['method']:r for r in reference if int(r['horizon'])==H}
    assert min(expected,key=lambda k:float(expected[k]['mae']))=='gp_motion'
    assert max(expected,key=lambda k:float(expected[k]['mae']))=='local'
    total=sum(len(c['hidden']) for c in curves)
    folds=sum(len(c['blocks']) for c in curves[::2])
    assert total==44 and folds==9
    diff=[]
    for key,source in METHODS.items():
        errors=[]
        for c in curves:
            x,y,q=[np.asarray(c[name],float) for name in ('x','observed',key)]
            assert x.shape==y.shape==q.shape and np.all(np.diff(x)>0)
            assert np.isfinite(np.stack([x,y,q])).all()
            held=np.zeros(len(y),bool);held[c['hidden']]=True
            assert np.array_equal(y[~held],q[~held])
            e=np.abs(y[held]-q[held])
            assert np.isclose(e.mean(),c['mae'][key],atol=1.e-12,rtol=0.)
            errors.append(e)
        paired=[np.concatenate(errors[j:j+2]) for j in (0,2)]
        macro=np.mean([e.mean() for e in paired])
        pooled=np.concatenate(paired).mean()
        diff.extend([abs(macro-float(expected[source]['mae'])),
                     abs(pooled-float(expected[source]['pooled_mae']))])
    if max(diff)>1.e-9:raise ValueError('Mismatch against previously frozen group metrics')
    return max(diff)


def export(traces,counts,out=None):
    out=d.OUT if out is None else out
    path=out/'curves.js'
    if path.is_symlink():raise ValueError('Unexpected output redirection')
    if path.exists() and not path.read_text(encoding='utf-8').startswith(START):
        raise FileExistsError('Refuse to replace an unrelated file')
    reference=d.read(out/'forks.csv')
    if counts!=json.loads((out/'junction_coverage.json').read_text(encoding='utf-8')):
        raise RuntimeError('Sampling coverage changed')
    curves=[]
    for r in traces:
        folds=list(validation.fork_blocks(r,H))
        if folds:curves.extend(build(r,folds,len(curves)//2+1))
    text=json.dumps(curves,ensure_ascii=False,allow_nan=False,separators=(',',':'))
    assert '<' not in text and '>' not in text
    difference=verify(json.loads(text),reference)
    local_script=START+'\n'+GUARD+'\nshowBolus('+text+');\n}\n'
    if path.exists() and path.read_text(encoding='utf-8')!=local_script:
        raise RuntimeError('An earlier local export differs. Inspect it before replacing.')
    if not path.exists():
        fd=os.open(path,os.O_WRONLY|os.O_CREAT|os.O_EXCL,0o600)
        with os.fdopen(fd,'w',encoding='utf-8',newline='\n') as f:f.write(local_script)
    assert path.read_text(encoding='utf-8')==local_script
    print('Local display checked, curves',len(curves),'aggregate maximum difference',difference)


if __name__=='__main__':export(*d.junctions())
