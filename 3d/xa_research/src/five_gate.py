"""Patient-blocked checks and descriptive repeatability diagnostics.
Never combine heterogeneous meshes, matched paths or fields into one leaderboard.
"""
from pathlib import Path
import numpy as np,csv,json,hashlib,itertools
R=Path(__file__).resolve().parents[1]
OUT=R/'out/five'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def load(p):return json.loads(p.read_bytes())
def rows(d,file='summary'):
    with (OUT/d/(file+'.csv')).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def write(file,data):
    with (OUT/'results'/(file+'.csv')).open('w',encoding='utf8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=data[0].keys());w.writeheader();w.writerows(data)
def gate(folder):
    records=rows(folder)
    folds=rows(folder,'folds')
    cases=rows(folder,'cases')
    frame=rows(folder,'frames')
    shifts=rows(folder,'permutation')
    n=len(records)
    assert [len(g) for g in [folds,cases,frame,shifts]]==[n*15,n*5,n*173,n*15*12]
    S={r['method']:{k:float(v) for k,v in r.items() if k!='method'} for r in records}
    base=S['static']
    assert abs(base['dice']-.23755084868714088)<1.e-9
    rec=[]
    for m,s in S.items():
        if m in ('static','cardiac'):continue
        obs=[r for r in cases if r['method']==m]
        diffs=np.array([float(v['delta']) for v in obs])
        assert len(diffs)==5 and np.isclose(diffs.mean(),s['delta'],rtol=0,atol=1.e-10)
        assert np.isclose(min((diffs.sum()-diffs)/4),s['loo_min'])
        # Exact sign test over study means. Descriptive only after inspecting families.
        signs=np.array(list(itertools.product([-1,1],repeat=5)))
        tail=float(((signs@diffs)>=diffs.sum()-1.e-10).mean())
        reference=S.get(m+'_still',base)
        static=m.endswith('_still')
        checks=dict(dice=s['delta']>0,cases=s['better_cases']>=4,loo=s['loo_min']>0,
                    f1=s['axis_f1']>=base['axis_f1'],precision=s['axis_precision']>=base['axis_precision'],thin=s['thin']>=base['thin'])
        if not static:
            checks.update(mean=s['dice']>reference['dice'],wrong=s['phase_vs_mean']>0,opposite=s['dice']>s['opposite'],
                           phase_cases=s['phase_cases']>=4)
        fail=[k for k,ok in checks.items() if not ok]
        rec.append(dict(folder=folder,method=m,**s,vs_own_mean=s['dice']-reference['dice'],sign_tail=tail,
                        passes=int(not fail),failed=' '.join(fail)))
    return rec
def verify(d):
    root=OUT/d
    records=load(root/'freeze.json')
    assert len(records)==16
    if (root/'protocol.json').is_file():
        protocol=load(root/'protocol.json')
        assert protocol['source']==sha(R/'src/five_xa.py')
        assert protocol['entry']==sha(R/('src/five_cardio.py' if d.startswith('card') else 'src/five_dyna.py'))
    count=0
    for key,v in records.items():
        p=root/(key+'.npz')
        assert sha(p)==v['sha']
        with np.load(p,allow_pickle=False) as data:
            assert list(data)==v['methods']
            for m in data:
                x=data[m]
                assert x.shape==(12,7000,3) and np.isfinite(x).all()
                if m.endswith('_ac') or d.startswith(('vote','strain')):
                    assert abs(x.mean(0)).max()<1.e-5
                if m.endswith('_still'):
                    assert np.max(abs(x-x[:1]))<1.e-6
                    assert np.allclose(data[m[:-6]],x+data[m[:-6]+'_ac'],atol=1.e-6)
        count+=1
        for label,record in v.get('extra',{}).items():
            assert record['weights']==sha(root/(key+'-'+label+'-weights.npz'))
            count+=1
    return count
def main():
    (OUT/'results').mkdir(exist_ok=True,parents=True)
    records=[];count=0;paired=[]
    for d in ('dyna','strain','card','vote'):
        first=gate(d);second=gate(d+'817')
        records.extend(first+second)
        count+=verify(d)+verify(d+'817')
        for s in second:
            m=s['method']
            f=next(a for a in first if a['method']==m)
            paired.append(dict(method=m,first=f['delta'],second=s['delta'],first_pass=f['passes'],second_pass=s['passes'],
               min_loo=min(f['loo_min'],s['loo_min']),min_f1=min(f['axis_f1'],s['axis_f1']),min_thin=min(f['thin'],s['thin']),
               both=f['passes']*s['passes']))
    write('gate',records);write('paired',paired)
    print('Checked',count,'arrays or weights.',len(records),'rows. Passing both:',[x['method'] for x in paired if x['both']])
    (OUT/'results/checks.json').write_text(json.dumps(dict(arrays=count,rows=len(records),pairs=len(paired))),encoding='utf8')
if __name__=='__main__':main()
