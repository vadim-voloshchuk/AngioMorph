"""Verify both locked runs and reference samples before importing the evaluator."""
from dc6_select import D,read,sha
from radius7 import SEEDS,MODES as METHODS,OUT
import numpy as np


def main():
    roots = {str(s):OUT/('radius'+str(s)) for s in SEEDS}
    both = {s:sha(root/'freeze.json') for s,root in roots.items()}
    for s,root in roots.items():
        assert both==read(root/'both.json')
        protocol = read(root/'protocol.json')
        assert protocol['source']==sha(D/'pairs/freeze.json') and protocol['variance']==sha(D/'variance.json')
        old = D/('fields'+s)
        targets = read(old/'freeze.json')
        rec = read(root/'freeze.json')
        assert set(rec)==set(targets) and len(rec)==16
        for key,z in rec.items():
            f = root/(key+'.npz')
            g = old/f.name
            assert sha(f)==z['sha'] and sha(g)==targets[key]['sha']
            assert list(METHODS)==z['methods']
            with np.load(f,allow_pickle=False) as a, np.load(g,allow_pickle=False) as b:
                assert np.array_equal(a['resample'],b['resample'])
    print('both locked, 32/32 resample fields match exactly',flush=True)
    import challenger
    for s,root in roots.items():
        print('score',s,flush=True)
        challenger.assess(root)


if __name__=='__main__':
    main()
