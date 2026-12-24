"""Synthetic tests with no private files. Run with python -I -B run_diagnostics.py."""
import os,sys
from pathlib import Path
if not __debug__:raise SystemExit('Enable assertions')
for v in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):os.environ[v]='1'
sys.path.insert(0,str(Path(__file__).resolve().parent/'src'))
def guard(event,args):
    if event=='socket.connect':raise RuntimeError('No network during tests')
sys.addaudithook(guard)
import diag4,rigidgraph,dense_inverse,diagbranch,temporal_gate,clscore,assist4,ceiling,relative4,scalexa
import axis_null,challenger,clock_data
from core import np
def interp():
    r=np.random.default_rng(42);x=r.random((75,2));y=r.random((30,2))
    t=axis_null.interpolate(x,y,[y,y+[3.,2.]])
    assert np.allclose(t[0],x) and np.allclose(t[1],x+[3.,2.])
def main():
    tests=[diag4.test,rigidgraph.test,dense_inverse.synthetic,diagbranch.synthetic,temporal_gate.synthetic,clscore.test,
           assist4.synthetic,ceiling.synthetic,relative4.synthetic,scalexa.test,interp]
    if '--torch' in sys.argv:
        import clock_train
        tests.append(clock_train.synth)
    for f in tests:
        result=f()
        assert result is not False
        print('PASS',f.__module__,f.__name__,flush=True)
    print('Passed',len(tests),'checks')
if __name__=='__main__':main()
