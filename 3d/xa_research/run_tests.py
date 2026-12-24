"""Run with python -I -B run_tests.py. No study files or internet needed."""
from pathlib import Path
import tempfile,sys,os
root=Path(__file__).resolve().parent
src=root/'src'
if not __debug__:raise RuntimeError('Assertions must be enabled')
sys.path.insert(0,str(src))
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[k]='1'
def guard(event,args):
    if event=='socket.connect':raise RuntimeError('Network access disabled during synthetic tests')
sys.addaudithook(guard)
import portable_test, joint_test, branch_test, bolus_test, bolus_benchmark
import separate, subvox, deform, four_refine, level_export, demo
import joint_local, joint_audit, joint_extra, bolus_control, bolus, branch_assisted, branch_audit
import resp_run, level_run, combine, display, group, report
from core import np
def shape():
    with tempfile.TemporaryDirectory() as d:level_export.selftest(Path(d))
def axis_integration():
    from joint_warm import warm
    from branch_test import camera
    from branch import uv
    cams=[camera(0),camera(90)]
    t=np.linspace(-10.,10.,60)
    # A straight line is a fixed point of the second-difference regularizer.
    x=np.column_stack([t,t*.2,t*.5])
    y=warm([x],cams,[uv(p,x) for p in cams])
    assert np.max(abs(y['xyz']-x))<1e-5
    assert np.min(combine.radius(x,cams[0],np.eye(512,dtype=bool)))>0
def check_report():
    import json
    a=json.loads((root/'metrics.json').read_text(encoding='utf8'))
    assert len(a['joint'])==8 and len(a['branch'])==len(a['combined'])==5
    assert len(a['drift'])==27 and len(a['phase'])==24
    assert a['mesh']['open_edges']==0 and a['mesh']['children']==53733893
    assert a['branch_unique']==dict(original=257,links=65,supported=0)
    assert a['combined_unique']==dict(original=409,links=99,supported=0)
    baseline=next(t for t in a['four'] if t['method']=='static')
    ref=next(t for t in a['phase'] if t['method']=='static' and t['subset']=='all')
    assert abs(baseline['dice']-ref['dice'])<1e-10
    assert all(t['dice']<=ref['dice'] for t in a['phase'] if t['subset']=='all')
    assert (root/'REPORT.md').read_text(encoding='utf8').count('\n## ')>=7
if __name__=='__main__':
    tests=[portable_test.run,joint_test.run,axis_integration,branch_test.phantom,bolus_test.test_core,bolus_benchmark.self_test,
        separate.simulate,deform.test,four_refine.synthetic,subvox.test,shape,demo.model,check_report]
    for f in tests:
        f()
        print('PASS',f.__module__,f.__name__,flush=True)
    print('Passed',len(tests),'checks')
