"""Offline research entry points. No archive or weight download."""
import argparse,sys,subprocess,os
from pathlib import Path
R=Path(__file__).resolve().parent
def run():
    jobs={
        'audit':['eight_report --public'],
        'keys':['radius7_keys'],
        'diff-review':['diff8_repeat','hybrid8'],
        'sampling':['strata8','spread8'],
        'phantom':['spread8_phantom','epi8_core'],
        'geometry':['epi8_fit','epi8_score','epi8_gauge'],
        'motion':['source8_motion --freeze','source8_motion --evaluate'],
        'persistence':['persist8 --freeze','persist8 --evaluate'],
        'detail':['detail8'],
        'detail-motion':['motion8_detail','motion8_local'],
        'viewer':['detail8_motion --best4','detail8_motion'],
        'report':['eight_report']
    }
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('stage',choices=list(jobs),nargs='?',default='audit')
    cli.add_argument('--cwd',type=Path,default=Path.cwd())
    args=cli.parse_args()
    env=os.environ.copy()
    for k in ('HF_HUB_OFFLINE','HF_HUB_DISABLE_TELEMETRY','TORCH_FORCE_WEIGHTS_ONLY_LOAD',
              'PYTHONDONTWRITEBYTECODE','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):
        env[k]='1'
    env['PYTHONIOENCODING']='utf-8'
    for spec in jobs[args.stage]:
        name,*argv=spec.split()
        cmd=[sys.executable,'-B','-s',str(R/'src'/(name+'.py')),*argv]
        if name=='epi8_core':
            cmd=[sys.executable,'-B','-s','-c',"import sys;sys.path.insert(0,sys.argv[1]);from epi8_core import phantom;phantom()",str(R/'src')]
        subprocess.run(cmd,cwd=args.cwd,env=env,check=True)
if __name__=='__main__':run()
