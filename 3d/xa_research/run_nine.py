"""Offline research entry points. No archive or weight download."""
import argparse,sys,subprocess,os
from pathlib import Path
R=Path(__file__).resolve().parent
def run():
    jobs={
        'audit':['nine_report --public'],
        'phantom':['compact9'],
        'sampling':['compact9_real'],
        'phase':['phase9_quality --freeze','phase9_quality --evaluate'],
        'motion':['motion9_blend --freeze','motion9_blend --evaluate'],
        'viewer':['detail9','detail9_motion'],
        'report':['nine_report']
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
        subprocess.run(cmd,cwd=args.cwd,env=env,check=True)
if __name__=='__main__':run()
