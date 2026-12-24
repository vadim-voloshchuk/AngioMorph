"""Offline research entry points. No archive or weight download."""
import argparse,sys,subprocess,os
from pathlib import Path
R=Path(__file__).resolve().parent
def run():
    jobs={
        'audit':['ten_report --public'],
        'trees':['ray10_data --serial','ray10_patch'],
        'train':['ray10_train'],
        'synthetic':['ray10_offline'],
        'fresh':['ray10_fresh'],
        'stress':['stress10','stress10_cal'],
        'pairs':['ray10_predict'],
        'clinical':['ray10_clinical','ray10_balance'],
        'depth':['depth10'],
        'time':['arrival10','arrival10_swap','arrival10_oracle'],
        'nodes':['junction10','junction10_motion'],
        'inspect':['inspect10_data','inspect10_audit','inspect10_view'],
        'report':['ten_report']
    }
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--cpu',action='store_true',help='Use PyTorch CPU for learning and inference')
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
        if args.cpu and args.stage in ('train','synthetic','fresh','pairs'):
            argv.append('--cpu')
        cmd=[sys.executable,'-B','-s',str(R/'src'/(name+'.py')),*argv]
        subprocess.run(cmd,cwd=args.cwd,env=env,check=True)
if __name__=='__main__':run()
