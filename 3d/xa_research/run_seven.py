"""Individual offline research stages for the seventh series. No automatic transfers."""
from pathlib import Path
import sys,subprocess,os,argparse
R=Path(__file__).resolve().parent
def run():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('stage',choices=['pose','radii','clock','scale','gan','unet','diff','score-gan','score-unet','score-diff','audit','report','dry'],default='audit',nargs='?')
    cli.add_argument('--cwd',type=Path,default=R)
    args=cli.parse_args()
    env=os.environ.copy()
    for k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS','HF_HUB_OFFLINE','HF_HUB_DISABLE_TELEMETRY','TORCH_FORCE_WEIGHTS_ONLY_LOAD'):env[k]='1'
    env['PYTHONDONTWRITEBYTECODE']='1'
    env['PYTHONIOENCODING']='utf-8'
    def step(spec):
        name,*argv=spec.split()
        print('Running',spec,flush=True)
        subprocess.run([sys.executable,'-B','-s',str(R/'src'/(name+'.py')),*argv],env=env,cwd=args.cwd,check=True)
    jobs={
        'pose':['pose7_fit','challenger seven/pose','pose7_group','seven_summary pose'],
        'radii':['radius7','radius7_score','radius7_summary','radius7_repeat','pose7_visibility','seven_summary radius'],
        'clock':['seven_motion','seven_visibility_gate'],
        'scale':['xra7_scale'],
        'unet':['xra7_unet'],
        'gan':['xra7_fit gan'],
        'diff':['xra7_fit diff'],
        'dry':['xra7_diff'],
        'report':['seven_report'],
        'audit':['seven_report --public']
    }
    for m in ['gan','unet','diff']:
        jobs['score-'+m]=['challenger seven/'+m+seed for seed in ['31','129']]+['seven_summary '+m]
    jobs['score-unet']+=['seven_consistency','radius7_stability']
    for spec in jobs[args.stage]:step(spec)
if __name__=='__main__':run()
