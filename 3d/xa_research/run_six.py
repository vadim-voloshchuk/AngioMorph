"""Reproduce the sixth series. No automatic downloads or transfers."""
from pathlib import Path
import os,sys,subprocess,argparse
R=Path(__file__).resolve().parent
def run():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('stage',choices=['tests','gpu-phantom','inputs','geometry','gpu','transfer','assisted','surfaces','ontology','transport','report','audit'],nargs='?',default='tests')
    cli.add_argument('--cwd',type=Path,default=R,help='Working directory for the original archive paths')
    args=cli.parse_args()
    env=os.environ.copy()
    for k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS'):env[k]='1'
    env['PYTHONDONTWRITEBYTECODE']='1'
    env['PYTHONIOENCODING']='utf-8'
    def step(spec):
        name,*argv=spec.split()
        print('Running',spec,flush=True)
        subprocess.run([sys.executable,'-B','-s',str(R/'src'/(name+'.py')),*argv],env=env,cwd=args.cwd,check=True)
    groups={
        'tests':['cal6_test','onto6_test','mesh6_test','dc6_balance --test','bolus6_test'],
        'gpu-phantom':['dc6_model','dc6_fit --phantom','dc6_stress'],
        'inputs':['dc6_inputs','dc6_adapt','dc6_bulk','dc6_select --early'],
        'geometry':['cal6_run','cal6_repeat','cal6_cv','cal6_pair','cal6_offset']+['challenger six/'+x for x in ('early31','early129','adaptive','adaptive817','body','body817')]+['cal6_phase'],
        'gpu':['dc6_fit','xra6_fit'],
        'transfer':['dc6_select','dc6_balance','challenger six/fields31','challenger six/fields129','dc6_balance_score','cal6_family --require-all','challenger six/xra31','challenger six/xra129'],
        'assisted':['dc6_register','dc6_regscore base','dc6_regscore diff','dc6_control','dc6_extra','cal6_visibility'],
        'surfaces':['mesh6','mesh6_score','cal6_sheet'],
        'ontology':['onto6_run','onto6_cases','onto6_motion','onto6_flags','onto6_repeat','onto6_report'],
        'transport':['bolus6 all','bolus6_blind','bolus6_stress --save','bolus6_plot'],
        'report':['six_report'],
        'audit':['six_report --public']
    }
    for spec in groups[args.stage]:step(spec)
if __name__=='__main__':run()
