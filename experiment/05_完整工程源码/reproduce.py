"""From the original bundle create an isolated copy. Never write into the archive."""
from pathlib import Path
import sys,shutil,subprocess,argparse
HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
def prepare(out):
    out.mkdir(parents=True,exist_ok=False)
    for n in [4,5,6,7,8,9,10]:
        src=next(ROOT.glob(f'{n:02d}_*'))
        dst=out/src.name
        if n==5:
            shutil.copytree(src,dst,ignore=shutil.ignore_patterns('__pycache__','*.gz','*.log','results'))
        else:
            dst.mkdir()
            if n in (4,6):
                name='实验协议.md' if n==4 else 'pretrain.json'
                shutil.copyfile(src/name,dst/name)
    return out/HERE.name
def main():
    p=argparse.ArgumentParser()
    p.add_argument('new_directory',type=Path)
    p.add_argument('--device',choices=['cuda','cpu'],default='cuda')
    p.add_argument('--tests-only',action='store_true')
    p.add_argument('--no-figures',action='store_true')
    a=p.parse_args()
    out=a.new_directory.resolve()
    if out.is_relative_to(ROOT):raise ValueError('Choose a path outside project')
    cwd=prepare(out)
    def run(*args):
        print('>>>',*args,flush=True)
        subprocess.run([sys.executable,'-X','utf8','-u',*args],cwd=cwd,check=True)
    run('ablation.py','check')
    for d in ['.','tests']:run('-m','unittest','discover','-s',d,'-v')
    run('dtype_test.py')
    if a.tests_only:return
    for stage in ['pilot','formal']:run('train.py',stage,'--device',a.device)
    run('ablation.py','validate')
    run('replay_validation.py')
    run('ablation.py','freeze')
    for task in ['speed','history','external']:run('evaluate.py',task)
    run('speed7.py')
    run('summarize.py')
    run('domain_shift.py')
    if not a.no_figures:
        for f in ['fig_arch','fig_train','fig_domain']:run(f+'.py')
        run('visualize.py','--history')
if __name__=='__main__':main()

