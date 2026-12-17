"""Sequential, fail-fast entry point. Run in the MMCD environment."""

# Resolve imports and project paths independently of this entry point location.
import sys as _pgd_sys
from pathlib import Path as _PgdPath
_pgd_base = next(p for p in _PgdPath(__file__).resolve().parents if (p / "util" / "_project_layout.py").is_file())
_pgd_sys.path.insert(0, str(_pgd_base))
from util._project_layout import ROOT as _PGD_ROOT, script_path as _pgd_script_path
from pathlib import Path
import argparse,subprocess,sys

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--stage',choices=['check','smoke','train','generate','evaluate','all'],required=True)
    p.add_argument('--n',type=int,default=1000);p.add_argument('--resume',action='store_true');a=p.parse_args()
    b=_PGD_ROOT
    def run(script,args):subprocess.run([sys.executable,'-u',str(_pgd_script_path(script)),*args],cwd=b,check=True)
    stages=['train','generate','evaluate'] if a.stage=='all' else [a.stage]
    for stage in stages:
        if stage=='evaluate':run('Figure2C_evaluate_Figure2C_dual_ablation.py',['--stage','all','--n',str(a.n)]);continue
        if stage=='train':
            run('run_Figure2C_dual_ablation_local.py',['--stage','import-both','--arm','both'])
            arms=['structure','sequence','neither']
        else:arms=['both','structure','sequence','neither']
        for arm in arms:
            args=['--stage',stage,'--arm',arm,'--n',str(a.n)]
            root=b/'ablation/runs/Figure2C_dual_ablation/seed2025'/arm
            if a.resume and ((stage=='train' and (root/'weights/last.ckpt').exists()) or
                             (stage=='generate' and (root/'generated'/f'n{a.n}_seed2026_ESMCzeroAI').exists())):args+=['--resume']
            run('run_Figure2C_dual_ablation_local.py',args)

if __name__=='__main__':main()
