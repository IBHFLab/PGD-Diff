"""Paired CFG=1 run: inherit the completed CFG=3 recipe, changing only CFG/output.
Usage: python generate_condition_CFG1_200.py [--resume] [--check-only]
"""

# Resolve imports and project paths independently of this entry point location.
import sys as _pgd_sys
from pathlib import Path as _PgdPath
_pgd_base = next(p for p in _PgdPath(__file__).resolve().parents if (p / "util" / "_project_layout.py").is_file())
_pgd_sys.path.insert(0, str(_pgd_base))
from util._project_layout import ROOT as _PGD_ROOT, script_path as _pgd_script_path
import os
os.environ['PYTHONIOENCODING']='utf-8'
import argparse,hashlib,json,sys,shutil
from pathlib import Path
import numpy as np
import generate_condition_tissues200 as native_runner

HERE=_PGD_ROOT
DATA=HERE/'条件微调训练_去通用完全重复AI_run01'
REF=DATA/'condition_generation200'
OUT=DATA/'condition_generation200_CFG1'

def main():
 p=argparse.ArgumentParser(description=__doc__)
 p.add_argument('--resume',action='store_true')
 p.add_argument('--check-only',action='store_true',help='Validate inputs without loading model or generating')
 a=p.parse_args()
 cfg=json.loads((REF/'configuration.json').read_text(encoding='utf-8'))
 assert cfg['guidance_scale']==3.0 and cfg['n_per_tissue']==200
 assert cfg['fixed_length'] is None and cfg['length_temperature']==1.
 assert cfg['tissues']==native_runner.TISSUES
 ck=Path(cfg['checkpoint'])
 assert native_runner.sha(ck)==cfg['checkpoint_sha256'],'Reference checkpoint changed'
 fit=[r for r in native_runner.read(native_runner.WORK/'development_manifest.csv') if r['development_role']=='fit']
 rng=np.random.default_rng(cfg['seed']);plan={}
 for tissue in cfg['tissues']:
  pool=[len(r['sequence']) for r in fit if r['selected_tissue']==tissue]
  lengths=rng.choice(pool,200,replace=len(pool)<200);rng.shuffle(lengths)
  plan[tissue]=[int(x) for x in lengths]
 assert plan==json.loads((REF/'length_plan.json').read_text(encoding='utf-8')),'Reference lengths cannot be reproduced'
 print('CHECK PASSED: same checkpoint, sample seeds, 1600 planned lengths and native sampler.',flush=True)
 print('Only CFG changes: 3 -> 1. Output: '+str(OUT),flush=True)
 if a.check_only:return
 sys.argv=[str(_pgd_script_path('generate_condition_tissues200.py')),'--n','200','--seed',str(cfg['seed']),
  '--checkpoint',str(ck),'--output',str(OUT),'--esmc-mode',cfg['esmc_mode'],
  '--guidance-scale','1','--temperature',str(cfg['temperature']),'--top-p',str(cfg['top_p'])]
 if a.resume:sys.argv.append('--resume')
 native_runner.main()
 shutil.copy2(Path(__file__),OUT/Path(__file__).name)
 assert json.loads((OUT/'length_plan.json').read_text(encoding='utf-8'))==plan
 print('CFG1 paired run complete.',flush=True)

if __name__=='__main__':main()
