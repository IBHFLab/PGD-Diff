"""Generate with the retrained epoch200 MPOGAN native sampling function only."""

# Resolve imports and project paths independently of this entry point location.
import sys as _pgd_sys
from pathlib import Path as _PgdPath
_pgd_base = next(p for p in _PgdPath(__file__).resolve().parents if (p / "util" / "_project_layout.py").is_file())
_pgd_sys.path.insert(0, str(_pgd_base))
from util._project_layout import ROOT as _PGD_ROOT, script_path as _pgd_script_path
from pathlib import Path
import argparse,os,sys,json,hashlib,time
BASE=_PGD_ROOT

def main():
    p=argparse.ArgumentParser();p.add_argument('--n',type=int,default=10000);p.add_argument('--seed',type=int,default=2025);a=p.parse_args()
    assert a.n>0
    import original_flow_common as common
    import torch
    w=BASE/'data/runs/generators/original_flow_epoch200AI/run01/MPOGAN'
    ck=w/'models/gen_models/MPOGAN/200_gen.pth'
    assert ck.is_file(),ck
    assert (w/'mpo_doneAI.json').is_file(),'MPO stage must be complete'
    out=w/f'export_{a.n}AIV2_seed{a.seed}'
    out.mkdir(exist_ok=False)
    os.chdir(w);sys.path.insert(0,str(common.REPOS['MPOGAN']))
    common.module('params',w/'scriptsAI/params.py')
    common.module('models',w/'scriptsAI/models.py')
    import MyUtils
    # Execute the original helper with only the missing device transfer added.
    import inspect,textwrap
    source=textwrap.dedent(inspect.getsource(MyUtils.generate_seqs))
    assert source.count('gen.eval()')==1
    source=source.replace('gen.eval()', 'gen.to(device)\n    gen.eval()')
    ns=dict(vars(MyUtils));exec(compile(source,'native_generate_seqs_device_fixAIV2','exec'),ns)
    generate=ns['generate_seqs']
    common.seed(a.seed);start=time.perf_counter()
    with torch.no_grad():
        sequences=generate('MPOGAN','200_gen.pth',a.n,device='cuda:0',max_seq_len=50)
    assert len(sequences)==a.n
    target=out/f'MPOGAN_{a.n}AI.fasta';common.fasta(target,sequences,'MPOGAN')
    metadata=dict(checkpoint=str(ck),checkpoint_sha256=common.sha(ck),seed=a.seed,n=len(sequences),unique=len(set(sequences)),
                  seconds=time.perf_counter()-start,sampler='Original MyUtils.generate_seqs + explicit gen.to(device); no_grad; max_seq_len50; original decoding; no activity/length filtering',fasta=str(target))
    (out/'generation_done.json').write_text(json.dumps(metadata,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(metadata,ensure_ascii=False,indent=2),flush=True)

if __name__=='__main__':main()
