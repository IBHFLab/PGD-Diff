"""Linux inference with strict checkpoint loading; no training or step reduction."""

# Resolve imports and project paths independently of this entry point location.
import sys as _pgd_sys
from pathlib import Path as _PgdPath
_pgd_base = next(p for p in _PgdPath(__file__).resolve().parents if (p / "util" / "_project_layout.py").is_file())
_pgd_sys.path.insert(0, str(_pgd_base))
from util._project_layout import ROOT as _PGD_ROOT, script_path as _pgd_script_path
from pathlib import Path
import argparse,csv,json,time,hashlib,random,os,sys
import numpy as np
import torch

def main():
    p=argparse.ArgumentParser();p.add_argument('--n',type=int,default=20);p.add_argument('--threads',type=int,default=1);p.add_argument('--seed',type=int,default=2026);p.add_argument('--device',default='cpu');p.add_argument('--output',default='inference20_diffusion200AI');a=p.parse_args()
    root=_PGD_ROOT;os.chdir(root/'runtime_training_data');sys.path.insert(0,str(root))
    torch.set_num_threads(a.threads);torch.set_num_interop_threads(1)
    ck=root/'weights_diffusion200AI/last.ckpt';payload=torch.load(ck,map_location='cpu')
    steps=payload['state_dict']['betas'].numel()
    assert steps==200, 'This entry requires the newly trained 200-step checkpoint'
    from models.mmcd import MMCD
    import models.mmcd as native
    native.tqdm=lambda x:x
    model=MMCD.load_from_checkpoint(str(ck),map_location=a.device,n_timestep=steps,strict=True).to(a.device).eval()
    model.seq_constant_data=model.seq_constant_data.to(a.device)
    assert model.num_timestep==steps
    out=root/a.output;out.mkdir(exist_ok=False)
    with (root/'data_manifest.csv').open(encoding='utf-8-sig',newline='') as f:rows=list(csv.DictReader(f))
    lengths=[int(r['length']) for r in rows if r['split']=='train' and r['class_label']=='ACP']
    requested=np.random.default_rng(a.seed).choice(lengths,a.n).tolist();records=[];start=time.perf_counter()
    for i,length in enumerate(requested):
        seed=a.seed+i;random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
        t=time.perf_counter()
        seq=model.denoise_seq_sample(n_seq=1,seq_length=[length],fasta_out_statue=False)[0][0]
        row=dict(index=i+1,length=length,sequence=seq,seconds=time.perf_counter()-t);records.append(row)
        (out/f'{i+1:05d}AI.json').write_text(json.dumps(row,indent=2),encoding='utf-8')
        print(json.dumps(row),flush=True)
    with (out/f'MMCD_{a.n}AI.fasta').open('x') as f:
        for r in records:f.write(f">MMCD_{r['index']:05d}\n{r['sequence']}\n")
    elapsed=time.perf_counter()-start
    result=dict(n=a.n,unique=len({r['sequence'] for r in records}),seconds=elapsed,mean_seconds=elapsed/a.n,projected_10000_hours=elapsed/a.n*10000/3600,epoch_completed=int(payload['epoch'])+1,diffusion_timesteps=steps,device=a.device,threads=a.threads,checkpoint_sha256=hashlib.sha256(ck.read_bytes()).hexdigest(),sampler='Native denoise_seq_sample; no reduced timesteps; no activity filtering')
    (out/'complete.json').write_text(json.dumps(result,indent=2),encoding='utf-8');print(json.dumps(result,indent=2),flush=True)

if __name__=='__main__':main()
