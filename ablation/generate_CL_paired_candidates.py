"""Matched native sequence sampling from existing CL/noCL checkpoints; no retraining."""

# Resolve imports and project paths independently of this entry point location.
import sys as _pgd_sys
from pathlib import Path as _PgdPath
_pgd_base = next(p for p in _PgdPath(__file__).resolve().parents if (p / "util" / "_project_layout.py").is_file())
_pgd_sys.path.insert(0, str(_pgd_base))
from util._project_layout import ROOT as _PGD_ROOT, script_path as _pgd_script_path
from pathlib import Path
import argparse,contextlib,hashlib,json,os,random,sys,time
import numpy as np
import pandas as pd
BASE=_PGD_ROOT
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def save(p,x):
    t=p.with_suffix(p.suffix+'.tmp');t.write_text(json.dumps(x,indent=2),encoding='utf-8');os.replace(t,p)
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--stage',choices=['check','generate'],default='check')
    p.add_argument('--arm',choices=['both','with_cl','without_cl'],default='both')
    p.add_argument('--n',type=int,default=1000);p.add_argument('--sample-seed',type=int,default=2026)
    p.add_argument('--esmc-mode',choices=['zero','full'],default='zero')
    p.add_argument('--threads',type=int,default=1);p.add_argument('--resume',action='store_true')
    p.add_argument('--output',type=Path,default=BASE/'CL_generation_pair_n1000AI')
    p.add_argument('--repo',type=Path,default=BASE)
    p.add_argument('--work',type=Path,default=BASE/'data/04_benchmark/PGD_reference')
    p.add_argument('--data',type=Path,default=BASE/'data/04_benchmark/original_inputs')
    p.add_argument('--verification',type=Path,default=BASE/'data/08_candidates/Figure2D_contrastive/checkpoint_verification.json')
    p.add_argument('--without-checkpoint',type=Path,default=BASE/'weights/ablation/contrastive/without_CL.ckpt')
    a=p.parse_args();assert a.n>0 and a.threads>0
    a.repo=a.repo.resolve();a.work=a.work.resolve();a.data=a.data.resolve();out=a.output.resolve()
    weights={'with_cl':BASE/'weights/generators/PGD-Diff.ckpt','without_cl':a.without_checkpoint.resolve()}
    v=json.loads(a.verification.read_text(encoding='utf-8'))
    for k,path in weights.items():assert sha(path)==v[k]['sha256'],'Wrong checkpoint: '+k
    rows=pd.read_csv(a.data/'manifest.csv');train=rows[(rows['split']=='train')&(rows.class_label=='ACP')]
    assert len(train)==1657
    lengths=np.random.default_rng(a.sample_seed).choice(train.length.to_numpy(dtype=int),a.n).tolist()
    plan=dict(n=a.n,sample_seed=a.sample_seed,training_seed=2025,epochs=200,diffusion_steps=200,esmc_mode=a.esmc_mode,checkpoint_sha256={k:sha(vv) for k,vv in weights.items()},manifest_sha256=sha(a.data/'manifest.csv'),requested_lengths=lengths,per_sample_seed=[a.sample_seed+i for i in range(a.n)],repo_code_sha256={str(q.relative_to(a.repo)):sha(q) for folder in ['models','modules','util'] for q in sorted((a.repo/folder).rglob('*.py'))},notes=['Native denoise_seq_sample, one sequence per call; no structure coordinates supplied during unconditional sampling.','All attempts retained; no score filtering, unique-sequence refill or postprocessing.','Zero mode masks the 1152-d ESMC sampling feature only; training used full ESMC. This must be reported.','One training seed per arm; sampling comparison cannot quantify training variability.','The 1000-attempt comparison is exploratory; downstream evaluator settings must be shared.'])
    print('CHECK OK: same length list, per-sample seeds, 200 diffusion steps; both checkpoint hashes verified.',flush=True)
    if a.stage=='check':return
    if out.exists() and not a.resume:raise FileExistsError('Use --resume or select a new --output')
    out.mkdir(parents=True,exist_ok=True);pf=out/'paired_sampling_protocol.json'
    if pf.exists():assert json.loads(pf.read_text())==plan,'Resume plan mismatch'
    else:save(pf,plan)
    pd.DataFrame(dict(attempt=np.arange(1,a.n+1),length=lengths,seed=plan['per_sample_seed'])).to_csv(out/'paired_length_seed_plan.csv',index=False)
    os.chdir(a.work);sys.path.insert(0,str(a.repo));os.environ['PGD_ESMC_LOG']=str(out/'ESMC_serviceAI.log')
    import torch
    torch.set_num_threads(a.threads);torch.backends.cudnn.benchmark=False
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    import util.embed.sequence as sf
    client=None
    if a.esmc_mode=='zero':sf.get_esmc_embedding_from_peptide=lambda s:np.zeros((len(s),1152),dtype=np.float32)
    else:
        from esmc_feature_client import shared_client
        client=shared_client();sf.get_esmc_embedding_from_peptide=lambda s:np.asarray(client(s),dtype=np.float32)
    from models.PGD_Diff import PGD_Diff
    arms=list(weights) if a.arm=='both' else [a.arm]
    try:
        for arm in arms:
            dest=out/arm;dest.mkdir(exist_ok=True);(dest/'samplesAI').mkdir(exist_ok=True)
            ck=torch.load(weights[arm],map_location='cpu');assert ck['epoch']==199
            random.seed(2025);np.random.seed(2025);torch.manual_seed(2025)
            model=PGD_Diff(n_timestep=200,beta_schedule='linear',beta_start=1e-7,beta_end=.01,temperature=.1,learning_rate_struct=.001,learning_rate_seq=.001,learning_rate_cont=.001)
            model.load_state_dict(ck['state_dict'],strict=True);del ck
            model=model.cuda().eval();model.seq_constant_data=model.seq_constant_data.cuda()
            sequences=[];records=[]
            with open(os.devnull,'w',encoding='utf-8') as sink:
                for i,length in enumerate(lengths):
                    f=dest/'samplesAI'/f'{i:05d}AI.json';seed=a.sample_seed+i
                    if f.exists():
                        assert a.resume;r=json.loads(f.read_text());assert r['seed']==seed and r['requested_length']==length and r['checkpoint_sha256']==plan['checkpoint_sha256'][arm]
                    else:
                        random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)
                        tic=time.perf_counter()
                        with torch.no_grad(),contextlib.redirect_stdout(sink):s=model.denoise_seq_sample(n_seq=1,seq_length=[length],fasta_out_statue=False)[0][0]
                        assert isinstance(s,str)
                        r=dict(attempt=i+1,sequence=s,requested_length=length,seed=seed,seconds=time.perf_counter()-tic,valid=len(s)==length and set(s)<=set('ACDEFGHIKLMNPQRSTVWY'),checkpoint_sha256=plan['checkpoint_sha256'][arm]);save(f,r)
                    records.append(r);sequences.append(r['sequence'])
                    print(arm,i+1,'/',a.n,flush=True)
                # Preserve every attempt, including any invalid/empty output.
                (dest/'candidates_all_attemptsAI.fasta').write_text(''.join(f'>{arm}_attempt_{i+1:05d}\n{s}\n' for i,s in enumerate(sequences)),encoding='utf-8')
                pd.DataFrame(records).to_csv(dest/'sampling_recordsAI.csv',index=False)
                save(dest/'completed.json',dict(completed=True,n_attempts=len(records),n_valid=sum(r['valid'] for r in records),n_unique=len(set(sequences)),duplicate_fraction=1-len(set(sequences))/len(sequences),mean_seconds=float(np.mean([r['seconds'] for r in records])),checkpoint_sha256=sha(weights[arm]),fasta_sha256=sha(dest/'candidates_all_attemptsAI.fasta')))
            assert sha(weights[arm])==plan['checkpoint_sha256'][arm]
            del model;torch.cuda.empty_cache()
        print('COMPLETE',out,flush=True)
    finally:
        if client is not None:client.close()
if __name__=='__main__':main()
