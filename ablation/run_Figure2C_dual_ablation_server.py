"""Native dual-path ablations. Does not remove either modality or alter losses."""

# Resolve imports and project paths independently of this entry point location.
import sys as _pgd_sys
from pathlib import Path as _PgdPath
_pgd_base = next(p for p in _PgdPath(__file__).resolve().parents if (p / "util" / "_project_layout.py").is_file())
_pgd_sys.path.insert(0, str(_pgd_base))
from util._project_layout import ROOT as _PGD_ROOT, script_path as _pgd_script_path
from pathlib import Path
import argparse, contextlib, difflib, hashlib, importlib.util, json, os, shutil, sys, time

B=_PGD_ROOT
REF=B/'referenceAI'
ROOT=B/'ablation/runs/Figure2C_dual_ablationAI'
REPO=B/'nativePGD'
ARMS={'both':(True,True),'structure':(True,False),'sequence':(False,True),'neither':(False,False)}
KW=dict(n_timestep=200,beta_schedule='linear',beta_start=1e-7,beta_end=.01,temperature=.1,
        learning_rate_struct=.001,learning_rate_seq=.001,learning_rate_cont=.001)

def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for z in iter(lambda:f.read(4194304),b''):h.update(z)
    return h.hexdigest()

def dump(p,obj):
    tmp=Path(str(p)+'.tmp');tmp.write_text(json.dumps(obj,indent=2,ensure_ascii=False),encoding='utf-8');tmp.replace(p)

def prepare(a):
    w=ROOT/f'seed{a.seed}'/a.arm;w.mkdir(parents=True,exist_ok=True)
    for d in ['weightsAI','logs','generated','scriptsAI']:(w/d).mkdir(exist_ok=True)
    src=REPO/'models/PGD_Diff.py';old=src.read_text(encoding='utf-8-sig')
    needle='use_dual_path_structure: bool = True,'
    assert old.count(needle)==1 and old.count('use_dual_path=True,')==1
    new=old.replace(needle,needle+'\n            use_dual_path_sequence: bool = True,').replace('use_dual_path=True,','use_dual_path=use_dual_path_sequence,')
    dest=w/'scriptsAI/PGD_Diff_dualAI.py'
    if dest.exists():assert dest.read_text(encoding='utf-8')==new,'Native model changed since preparation'
    else:
        dest.write_text(new,encoding='utf-8')
        dest.with_suffix('.diff').write_text(''.join(difflib.unified_diff(old.splitlines(True),new.splitlines(True),fromfile=str(src),tofile=str(dest))),encoding='utf-8')
    inputs={}
    for folder in ['data','data_processing']:
        if not (w/folder).exists():shutil.copytree(REF/folder,w/folder)
        for p in (REF/folder).rglob('*'):
            if p.is_file():
                q=w/p.relative_to(REF);h=sha(p);assert sha(q)==h
                inputs[p.relative_to(REF).as_posix()]=h
    manifest=w/'data_manifest.csv'
    if not manifest.exists():shutil.copy2(REF/'data_manifest.csv',manifest)
    assert sha(manifest)==sha(REF/'data_manifest.csv')
    inputs['data_manifest.csv']=sha(manifest)
    native={str(p):sha(p) for p in REPO.rglob('*.py') if '__pycache__' not in p.parts and '.git' not in p.parts}
    plan=dict(arm=a.arm,structure_dual=ARMS[a.arm][0],sequence_dual=ARMS[a.arm][1],training_seed=a.seed,
              epochs=a.epochs,batch_size=32,kwargs=KW,original_input_sha256=inputs,native_source_sha256=native,
              adapted_model_sha256=sha(dest),both_modalities_retained=True,contrastive_retained=True,
              early_stopping=False,training_ESMC='original full online provider',sampling_ESMC='zero, explicit common inference setting',
              checkpoint='last epoch, not selected by evaluator',not_capacity_matched=True)
    cp=w/'configuration.json'
    if cp.exists():assert json.loads(cp.read_text(encoding='utf-8'))==plan,'Configuration changed; do not reuse this run'
    else:dump(cp,plan)
    return w,dest

def setup(a,w,dest):
    import numpy as np, torch
    import original_flow_common as original
    os.chdir(w);sys.path.insert(0,str(REPO));original.seed(a.seed)
    spec=importlib.util.spec_from_file_location('PGD_Diff_dualAI',dest)
    mod=importlib.util.module_from_spec(spec);sys.modules[spec.name]=mod;spec.loader.exec_module(mod)
    kw=dict(KW,use_dual_path_structure=ARMS[a.arm][0],use_dual_path_sequence=ARMS[a.arm][1])
    return mod.PGD_Diff,kw

def train(a,w,dest):
    import numpy as np, torch, pytorch_lightning as pl
    from pytorch_lightning.callbacks import ModelCheckpoint
    Model,kw=setup(a,w,dest)
    import util.embed.sequence as features
    from esmc_feature_client import shared_client
    from modules.data_module.dataModule import pgddiffDataModule
    dm=pgddiffDataModule(batch_size=32);model=Model(**kw)
    client=shared_client();features.get_esmc_embedding_from_peptide=lambda s:np.asarray(client(s),dtype=np.float32)
    try:
        if a.stage=='smoke':
            model=model.cuda();batch=next(iter(dm.train_dataloader())).to('cuda');model.log=lambda *args,**kwargs:None
            opt=model.configure_optimizers();opt.zero_grad();loss,*_=model.get_loss(batch)
            assert torch.isfinite(loss);loss.backward()
            print('SMOKE PASSED',a.arm,float(loss),flush=True);return
        if (w/'training_done.json').exists():print('Already completed:',w);return
        last=w/'weightsAI/last.ckpt'
        if list((w/'weightsAI').glob('*.ckpt')) and not a.resume:raise RuntimeError('Partial checkpoint exists. Add --resume.')
        if a.resume and not last.exists():raise FileNotFoundError(last)
        h=hashlib.sha256()
        for k,v in model.state_dict().items():h.update(k.encode());h.update(v.detach().cpu().contiguous().numpy().tobytes())
        init=dict(state_sha256=h.hexdigest(),parameters=sum(p.numel() for p in model.parameters()),fresh_initialization=True)
        ip=w/'initializationAI.json'
        if ip.exists():assert json.loads(ip.read_text())==init
        else:dump(ip,init)
        cb=ModelCheckpoint(dirpath=str(w/'weightsAI'),monitor='total_loss',mode='min',save_top_k=1,save_last=True,
                           filename='dual-{epoch:03d}-{total_loss:.5f}',save_on_train_epoch_end=True,every_n_epochs=1)
        trainer=pl.Trainer(max_epochs=a.epochs,gpus=1,logger=pl.loggers.CSVLogger(str(w/'logs'),name='nativeAI'),callbacks=[cb])
        trainer.fit(model,dm,ckpt_path=str(last) if a.resume else None)
        epoch=int(torch.load(last,map_location='cpu')['epoch'])
        if epoch!=a.epochs-1:raise RuntimeError('Incomplete training; no completion marker written. Resume with --resume.')
        dump(w/'training_done.json',dict(epoch=epoch,last_sha256=sha(last),last=str(last),parameters=init['parameters']))
    finally:client.close()

def generate(a,w,dest):
    import numpy as np, torch
    import original_flow_common as original
    assert (w/'training_done.json').exists(),'Complete training first'
    Model,kw=setup(a,w,dest)
    import util.embed.sequence as features
    features.get_esmc_embedding_from_peptide=lambda s:np.zeros((len(s),1152),dtype=np.float32)
    ck=w/'weightsAI/last.ckpt';done=json.loads((w/'training_done.json').read_text());assert sha(ck)==done['last_sha256']
    device='cuda' if torch.cuda.is_available() else 'cpu'
    torch.set_num_threads(a.threads)
    model=Model.load_from_checkpoint(str(ck),map_location=device,strict=True,**kw).to(device).eval()
    model.seq_constant_data=model.seq_constant_data.to(device)
    out=w/'generated'/f'n{a.n}_seed{a.sample_seed}_ESMCzeroAI'
    if out.exists() and not a.resume:raise FileExistsError('Generation exists; add --resume')
    out.mkdir(parents=True,exist_ok=True)
    rows=original.read(w/'data_manifest.csv');lengths=[int(r['length']) for r in rows if r['split']=='train' and r['class_label']=='ACP']
    requested=np.random.default_rng(a.sample_seed).choice(lengths,a.n).tolist()
    plan=dict(n=a.n,sample_seed=a.sample_seed,lengths=requested,checkpoint_sha256=sha(ck),device=device,ESMC='zero',sampling='native denoise_seq_sample; no temperature modification',timesteps=200)
    pf=out/'configuration.json'
    if pf.exists():assert json.loads(pf.read_text())==plan
    else:dump(pf,plan)
    ss=[]
    with open(os.devnull,'w',encoding='utf-8') as sink:
        for i,length in enumerate(requested):
            rp=out/f'{i:05d}AI.json'
            if rp.exists():r=json.loads(rp.read_text());assert r['seed']==a.sample_seed+i and r['length']==length
            else:
                original.seed(a.sample_seed+i);tic=time.perf_counter()
                with contextlib.redirect_stdout(sink):s=model.denoise_seq_sample(n_seq=1,seq_length=[length],fasta_out_statue=False)[0][0]
                assert len(s)==length and set(s)<=set('ACDEFGHIKLMNPQRSTVWY')
                r=dict(sequence=s,length=length,seed=a.sample_seed+i,seconds=time.perf_counter()-tic);dump(rp,r)
            ss.append(r['sequence']);print(a.arm,i+1,'/',a.n,flush=True)
    fa=out/'candidates.fasta';content=''.join(f'>{a.arm}_{i+1}\n{s}\n' for i,s in enumerate(ss))
    if fa.exists():assert fa.read_text()==content
    else:fa.write_text(content,encoding='ascii')
    dump(out/'complete.json',dict(n=len(ss),unique=len(set(ss)),fasta_sha256=sha(fa),configuration=plan))

def import_both(a,w,dest):
    """Reuse the verified original full-model run instead of fitting it again."""
    assert a.arm=='both' and a.seed==2025 and a.epochs==200
    import torch
    Model,kw=setup(a,w,dest)
    source=json.loads((REF/'configuration.json').read_text(encoding='utf-8'))
    assert source['seed']==2025 and source['epochs']==200 and source['batch_size_native']==32 and source['PGD_esmc_policy']=='online'
    for p,h in json.loads((REF/'original_source_hashesAI.json').read_text(encoding='utf-8')).items():assert sha(REPO / Path(p.replace('\\','/')).relative_to(Path('D:/Issue/2024_2025/PGD-Diff')))==h,'Original source changed: '+p
    ck=REF/'weightsAI/last.ckpt';checkpoint=torch.load(ck,map_location='cpu');assert int(checkpoint['epoch'])==199
    model=Model(**kw);model.load_state_dict(checkpoint['state_dict'],strict=True)
    target=w/'weightsAI/last.ckpt'
    if target.exists():assert sha(target)==sha(ck)
    else:shutil.copy2(ck,target)
    report=dict(epoch=199,last=str(target),last_sha256=sha(ck),reused_original_both_run=True,source=str(ck),
                source_configuration=source,parameters=sum(p.numel() for p in model.parameters()))
    marker=w/'training_done.json'
    if marker.exists():assert json.loads(marker.read_text(encoding='utf-8'))==report
    else:dump(marker,report)
    print('REUSED ORIGINAL EPOCH200 FULL MODEL:',target,flush=True)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--stage',choices=['check','smoke','train','generate','import-both'],required=True);p.add_argument('--arm',choices=list(ARMS),required=True)
    p.add_argument('--seed',type=int,default=2025);p.add_argument('--epochs',type=int,default=200)
    p.add_argument('--n',type=int,default=1000);p.add_argument('--sample-seed',type=int,default=2026);p.add_argument('--threads',type=int,default=4)
    p.add_argument('--resume',action='store_true');a=p.parse_args();assert a.epochs>0 and a.n>0
    os.environ.update(PYTHONUTF8='1',PYTHONDONTWRITEBYTECODE='1',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1')
    sys.dont_write_bytecode=True
    for f in [sys.stdout,sys.stderr]:
        if hasattr(f,'reconfigure'):f.reconfigure(encoding='utf-8',errors='backslashreplace')
    w,dest=prepare(a)
    if a.stage=='check':print('READY',w);return
    if a.stage=='import-both':import_both(a,w,dest);return
    if a.stage in ['train','smoke']:train(a,w,dest)
    else:generate(a,w,dest)

if __name__=='__main__':main()
