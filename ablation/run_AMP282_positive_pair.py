"""Positive-only paired structural-source experiment, explicitly adapted objective."""

# Resolve imports and project paths independently of this entry point location.
import sys as _pgd_sys
from pathlib import Path as _PgdPath
_pgd_base = next(p for p in _PgdPath(__file__).resolve().parents if (p / "util" / "_project_layout.py").is_file())
_pgd_sys.path.insert(0, str(_pgd_base))
from util._project_layout import ROOT as _PGD_ROOT, script_path as _pgd_script_path
from pathlib import Path
import argparse,contextlib,csv,hashlib,json,os,random,shutil,subprocess,sys,time
import numpy as np

B=_PGD_ROOT
KW=dict(n_timestep=200,beta_schedule='linear',beta_start=1e-7,beta_end=.01,temperature=.1,
        learning_rate_struct=.001,learning_rate_seq=.001,learning_rate_cont=.001)
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for z in iter(lambda:f.read(4194304),b''):h.update(z)
    return h.hexdigest()
def dump(p,d):
    q=Path(str(p)+'.tmp');q.write_text(json.dumps(d,indent=2),encoding='utf-8');q.replace(p)
def read(p):
    with p.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def seed(n):
    import torch
    random.seed(n);np.random.seed(n);torch.manual_seed(n);torch.cuda.manual_seed_all(n)
def wait_gpu(a):
    while True:
        free=int(subprocess.check_output(['nvidia-smi','--id=0','--query-gpu=memory.free','--format=csv,noheader,nounits'],text=True).strip())
        if free>=a.min_free_vram:return
        if not a.wait_for_gpu:raise RuntimeError(f'GPU has only {free}MiB free. Use --wait-for-gpu, or wait for other jobs to finish.')
        print('Waiting for GPU0, free MiB:',free,flush=True);time.sleep(45)
def prepare(a):
    for rel,h in json.loads((B/'bundle_sha256AI.json').read_text()).items():assert sha(B/rel)==h,'Input/source changed: '+rel
    w=B/('smoke_runsAI' if a.stage=='smoke' else 'runsAI')/f'seed{a.seed}'/a.arm
    for d in ['data/source/fasta','weightsAI','generated','logs']:(w/d).mkdir(parents=True,exist_ok=True)
    for src,dest in [('AMP282AI.fasta','data/source/fasta/ACP.fasta'),('aaindex.csv','data/source/aaindex.csv')]:
        p=w/dest
        if p.exists():assert sha(p)==sha(B/'inputs'/src)
        else:shutil.copy2(B/'inputs'/src,p)
    plan=dict(arm=a.arm,seed=a.seed,epochs=a.epochs,batch_size=a.batch_size,kwargs=KW,recipe_sha256=sha(B/'recipeAI.json'),coordinates_sha256=sha(B/'inputs'/(a.arm+'_coordsAI.npz')))
    p=w/'configuration.json'
    if p.exists():assert json.loads(p.read_text())==plan,'Configuration changed; do not reuse run'
    else:dump(p,plan)
    return w
def build(a,w):
    import torch,pytorch_lightning as pl
    from torch_geometric.data import Data
    from torch_geometric.loader import DataLoader
    os.chdir(w);sys.path.insert(0,str(B/'nativePGD'));seed(a.seed)
    import models.PGD_Diff as native
    from util.embed.sequence import fasta_to_index
    from modules.sequence.encode import index_to_onehot
    class AMPPositivePairModel(native.PGD_Diff):
        def get_loss(self,batch):
            n=len(batch.x);t=torch.ones(n,device=self.device,dtype=torch.int64)*self.time_sampler.sample()
            noise_pred,_,graph_match,pos0,pos_t,noise,a_pos,struct_emb=self.struct_forward(batch,t,'ACP')
            real,pred,_,seq_match=self.seq_forward(t,batch,n,'ACP',struct_emb=struct_emb)
            struct_loss=native.mse_loss(noise_pred,noise)
            seq_loss=native.multinomial_kl(pred,real)
            pair_loss=self.match_loss(graph_match,seq_match,match_type='graph')
            loss=self.loss_weight*(struct_loss+seq_loss)+(1-self.loss_weight)*pair_loss
            reconstructed=(1/a_pos).sqrt()*(pos_t-(1-a_pos).sqrt()*noise_pred)
            for name,val in [('struct_score',torch.sqrt(native.mse_loss(reconstructed,pos0))),('seq_score',native.token_aa_acc(pred,real,self.device)),
                             ('diff_loss',struct_loss+seq_loss),('contrast_loss',pair_loss),('total_loss',loss)]:self.log(name,val,prog_bar=True,batch_size=n)
            return loss,reconstructed,pos0,pred,real
    rows=read(B/'inputs/manifest.csv');archive=np.load(B/'inputs'/(a.arm+'_coordsAI.npz'))
    positions={r['id']:archive[r['id']] for r in rows};archive.close()
    class PositiveDataset(torch.utils.data.Dataset):
        def __len__(self):return len(rows)
        def __getitem__(self,i):
            r=rows[i];return Data(x=i,pos=torch.tensor(positions[r['id']]),fasta=r['sequence'],logit=index_to_onehot(fasta_to_index(r['sequence'])))
    class PositiveDataModule(pl.LightningDataModule):
        def train_dataloader(self):return DataLoader(PositiveDataset(),batch_size=a.batch_size,shuffle=False,num_workers=0)
    return AMPPositivePairModel,PositiveDataModule(),rows
def train(a,w):
    import torch,pytorch_lightning as pl
    from pytorch_lightning.callbacks import ModelCheckpoint
    if (w/'training_done.json').exists():print('Training already completed:',w);return
    if a.stage!='smoke':wait_gpu(a)
    Model,dm,rows=build(a,w);model=Model(**KW)
    h=hashlib.sha256()
    for k,v in model.state_dict().items():h.update(k.encode());h.update(v.detach().cpu().contiguous().numpy().tobytes())
    init=dict(state_sha256=h.hexdigest(),fresh_initialization=True)
    f=w/'initializationAI.json'
    if f.exists():assert json.loads(f.read_text())==init
    else:dump(f,init)
    other=w.parent/('experimental' if a.arm=='ESMFold' else 'ESMFold')/'initializationAI.json'
    if other.exists():assert json.loads(other.read_text())==init,'Paired initialization mismatch'
    import util.embed.sequence as features
    from esmc_feature_client import shared_client
    os.environ['PGD_ESMC_LOG']=str(w/'logs/ESMC_serviceAI.log')
    client=shared_client();features.get_esmc_embedding_from_peptide=lambda s:np.asarray(client(s),dtype=np.float32)
    try:
        if a.stage=='smoke':
            model=model.cuda();model.log=lambda *args,**kwargs:None
            loader=dm.train_dataloader();batch=next(iter(loader)).to('cuda');opt=model.configure_optimizers();opt.zero_grad()
            loss,*_=model.get_loss(batch);assert torch.isfinite(loss);loss.backward()
            dump(w/'smoke_passedAI.json',dict(loss=float(loss),batch_size=a.batch_size,all_inputs_positive=True,optimizer_step_performed=False))
            print('SMOKE PASSED',a.arm,float(loss),flush=True);return
        ck=w/'weightsAI/last.ckpt'
        if list((w/'weightsAI').glob('*.ckpt')) and not a.resume:raise RuntimeError('Existing checkpoint; add --resume')
        if a.resume and not ck.exists():raise FileNotFoundError(ck)
        cb=ModelCheckpoint(dirpath=str(w/'weightsAI'),monitor='total_loss',mode='min',save_top_k=1,save_last=True,
            filename='AMP-{epoch:03d}-{total_loss:.5f}',save_on_train_epoch_end=True,every_n_epochs=1)
        trainer=pl.Trainer(max_epochs=a.epochs,gpus=1,callbacks=[cb],logger=pl.loggers.CSVLogger(str(w/'logs'),name='AMPpositiveAI'))
        trainer.fit(model,dm,ckpt_path=str(ck) if a.resume else None)
        checkpoint=torch.load(ck,map_location='cpu');epoch=int(checkpoint['epoch']);del checkpoint
        if epoch!=a.epochs-1:raise RuntimeError('Training interrupted; no completion marker written. Resume with --resume')
        dump(w/'training_done.json',dict(epoch=epoch,last=str(ck),last_sha256=sha(ck),initial_state_sha256=init['state_sha256'],n=282,objective='positive-only diffusion + paired MatchLoss'))
    finally:client.close()
def generate(a,w):
    import torch
    assert (w/'training_done.json').exists(),'Complete training first'
    if a.device=='cuda':wait_gpu(a)
    Model,_,rows=build(a,w)
    import util.embed.sequence as features
    features.get_esmc_embedding_from_peptide=lambda s:np.zeros((len(s),1152),dtype=np.float32)
    ck=w/'weightsAI/last.ckpt';assert sha(ck)==json.loads((w/'training_done.json').read_text())['last_sha256']
    model=Model.load_from_checkpoint(str(ck),map_location=a.device,strict=True,**KW).to(a.device).eval();model.seq_constant_data=model.seq_constant_data.to(a.device)
    torch.set_num_threads(1 if a.device=='cpu' else 4)
    lengths=np.random.default_rng(a.sample_seed).choice([int(r['length']) for r in rows],a.n).tolist()
    out=w/'generated'/f'n{a.n}_seed{a.sample_seed}_ESMCzeroAI'
    if out.exists() and not a.resume:raise FileExistsError('Generation exists; add --resume')
    out.mkdir(exist_ok=True)
    plan=dict(n=a.n,sample_seed=a.sample_seed,requested_lengths=lengths,checkpoint_sha256=sha(ck),device=a.device,ESMC='zero',sampling='native; no additional temperature transform')
    p=out/'configuration.json'
    if p.exists():assert json.loads(p.read_text())==plan
    else:dump(p,plan)
    ss=[]
    with open(os.devnull,'w',encoding='utf-8') as sink:
        for i,length in enumerate(lengths):
            p=out/f'{i:05d}AI.json'
            if p.exists():r=json.loads(p.read_text());assert r['seed']==a.sample_seed+i and r['length']==length
            else:
                seed(a.sample_seed+i);tic=time.perf_counter()
                with contextlib.redirect_stdout(sink):s=model.denoise_seq_sample(n_seq=1,seq_length=[length],fasta_out_statue=False)[0][0]
                assert len(s)==length;r=dict(sequence=s,length=length,seed=a.sample_seed+i,seconds=time.perf_counter()-tic);dump(p,r)
            ss.append(r['sequence']);print(a.arm,i+1,'/',a.n,flush=True)
    fa=out/f'AMP_{a.arm}_{a.n}AI.fasta';content=''.join(f'>{a.arm}_{i+1}\n{s}\n' for i,s in enumerate(ss))
    if fa.exists():assert fa.read_text()==content
    else:fa.write_text(content,encoding='ascii')
    dump(out/'complete.json',dict(n=len(ss),unique=len(set(ss)),checkpoint_sha256=sha(ck),fasta_sha256=sha(fa)))
class PrefixNoticeFilter:
    # Filter only the expected unconditioned "no prefix" print; preserve all other output.
    def __init__(self,stream):self.stream=stream;self.drop_newline=False
    def write(self,text):
        if 'skipped prefix! extra_kv=False, len=0' in text:
            self.drop_newline=not text.endswith('\n');return len(text)
        if self.drop_newline and text=='\n':self.drop_newline=False;return len(text)
        self.drop_newline=False;return self.stream.write(text)
    def flush(self):return self.stream.flush()
    def __getattr__(self,name):return getattr(self.stream,name)

def main():
    for stream in [sys.stdout,sys.stderr]:
        if hasattr(stream,"reconfigure"):stream.reconfigure(encoding="utf-8",errors="backslashreplace")
    sys.stdout=PrefixNoticeFilter(sys.stdout)
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--stage',choices=['prepare','smoke','train','generate'],required=True)
    p.add_argument('--arm',choices=['ESMFold','experimental'],required=True);p.add_argument('--epochs',type=int,default=100)
    p.add_argument('--seed',type=int,default=2025);p.add_argument('--batch-size',type=int,default=32)
    p.add_argument('--n',type=int,default=500);p.add_argument('--sample-seed',type=int,default=2026)
    p.add_argument('--min-free-vram',type=int,default=8000);p.add_argument('--device',choices=['cpu','cuda'],default='cuda');p.add_argument('--resume',action='store_true');p.add_argument('--wait-for-gpu',action='store_true')
    a=p.parse_args();assert a.epochs==100 and a.batch_size>0 and a.n>0
    os.environ.update(PYTHONUTF8='1',PYTHONDONTWRITEBYTECODE='1',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1');sys.dont_write_bytecode=True
    w=prepare(a)
    if a.stage=='prepare':print('PREPARED',w);return
    if a.stage in ['train','smoke']:train(a,w)
    else:generate(a,w)
if __name__=='__main__':main()
