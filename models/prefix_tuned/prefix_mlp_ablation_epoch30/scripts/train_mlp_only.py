"""Frozen generic checkpoint + tissue-conditioned terminal MLP.
No tissue test records enter fitting/selection. Batched equal-length inference
is checked against native forward. Original categorical posterior is retained.
"""
import os
os.environ.update(USE_TF='0',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',MPLBACKEND='Agg',PYTHONDONTWRITEBYTECODE='1')
import sys,json,time,random,hashlib,shutil,contextlib,types,argparse
from pathlib import Path
from functools import lru_cache
import numpy as np,pandas as pd,torch
from torch import nn
HERE=Path(__file__).resolve().parent.parent
DATA=HERE
GENERIC=HERE
ROOT=HERE/'retraining/MLP_only'
T=['blood','brain','breast','cervix','liver','lung','prostate','skin']
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def dump(name,x):(ROOT/name).write_text(json.dumps(x,indent=2,ensure_ascii=False),encoding='utf-8')

class TissueResidual(nn.Module):
 def __init__(self):
  super().__init__();self.norm=nn.LayerNorm(128);self.mlp=nn.Sequential(nn.Linear(152,64),nn.SiLU(),nn.Linear(64,20));nn.init.zeros_(self.mlp[-1].weight);nn.init.zeros_(self.mlp[-1].bias)
 def forward(self,h,c,t):
  freq=2.**torch.arange(8,device=h.device,dtype=h.dtype);a=t.to(h.dtype)[:,None]/199*freq[None,:]*np.pi
  normalized=c/c.sum(-1,keepdim=True).clamp_min(1)
  return 2*torch.tanh(self.mlp(torch.cat([self.norm(h),normalized,torch.sin(a),torch.cos(a)],-1))/2)*(c.sum(-1,keepdim=True)>0)

def fast_attention(self,x,batch,pair_bias=None,extra_kv=None):
 assert pair_bias is None and extra_kv is None
 lens=torch.bincount(batch);assert bool((lens==lens[0]).all());B=len(lens);L=int(lens[0]);C=x.shape[-1];H=self.n_head;D=C//H
 q=self.query(x).view(B,L,H,D).permute(0,2,1,3);k=self.key(x).view(B,L,H,D).permute(0,2,1,3);v=self.value(x).view(B,L,H,D).permute(0,2,1,3)
 a=(q@k.transpose(-2,-1)/D**.5).softmax(-1);z=(a@v).permute(0,2,1,3).reshape(B*L,C)
 return self.resid_drop(self.proj(z)),[a[i].mean(0) for i in range(B)]

def fast_local(self,x,batch=None):
 lens=torch.bincount(batch);assert bool((lens==lens[0]).all());B=len(lens);L=int(lens[0]);C=x.shape[-1]
 z=x if L<self.conv.kernel_size[0] else self.conv(x.view(B,L,C).transpose(1,2)).transpose(1,2).reshape(B*L,C)
 return self.dropout(self.proj(self.activation(z)))

def main():
 p=argparse.ArgumentParser();p.add_argument('--stage',choices=['all','train','generate'],default='all');p.add_argument('--n',type=int,default=100);p.add_argument('--epochs',type=int,default=100);a=p.parse_args();started=time.time()
 if not ROOT.exists():
  ROOT.mkdir(parents=True)
  for f in ['train.csv','development_original.csv','eligible_original_mothers.csv','test_original_multilabel.csv']:shutil.copy2(DATA/f,ROOT/f)
  shutil.copytree(GENERIC/'runtime',ROOT/'runtime',ignore=shutil.ignore_patterns('__pycache__','*.ckpt'))
 shutil.copy2(Path(__file__),ROOT/Path(__file__).name);sys.dont_write_bytecode=True;torch.set_num_threads(2)
 os.chdir(ROOT/'runtime');sys.path.insert(0,str(ROOT/'runtime'));sys.path.insert(0,str(HERE))
 from models.PGD_Diff import PGD_Diff
 from util.embed.embedding import sequence_embedding
 import util.embed.sequence as features
 from util.embed.sequence import AA_dict,index_to_fasta
 from util.constant import aa_count_freq
 features.get_esmc_embedding_from_peptide=lambda s:np.zeros((len(s),1152),np.float32)
 random.seed(2025);np.random.seed(2025);torch.manual_seed(2025);torch.cuda.manual_seed_all(2025)
 free,_=torch.cuda.mem_get_info() if torch.cuda.is_available() else (0,0);device='cuda' if free>1200*1024**2 else 'cpu'
 ck=GENERIC/'generic_last.ckpt';digest=sha(ck);m=PGD_Diff(n_timestep=200,beta_schedule='linear',beta_start=1e-7,beta_end=.01,temperature=.1,learning_rate_struct=.001,learning_rate_seq=.001,learning_rate_cont=.001)
 state=torch.load(ck,map_location='cpu',weights_only=False)['state_dict'];
 for key,value in state.items():
  if '.node_norm.' in key and value.numel()==1:
   path,attr=key.rsplit('.',1);setattr(m.get_submodule(path),attr,nn.Parameter(value.clone()))
 m.load_state_dict(state,strict=True);m.to(device).eval();m.seq_constant_data=m.seq_constant_data.to(device)
 for v in m.parameters():v.requires_grad=False
 head=TissueResidual().to(device);opt=torch.optim.AdamW(head.parameters(),lr=.001,weight_decay=.01)
 fit=pd.read_csv(ROOT/'train.csv').to_dict('records');dev=pd.read_csv(ROOT/'development_original.csv').to_dict('records');test=pd.read_csv(ROOT/'test_original_multilabel.csv')
 assert not ({r['sequence'] for r in fit}&set(test.sequence)) and not ({r['sequence'] for r in dev}&set(test.sequence)) and not ({r['sequence'] for r in fit}&{r['sequence'] for r in dev})
 prior=torch.tensor(aa_count_freq,dtype=torch.float32)
 @lru_cache(maxsize=1024)
 def embed(s):
  with open(os.devnull,'w',encoding='utf-8') as sink,contextlib.redirect_stdout(sink):return sequence_embedding(fasta=s).astype(np.float32)
 def extract(rows,t,seed):
  ss=[];ys=[];lengths=[]
  for r in rows:
   gen=torch.Generator().manual_seed(seed+int(hashlib.sha256(r['sequence'].encode()).hexdigest()[:8],16)+t);y=torch.tensor([AA_dict[c] for c in r['sequence']]);bar=float(m.alphas_bar[t]);z=torch.multinomial(bar*torch.nn.functional.one_hot(y,20)+(1-bar)*prior,1,generator=gen).squeeze(1);ss.append(index_to_fasta(z));ys.extend(y.tolist());lengths.append(len(y))
  x=torch.tensor(np.concatenate([embed(s) for s in ss]),device=device);idx=torch.repeat_interleave(torch.arange(len(rows),device=device),torch.tensor(lengths,device=device));tt=torch.full_like(idx,t)
  with torch.no_grad(),open(os.devnull,'w',encoding='utf-8') as sink,contextlib.redirect_stdout(sink):_,h=m.seq_pred(m.projection(x),tt,idx);base=m.seq_ffn(h)
  y=torch.tensor(ys,device=device);records=[]
  for i,r in enumerate(rows):
   mask=idx==i;records.append(dict(h=h[mask].detach(),base=base[mask].detach(),y=y[mask],t=tt[mask],labels=[T.index(c) for c in r['labels'].split(';') if c in T]))
  return records
 def objective(rows,training):
  h=torch.cat([r['h'] for r in rows]);b=torch.cat([r['base'] for r in rows]);y=torch.cat([r['y'] for r in rows]);t=torch.cat([r['t'] for r in rows]);idx=torch.repeat_interleave(torch.arange(len(rows),device=device),torch.tensor([len(r['y']) for r in rows],device=device));c=torch.zeros(len(rows),8,device=device)
  for i,r in enumerate(rows):
   labs=r['labels']
   if training:
    u=random.random()
    if u<.5:labs=random.sample(labs,1)
    elif u<.8:labs=random.sample(labs,random.randint(1,len(labs)))
   c[i,labs]=1
  delta=head(h,c[idx],t);z=b+delta;ce=torch.nn.functional.cross_entropy(z,y,reduction='none');nll=torch.stack([ce[idx==i].mean() for i in range(len(rows))]).mean()
  kl=(z.softmax(-1)*(z.log_softmax(-1)-b.log_softmax(-1))).sum(-1).mean()
  return nll+.1*kl+.001*delta.square().mean() if training else nll
 weights=ROOT/'weights';weights.mkdir(exist_ok=True)
 if not (ROOT/'training_done.json').exists():
  bank=[];valid=[]
  for t in [20,100,175,199]:
   for start in range(0,len(fit),16):bank.extend(extract(fit[start:start+16],t,73000))
   print('BANK_READY',t,flush=True)
  for t in [1,20,100,175,199]:
   for start in range(0,len(dev),16):valid.extend(extract(dev[start:start+16],t,99000))
  def validate():
   head.eval()
   with torch.no_grad():return float(np.mean([float(objective(valid[i:i+32],False)) for i in range(0,len(valid),32)]))
  initial=validate();best=initial;best_epoch=0;bad=0;history=[];torch.save(dict(head=head.state_dict(),epoch=0),weights/'best_residual.pt')
  config=dict(original_checkpoint_sha256=digest,trainable_parameters=sum(p.numel() for p in head.parameters()),all_original_parameters_frozen=True,training_records=len(fit),training_real_parents=len({r['parent'] for r in fit}),validation_records=len(dev),test_records=len(test),training_data_sha256=sha(ROOT/'train.csv'),validation_data_sha256=sha(ROOT/'development_original.csv'),test_data_sha256=sha(ROOT/'test_original_multilabel.csv'),ESMC='zero train/sample',labels=T,condition_training='50% single annotation;30% random nonempty subset;20% all annotations; normalize multihot by active count',architecture='Frozen original generic; only terminal residual MLP; delta bounded±2; hard zero for empty label',sampler='original posterior/day schedule; batching validated, inverse-CDF categorical draw with common random numbers',n_per_tissue=None,seed=2025,device=device,limitations='Centroid fitting preceded split and used test features/labels for curation. Curated-distribution exploratory experiment; not untouched generalization. Internal validation uses real held-family mothers; their augmented descendants excluded. No tissue-selective biological interpretation.')
  dump('configuration.json',config)
  for epoch in range(1,a.epochs+1):
   head.train();order=np.random.permutation(len(bank));losses=[]
   for start in range(0,len(order),32):
    opt.zero_grad(set_to_none=True);value=objective([bank[i] for i in order[start:start+32]],True);value.backward();torch.nn.utils.clip_grad_norm_(head.parameters(),1.);opt.step();losses.append(float(value))
   if epoch%5==0:torch.save(dict(head=head.state_dict(),optimizer=opt.state_dict(),epoch=epoch,python_rng=random.getstate(),numpy_rng=np.random.get_state(),torch_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None),weights/('epoch%03d_residual.pt'%epoch))
   score=validate();history.append(dict(epoch=epoch,training_objective=float(np.mean(losses)),validation_NLL=score));pd.DataFrame(history).to_csv(ROOT/'learning_curve.csv',index=False)
   if score<best-1e-5:best=score;best_epoch=epoch;bad=0;torch.save(dict(head=head.state_dict(),epoch=epoch),weights/'best_residual.pt')
   else:bad+=1
   print('EPOCH',epoch,'val',score,flush=True)
   if bad>=15:break
  torch.save(dict(head=head.state_dict(),epoch=epoch,optimizer=opt.state_dict()),weights/'last_residual.pt');dump('training_done.json',dict(initial_val_NLL=initial,best_val_NLL=best,best_epoch=best_epoch,epochs_completed=epoch))
  del bank,valid
 head.load_state_dict(torch.load(weights/'best_residual.pt',map_location=device,weights_only=False)['head']);head.eval()
 assert sha(ck)==digest and all(torch.equal(v,m.state_dict()[k].detach().cpu()) for k,v in state.items())
 dump('frozen_backbone_check.json',dict(original_weights_unchanged=True,original_checkpoint_sha256=digest,checkpoint_interval=5))
 if a.stage=='train':return
 # Validate vectorized equal-length attention and depthwise convolution.
 L=12;B=9;xs=torch.tensor(np.concatenate([embed('AKLDEGPRSTVC')]*B),device=device);idx=torch.arange(B,device=device).repeat_interleave(L);tt=torch.full_like(idx,100)
 with torch.inference_mode(),open(os.devnull,'w',encoding='utf-8') as sink,contextlib.redirect_stdout(sink):serial=m.seq_pred(m.projection(xs),tt,idx)[0]
 for block in m.transformer.blocks:
  block.attn_global.forward=types.MethodType(fast_attention,block.attn_global);block.attn_local.forward=types.MethodType(fast_local,block.attn_local)
 with torch.inference_mode():batched=m.seq_pred(m.projection(xs),tt,idx)[0]
 error=float((serial-batched).abs().max());assert torch.allclose(serial,batched,atol=1e-5,rtol=1e-4),error
 # Fewer repeated time entries in native posterior give the same per-token kernels.
 with torch.inference_mode():
  p1=m.q_posterior(batched,tt,idx);p2=m.q_posterior(batched,torch.full((B,),100,device=device,dtype=torch.long),idx)
 posterior_error=float((p1-p2).abs().max());assert torch.allclose(p1,p2,atol=1e-6,rtol=1e-5)
 dump('batching_checks.json',dict(max_probability_error=error,max_posterior_error=posterior_error,weights_unchanged=True,random_draw='inverse-CDF categorical; common per-position uniforms across labels; same law, not bit-identical historical random stream'))
 lengths=np.random.default_rng(42).choice([len(r['sequence']) for r in fit],a.n).tolist();out=ROOT/f'generated{a.n}_each';out.mkdir(exist_ok=True);labels=['unconditional']+T;allrows=[];pd.DataFrame(dict(index=range(a.n),length=lengths,seed=[42+i for i in range(a.n)])).to_csv(out/'sampling_plan.csv',index=False)
 with torch.inference_mode():
  for i,L in enumerate(lengths):
   path=out/f'paired_seed{i:03d}.json'
   if path.exists():records=json.loads(path.read_text(encoding='utf-8'));assert len(records)==9 and all(r['length']==L for r in records)
   else:
    beg=time.time();rng=torch.Generator().manual_seed(42+i);uniforms=torch.rand((200,L),generator=rng).to(device);pi=prior.to(device);initial=(pi.cumsum(-1)[None,:]<uniforms[0,:,None]).sum(-1).clamp(max=19);z=initial.repeat(B);idx=torch.arange(B,device=device).repeat_interleave(L);c=torch.cat([torch.zeros(1,8,device=device),torch.eye(8,device=device)])[idx]
    for t in range(199,0,-1):
     ss=[index_to_fasta(q) for q in z.view(B,L)];x=torch.tensor(np.concatenate([embed(s) for s in ss]),device=device);tt=torch.full_like(idx,t);_,h=m.seq_pred(m.projection(x),tt,idx);base=m.seq_ffn(h);delta=head(h,c,tt);assert torch.count_nonzero(delta[:L])==0;p0=(base+delta).softmax(-1);post=m.q_posterior(p0,torch.full((B,),t,device=device,dtype=torch.long),idx);post=post.double()/post.double().sum(-1,keepdim=True);u=uniforms[200-t].repeat(B);z=(post.cumsum(-1)<u[:,None]).sum(-1).clamp(max=19)
    seqs=[index_to_fasta(q) for q in z.view(B,L)];records=[dict(tissue=label,index=i,seed=42+i,length=L,sequence=s) for label,s in zip(labels,seqs)];path.write_text(json.dumps(records),encoding='utf-8');print('GROUP_DONE',i+1,'/',a.n,'nine_sequences_seconds',time.time()-beg,flush=True)
   allrows.extend(records);pd.DataFrame(allrows).to_csv(out/'candidates.csv',index=False)
 assert sha(ck)==digest and all(torch.equal(v,m.state_dict()[k].detach().cpu()) for k,v in state.items())
 for label in labels:
  rows=[r for r in allrows if r['tissue']==label];assert len(rows)==a.n;(out/(label+'.fasta')).write_text(''.join('>%s_%03d\n%s\n'%(label,r['index'],r['sequence']) for r in rows),encoding='utf-8')
 dump('generation_done.json',dict(completed=True,n_tissues=8,n_per_tissue=a.n,n_unconditional=a.n,original_weights_unchanged=True,best_head_sha256=sha(weights/'best_residual.pt'),seconds=time.time()-started))
 print('GENERATION_DONE',ROOT,flush=True)
if __name__=='__main__':main()
