"""Additional paired sampling from three fixed epoch30 checkpoints; no training."""
import os
os.environ.update(USE_TF='0',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',PYTHONDONTWRITEBYTECODE='1')
import sys,json,contextlib,hashlib,types
from pathlib import Path
from functools import lru_cache
import numpy as np
import pandas as pd
import torch
from torch import nn
from train_prefix_mlp import ResidualMLP

BASE=Path(__file__).resolve().parent.parent
EXTRA=BASE/'epoch30_20each';EXTRA.mkdir(exist_ok=True)
OLD=Path('D:/Issue/2024_2025/big article/design/投稿/Briefings in Bioinformatics/返修')
T=['blood','brain','breast','cervix','liver','lung','prostate','skin']
SEED=1042
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def save(p,v):p.write_text(json.dumps(v,indent=2),encoding='utf-8')

def fast_attention(self,x,batch,pair_bias=None,extra_kv=None):
    assert pair_bias is None
    lens=torch.bincount(batch);assert bool((lens==lens[0]).all())
    B=len(lens);L=int(lens[0]);C=x.shape[-1];H=self.n_head;D=C//H
    q=self.query(x).view(B,L,H,D).permute(0,2,1,3)
    k=self.key(x).view(B,L,H,D).permute(0,2,1,3)
    v=self.value(x).view(B,L,H,D).permute(0,2,1,3)
    if extra_kv is not None:
        pk=torch.stack([p[0] for p in extra_kv]).view(B,-1,H,D).permute(0,2,1,3)
        pv=torch.stack([p[1] for p in extra_kv]).view(B,-1,H,D).permute(0,2,1,3)
        k=torch.cat([pk,k],2);v=torch.cat([pv,v],2)
    a=self.attn_drop((q@k.transpose(-2,-1)/D**.5).softmax(-1))
    z=(a@v).permute(0,2,1,3).reshape(B*L,C)
    return self.resid_drop(self.proj(z)),[a[i].mean(0) for i in range(B)]

def fast_local(self,x,batch=None):
    lens=torch.bincount(batch);assert bool((lens==lens[0]).all());B=len(lens);L=int(lens[0]);C=x.shape[-1]
    z=x if L<self.conv.kernel_size[0] else self.conv(x.view(B,L,C).transpose(1,2)).transpose(1,2).reshape(B*L,C)
    return self.dropout(self.proj(self.activation(z)))

def main():
    torch.set_num_threads(2);torch.manual_seed(2025)
    root=BASE;runtime=root/'runtime';sys.path.insert(0,str(runtime));os.chdir(runtime)
    from models.PGD_Diff import PGD_Diff
    import util.embed.sequence as features
    from util.embed.embedding import sequence_embedding
    from util.embed.sequence import index_to_fasta
    from util.constant import aa_count_freq
    features.get_esmc_embedding_from_peptide=lambda s:np.zeros((len(s),1152),np.float32)
    original=torch.load(root/'generic_last.ckpt',map_location='cpu',weights_only=False)['state_dict']
    fit=pd.read_csv(root/'train.csv');lengths=np.random.default_rng(SEED).choice(fit.sequence.str.len(),20)
    save(EXTRA/'sampling_plan.json',dict(seed=SEED,lengths=lengths.tolist(),n_per_tissue=20,epochs=30,ESMC='zero',CFG=1,temperature=1,no_filtering=True))
    prior=torch.tensor(aa_count_freq,dtype=torch.float32,device='cuda')
    @lru_cache(maxsize=8192)
    def embed(s):
        with open(os.devnull,'w',encoding='utf-8') as sink,contextlib.redirect_stdout(sink):return sequence_embedding(fasta=s).astype(np.float32)
    arms=[(name,BASE/'weights'/(name+'_epoch030.pt')) for name in ['MLP_only','Prefix_MLP']]
    for name,ck in arms:
        out=EXTRA/name;out.mkdir(exist_ok=True)
        m=PGD_Diff(n_timestep=200,beta_schedule='linear',beta_start=1e-7,beta_end=.01,temperature=.1,learning_rate_struct=.001,learning_rate_seq=.001,learning_rate_cont=.001)
        for key,value in original.items():
            if '.node_norm.' in key and value.numel()==1:
                path,attr=key.rsplit('.',1);setattr(m.get_submodule(path),attr,nn.Parameter(value.clone()))
        m.load_state_dict(original,strict=True)
        saved=torch.load(ck,map_location='cpu',weights_only=False);assert saved['epoch']==30
        if name!='MLP_only':
            for block in m.transformer.blocks:
                width=block.attn_global.query.in_features
                block.prefix_k=nn.Parameter(torch.zeros(8,10,width));block.prefix_v=nn.Parameter(torch.zeros(8,10,width))
            for n,p in m.named_parameters():
                if n in saved['prefix']:p.data.copy_(saved['prefix'][n])
        m.cuda().eval();m.seq_constant_data=m.seq_constant_data.cuda()
        head=ResidualMLP().cuda().eval()
        head.load_state_dict(saved['head'],strict=True)
        def logits(seqs,t):
            L=len(seqs[0]);idx=torch.arange(8,device='cuda').repeat_interleave(L);tt=torch.full_like(idx,t)
            x=torch.tensor(np.concatenate([embed(s) for s in seqs]),device='cuda')
            with open(os.devnull,'w',encoding='utf-8') as sink,contextlib.redirect_stdout(sink):h=m.transformer(m.projection(x),tt,idx,cancer_idx=None if name=='MLP_only' else torch.arange(8,device='cuda'))
            base=m.seq_ffn(h)
            delta=head(h,torch.eye(8,device='cuda')[idx],tt)
            return base+delta,idx
        with torch.inference_mode():
            serial=logits(['AKLDEGPRSTVC']*8,100)[0]
            for block in m.transformer.blocks:
                block.attn_global.forward=types.MethodType(fast_attention,block.attn_global)
                block.attn_local.forward=types.MethodType(fast_local,block.attn_local)
            batched=logits(['AKLDEGPRSTVC']*8,100)[0]
            error=float((serial-batched).abs().max());assert torch.allclose(serial,batched,atol=1e-5,rtol=1e-4),error
            save(out/'provenance.json',dict(checkpoint=ck.relative_to(BASE).as_posix(),checkpoint_sha256=sha(ck),max_vectorization_logit_error=error,sample_seed=SEED))
            rows=[]
            for i,L in enumerate(lengths):
                L=int(L);p=out/f'paired_{i:03d}.json'
                if p.exists():records=json.loads(p.read_text())
                else:
                    u=torch.rand((200,L),generator=torch.Generator().manual_seed(SEED+i)).cuda()
                    z=(prior.cumsum(-1)[None,:]<u[0,:,None]).sum(-1).clamp(max=19).repeat(8)
                    for t in range(199,0,-1):
                        pred,idx=logits([index_to_fasta(v) for v in z.view(8,L)],t)
                        post=m.q_posterior(pred.softmax(-1),torch.full((8,),t,device='cuda',dtype=torch.long),idx).double()
                        post=post/post.sum(-1,keepdim=True)
                        z=(post.cumsum(-1)<u[200-t].repeat(8)[:,None]).sum(-1).clamp(max=19)
                    records=[dict(tissue=tissue,index=i,seed=SEED+i,length=L,sequence=index_to_fasta(v),batch='epoch30_20each') for tissue,v in zip(T,z.view(8,L))]
                    save(p,records)
                rows.extend(records);pd.DataFrame(rows).to_csv(out/'candidates.csv',index=False)
                print(name,'GENERATED',i+1,'/20',flush=True)
            assert len(rows)==160
            assert all(torch.equal(m.state_dict()[k].cpu(),v) for k,v in original.items())
            for tissue in T:
                (out/(tissue+'.fasta')).write_text(''.join(f'>{tissue}_extra_{r["index"]}\n{r["sequence"]}\n' for r in rows if r['tissue']==tissue),encoding='ascii')
            save(out/'complete.json',dict(completed=True,n=160,backbone_unchanged=True))
        del m,head;torch.cuda.empty_cache()

if __name__=='__main__':main()
