"""Isolated native K/V prefix + terminal residual MLP experiment.
Frozen generic backbone, latest curated training/development data, zero ESMC.
Stage all trains exactly 20 epochs, samples epoch20, then plots external ESM2.
"""

# Resolve imports and project paths independently of this entry point location.
import sys as _pgd_sys
from pathlib import Path as _PgdPath
_pgd_base = next(p for p in _PgdPath(__file__).resolve().parents if (p / "util" / "_project_layout.py").is_file())
_pgd_sys.path.insert(0, str(_pgd_base))
from util._project_layout import ROOT as _PGD_ROOT, script_path as _pgd_script_path
import os
os.environ.update(USE_TF='0', HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1',
                  MPLBACKEND='Agg', PYTHONDONTWRITEBYTECODE='1')
import sys, json, random, hashlib, shutil, argparse, contextlib, time, inspect
from pathlib import Path
from functools import lru_cache
import numpy as np
import pandas as pd
import torch
from torch import nn

HERE = _PGD_ROOT
SOURCE = HERE/'data/06_tissue/mlp_runtime'
DATA = HERE/'data/06_tissue/mlp_reference'
DEFAULT_OUT = HERE/'data/runs/conditional/prefix_MLP_joint20'
TISSUES = ['blood','brain','breast','cervix','liver','lung','prostate','skin']

def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def save_json(p, obj):
    Path(p).write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding='utf-8')

class ResidualMLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm = nn.LayerNorm(128)
        self.mlp = nn.Sequential(nn.Linear(152,64),nn.SiLU(),nn.Linear(64,20))
        nn.init.zeros_(self.mlp[-1].weight)
        nn.init.zeros_(self.mlp[-1].bias)

    def forward(self,h,c,t):
        f = 2.**torch.arange(8,device=h.device,dtype=h.dtype)
        a = t.to(h.dtype)[:,None]/199*f[None,:]*np.pi
        return 2*torch.tanh(self.mlp(torch.cat([
            self.norm(h),c,torch.sin(a),torch.cos(a)],-1))/2)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage',choices=['all','smoke','train','generate','plot'],default='train')
    ap.add_argument('--output',type=Path,default=DEFAULT_OUT)
    ap.add_argument('--epochs',type=int,default=20)
    ap.add_argument('--n-per-tissue',type=int,default=20)
    ap.add_argument('--batch-size',type=int,default=8)
    ap.add_argument('--seed',type=int,default=2025)
    ap.add_argument('--sample-seed',type=int,default=42)
    ap.add_argument('--esm2-model',default='E:/huggingface/esm2_t6_8M_UR50D')
    ap.add_argument('--resume',action='store_true')
    args = ap.parse_args()
    out = args.output.resolve()
    if args.stage=='smoke' and (out/'training_done.json').exists():
        ap.error('Use a fresh --output directory for smoke')
    out.mkdir(parents=True,exist_ok=True)
    if args.stage == 'plot':
        plot(args,out)
        return
    torch.set_num_threads(2)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():torch.cuda.manual_seed_all(args.seed)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    runtime = out/'runtimeAI'
    if not runtime.exists():
        shutil.copytree(SOURCE/'runtime',runtime,ignore=shutil.ignore_patterns('__pycache__','*.ckpt'))
    for f in ['train.csv','development_original.csv','test_original_multilabel.csv']:
        if not (out/f).exists():shutil.copy2(DATA/f,out/f)
    ck = out/'generic_lastAI.ckpt'
    if not ck.exists():shutil.copy2(SOURCE/'generic_last.ckpt',ck)
    shutil.copy2(__file__,out/Path(__file__).name)
    sys.path.insert(0,str(runtime))
    os.chdir(runtime)
    from models.PGD_Diff import PGD_Diff
    import util.embed.sequence as features
    from util.embed.embedding import sequence_embedding
    from util.embed.sequence import AA_dict,index_to_fasta
    from util.constant import aa_count_freq
    features.get_esmc_embedding_from_peptide=lambda s:np.zeros((len(s),1152),np.float32)
    model=PGD_Diff(n_timestep=200,beta_schedule='linear',beta_start=1e-7,beta_end=.01,
        temperature=.1,learning_rate_struct=.001,learning_rate_seq=.001,learning_rate_cont=.001)
    original=torch.load(ck,map_location='cpu',weights_only=False)['state_dict']
    model.load_state_dict(original,strict=True)
    for p in model.parameters():p.requires_grad_(False)
    # Activate native prefix path without changing any pretrained tensor.
    prefix=[]
    for block in model.transformer.blocks:
        width=block.attn_global.query.in_features
        block.prefix_k=nn.Parameter(torch.randn(8,10,width)*.02)
        block.prefix_v=nn.Parameter(torch.randn(8,10,width)*.02)
        prefix.extend([block.prefix_k,block.prefix_v])
    model.to(device).eval()
    model.seq_constant_data=model.seq_constant_data.to(device)
    head=ResidualMLP().to(device)
    optimizer=torch.optim.AdamW([{'params':prefix,'lr':3e-4},
                                {'params':head.parameters(),'lr':1e-3}],weight_decay=.01)
    fit=pd.read_csv(out/'train.csv').to_dict('records')
    dev=pd.read_csv(out/'development_original.csv').to_dict('records')
    test=pd.read_csv(out/'test_original_multilabel.csv')
    assert not (set(r['sequence'] for r in fit)&set(test.sequence))
    assert not (set(r['sequence'] for r in fit)&set(r['sequence'] for r in dev))
    assert all(r['labels'] in TISSUES for r in fit+dev),'Expected selected single conditioning labels'
    config=dict(seed=args.seed,epochs=args.epochs,batch_size=args.batch_size,
        backbone_sha256=sha(ck),data_hashes={f:sha(out/f) for f in ['train.csv','development_original.csv','test_original_multilabel.csv']},
        prefix_length=10,prefix_layers=len(model.transformer.blocks),prefix_lr=.0003,MLP_lr=.001,
        ESMC='zero during training and sampling',CFG=1,temperature=1,
        training_records=len(fit),development_records=len(dev),test_records=len(test),
        trainable_parameters=sum(p.numel() for p in prefix)+sum(p.numel() for p in head.parameters()),
        architecture='Native per-layer tissue K/V prefixes plus terminal residual MLP; generic backbone frozen',
        sampling_checkpoint='Final requested epoch; no test-based checkpoint selection',
        runtime_hashes={str(p.relative_to(runtime)):sha(p) for p in runtime.rglob('*.py')})
    cp=out/'configuration.json'
    if cp.exists():assert json.loads(cp.read_text(encoding='utf-8'))==config,'Use a fresh output directory for changed training settings'
    else:save_json(cp,config)
    prior=torch.tensor(aa_count_freq,dtype=torch.float32)
    @lru_cache(maxsize=8192)
    def embed(s):
        with open(os.devnull,'w',encoding='utf-8') as sink,contextlib.redirect_stdout(sink):
            return sequence_embedding(fasta=s).astype(np.float32)
    def logits(seqs,times,labels,enable_prefix=True):
        lengths=torch.tensor([len(s) for s in seqs],device=device)
        batch=torch.repeat_interleave(torch.arange(len(seqs),device=device),lengths)
        tt=torch.repeat_interleave(torch.tensor(times,device=device),lengths)
        ids=torch.tensor(labels,device=device)
        x=torch.tensor(np.concatenate([embed(s) for s in seqs]),device=device)
        # Calls the actual native SeqTransformer prefix route in every block.
        with open(os.devnull,'w',encoding='utf-8') as sink,contextlib.redirect_stdout(sink):
            h=model.transformer(model.projection(x),tt,batch,cancer_idx=ids if enable_prefix else None)
        base=model.seq_ffn(h)
        condition=torch.nn.functional.one_hot(ids,8).float()[batch]
        delta=head(h,condition,tt)
        return base+delta,base,delta,batch
    def loss(rows,training):
        seqs=[];targets=[];times=[];labels=[]
        for r in rows:
            g=None if training else torch.Generator().manual_seed(90000+int(hashlib.sha256(r['sequence'].encode()).hexdigest()[:8],16))
            t=int(torch.randint(1,200,(1,),generator=g))
            y=torch.tensor([AA_dict[c] for c in r['sequence']])
            bar=float(model.alphas_bar[t])
            z=torch.multinomial(bar*torch.nn.functional.one_hot(y,20).float()+(1-bar)*prior,1,generator=g).squeeze(1)
            seqs.append(index_to_fasta(z));targets.extend(y.tolist());times.append(t);labels.append(TISSUES.index(r['labels']))
        z,base,delta,batch=logits(seqs,times,labels)
        ce=torch.nn.functional.cross_entropy(z,torch.tensor(targets,device=device),reduction='none')
        nll=torch.stack([ce[batch==i].mean() for i in range(len(rows))]).mean()
        if not training:return nll
        kl=(z.softmax(-1)*(z.log_softmax(-1)-base.log_softmax(-1))).sum(-1).mean()
        return nll+.1*kl+.001*delta.square().mean()
    weights=out/'weightsAI';weights.mkdir(exist_ok=True)
    def packed(epoch):
        return dict(epoch=epoch,prefix={n:p.detach().cpu() for n,p in model.named_parameters() if p.requires_grad},
            head=head.state_dict(),optimizer=optimizer.state_dict(),python_rng=random.getstate(),
            numpy_rng=np.random.get_state(),torch_rng=torch.get_rng_state(),
            cuda_rng=torch.cuda.get_rng_state_all() if device=='cuda' else None)
    def restore(path,training=False):
        saved=torch.load(path,map_location=device,weights_only=False)
        with torch.no_grad():
            for n,p in model.named_parameters():
                if p.requires_grad:p.copy_(saved['prefix'][n])
        head.load_state_dict(saved['head'])
        if training:
            optimizer.load_state_dict(saved['optimizer']);random.setstate(saved['python_rng']);np.random.set_state(saved['numpy_rng'])
            torch.set_rng_state(saved['torch_rng'].cpu())
            if device=='cuda':torch.cuda.set_rng_state_all([s.cpu() for s in saved['cuda_rng']])
        return saved['epoch']
    final=weights/f'epoch{args.epochs:03d}_prefix_MLP_AI.pt'
    if args.stage in ['all','smoke','train'] and not (out/'training_done.json').exists():
        head.train();optimizer.zero_grad(set_to_none=True)
        probe=loss(fit[:2],True);probe.backward()
        gradients={n:float(p.grad.norm()) for n,p in model.named_parameters() if p.requires_grad and p.grad is not None}
        assert np.isfinite(float(probe)) and sum(gradients.values())>0
        assert any('prefix_k' in n and v>0 for n,v in gradients.items())
        assert any('prefix_v' in n and v>0 for n,v in gradients.items())
        assert any(p.grad is not None and float(p.grad.norm())>0 for p in head.parameters())
        assert all(p.grad is None for p in model.parameters() if not p.requires_grad)
        head.eval()
        with torch.no_grad():
            on=logits([fit[0]['sequence']],[100],[0])[0]
            off=logits([fit[0]['sequence']],[100],[0],False)[0]
        difference=float((on-off).abs().max());assert difference>0
        save_json(out/'prefix_execution_check.json',dict(loss=float(probe.detach()),prefix_gradients=gradients,
            max_logits_difference_prefix_on_off=difference,MLP_gradient_nonzero=True,frozen_backbone_gradient_absent=True))
        print('PREFIX_AND_MLP_CHECK_PASSED',flush=True)
        if args.stage=='smoke':return
        start=0
        if args.resume and (weights/'lastAI.pt').exists():start=restore(weights/'lastAI.pt',True)
        elif (weights/'lastAI.pt').exists():raise RuntimeError('Existing training found; add --resume')
        history=pd.read_csv(out/'learning_curveAI.csv').to_dict('records') if start else []
        for epoch in range(start+1,args.epochs+1):
            head.train();values=[];begin=time.time()
            order=np.random.permutation(len(fit))
            for pos in range(0,len(order),args.batch_size):
                optimizer.zero_grad(set_to_none=True)
                value=loss([fit[j] for j in order[pos:pos+args.batch_size]],True)
                assert torch.isfinite(value)
                value.backward();torch.nn.utils.clip_grad_norm_(prefix+list(head.parameters()),1.);optimizer.step()
                values.append(float(value.detach()))
            head.eval()
            with torch.no_grad():valid=[float(loss(dev[i:i+args.batch_size],False)) for i in range(0,len(dev),args.batch_size)]
            row=dict(epoch=epoch,train_objective=float(np.mean(values)),validation_NLL=float(np.average(valid,weights=[len(dev[i:i+args.batch_size]) for i in range(0,len(dev),args.batch_size)])),seconds=time.time()-begin)
            history.append(row);pd.DataFrame(history).to_csv(out/'learning_curveAI.csv',index=False)
            torch.save(packed(epoch),weights/'lastAI.pt')
            if epoch%5==0 or epoch==args.epochs:torch.save(packed(epoch),weights/f'epoch{epoch:03d}_prefix_MLP_AI.pt')
            print('EPOCH',json.dumps(row),flush=True)
        save_json(out/'training_done.json',dict(epochs=args.epochs,checkpoint=str(final)))
    if args.stage=='train':return
    assert final.exists(),'Train first'
    restore(final);head.eval();model.eval()
    # Verify pretrained tensors remained identical, including frozen parameters.
    current=model.state_dict()
    assert all(torch.equal(current[k].detach().cpu(),v) for k,v in original.items())
    generated=out/f'generated_epoch{args.epochs:03d}_{args.n_per_tissue}eachAI';generated.mkdir(exist_ok=True)
    sample_config=dict(checkpoint_sha256=sha(final),n_per_tissue=args.n_per_tissue,sample_seed=args.sample_seed,CFG=1,temperature=1)
    sp=generated/'sampling_configuration.json'
    if sp.exists():assert json.loads(sp.read_text())==sample_config
    else:save_json(sp,sample_config)
    lengths=np.random.default_rng(args.sample_seed).choice([len(r['sequence']) for r in fit],args.n_per_tissue)
    allrows=[]
    with torch.inference_mode():
        for i,L in enumerate(lengths):
            path=generated/f'paired_{i:03d}AI.json'
            if path.exists():records=json.loads(path.read_text())
            else:
                g=torch.Generator().manual_seed(args.sample_seed+i)
                uniforms=torch.rand((200,int(L)),generator=g).to(device)
                z=(prior.to(device).cumsum(-1)[None,:]<uniforms[0,:,None]).sum(-1).clamp(max=19).repeat(8)
                for t in range(199,0,-1):
                    seqs=[index_to_fasta(v) for v in z.view(8,int(L))]
                    pred,_,_,batch=logits(seqs,[t]*8,list(range(8)))
                    post=model.q_posterior(pred.softmax(-1),torch.full((8,),t,device=device,dtype=torch.long),batch).double()
                    post=post/post.sum(-1,keepdim=True)
                    z=(post.cumsum(-1)<uniforms[200-t].repeat(8)[:,None]).sum(-1).clamp(max=19)
                records=[dict(tissue=tissue,index=i,seed=args.sample_seed+i,sequence=index_to_fasta(v)) for tissue,v in zip(TISSUES,z.view(8,int(L)))]
                save_json(path,records)
            allrows.extend(records)
            print('GENERATED',i+1,'/',args.n_per_tissue,'per tissue',flush=True)
    pd.DataFrame(allrows).to_csv(generated/'candidates.csv',index=False)
    for tissue in TISSUES:
        rows=[r for r in allrows if r['tissue']==tissue]
        (generated/f'{tissue}AI.fasta').write_text(''.join(f'>{tissue}_{r["index"]:03d}\n{r["sequence"]}\n' for r in rows),encoding='ascii')
    save_json(generated/'generation_done.json',dict(completed=True,total=len(allrows),backbone_unchanged=True,**sample_config))
    if args.stage=='all':plot(args,out)

def plot(args,out):
    from transformers import AutoTokenizer,AutoModel
    from sklearn.preprocessing import StandardScaler
    from sklearn.decomposition import PCA
    from sklearn.manifold import TSNE
    from sklearn.metrics import silhouette_score
    import matplotlib.pyplot as plt
    generated=out/f'generated_epoch{args.epochs:03d}_{args.n_per_tissue}eachAI'
    d=pd.read_csv(generated/'candidates.csv');d['source']='Generated'
    test=pd.read_csv(out/'test_original_multilabel.csv').rename(columns={'selected_tissue':'tissue'});test['source']='Test'
    combined=pd.concat([d[['sequence','tissue','source']],test[['sequence','tissue','source']]],ignore_index=True)
    seqs=list(dict.fromkeys(combined.sequence))
    tok=AutoTokenizer.from_pretrained(args.esm2_model,local_files_only=True)
    m=AutoModel.from_pretrained(args.esm2_model,local_files_only=True).eval()
    vectors=[]
    with torch.inference_mode():
        for i in range(0,len(seqs),32):
            x=tok(seqs[i:i+32],padding=True,return_tensors='pt',return_special_tokens_mask=True)
            mask=(x.attention_mask.bool()&~x.pop('special_tokens_mask').bool()).unsqueeze(-1)
            h=m(**x).last_hidden_state
            vectors.extend(((h*mask).sum(1)/mask.sum(1)).numpy())
    lookup=dict(zip(seqs,vectors));X=np.stack([lookup[s] for s in combined.sequence])
    np.savez_compressed(generated/'ESM2_embeddings.npz',sequences=combined.sequence.to_numpy(),embeddings=X)
    colors=['#0072B2','#E69F00','#009E73','#CC79A7','#D55E00','#56B4E9','#7A5195','#757575']
    for name,frame,features in [('generated',d,X[:len(d)]),('generated_and_test',combined,X)]:
        v=PCA(n_components=min(50,len(frame)-1,features.shape[1]),random_state=42).fit_transform(StandardScaler().fit_transform(features))
        kw=dict(perplexity=20,random_state=42,init='pca',learning_rate='auto')
        kw['max_iter' if 'max_iter' in inspect.signature(TSNE).parameters else 'n_iter']=1000
        xy=TSNE(**kw).fit_transform(v)
        fig,ax=plt.subplots(figsize=(8,6.5))
        for tissue,color in zip(TISSUES,colors):
            for source,marker in [('Generated','o'),('Test','^')]:
                keep=(frame.tissue.eq(tissue)&frame.source.eq(source)).to_numpy()
                if keep.any():ax.scatter(xy[keep,0],xy[keep,1],s=24 if source=='Generated' else 50,c=color,marker=marker,alpha=.8,label=f'{tissue.capitalize()} {source}')
        ax.set(xlabel='t-SNE 1',ylabel='t-SNE 2');ax.set_title('Prefix tuning + residual MLP | epoch '+str(args.epochs),fontweight='bold')
        ax.legend(fontsize=8,loc='center left',bbox_to_anchor=(1,0.5));fig.tight_layout()
        fig.savefig(generated/f'ESM2_tsne_{name}AI.png',dpi=450,bbox_inches='tight');fig.savefig(generated/f'ESM2_tsne_{name}AI.pdf',bbox_inches='tight');plt.close(fig)
        frame=frame.copy();frame['tsne1']=xy[:,0];frame['tsne2']=xy[:,1];frame.to_csv(generated/f'ESM2_tsne_{name}_coordinatesAI.csv',index=False)
    save_json(generated/'ESM2_summary.json',dict(n=len(d),unique_sequences=d.sequence.nunique(),
        generated_silhouette_cosine=float(silhouette_score(X[:len(d)],d.tissue,metric='cosine')),
        feature='ESM2 t6 8M residue mean; no tissue label input',perplexity=20,seed=42,
        interpretation='Exploratory visualization; use high-dimensional metrics and held-out evaluation for task claims'))
    print('ALL_DONE',generated,flush=True)

if __name__=='__main__':main()
