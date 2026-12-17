"""Auditable ACP adaptation of local AMP-Designer; no original files overwritten.

GPT2 and SoftEmbedding are the project's native implementations. Prompt fixes
are explicit: two class-specific native SoftEmbedding banks, ten placeholder
tokens, no ignored negative class, and fixed held-out validation.
"""

# Resolve imports and project paths independently of this entry point location.
import sys as _pgd_sys
from pathlib import Path as _PgdPath
_pgd_base = next(p for p in _PgdPath(__file__).resolve().parents if (p / "util" / "_project_layout.py").is_file())
_pgd_sys.path.insert(0, str(_pgd_base))
from util._project_layout import ROOT as _PGD_ROOT, script_path as _pgd_script_path
from pathlib import Path
import argparse,csv,json,hashlib,os,random,shutil,sys,time
import numpy as np

BASE=_PGD_ROOT
WORK=BASE/'data/04_benchmark/AMP_Designer_runtime'
REPO=Path('D:/jupyter_code/AMP-Designer-main')
DATA=BASE/'data/04_benchmark/original_inputs/manifest.csv'
AA='ACDEFGHIKLMNPQRSTVWY'

def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for block in iter(lambda:f.read(4194304),b''):h.update(block)
    return h.hexdigest()

def dump(p,x):
    p=Path(p);tmp=p.with_suffix(p.suffix+'.tmp')
    tmp.write_text(json.dumps(x,ensure_ascii=False,indent=2),encoding='utf-8');os.replace(tmp,p)

def read(p):
    with Path(p).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))

def prepare():
    WORK.mkdir(parents=True,exist_ok=False)
    (WORK/'source_snapshot').mkdir();(WORK/'data').mkdir()
    files=['README.md','train_AMP_GPT.py','train_prompt_contrast.py','soft_prompt_embedding.py',
           'prompt_model_generator.py','AMP_GPT_generator.py','AMP_prompt_generator.py',
           'train_distilation.py','AMP_distiilation.py','early_stop/pytorchtools.py','voc/vocab.txt','gpt2/config.json']
    hashes={}
    for name in files:
        p=REPO/name;q=WORK/'source_snapshot'/name;q.parent.mkdir(parents=True,exist_ok=True)
        shutil.copy2(p,q);hashes[name]=sha(q)
    shutil.copy2(DATA,WORK/'data/manifest.csv')
    rows=read(DATA);assert len(rows)==4142 and len({r['sequence'] for r in rows})==4142
    counts={}
    for split,n in [('train',1657),('validation',207),('test',207)]:
        rr=[r for r in rows if r['split']==split]
        for label in ['ACP','nonACP']:assert sum(r['class_label']==label for r in rr)==n
        assert all(5<=len(r['sequence'])<=50 and set(r['sequence'])<=set(AA) for r in rr)
        counts[split]={'ACP':n,'nonACP':n}
        with (WORK/'data'/f'{split}.csv').open('x',encoding='utf-8',newline='') as f:
            w=csv.writer(f);w.writerow(['id','sequence','label'])
            for r in rr:w.writerow([r['sequence_id'],r['sequence'],int(r['class_label']=='ACP')])
    cfg=dict(source_sha256=hashes,manifest_sha256=sha(DATA),counts=counts,
        initialization='Fresh GPT2; no original learned weights or old AMP/UniProt data are loaded.',
        base_training_pool='All 3314 training sequences as unlabeled protein language-model data.',
        prompt_training_pool='Same 1657 ACP + 1657 nonACP, with class labels; fixed validation only.',
        GPT2=dict(n_layer=12,n_embd=768,n_head=8,n_positions=62,vocab_size=25),
        changes=['Fixed published dataset partitions, no internal random resplit.',
        'train() restored each epoch; real validation early stopping and best/last checkpoints.',
        'Position capacity 50 -> 62 to retain 50 residues + CLS/SEP + 10 prompt positions; no sequence truncation.',
        'Two class-specific native SoftEmbedding banks replace the ineffective shared bank.',
        'Ten dummy prefix tokens prevent removal of nine sequence tokens.',
        'Classification CE uses both labels; class 0 is not a padding class.',
        'Validation uses the same class-conditioned prompt objective as training.',
        'Same character tokenizer during training and generation; proper special-token decoding.',
        'This is an explicitly corrected ACP adaptation, not an unmodified official reproduction.'],
        stages='GPT -> contrastive soft prompt -> direct prompt sampling. Distillation is a separate optional student and not implemented here.')
    dump(WORK/'preparation.json',cfg)
    print(json.dumps(cfg,ensure_ascii=False,indent=2),flush=True)

def imports():
    import torch
    sys.path.insert(0,str(WORK/'source_snapshot'))
    from train_AMP_GPT import SimpleTokenizer,calculate_loss_and_accuracy
    from soft_prompt_embedding import SoftEmbedding
    from transformers import GPT2LMHeadModel,GPT2Config,get_scheduler
    tok=SimpleTokenizer(WORK/'source_snapshot/voc/vocab.txt')
    assert len(tok)==25 and tok.pad_token_id==0 and tok.cls_token_id==2 and tok.sep_token_id==3
    return torch,tok,SoftEmbedding,GPT2LMHeadModel,GPT2Config,get_scheduler,calculate_loss_and_accuracy

def verify():
    cfg=json.loads((WORK/'preparation.json').read_text(encoding='utf-8'))
    for name,h in cfg['source_sha256'].items():assert sha(WORK/'source_snapshot'/name)==h
    assert sha(WORK/'data/manifest.csv')==cfg['manifest_sha256']
    return cfg

def seed(n):
    import torch
    random.seed(n);np.random.seed(n);torch.manual_seed(n);torch.cuda.manual_seed_all(n)

def model_and_banks(stage,config,torch,GPT,Soft):
    model=GPT(config)
    banks=None
    if stage=='prompt':
        for p in model.parameters():p.requires_grad=False
        banks=torch.nn.ModuleList([Soft(model.get_input_embeddings(),n_tokens=10,initialize_from_vocab=False) for _ in range(2)])
        for bank in banks:bank.learned_embedding.requires_grad=True
    return model,banks

def collate(rows,tok,torch):
    ids=[tok.encode(r['sequence']) for r in rows];length=max(map(len,ids))
    return torch.tensor([s+[0]*(length-len(s)) for s in ids]),torch.tensor([int(r['label']) for r in rows])

def objective(model,banks,x,y,torch,tok,native_loss):
    mask=x.ne(tok.pad_token_id)
    if banks is None:
        out=model(input_ids=x,attention_mask=mask,use_cache=False)
        loss,acc=native_loss(out,x,x.device,tok.pad_token_id)
        return loss,int(mask[:,1:].sum())
    n=10;targets=x[:,1:];valid=targets.ne(0)
    padded=torch.cat([torch.zeros(x.shape[0],n,dtype=x.dtype,device=x.device),x],1)
    att=torch.cat([torch.ones(x.shape[0],n,dtype=mask.dtype,device=x.device),mask],1)
    means=[]
    for bank in banks:
        out=model(inputs_embeds=bank(padded),attention_mask=att,use_cache=False)
        logits=out.logits[:,n:-1,:]
        losses=torch.nn.functional.cross_entropy(logits.transpose(1,2),targets,ignore_index=0,reduction='none')
        means.append(losses.sum(1)/valid.sum(1))
    nll=torch.stack(means,1)
    generative=nll.gather(1,y[:,None]).mean()
    contrast=torch.nn.functional.cross_entropy(-nll,y)
    return .9*generative+.1*contrast,len(x)

def state_rng(torch):
    return dict(py=random.getstate(),np=np.random.get_state(),cpu=torch.get_rng_state(),cuda=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [])

def restore_rng(r,torch):
    random.setstate(r['py']);np.random.set_state(r['np']);torch.set_rng_state(r['cpu'].cpu())
    if torch.cuda.is_available():torch.cuda.set_rng_state_all([v.cpu() for v in r['cuda']])

def save_checkpoint(p,state,torch):
    temp=p.with_suffix('.tmp');torch.save(state,temp);os.replace(temp,p)

def train(a,stage):
    cfg=verify();torch,tok,Soft,GPT,Config,scheduler,native_loss=imports()
    if a.device.startswith('cuda') and not torch.cuda.is_available():raise RuntimeError('CUDA unavailable')
    seed(a.seed);out=WORK/stage;out.mkdir(exist_ok=True)
    if (out/'complete.json').exists():raise RuntimeError('Stage already completed; preserved, not overwritten.')
    if (out/'last.pt').exists() and not a.resume:raise RuntimeError('Use --resume to continue existing stage')
    backbone=None
    if stage=='prompt':
        assert (WORK/'gpt/complete.json').exists(),'Finish GPT training first'
        backbone=WORK/'gpt/best.pt'
    recipe=dict(stage=stage,epochs=a.epochs,patience=a.patience,batch_size=a.batch_size,seed=a.seed,
                lr=a.lr if a.lr is not None else (5e-3 if stage=='gpt' else 1e-4),
                warmup_steps=1000 if stage=='gpt' else 500,gradient_clip=1.,gen_weight=.9,
                position_capacity=62,backbone_sha256=sha(backbone) if backbone else None,
                manifest_sha256=cfg['manifest_sha256'])
    if (out/'recipe.json').exists():assert json.loads((out/'recipe.json').read_text())==recipe,'Recipe differs'
    else:dump(out/'recipe.json',recipe)
    config=Config(**cfg['GPT2'],n_ctx=62,bos_token_id=2,eos_token_id=3,pad_token_id=0)
    model,banks=model_and_banks(stage,config,torch,GPT,Soft)
    if backbone:model.load_state_dict(torch.load(backbone,map_location='cpu')['model'],strict=True)
    model.to(a.device)
    if banks is not None:banks.to(a.device)
    params=list(model.parameters()) if banks is None else [bank.learned_embedding for bank in banks]
    optimizer=torch.optim.AdamW(params,lr=recipe['lr'])
    train_rows=read(WORK/'data/train.csv');val_rows=read(WORK/'data/validation.csv')
    from functools import partial
    loader=torch.utils.data.DataLoader(train_rows,batch_size=a.batch_size,shuffle=True,num_workers=0,collate_fn=partial(collate,tok=tok,torch=torch))
    val=torch.utils.data.DataLoader(val_rows,batch_size=a.batch_size,shuffle=False,num_workers=0,collate_fn=partial(collate,tok=tok,torch=torch))
    sched=scheduler('linear',optimizer=optimizer,num_warmup_steps=recipe['warmup_steps'],num_training_steps=a.epochs*len(loader))
    start=0;best=float('inf');bad=0
    if a.resume and (out/'last.pt').exists():
        ck=torch.load(out/'last.pt',map_location=a.device)
        model.load_state_dict(ck['model']);optimizer.load_state_dict(ck['optimizer']);sched.load_state_dict(ck['scheduler'])
        if banks is not None:
            for bank,emb in zip(banks,ck['prompts']):bank.learned_embedding.data.copy_(emb)
        start=ck['epoch']+1;best=ck['best'];bad=ck['bad'];restore_rng(ck['rng'],torch);del ck
    print('STAGE',stage,'train',len(train_rows),'validation',len(val_rows),'test never read; max epochs',a.epochs,'lr',recipe['lr'],flush=True)
    epoch=start-1
    for epoch in (range(start,a.epochs) if bad<a.patience else []):
        tic=time.perf_counter();model.train();total=0.;count=0
        for step,(x,y) in enumerate(loader,1):
            x=x.to(a.device);y=y.to(a.device);optimizer.zero_grad(set_to_none=True)
            loss,n=objective(model,banks,x,y,torch,tok,native_loss)
            if not torch.isfinite(loss):raise RuntimeError('Nonfinite training loss; no sample or update silently discarded')
            loss.backward();torch.nn.utils.clip_grad_norm_(params,1.);optimizer.step();sched.step()
            total+=float(loss.detach())*n;count+=n
            if step%10==0:print(stage,epoch+1,step,'/',len(loader),'loss',float(loss.detach()),flush=True)
        model.eval();vt=0.;vn=0
        with torch.no_grad():
            for x,y in val:
                loss,n=objective(model,banks,x.to(a.device),y.to(a.device),torch,tok,native_loss);vt+=float(loss)*n;vn+=n
        value=vt/vn
        if not np.isfinite(value):raise RuntimeError('Nonfinite validation loss')
        improved=value<best-1e-6
        if improved:best=value;bad=0
        else:bad+=1
        state=dict(epoch=epoch,model=model.state_dict(),prompts=[bank.learned_embedding.detach().cpu() for bank in banks] if banks is not None else None,
            optimizer=optimizer.state_dict(),scheduler=sched.state_dict(),rng=state_rng(torch),best=best,bad=bad,recipe=recipe)
        save_checkpoint(out/'last.pt',state,torch)
        if improved:save_checkpoint(out/'best.pt',state,torch)
        record=dict(epoch=epoch+1,train_loss=total/count,validation_loss=value,best_validation=best,bad_epochs=bad,seconds=time.perf_counter()-tic)
        with (out/'metrics.jsonl').open('a',encoding='utf-8') as f:f.write(json.dumps(record)+'\n')
        print(json.dumps(record),flush=True)
    dump(out/'complete.json',dict(epochs_completed=epoch+1,early_stopped=bad>=a.patience,best_validation_loss=best,best_sha256=sha(out/'best.pt'),last_sha256=sha(out/'last.pt')))

def generate(a,stage):
    cfg=verify();torch,tok,Soft,GPT,Config,_,_=imports();seed(a.sample_seed)
    root=WORK/stage;assert (root/'complete.json').exists()
    checkpoint=root/(a.checkpoint+'.pt');ck=torch.load(checkpoint,map_location='cpu')
    config=Config(**cfg['GPT2'],n_ctx=62,bos_token_id=2,eos_token_id=3,pad_token_id=0)
    model,banks=model_and_banks(stage,config,torch,GPT,Soft);model.load_state_dict(ck['model'])
    if banks is not None:
        for bank,emb in zip(banks,ck['prompts']):bank.learned_embedding.data.copy_(emb)
        banks.to(a.device)
    del ck;model.to(a.device).eval()
    out=WORK/'generated'/f'{stage}_{a.checkpoint}_n{a.n}_seed{a.sample_seed}';out.mkdir(parents=True,exist_ok=True)
    plan=dict(stage=stage,n=a.n,sample_seed=a.sample_seed,checkpoint_sha256=sha(checkpoint),temperature=1.,top_k=0,top_p=1.,max_residues=50,
        filtering='None. Duplicates, early special-token stops and sequences shorter than 5 are retained and flagged.',device=a.device)
    if (out/'configuration.json').exists():assert json.loads((out/'configuration.json').read_text())==plan
    else:dump(out/'configuration.json',plan)
    records=[]
    with torch.no_grad():
        for i in range(a.n):
            dest=out/f'{i:05d}.json'
            if dest.exists():
                assert a.resume,'Existing outputs; use --resume';r=json.loads(dest.read_text())
            else:
                seed(a.sample_seed+i);x=torch.tensor([[tok.cls_token_id]],device=a.device);tokens=[];reason='length_cap';tic=time.perf_counter()
                for _ in range(50):
                    if banks is None:logits=model(input_ids=x,use_cache=False).logits[0,-1]
                    else:
                        dummy=torch.zeros(1,10,dtype=x.dtype,device=x.device)
                        logits=model(inputs_embeds=banks[1](torch.cat([dummy,x],1)),use_cache=False).logits[0,-1]
                    token=int(torch.multinomial(torch.softmax(logits,dim=-1),1));char=tok.id_to_token[token]
                    if char not in AA:reason=char;break
                    tokens.append(char);x=torch.cat([x,torch.tensor([[token]],device=a.device)],1)
                seq=''.join(tokens);r=dict(index=i+1,sequence=seq,length=len(seq),valid_5_50=5<=len(seq)<=50,stop_reason=reason,seed=a.sample_seed+i,seconds=time.perf_counter()-tic);dump(dest,r)
            records.append(r)
            if (i+1)%10==0:print(stage,i+1,'/',a.n,flush=True)
    with (out/'all_candidates.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(records[0]));w.writeheader();w.writerows(records)
    fasta=''.join(f">AMP_Designer_{stage}_{r['index']}\n{r['sequence']}\n" for r in records)
    (out/'AMP_Designer_candidates.fasta').write_text(fasta,encoding='utf-8')
    dump(out/'complete.json',dict(n=a.n,unique=len({r['sequence'] for r in records}),valid_5_50=sum(r['valid_5_50'] for r in records),empty=sum(not r['sequence'] for r in records),checkpoint_sha256=sha(checkpoint)))
    print('GENERATED',out,flush=True)

def check():
    cfg=verify();torch,tok,Soft,GPT,Config,_,loss=imports()
    # CPU-only tiny-model smoke; never allocates a full model on the busy GPU.
    seed(2025);model,banks=model_and_banks('prompt',Config(vocab_size=25,n_positions=62,n_ctx=62,n_embd=16,n_layer=1,n_head=2),torch,GPT,Soft)
    x,y=collate([dict(sequence='ACDEFG',label=0),dict(sequence='KKLLAA',label=1)],tok,torch)
    value,_=objective(model,banks,x,y,torch,tok,loss);value.backward()
    grads=[float(bank.learned_embedding.grad.norm()) for bank in banks]
    assert all(np.isfinite(grads)) and min(grads)>0
    model.eval();dummy=torch.cat([torch.zeros(2,10,dtype=torch.long),x],1)
    assert torch.equal(banks[0](dummy)[:,10:],model.get_input_embeddings()(x))
    with torch.no_grad():
        dif=float((banks[0](dummy)[:,:10]-banks[1](dummy)[:,:10]).abs().max());assert dif>0
        full=torch.tensor([tok.encode('A'*50)]);assert full.shape[1]==52
        embedded=banks[1](torch.cat([torch.zeros(1,10,dtype=torch.long),full],1))
        assert model(inputs_embeds=embedded).logits.shape[1]==62
    dump(WORK/'smoke_check.json',dict(torch=torch.__version__,cuda_available=torch.cuda.is_available(),both_class_prompt_gradients=grads,
        no_residue_truncation=True,max_residue_50_forward_pass=True,full_model_training_started=False))
    print('PASS: fixed splits, vocabulary, both-class gradients, prefix alignment and 50-residue context; no training started.',flush=True)

def main():
    for stream in [sys.stdout,sys.stderr]:
        if hasattr(stream,'reconfigure'):stream.reconfigure(encoding='utf-8',errors='backslashreplace')
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--stage',required=True,choices=['prepare','check','train-gpt','train-prompt','generate-gpt','generate-prompt'])
    p.add_argument('--epochs',type=int,default=200);p.add_argument('--patience',type=int,default=20);p.add_argument('--batch-size',type=int,default=32)
    p.add_argument('--seed',type=int,default=2025);p.add_argument('--lr',type=float);p.add_argument('--resume',action='store_true')
    p.add_argument('--n',type=int,default=1000);p.add_argument('--sample-seed',type=int,default=2026);p.add_argument('--checkpoint',choices=['best','last'],default='best')
    p.add_argument('--device',default='cuda:0');a=p.parse_args()
    assert min(a.epochs,a.patience,a.batch_size,a.n)>0
    if a.stage=='prepare':prepare()
    elif a.stage=='check':check()
    elif a.stage.startswith('train-'):train(a,a.stage.split('-')[1])
    else:generate(a,a.stage.split('-')[1])

if __name__=='__main__':main()
