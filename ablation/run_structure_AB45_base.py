"""Supplementary paired retraining:45 TRAIN references, all other inputs fixed."""

# Resolve imports and project paths independently of this entry point location.
import sys as _pgd_sys
from pathlib import Path as _PgdPath
_pgd_base = next(p for p in _PgdPath(__file__).resolve().parents if (p / "util" / "_project_layout.py").is_file())
_pgd_sys.path.insert(0, str(_pgd_base))
from util._project_layout import ROOT as _PGD_ROOT, script_path as _pgd_script_path
from pathlib import Path
from contextlib import ExitStack,redirect_stdout
import argparse,json,os,pickle,sys,time,hashlib
import numpy as np
import FigureS4_S5_structure_evidence_common as c

def prepare(seed):
    pairs=c.verify_bundle();replacements=[r for r in pairs if r['split']=='train'];assert len(replacements)==45
    byid={r['final_sequence_id']:r for r in replacements};rows=c.read(c.DATA/'manifest.csv')
    tr=[r for r in rows if r['split']=='train'];assert len(tr)==3314
    assert sum(r['class_label']=='ACP' for r in tr)==1657
    import original_flow_common as original
    with np.load(c.DATA/'coordinatesAI.npz') as old,np.load(c.PAIRS/'coordinatesAI.npz') as new:
        for arm in ['ESMFold','experimental']:
            w=c.AB/f'seed{seed}'/arm
            if w.exists():raise FileExistsError('Prepared arm exists; do not overwrite: '+str(w))
        for arm in ['ESMFold','experimental']:
            w=c.AB/f'seed{seed}'/arm;w.mkdir(parents=True)
            for n in ['data/source/fasta','weightsAI','logs','generated']:(w/n).mkdir(parents=True)
            c.write(w/'data_manifest.csv',rows)
            (w/'data/source/aaindex.csv').write_bytes((original.REPOS['PGD_Diff']/'data/source/aaindex.csv').read_bytes())
            actual=[];changed=[]
            for label in ['ACP','nonACP']:
                subset=[r for r in tr if r['class_label']==label];coords={}
                with (w/'data/source/fasta'/(label+'.fasta')).open('x',encoding='utf-8') as f:
                    for r in subset:
                        sid=r['sequence_id'];ref=byid.get(sid)
                        pos=new[ref['reference_id']+'_'+arm] if ref else old[sid]
                        assert pos.shape==(len(r['sequence']),4,3) and np.isfinite(pos).all()
                        if ref:changed.append(sid)
                        else:assert np.array_equal(pos,old[sid])
                        coords[sid]=np.asarray(pos).copy()
                        f.write('>'+sid+'\n'+r['sequence']+'\n')
                        actual.append(dict(sequence_id=sid,sequence=r['sequence'],class_label=label,intervention=int(ref is not None),reference_id=ref['reference_id'] if ref else '',coordinate_sha256=hashlib.sha256(coords[sid].tobytes()).hexdigest()))
                with (w/'data/source'/(label+'_structure.pickle')).open('xb') as f:pickle.dump(coords,f)
            assert len(changed)==45 and set(changed)==set(byid)
            c.write(w/'coordinate_manifest.csv',actual)
            c.write(w/'replacement45AI.csv',replacements)
            source=original.REPOS['PGD_Diff'];code={str(p):c.sha(p) for p in source.rglob('*.py') if not {'__pycache__','.git'}&set(p.parts)}
            c.dump(w/'configuration.json',dict(seed=seed,arm=arm,model_kwargs=c.KW,train_samples=3314,replaced_samples=45,replaced_ACP=37,replaced_nonACP=8,
                input_manifest_sha256=c.sha(c.DATA/'manifest.csv'),reference_manifest_sha256=c.sha(c.PAIRS/'manifest.csv'),
                initialization='Fresh supervised model; same seed per arm. Frozen online ESMC during training.',checkpoint_policy='Last epoch for fixed-budget comparison; training-loss best checkpoint also retained, not validation-selected.',
                geometry_policy='Two variants of the45 references aligned to original-input frame;3269 remaining train inputs identical. Validation/test never added to training.',
                source_hashes=code,limits=['45 of3314 training samples is1.36%; small aggregate effects are plausible.','Reference chemical/experimental environment equivalence remains incompletely adjudicated.','Supplementary sensitivity experiment, not a general equivalence proof.']))
    print('PREPARED',c.AB/f'seed{seed}',flush=True)

def setup(w,seed):
    import torch
    import original_flow_common as original
    cfg=json.loads((w/'configuration.json').read_text(encoding='utf-8'))
    assert cfg['seed']==seed and cfg['model_kwargs']==c.KW
    for path,h in cfg['source_hashes'].items():assert c.sha(path)==h,'Model source changed: '+path
    for label in ['ACP','nonACP']:
        with (w/'data/source'/(label+'_structure.pickle')).open('rb') as f:coords=pickle.load(f)
        expected={r['sequence_id']:r for r in c.read(w/'coordinate_manifest.csv') if r['class_label']==label}
        assert set(coords)==set(expected)
        for sid,v in coords.items():assert hashlib.sha256(v.tobytes()).hexdigest()==expected[sid]['coordinate_sha256']
    os.environ.update(HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',PYTHONDONTWRITEBYTECODE='1')
    os.chdir(w);sys.path.insert(0,str(original.REPOS['PGD_Diff']))
    assert torch.cuda.is_available(),'Run in local MMCD environment with CUDA'
    c.seed(seed)
    return cfg

def train(a,w):
    import torch,pytorch_lightning as pl
    from pytorch_lightning.callbacks import ModelCheckpoint
    setup(w,a.seed)
    if (w/'training_done.json').exists():
        saved=torch.load(w/'weightsAI/last.ckpt',map_location='cpu')
        saved_epoch=int(saved.get('epoch',-1))
        del saved
        if saved_epoch>=a.epochs-1:
            raise RuntimeError('Checkpoint already reached requested epochs; refusing another fit')
        if not a.resume:
            raise RuntimeError('Incomplete checkpoint with stale completion marker; use --resume')
        backup=w/('training_done_invalidAI_'+str(time.time_ns())+'.json')
        (w/'training_done.json').rename(backup)
        print('Archived stale completion marker:',backup,'; last checkpoint epoch (zero based):',saved_epoch,flush=True)
    if list((w/'weightsAI').glob('*.ckpt')) and not a.resume:raise RuntimeError('Partial weights exist; use --resume')
    recipe=dict(epochs=a.epochs,batch_size=a.batch_size,seed=a.seed,loss='Unmodified native get_loss',optimizer='Unmodified native configure_optimizers',feature_policy='full ESMC')
    rp=w/'training_recipeAI.json'
    if rp.exists():assert json.loads(rp.read_text(encoding='utf-8'))==recipe,'Training recipe changed'
    else:c.dump(rp,recipe)
    with ExitStack() as stack:
        from esmc_feature_client import shared_client
        client=shared_client();stack.callback(client.close)
        import util.embed.sequence as features
        features.get_esmc_embedding_from_peptide=lambda s:np.asarray(client(s),dtype=np.float32)
        from models.PGD_Diff import PGD_Diff
        from modules.data_module.dataModule import pgddiffDataModule
        # Same construction order and original dataset pairing as the current run.
        callback=ModelCheckpoint(dirpath=str(w/'weightsAI'),monitor='total_loss',mode='min',save_top_k=1,save_last=True,
            filename='AB-{epoch:03d}-{total_loss:.5f}',save_on_train_epoch_end=True,every_n_epochs=1)
        dm=pgddiffDataModule(batch_size=a.batch_size);model=PGD_Diff(**c.KW)
        h=hashlib.sha256()
        for key,v in sorted(model.state_dict().items()):h.update(key.encode());h.update(v.detach().cpu().contiguous().numpy().tobytes())
        init=w/'initializationAI.json'
        if init.exists():assert json.loads(init.read_text())['state_sha256']==h.hexdigest()
        else:c.dump(init,dict(seed=a.seed,state_sha256=h.hexdigest(),supervised_checkpoint_loaded=False))
        trainer=pl.Trainer(max_epochs=a.epochs,gpus=1,logger=pl.loggers.CSVLogger(str(w/'logs'),name='native_ABAI'),callbacks=[callback],enable_progress_bar=True)
        trainer.fit(model,dm,ckpt_path=str(w/'weightsAI/last.ckpt') if a.resume else None)
        if trainer.interrupted or trainer.current_epoch<a.epochs:
            c.dump(w/('training_interruptedAI_'+str(time.time_ns())+'.json'),dict(
                requested_epochs=a.epochs,trainer_current_epoch=int(trainer.current_epoch),
                interrupted=bool(trainer.interrupted),completion_marker_written=False))
            raise RuntimeError('Training interrupted or stopped before requested epochs. No completion marker written; use --resume.')
        final_checkpoint=torch.load(w/'weightsAI/last.ckpt',map_location='cpu')
        if int(final_checkpoint.get('epoch',-1))<a.epochs-1:
            raise RuntimeError('Last checkpoint does not reach requested epoch budget; no completion marker written')
        del final_checkpoint
        c.dump(w/'training_done.json',dict(epochs=a.epochs,last=callback.last_model_path,best_training_loss=callback.best_model_path,
            last_sha256=c.sha(w/'weightsAI/last.ckpt'),input_configuration_sha256=c.sha(w/'configuration.json')))
    other=c.AB/f'seed{a.seed}'/('experimental' if a.arm=='ESMFold' else 'ESMFold')/'initializationAI.json'
    if other.exists():assert json.loads(other.read_text())['state_sha256']==h.hexdigest(),'Paired initialization mismatch'
    print('TRAINED',w,flush=True)

def generate(a,w):
    setup(w,a.seed);assert (w/'training_done.json').exists()
    out=w/'generated'/f'{a.esmc_mode}_n{a.n}_seed{a.sample_seed}AI'
    if out.exists() and not a.resume:raise FileExistsError('Generation exists; use --resume')
    out.mkdir(exist_ok=True)
    rows=c.read(w/'data_manifest.csv');lengths=[int(r['length']) for r in rows if r['split']=='train' and r['class_label']=='ACP']
    requested=np.random.default_rng(a.sample_seed).choice(lengths,a.n).tolist();ck=w/'weightsAI/last.ckpt'
    plan=dict(n=a.n,training_seed=a.seed,sample_seed=a.sample_seed,esmc_mode=a.esmc_mode,checkpoint_sha256=c.sha(ck),requested_lengths=requested)
    pf=out/'configuration.json'
    if pf.exists():assert json.loads(pf.read_text())==plan
    else:c.dump(pf,plan)
    sequences=[];times=[]
    with c.native_model(ck,a.esmc_mode) as model,open(os.devnull,'w',encoding='utf-8') as sink:
        for i,length in enumerate(requested):
            path=out/f'{i:05d}AI.json'
            if path.exists():
                r=json.loads(path.read_text());assert a.resume and r['length']==length and r['seed']==a.sample_seed+i
            else:
                c.seed(a.sample_seed+i);tic=time.perf_counter()
                with redirect_stdout(sink):s=model.denoise_seq_sample(n_seq=1,seq_length=[length],fasta_out_statue=False)[0][0]
                assert len(s)==length and set(s)<=set(c.AA)
                r=dict(sequence=s,length=length,seed=a.sample_seed+i,seconds=time.perf_counter()-tic);c.dump(path,r)
            sequences.append(r['sequence']);times.append(r['seconds']);print(a.arm,i+1,'/',a.n,flush=True)
    fasta=out/f'{a.arm}_{a.n}AI.fasta'
    content=''.join(f'>AB_{i+1}\n{s}\n' for i,s in enumerate(sequences))
    if fasta.exists():assert fasta.read_text()==content
    else:fasta.write_text(content,encoding='utf-8')
    c.dump(out/'complete.json',dict(n=len(sequences),unique=len(set(sequences)),mean_seconds=float(np.mean(times)),esmc_mode=a.esmc_mode,checkpoint_sha256=c.sha(ck),fasta_sha256=c.sha(fasta)))
    print('GENERATED',fasta,flush=True)

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--stage',choices=['prepare','train','generate'],required=True)
    p.add_argument('--seed',type=int,default=2025);p.add_argument('--arm',choices=['ESMFold','experimental'])
    p.add_argument('--epochs',type=int,default=200);p.add_argument('--batch-size',type=int,default=32)
    p.add_argument('--n',type=int,default=1000);p.add_argument('--sample-seed',type=int,default=2026)
    p.add_argument('--esmc-mode',choices=['full','zero'],default='zero');p.add_argument('--resume',action='store_true');a=p.parse_args()
    assert a.epochs>0 and a.batch_size>0 and a.n>0
    if a.stage=='prepare':prepare(a.seed);return
    assert a.arm,'Specify --arm ESMFold or --arm experimental'
    w=c.AB/f'seed{a.seed}'/a.arm;assert w.exists(),'Run --stage prepare first'
    os.environ['PGD_ESMC_LOG']=str(w/'logs/ESMC_serviceAI.log')
    if a.stage=='train':train(a,w)
    else:generate(a,w)

if __name__=='__main__':main()
