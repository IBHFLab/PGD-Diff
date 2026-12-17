# -*- coding: utf-8 -*-
"""Isolated adapters to local ORIGINAL methods. No repaired PGD/handwritten GAN losses.

Default200 epochs for every neural stage; no early stopping. All changes to
author entry scripts are saved as  files and unified diffs. Test split reserved.
"""

# Resolve imports and project paths independently of this entry point location.
import sys as _pgd_sys
from pathlib import Path as _PgdPath
_pgd_base = next(p for p in _PgdPath(__file__).resolve().parents if (p / "util" / "_project_layout.py").is_file())
_pgd_sys.path.insert(0, str(_pgd_base))
from util._project_layout import ROOT as _PGD_ROOT, script_path as _pgd_script_path
from pathlib import Path
import argparse,csv,json,os,sys,shutil,pickle,random,runpy,importlib.util,difflib,hashlib
BASE=_PGD_ROOT
DATA=BASE/'data/04_benchmark/original_inputs'
REPOS={'MMCD':Path('D:/jupyter_code/MMCD-main/MMCD-main'),
       'PGD_Diff':BASE,
       'MPOGAN':Path('D:/jupyter_code/MPOGAN-main/MPOGAN-main'),
       'WAE_PSO':Path('D:/jupyter_code/ACPs_generator-main/ACPs_generator-main')}

def read(p):
    with p.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def dump(p,x):p.write_text(json.dumps(x,ensure_ascii=False,indent=2),encoding='utf-8')
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def seed(n):
    import numpy as np,torch
    random.seed(n);np.random.seed(n);torch.manual_seed(n);torch.cuda.manual_seed_all(n)
def module(name,path):
    spec=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(spec);sys.modules[name]=m;spec.loader.exec_module(m);return m
def adapted(repo,work,filename,replacements):
    original=(repo/filename).read_text(encoding='utf-8-sig');text=original
    for old,new in replacements:
        if old not in text:raise RuntimeError(f'Original source differs: {filename}: {old!r}')
        text=text.replace(old,new)
    p=work/'scripts'/(Path(filename).stem+'.py');p.parent.mkdir(exist_ok=True)
    compile(text,str(p),'exec')
    if p.exists() and p.read_text(encoding='utf-8')!=text:raise RuntimeError('Configuration changed; choose a new --run-name')
    p.write_text(text,encoding='utf-8')
    diff=''.join(difflib.unified_diff(original.splitlines(True),text.splitlines(True),fromfile=str(repo/filename),tofile=str(p)))
    p.with_suffix('.diff').write_text(diff,encoding='utf-8')
    return p
def execute(path,argv=()):
    sys.argv=[str(path),*map(str,argv)];runpy.run_path(str(path),run_name='__main__')
def fasta(path,ss,prefix):
    with path.open('x',encoding='utf-8') as f:f.write(''.join(f'>{prefix}_{i+1:05d}\n{s}\n' for i,s in enumerate(ss)))

def prepare(a,work):
    import numpy as np
    rows=read(DATA/'manifest.csv');assert len(rows)==4142
    config=dict(model=a.model,epochs=a.epochs,batch_size_native=a.batch_size,seed=a.seed,n=a.n,
       max_length=a.max_length,split_seed=42,train_ACP=1657,train_nonACP=1657,
       original_model_root=str(REPOS[a.model]),original_neural_losses=True,
       diffusion_timesteps=200,beta_schedule='linear',beta_start=1e-7,
       beta_end=.01 if a.model=='PGD_Diff' else .02,temperature=.1,
       initialization='fresh; only author unsupervised pretrained backbone permitted',
       early_stopping=False,PGD_esmc_policy=a.esmc_policy,
       esmc_json=str(Path(a.esmc_json).resolve()) if a.esmc_json else None,
       toxin=a.toxin,CDHIT_threshold=.6,
       adaptations=['frozen seed42 train/validation data and isolated outputs','native batch32; paired diffusion batches contain32 positive+32negative; not equal FLOPs',
       'generator neural stages200 epochs; original model learning rates and optimizers retained','max output length50 and WAE padded input52; explicit length-range adaptation',
       'MPO activity and WAE lung classifiers retrained for generic ACP, validation field replaces old test field',
       'Windows CD-HIT executable replacement; WAE legacy Biopython matrix import compatibility',
       'MPO optional toxin off by default because assets absent; enabling requires original assets',
       'PGD online ESMC is an explicitly declared input-provider adaptation; original get_loss/denoise_seq_sample remain',
       'MMCD trained from random initialization with200 diffusion timesteps, not1000; PGD remains200',
       'no batched-attention replacement, repaired losses, new posterior, feature normalization or coordinate augmentation'])
    cp=work/'configuration.json'
    if cp.exists():
        if json.loads(cp.read_text(encoding='utf-8'))!=config:raise RuntimeError('Configuration changed. Use a new --run-name.')
        return rows
    work.mkdir(parents=True,exist_ok=True)
    for d in ['weights','generated','scripts','data/source/fasta','data_processing/data','output/wae','output/classifier','output/PSO_samples','models/gen_models','models/AMP_classifier/best_model','data/AMP_classifier_data','logs']:(work/d).mkdir(parents=True,exist_ok=True)
    shutil.copyfile(DATA/'manifest.csv',work/'data_manifest.csv')
    for split in ['train','validation']:
        for label in ['ACP','nonACP']:
            rr=[r for r in rows if r['split']==split and r['class_label']==label]
            fasta(work/'data'/f'{split}_{label}.fasta',[r['sequence'] for r in rr],label)
    tr=[r for r in rows if r['split']=='train'];va=[r for r in rows if r['split']=='validation']
    for split,rr in [('train',tr),('val',va),('test',va)]:
        with (work/'data/AMP_classifier_data'/f'{split}.csv').open('w',newline='',encoding='utf-8') as f:
            w=csv.writer(f);w.writerow(['sequence','amp']);w.writerows((r['sequence'],int(r['class_label']=='ACP')) for r in rr)
    (work/'data_processing/data/train.txt').write_text(''.join(r['sequence']+'\n' for r in tr if r['class_label']=='ACP'),encoding='utf-8')
    dump(work/'data_processing/data/ACPs_generic.json',{'train':[[r['sequence'],int(r['class_label']=='ACP')] for r in tr],
       'test':[[r['sequence'],int(r['class_label']=='ACP')] for r in va]})
    if a.model in ['MMCD','PGD_Diff']:
        repo=REPOS[a.model];shutil.copyfile(repo/'data/source/aaindex.csv',work/'data/source/aaindex.csv')
        archive=np.load(DATA/'coordinates.npz')
        for label,name in [('ACP','AMP' if a.model=='MMCD' else 'ACP'),('nonACP','nonAMP' if a.model=='MMCD' else 'nonACP')]:
            rr=[r for r in tr if r['class_label']==label]
            with (work/'data/source/fasta'/f'{name}.fasta').open('w',encoding='utf-8') as f:f.write(''.join('>'+r['sequence_id']+'\n'+r['sequence']+'\n' for r in rr))
            with (work/'data/source'/f'{name}_structure.pickle').open('wb') as f:pickle.dump({r['sequence_id']:archive[r['sequence_id']] for r in rr},f)
        archive.close()
    shutil.copyfile(work/'data/train_ACP.fasta',work/'data/positive.fasta')
    dump(cp,config)
    files=[p for p in (p for folder in (['models','modules','util','train'] if a.model=='PGD_Diff' else ['.']) for p in (REPOS[a.model]/folder).rglob('*.py')) if not any(x in p.parts for x in ['__pycache__','.git'])]
    dump(work/'original_source_hashes.json',{str(p):sha(p) for p in files})
    return rows

def diffusion(a,w):
    import torch,pytorch_lightning as pl,numpy as np
    from pytorch_lightning.callbacks import ModelCheckpoint
    if a.model=='PGD_Diff':
        import util.embed.sequence as features
        if a.esmc_policy=='online':
            sys.path.insert(0,str(BASE))
            from esmc_feature_client import shared_client
            client=shared_client()
            features.get_esmc_embedding_from_peptide=lambda s:np.asarray(client(s),dtype=np.float32)
        else:
            if not a.esmc_json:raise RuntimeError('Supply --esmc-json for cache policy; no silent zero-ESMC fallback.')
            features.ESMC_EMBEDDINGS=json.loads(Path(a.esmc_json).read_text(encoding='utf-8'))
        from models.PGD_Diff import PGD_Diff as Model
        from modules.data_module.dataModule import pgddiffDataModule as DM
    else:
        from models.mmcd import MMCD as Model
        from modules.data_module.dataModule import MMCDDataModule as DM
    if a.stage in ['train','all','smoke']:
        checkpoint=ModelCheckpoint(dirpath=str(w/'weights'),monitor='total_loss',mode='min',save_top_k=1,save_last=True,
            filename='original-{epoch:03d}-{total_loss:.5f}',save_on_train_epoch_end=True,every_n_epochs=1)
        dm=DM(batch_size=a.batch_size)
        model=Model(**({'n_timestep':200,'beta_schedule':'linear','beta_start':1e-7,'beta_end':.01,
              'temperature':.1,'learning_rate_struct':.001,'learning_rate_seq':.001,'learning_rate_cont':.001} if a.model=='PGD_Diff' else {'n_timestep':200}))
        if a.stage=='smoke':
            model=model.cuda();batch=next(iter(dm.train_dataloader())).to('cuda')
            model.log=lambda *args,**kwargs:None
            optimizer=model.configure_optimizers();optimizer.zero_grad();loss,*_=model.get_loss(batch)
            if not torch.isfinite(loss):raise RuntimeError('Original get_loss nonfinite; no replacement loss will be used.')
            loss.backward();print('Original forward/backward passed:',float(loss));return
        if (w/'training_done.json').exists():print('Training already completed.');return
        if list((w/'weights').glob('*.ckpt')) and not a.resume:raise RuntimeError('Existing partial training: use --resume to continue, or a new --run-name.')
        trainer=pl.Trainer(max_epochs=a.epochs,gpus=1,logger=pl.loggers.CSVLogger(str(w/'logs'),name='originalCSV'),callbacks=[checkpoint],enable_progress_bar=True)
        trainer.fit(model,dm,ckpt_path=str(w/'weights/last.ckpt') if a.resume else None)
        dump(w/'training_done.json',dict(best=checkpoint.best_model_path,last=checkpoint.last_model_path,epochs=a.epochs,diffusion_timesteps=200))
    if a.stage in ['generate','all']:
        meta=json.loads((w/'training_done.json').read_text(encoding='utf-8'))
        ck=meta['best'] if a.checkpoint=='best' else meta['last'];model=Model.load_from_checkpoint(ck,map_location='cuda',**({'n_timestep':200,'beta_schedule':'linear','beta_start':1e-7,'beta_end':.01,'temperature':.1,'learning_rate_struct':.001,'learning_rate_seq':.001,'learning_rate_cont':.001} if a.model=='PGD_Diff' else {'n_timestep':200})).cuda().eval()
        assert model.num_timestep==200 and model.betas.numel()==200, 'Diffusion schedule mismatch'
        model.seq_constant_data=model.seq_constant_data.cuda()
        lengths=[int(r['length']) for r in read(w/'data_manifest.csv') if r['split']=='train' and r['class_label']=='ACP']
        requested=np.random.default_rng(a.seed+1).choice(lengths,size=a.n).tolist();folder=w/'generated/batches';folder.mkdir(exist_ok=True)
        ss=[]
        for i,length in enumerate(requested):
            p=folder/f'{i:05d}.json'
            if p.exists():r=json.loads(p.read_text(encoding='utf-8'));assert r['length']==length
            else:
                seed(a.seed+1+i);chunk,_,_=model.denoise_seq_sample(n_seq=1,seq_length=[length],fasta_out_statue=False)
                r=dict(length=length,sequence=chunk[0]);dump(p,r)
            ss.append(r['sequence']);print('Generated',i+1,'/',a.n,flush=True)
        target=w/'generated'/f'{a.model}_{a.n}.fasta'
        if not target.exists():fasta(target,ss,a.model)
        dump(w/'generation_done.json',dict(n=len(ss),unique=len(set(ss)),checkpoint=ck,sha256=sha(Path(ck)),sampler='original denoise_seq_sample',filtering=False))
    if a.model=='PGD_Diff' and a.esmc_policy=='online':client.close()

def mpo(a,w):
    repo=REPOS[a.model]
    pp=adapted(repo,w,'params.py', [('SEQ_LEN = (0, 25)',f'SEQ_LEN = (0, {a.max_length})'),('BATCH_SIZE = 256',f'BATCH_SIZE = {a.batch_size}')]);module('params',pp)
    model=adapted(repo,w,'models.py', [('"./models/esm2_t6_8M_UR50D"',repr('E:/huggingface/esm2_t6_8M_UR50D'))]);module('models',model)
    import MyUtils
    if a.stage=='smoke':
        import torch
        gen=sys.modules['models'].Generator(3,128,22,a.max_length,'cuda:0').cuda()
        values=read(w/'data_manifest.csv')[:2]
        tokens=torch.tensor([MyUtils.sequence_to_vector(r['sequence']) for r in values],device='cuda')
        inp,target,_=MyUtils.prepare_generator_batch(tokens,device='cuda:0')
        loss=gen.batchNLLLoss(inp,target);loss.backward()
        print('Original MPOGAN NLL/backward passed',float(loss));return
    # Preserve algorithmic helpers; prevent original deletion helpers touching old runs.
    def clean(run_name):
        for base in ['models/gen_models','logs']:
            p=w/base/run_name
            if p.exists():raise FileExistsError('Stage directory exists: '+str(p))
    MyUtils.clean_run_dir=clean
    def create(run_name):
        if not run_name or not run_name.replace('_','').isalnum():raise ValueError(run_name)
        targets=[w/base/run_name for base in ['logs','models/gen_models','data/tmp/run_tmp']]
        if any(p.exists() for p in targets):raise FileExistsError('Stage directory already exists; no deletion: '+run_name)
        for p in targets:
            assert p.resolve().is_relative_to(w.resolve())
            p.mkdir(parents=True)
        return run_name+'/'
    MyUtils.create_run_dir=create
    def cdhit(input_fasta_file,output_fasta_file,similarity=.6):
        import subprocess
        subprocess.run([str(BASE/'CDHIT_tools/cd-hit.exe'),'-i',input_fasta_file,'-o',output_fasta_file,'-c',str(similarity),'-T','4','-n','2','-M','2000'],check=True)
    MyUtils.CD_HIT=cdhit
    stages=['gpre','dpre','adversarial','mpo'] if a.stage in ['train','all'] else [a.stage]
    for stage in stages:
        if stage in ['check','generate','prepare']:continue
        marker=w/(stage+'_done.json')
        if marker.exists():print('Completed stage preserved:',stage);continue
        seed(a.seed)
        if stage=='gpre':
            p=adapted(repo,w,'GeneratorPretraining.py',[('MLE_TRAIN_EPOCHS = 1000',f'MLE_TRAIN_EPOCHS = {a.epochs}'),('BATCH_SIZE = 256',f'BATCH_SIZE = {a.batch_size}'),('torch.manual_seed(2024)',f'torch.manual_seed({a.seed})')]);execute(p,['--run_name','generator_pretraining'])
        elif stage=='dpre':
            p=adapted(repo,w,'DiscriminatorPretraining.py',[('MAX_SEQ_LEN = 25',f'MAX_SEQ_LEN = {a.max_length}'),('EPOCH = 200',f'EPOCH = {a.epochs}'),('BATCH_SIZE = 256',f'BATCH_SIZE = {a.batch_size}'),('np.random.seed(2024)',f'np.random.seed({a.seed})'),("test_file='./data/AMP_classifier_data/test.csv'","test_file='./data/AMP_classifier_data/val.csv'")]);execute(p)
        elif stage=='adversarial':
            p=adapted(repo,w,'AdversarialLearning.py',[('torch.manual_seed(2024)',f'torch.manual_seed({a.seed})')]);execute(p,['--run_name','adversarial_learning','--device','cuda:0','--epoch',a.epochs,'--gen_lr','.00005','--dis_lr','.00005','--adv_d_steps',1,'--adv_d_epochs',5])
        elif stage=='mpo':
            source=repo/'MultiPropertyOptim.py'
            p=adapted(repo,w,source.name,[("'./models/gen_models/adversarial_learning/2000_gen.pth'",repr(f'./models/gen_models/adversarial_learning/{a.epochs}_gen.pth')),('torch.manual_seed(2024)',f'torch.manual_seed({a.seed})')]);execute(p,['--run_name','MPOGAN','--epoch',a.epochs,'--device','cuda:0','--dataset_max_size',1000,'--gen_lr','.00005','--dis_lr','.00005','--ur','.25','--ugr','.7','--with_toxin',a.toxin,'--with_cdhit',1,'--amp_threshold','.8','--toxin_threshold','.7','--cdhit_threshold','.6'])
        else:raise ValueError('Unknown MPOGAN stage: '+stage)
        dump(marker,dict(completed=True,epochs=a.epochs,diffusion_timesteps=200))
    if a.stage in ['generate','all']:
        ss=MyUtils.generate_seqs('MPOGAN',f'{a.epochs}_gen.pth',a.n,device='cuda:0',max_seq_len=a.max_length)
        fasta(w/'generated'/f'MPOGAN_{a.n}.fasta',ss,'MPOGAN')
        dump(w/'generation_done.json',dict(n=len(ss),unique=len(set(ss)),sampler='original MyUtils.generate_seqs',filtering=False))

def wae(a,w):
    repo=REPOS[a.model]
    if a.stage=='smoke':
        import torch,numpy as np
        from models.model_VAE import RNN_VAE
        from params import paramters
        from models import losses
        from data_processing.utils import prepare_dataset
        model=RNN_VAE(vocab_size=24,max_seq_len=a.max_length,device='cuda:0',**paramters.model).cuda()
        rows=read(w/'data_manifest.csv')[:2]
        x=torch.from_numpy(prepare_dataset(np.array([r['sequence'] for r in rows]),a.max_length+2)).cuda()
        (mu,lv),(z,c),logits=model(x)
        loss=losses.recon_dec(x,logits)+losses.wae_mmd_gaussianprior(z,method='rf',sigma=7)+.001*losses.kl_gaussian_sharedmu(mu,lv)
        loss.backward();print('Original WAE loss/backward passed',float(loss));return
    stages=['wae','classifier','pso','properties'] if a.stage in ['train','all'] else [a.stage]
    for stage in stages:
        if stage in ['check','prepare','generate']:continue
        marker=w/(stage+'_done.json')
        if marker.exists():print('Completed stage preserved:',stage);continue
        seed(a.seed)
        if stage=='wae':
            p=adapted(repo,w,'1_train_wae.py',[('epochs = 100',f'epochs = {a.epochs}'),('batch_size = 32',f'batch_size = {a.batch_size}'),("train.txt', 35)",f"train.txt', {a.max_length+2})"),('max_seq_len=25',f'max_seq_len={a.max_length}')]);execute(p)
        elif stage=='classifier':
            p=adapted(repo,w,'2_train_classifier.py',[('ACPs_lung_cancer.json','ACPs_generic.json'),("data['train'], 35)",f"data['train'], {a.max_length+2})"),("data['test'], 35)",f"data['test'], {a.max_length+2})"),('batch_size=32',f'batch_size={a.batch_size}'),('num_workers=1','num_workers=0'),('model_epoch_80.pt',f'model_epoch_{a.epochs}.pt'),('range(1, 100+1)',f'range(1, {a.epochs}+1)')]);execute(p)
        elif stage=='pso':
            p=adapted(repo,w,'3_PSO.py',[("train.txt', 35)",f"train.txt', {a.max_length+2})"),('max_seq_len=20',f'max_seq_len={a.max_length}'),('model_epoch_80.pt',f'model_epoch_{a.epochs}.pt'),('classifier_lung.tar',f'classifier_lung_{a.epochs}.tar'),('prepare_dataset(np.array(one), 35)',f'prepare_dataset(np.array(one), {a.max_length+2})')]);execute(p)
        elif stage=='properties':
            matrix_code="from types import SimpleNamespace\nfrom Bio.Align import substitution_matrices\n_b62 = substitution_matrices.load('BLOSUM62')\nmatlist = SimpleNamespace(blosum62={(x,y):float(_b62[x,y]) for i,x in enumerate(_b62.alphabet) for j,y in enumerate(_b62.alphabet) if i>=j})"
            p=adapted(repo,w,'peptide_evals.py',[('from Bio.SubsMat import MatrixInfo as matlist',matrix_code)]);module('peptide_evals',p)
            p=adapted(repo,w,'4_cal_pep_properties.py',[]);execute(p)
        else:raise ValueError('Unknown WAE stage: '+stage)
        dump(marker,dict(completed=True,epochs=a.epochs if stage in ['wae','classifier'] else None))
    if a.stage in ['generate','all']:
        raw=json.loads((w/'output/PSO_samples/output.json').read_text());fasta(w/'generated/WAE_PSO_native_PSO_all.fasta',raw,'WAE_PSO_raw')
        rr=read(w/'output/PSO_samples/clustered_ACPs.csv');ss=[r[' Sequences'] for r in rr]
        fasta(w/'generated/WAE_PSO_native_final_all.fasta',ss,'WAE_PSO_final')
        chosen=ss[:a.n];fasta(w/'generated'/f'WAE_PSO_first_{len(chosen)}.fasta',chosen,'WAE_PSO')
        dump(w/'generation_done.json',dict(native_PSO=len(raw),native_final=len(ss),requested=a.n,exported=len(chosen),
             quota_met=len(chosen)==a.n,rule='Original PSO dedup and step4 clustering retained; no duplication or extra swarms to force quota. Selection is native output order, not activity-score sorting.'))
        print('WAE native final:',len(ss),'exported:',len(chosen),'; quota not padded.')

def main(model):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage',default='check',choices=['check','prepare','smoke','train','generate','all','gpre','dpre','adversarial','mpo','wae','classifier','pso','properties'])
    parser.add_argument('--epochs',type=int,default=200);parser.add_argument('--batch-size',type=int,default=32)
    parser.add_argument('--seed',type=int,default=2025);parser.add_argument('--n',type=int,default=1000)
    parser.add_argument('--max-length',type=int,default=50);parser.add_argument('--run-name',default='general' if model=='PGD_Diff' else 'run01')
    parser.add_argument('--esmc-policy',choices=['online','cache'],default='online');parser.add_argument('--esmc-json')
    parser.add_argument('--output',type=str,default=None,help='Optional output root directory; default data/runs/generators/original_flow_diffusion200')
    parser.add_argument('--toxin',type=int,choices=[0,1],default=0);parser.add_argument('--checkpoint',choices=['best','last'],default='best')
    parser.add_argument('--resume',action='store_true');a=parser.parse_args();a.model=model
    if a.esmc_json:a.esmc_json=str(Path(a.esmc_json).resolve())
    if not a.run_name.replace('_','').replace('-','').isalnum():raise ValueError('Use an alphanumeric --run-name.')
    if a.epochs%20 or (model=='MPOGAN' and a.epochs%100):raise ValueError('Epoch count must be a multiple of20 for original saved-stage checkpoint names.')
    w=(Path(a.output).resolve() if a.output else BASE/'data/runs/generators/original_flow_diffusion200')/a.run_name/model
    prepare(a,w);print('ISOLATED OUTPUT:',w,flush=True)
    if a.stage in ['check','prepare']:
        print('Data/config prepared; no training started. Original function execution still requires --smoke or training.');return
    os.environ.update(PYTHONUTF8='1',PYTHONDONTWRITEBYTECODE='1',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1')
    sys.dont_write_bytecode=True;os.chdir(w);sys.path.insert(0,str(REPOS[model]));seed(a.seed)
    os.environ['PGD_ESMC_LOG']=str(w/'logs/ESMC_service.log')
    import torch
    if not torch.cuda.is_available():raise RuntimeError('CUDA GPU required by original local models.')
    if model in ['MMCD','PGD_Diff']:diffusion(a,w)
    elif model=='MPOGAN':mpo(a,w)
    else:wae(a,w)
    print('DONE:',model,a.stage,flush=True)
