"""Original PGD-Diff recipe, independent seed2025 initialization,150 completed epochs.

Copies original run01 input files byte-for-byte, not AB45 coordinates. Reuses
the original training function, online ESMC provider, optimizer and loss.
"""

# Resolve imports and project paths independently of this entry point location.
import sys as _pgd_sys
from pathlib import Path as _PgdPath
_pgd_base = next(p for p in _PgdPath(__file__).resolve().parents if (p / "util" / "_project_layout.py").is_file())
_pgd_sys.path.insert(0, str(_pgd_base))
from util._project_layout import ROOT as _PGD_ROOT, script_path as _pgd_script_path
from pathlib import Path
import json,shutil,sys,os,time
import original_flow_common_PGD150 as original

BASE=_PGD_ROOT
SOURCE=BASE/'data/04_benchmark/PGD_reference'
RUN='repeat_seed2025_epoch150'

def exact_prepare(a,w):
    assert a.seed==2025 and a.epochs==150 and a.batch_size==32
    assert a.max_length==50 and a.esmc_policy=='online' and a.esmc_json is None
    assert a.run_name==RUN and a.model=='PGD_Diff'
    source_config=json.loads((SOURCE/'configuration.json').read_text(encoding='utf-8'))
    assert source_config['seed']==2025 and source_config['epochs']==200
    config=dict(source_config);config['seed']=2025;config['epochs']=150
    for name,h in json.loads((SOURCE/'original_source_hashes.json').read_text(encoding='utf-8')).items():
        assert original.sha(Path(name))==h,'Native code changed: '+name
    if not (w/'configuration.json').exists():
        w.mkdir(parents=True,exist_ok=True)
        for folder in ['data','data_processing']:shutil.copytree(SOURCE/folder,w/folder)
        for name in ['data_manifest.csv','original_source_hashes.json']:shutil.copy2(SOURCE/name,w/name)
        for folder in ['weights','generated','scripts','logs']:(w/folder).mkdir(exist_ok=True)
        original.dump(w/'configuration.json',config)
    else:assert json.loads((w/'configuration.json').read_text(encoding='utf-8'))==config
    hashes={}
    for folder in ['data','data_processing']:
        for p in (SOURCE/folder).rglob('*'):
            if p.is_file():
                dest=w/p.relative_to(SOURCE);h=original.sha(p)
                assert original.sha(dest)==h,'Input changed: '+str(dest)
                hashes[p.relative_to(SOURCE).as_posix()]=h
    assert original.sha(SOURCE/'data_manifest.csv')==original.sha(w/'data_manifest.csv')
    report=dict(reference_run=str(SOURCE),changed_training_setting={'epochs':[200,150]},
        input_files_sha256=hashes,all_inputs_byte_identical=True,AB45_coordinates_used=False,
        epochs=150,early_stopping=False,initialization='Fresh native model; no trained checkpoint inherited',
        training_function='Unmodified original_flow_common.diffusion',
        training_script_sha256=original.sha(_pgd_script_path('original_flow_common_PGD150.py')),
        ESMC='Same online provider as reference run; no new disk-cache adapter',
        checkpoint_policy='Native training-loss best plus last; use epoch150 last for fixed-budget comparison')
    report['periodic_checkpoint_interval']=10
    report['training_seed']=2025
    report['helper_adaptation']='Only waive unrelated multiples-of20 argument restriction for PGD_Diff; diffusion function AST identical to original.'
    for name in [Path(__file__).name,'original_flow_common_PGD150.py']:
        shutil.copy2(_pgd_script_path(name),w/'scripts'/name)
    original.dump(w/'repeat_provenance.json',report)
    print('Verified exact original inputs; training seed2025,150 epochs; identical data and remaining training settings.',flush=True)
    return original.read(w/'data_manifest.csv')

def main():
    os.environ['PYTHONUTF8']='1'
    for stream in [sys.stdout,sys.stderr]:
        if hasattr(stream,'reconfigure'):stream.reconfigure(encoding='utf-8',errors='backslashreplace')
    if '--epochs' not in sys.argv:sys.argv.extend(['--epochs','150'])
    if '--seed' not in sys.argv:sys.argv.extend(['--seed','2025'])
    if '--run-name' not in sys.argv:sys.argv.extend(['--run-name',RUN])
    original.prepare=exact_prepare
    # Additional periodic checkpoints; native optimizer/loss/trainer settings retained.
    import pytorch_lightning as pl
    from pytorch_lightning.callbacks import ModelCheckpoint
    class EveryTen(ModelCheckpoint):
        def _monitor_candidates(self,trainer):
            values=super()._monitor_candidates(trainer);values['epoch']=values['epoch']+1;return values
    native_trainer=pl.Trainer
    def periodic_trainer(*args,**kwargs):
        out=BASE/'data/runs/generators/original_flow_epoch200'/RUN/'PGD_Diff'
        callbacks=list(kwargs.get('callbacks',[]))
        callbacks.append(EveryTen(dirpath=str(out/'weights/every10'),filename='epoch{epoch:03d}',auto_insert_metric_name=False,monitor=None,save_top_k=-1,save_last=False,save_weights_only=False,every_n_epochs=10,save_on_train_epoch_end=True))
        kwargs['callbacks']=callbacks
        return native_trainer(*args,**kwargs)
    pl.Trainer=periodic_trainer
    try:original.main('PGD_Diff')
    finally:pl.Trainer=native_trainer
    # Do not leave a misleading 200-epoch completion marker after an interruption.
    w=BASE/'data/runs/generators/original_flow_epoch200'/RUN/'PGD_Diff'
    marker=w/'training_done.json'
    if marker.exists():
        import torch
        ck=torch.load(w/'weights/last.ckpt',map_location='cpu');epoch=int(ck.get('epoch',-1));del ck
        if epoch!=149:
            marker.rename(w/f'training_done_incomplete_{time.time_ns()}.json')
            raise RuntimeError('Training did not reach epoch150; use the same command with --resume')

if __name__=='__main__':main()
