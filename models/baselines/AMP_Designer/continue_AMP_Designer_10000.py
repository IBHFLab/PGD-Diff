"""Wait for this run's Prompt training, then generate exactly 10,000 candidates."""

# Resolve imports and project paths independently of this entry point location.
import sys as _pgd_sys
from pathlib import Path as _PgdPath
_pgd_base = next(p for p in _PgdPath(__file__).resolve().parents if (p / "util" / "_project_layout.py").is_file())
_pgd_sys.path.insert(0, str(_pgd_base))
from util._project_layout import ROOT as _PGD_ROOT, script_path as _pgd_script_path
from pathlib import Path
import hashlib,json,os,subprocess,sys,time
import psutil
BASE=_PGD_ROOT
ROOT=BASE/'AMP_Designer_retrainingAI/run01/prompt'

def training_processes():
    result=[]
    for p in psutil.process_iter(['pid','name','cmdline']):
        try:
            cmd=p.info['cmdline'] or []
            direct=any(Path(x).name.lower()=='train_prompt_contrast.py' for x in cmd)
            unified=any(Path(x).name.lower()=='run_amp_designer.py' for x in cmd) and '--stage' in cmd and cmd[cmd.index('--stage')+1]=='train-prompt'
            if p.pid!=os.getpid() and (direct or unified):result.append(p)
        except (psutil.Error,IndexError):continue
    return result

def main():
    marker=ROOT/'complete.json'
    running=training_processes()
    if not marker.exists() and not running:
        raise SystemExit('No matching training process or completion marker found; generation not started.')
    print('Waiting for Prompt training to finish; generation target: 10000.',flush=True)
    while training_processes():time.sleep(5)
    if not marker.exists():raise SystemExit('Training exited without a completion marker; generation not started. Check training log.')
    meta=json.loads(marker.read_text(encoding='utf-8'))
    weight=ROOT/'bestAI.pt'
    h=hashlib.sha256()
    with weight.open('rb') as f:
        for block in iter(lambda:f.read(4194304),b''):h.update(block)
    if h.hexdigest()!=meta['best_sha256']:raise SystemExit('Best-checkpoint checksum mismatch; generation not started.')
    command=[sys.executable,'-u',str(_pgd_script_path('prompt_model_generator.py')),'--n','10000','--sample-seed','2026','--checkpoint','best','--resume']
    print('Training complete. Starting 10000-candidate generation.',flush=True)
    subprocess.run(command,cwd=BASE,check=True)
if __name__=='__main__':main()
