"""Parent-side offline ESMC service bridge; no fallback to zero or target cache."""

# Resolve imports and project paths independently of this entry point location.
import sys as _pgd_sys
from pathlib import Path as _PgdPath
_pgd_base = next(p for p in _PgdPath(__file__).resolve().parents if (p / "util" / "_project_layout.py").is_file())
_pgd_sys.path.insert(0, str(_pgd_base))
from util._project_layout import ROOT as _PGD_ROOT, script_path as _pgd_script_path
import atexit
import base64
import json
import os
from pathlib import Path
import subprocess
from collections import OrderedDict
import numpy as np

DEFAULT_PYTHON='D:/anaconda/envs/esm/python.exe'
DEFAULT_WEIGHTS='E:/huggingface/hub/hub/models--EvolutionaryScale--esmc-600m-2024-12/snapshots/e4d83bc7e10fd55c92e598e545f4a76bf04a6e5c/data/weights/esmc_600m_2024_12_v0.pth'
_CLIENT=None


class ESMCFeatureClient:
    def __init__(self,python=DEFAULT_PYTHON,weights=DEFAULT_WEIGHTS,device='cuda',log=None,max_cache=2048):
        base=_PGD_ROOT
        self.log=open(log or os.environ.get('PGD_ESMC_LOG',str(base/'ESMC_serviceAI.log')),'a',encoding='utf-8')
        command=[python,'-u',str(_pgd_script_path('esmc_feature_server.py')),'--weights',weights,'--device',device]
        env=dict(os.environ);env['PYTHONIOENCODING']='utf-8';env['PYTHONDONTWRITEBYTECODE']='1'
        self.process=subprocess.Popen(command,stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=self.log,text=True,encoding='utf-8',
            bufsize=1,env=env,creationflags=subprocess.CREATE_NO_WINDOW if os.name=='nt' else 0)
        self.ready=self._read();self.cache=OrderedDict();self.max_cache=max_cache;self.requests=0;self.sequences=0;self.server_seconds=0.
        if not self.ready.get('ready'):raise RuntimeError(self.ready)
        atexit.register(self.close)

    def _read(self):
        line=self.process.stdout.readline()
        if not line:raise RuntimeError('ESMC worker exited; inspect its local log')
        value=json.loads(line)
        if 'error' in value:raise RuntimeError(value['error'])
        return value

    def request(self,sequences,include_special=False):
        if self.process.poll() is not None:raise RuntimeError('ESMC process no longer running')
        self.process.stdin.write(json.dumps({'sequences':sequences,'include_special':include_special})+'\n');self.process.stdin.flush()
        data=self._read();self.requests+=1;self.sequences+=len(sequences);self.server_seconds+=data['seconds']
        return [np.frombuffer(base64.b64decode(a['data']),dtype=np.float16).reshape(a['shape']).astype(np.float32) for a in data['arrays']]

    def prefetch(self,sequences):
        missing=list(dict.fromkeys(s for s in sequences if s not in self.cache))
        for start in range(0,len(missing),64):
            chunk=missing[start:start+64]
            for s,x in zip(chunk,self.request(chunk)):
                if x.shape!=(len(s),1152) or not np.isfinite(x).all():raise ValueError('Bad ESMC residue embeddings')
                self.cache[s]=x
        # Never evict entries in the just-prefetched batch.
        protected=set(sequences)
        while len(self.cache)>self.max_cache:
            key=next(iter(self.cache))
            if key in protected:self.cache.move_to_end(key)
            else:self.cache.popitem(last=False)

    def __call__(self,sequence):
        self.prefetch([sequence]);self.cache.move_to_end(sequence);return self.cache[sequence]

    def statistics(self):return {'requests':self.requests,'sequences_computed':self.sequences,'server_compute_seconds':self.server_seconds,'ready':self.ready}

    def close(self):
        if getattr(self,'process',None) is not None and self.process.poll() is None:
            try:self.process.stdin.write('{"close":true}\n');self.process.stdin.flush();self.process.wait(timeout=10)
            except Exception:self.process.terminate()
        if getattr(self,'log',None) is not None and not self.log.closed:self.log.close()


def shared_client():
    global _CLIENT
    if _CLIENT is None:_CLIENT=ESMCFeatureClient(python=os.getenv("PGD_ESMC_PYTHON",DEFAULT_PYTHON),weights=os.getenv("PGD_ESMC_WEIGHTS",DEFAULT_WEIGHTS))
    return _CLIENT
