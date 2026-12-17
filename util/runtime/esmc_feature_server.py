"""Offline ESMC worker in the EXISTING esm Python environment.

Only machine-readable replies on stdout. Local weights read-only; no downloads,
no network, no modification to either conda environment. Arrays stay in pipes.
"""

# Resolve imports and project paths independently of this entry point location.
import sys as _pgd_sys
from pathlib import Path as _PgdPath
_pgd_base = next(p for p in _PgdPath(__file__).resolve().parents if (p / "util" / "_project_layout.py").is_file())
_pgd_sys.path.insert(0, str(_pgd_base))
from util._project_layout import ROOT as _PGD_ROOT, script_path as _pgd_script_path
import argparse
import base64
import json
import os
import sys
import time
from contextlib import redirect_stdout

sys.dont_write_bytecode=True
os.environ['HF_HUB_OFFLINE']='1';os.environ['TRANSFORMERS_OFFLINE']='1'


def reply(data):
    sys.stdout.write(json.dumps(data,separators=(',',':'))+'\n');sys.stdout.flush()


def run(args):
    import numpy as np
    import torch
    with redirect_stdout(sys.stderr):
        from esm.models.esmc import ESMC
        from esm.tokenization import get_esmc_model_tokenizers
        torch.set_num_threads(4)
        model=ESMC(d_model=1152,n_heads=18,n_layers=36,tokenizer=get_esmc_model_tokenizers(),use_flash_attn=False)
        state=torch.load(args.weights,map_location='cpu',weights_only=True);model.load_state_dict(state,strict=True);del state
        model.to(device=args.device,dtype=torch.bfloat16 if args.device=='cuda' else torch.float32).eval()
        for p in model.parameters():p.requires_grad_(False)
    reply({'ready':True,'weights':args.weights,'dtype':'bfloat16' if args.device=='cuda' else 'float32','width':1152})
    for line in sys.stdin:
        try:
            request=json.loads(line)
            if request.get('close'):break
            sequences=request['sequences']
            if not sequences or any(not s or not set(s)<=set('ACDEFGHIKLMNPQRSTVWY') for s in sequences):raise ValueError('Canonical nonempty peptide sequences required')
            started=time.monotonic()
            with redirect_stdout(sys.stderr),torch.inference_mode(),torch.autocast(device_type='cuda',dtype=torch.bfloat16,enabled=args.device=='cuda'):
                tokens=model._tokenize(sequences)
                output=model(sequence_tokens=tokens).embeddings.float().cpu().numpy()
            arrays=[]
            for i,s in enumerate(sequences):
                arr=output[i,:len(s)+2] if request.get('include_special') else output[i,1:len(s)+1]
                arr=np.ascontiguousarray(arr,dtype=np.float16)
                arrays.append({'shape':list(arr.shape),'data':base64.b64encode(arr.tobytes()).decode('ascii')})
            reply({'arrays':arrays,'seconds':time.monotonic()-started,
                'residue_slice':'1:L+1 excludes BOS/EOS' if not request.get('include_special') else 'includes BOS and EOS'})
        except Exception as exc:
            import traceback
            traceback.print_exc(file=sys.stderr);reply({'error':repr(exc)})


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--weights',required=True);p.add_argument('--device',default='cuda')
    run(p.parse_args())
