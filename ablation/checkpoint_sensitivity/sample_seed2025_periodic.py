"""Native 200-step sampler with the existing ESMC block replaced by zeros.

Optional reference folder supplies completed FULL-ESMC records; no full-ESMC
model is loaded or recomputed. Original scripts/checkpoints stay unchanged.
"""

# Resolve imports and project paths independently of this entry point location.
import sys as _pgd_sys
from pathlib import Path as _PgdPath
_pgd_base = next(p for p in _PgdPath(__file__).resolve().parents if (p / "util" / "_project_layout.py").is_file())
_pgd_sys.path.insert(0, str(_pgd_base))
from util._project_layout import ROOT as _PGD_ROOT, script_path as _pgd_script_path
from pathlib import Path
import argparse, contextlib, csv, hashlib, json, os, random, time
os.environ.update(USE_TF='0',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1')
import numpy as np
import torch

AA = set('ACDEFGHIKLMNPQRSTVWY')

def sha(p):
    h = hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda: f.read(4194304), b''): h.update(b)
    return h.hexdigest()

def atomic(p, value):
    tmp = p.with_suffix(p.suffix + '.tmp')
    with tmp.open('w') as f:
        json.dump(value, f, indent=2); f.flush(); os.fsync(f.fileno())
    os.replace(tmp, p)

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--epoch',type=int,choices=[100,110,120,130,140,150],required=True)
    p.add_argument('--n', type=int, default=1000)
    p.add_argument('--seed', type=int, default=2026)
    p.add_argument('--threads', type=int, default=1)
    p.add_argument('--reference', help='Existing FULL-ESMC output directory, e.g. generation10000AI')
    p.add_argument('--output', default=None)
    p.add_argument('--resume', action='store_true')
    p.add_argument('--check-only', action='store_true')
    a = p.parse_args()
    assert a.n > 0 and a.threads > 0
    root = _PGD_ROOT/'ablation/checkpoint_sensitivity/runs'
    root.mkdir(parents=True,exist_ok=True)
    a.output=a.output or f'epoch{a.epoch:03d}_n{a.n}_sample{a.seed}AI'
    out = (root / a.output).resolve()
    assert out.parent == root, 'Use a simple new output folder name'
    if out.exists() and not a.resume: raise FileExistsError('Use a new output folder or --resume')
    torch.set_num_threads(a.threads); torch.set_num_interop_threads(1)
    checkpoint = _PGD_ROOT / f'weights/checkpoint_sensitivity/epoch{a.epoch:03d}.ckpt'
    spec=json.loads((_PGD_ROOT/'data/08_candidates/Table3_checkpoint/weights_manifest.json').read_text())[str(a.epoch)]
    assert sha(checkpoint)==spec['sha256']
    cksha = sha(checkpoint)
    with (_PGD_ROOT / 'data/04_benchmark/original_inputs/manifest.csv').open(encoding='utf-8-sig', newline='') as f:
        rows = list(csv.DictReader(f))
    lengths = [int(r['length']) for r in rows if r['split'] == 'train' and r['class_label'] == 'ACP']
    requested = np.random.default_rng(a.seed).choice(lengths, a.n).tolist()
    reference = None; full = []; reference_hashes = {}
    if a.reference:
        reference = (root / a.reference).resolve()
        assert reference != out
        rp = reference / 'configuration.json'
        cfg = json.loads(rp.read_text())
        assert cfg['n'] >= a.n and cfg['seed'] == a.seed and cfg['threads'] == a.threads
        assert cfg['checkpoint_sha256'] == cksha and cfg['diffusion_timesteps'] == 200
        assert cfg['beta_end'] == .01 and cfg['features'].startswith('Full ESMC600M')
        original_lengths = np.random.default_rng(a.seed).choice(lengths, cfg['n']).tolist()
        assert original_lengths[:a.n] == requested
        reference_hashes[str(rp)] = sha(rp)
        for i, length in enumerate(requested):
            src = reference / f'{i+1:05d}AI.json'
            r = json.loads(src.read_text())
            assert r['index'] == i+1 and r['length'] == length
            assert len(r['sequence']) == length and set(r['sequence']) <= AA and r['seconds'] > 0
            full.append(r); reference_hashes[str(src)] = sha(src)
    if a.check_only:
        print('READY',str(checkpoint),cksha,flush=True);return
    project=_PGD_ROOT
    os.chdir(project / 'data/04_benchmark/PGD_reference')
    import sys
    sys.path.insert(0, str(project))
    import util.embed.sequence as features
    calls = [0]
    def zero_esmc(sequence):
        calls[0] += 1
        return np.zeros((len(sequence), 1152), dtype=np.float32)
    features.get_esmc_embedding_from_peptide = zero_esmc
    # Verify the original concatenation order, total width, and ESMC slice.
    order = ['blosum', 'pam', 'hydrophobicity', 'esmc', 'aac', 'aarpc', 'cksapp']
    probe = 'ACDE'
    blocks = [np.asarray(features.get_embedding_form_peptide(probe, et)) for et in order]
    widths = [b.shape[1] for b in blocks]
    offset = sum(widths[:3]); assert widths[3] == 1152
    actual = features.get_bio_embedding_for_sequence(probe)
    expected = np.concatenate(blocks, axis=1)
    if expected.shape[1] < 2052: expected = np.pad(expected, ((0,0),(0,2052-expected.shape[1])))
    expected = expected[:, :2052]
    assert actual.shape == (len(probe), 2052)
    assert np.array_equal(actual, expected) and np.count_nonzero(actual[:, offset:offset+1152]) == 0
    assert offset+1152 <= actual.shape[1]
    out.mkdir(exist_ok=True)
    plan = dict(n=a.n,seed=a.seed,threads=a.threads,checkpoint_sha256=cksha,training_seed=2025,completed_epochs=a.epoch,
                diffusion_timesteps=200,beta_end=.01,temperature=.1,mode='ESMC zero-block sampling ablation',
                feature_order=order,block_widths=widths,ESMC_slice_start=offset,ESMC_slice_stop=offset+1152,
                bio_width=2052,reference=str(reference) if reference else None,
                reference_hashes=reference_hashes,script_sha256=sha(Path(__file__)))
    pp = out / 'configuration.json'
    if pp.exists(): assert json.loads(pp.read_text()) == plan, 'Resume configuration mismatch'
    else: atomic(pp,plan)
    from models.PGD_Diff import PGD_Diff
    import models.PGD_Diff as native
    native.tqdm = lambda x: x
    model = PGD_Diff.load_from_checkpoint(str(checkpoint),map_location='cpu',n_timestep=200,
        beta_schedule='linear',beta_start=1e-7,beta_end=.01,temperature=.1,
        learning_rate_struct=.001,learning_rate_seq=.001,learning_rate_cont=.001,strict=True).eval()
    model.seq_constant_data = model.seq_constant_data.cpu()
    assert model.betas.numel() == 200
    records = []; new = 0; started = time.perf_counter()
    for i, length in enumerate(requested):
        dest = out / f'{i+1:05d}AI.json'
        if dest.exists():
            r=json.loads(dest.read_text()); assert r['index']==i+1 and r['length']==length and r['seed']==a.seed+i
        else:
            seed=a.seed+i; random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
            before_calls=calls[0]; t=time.perf_counter()
            with open(os.devnull,'w',encoding='utf-8') as sink, contextlib.redirect_stdout(sink):
                sequence=model.denoise_seq_sample(n_seq=1,seq_length=[length],fasta_out_statue=False)[0][0]
            elapsed=time.perf_counter()-t
            assert calls[0] > before_calls, 'ESMC override was never called'
            r=dict(index=i+1,length=length,sequence=sequence,seed=seed,seconds=elapsed,
                   zero_ESMC_requests=calls[0]-before_calls,mode='ESMC_zero')
            atomic(dest,r); new+=1
        assert len(r['sequence'])==length and set(r['sequence'])<=AA
        records.append(r); print(json.dumps(r),flush=True)
    def fasta(name,rr):
        content=''.join(f">PGD_{i+1:05d}\n{r['sequence']}\n" for i,r in enumerate(rr))
        path=out/name
        if path.exists(): assert path.read_text()==content
        else:
            with path.open('x') as f:f.write(content)
    fasta(f'PGD_Diff_ESMCzero_{a.n}AI.fasta',records)
    stats=dict(completed=True,n=a.n,unique_zero=len({r['sequence'] for r in records}),
               duplicate_fraction_zero=1-len({r['sequence'] for r in records})/a.n,
               mean_seconds_zero=float(np.mean([r['seconds'] for r in records])),
               seconds_this_session=time.perf_counter()-started,new_sequences_this_session=new,
               zero_ESMC_calls_this_session=calls[0],checkpoint_sha256=cksha,weights_unchanged=sha(checkpoint)==cksha,
               limits=['Sampling ablation under weights trained with ESMC; not a retrained ESMC-free model.',
                       'Full-reference timings are historical, not simultaneous matched-load benchmarks.',
                       'A small paired sample is exploratory; do not select sampler using test outcomes.'])
    if full:
        fasta(f'PGD_Diff_ESMCfull_{a.n}AI.fasta',full)
        pairs=[]
        for i,(f,z) in enumerate(zip(full,records)):
            pairs.append(dict(index=i+1,seed=a.seed+i,length=z['length'],full_sequence=f['sequence'],
                zero_sequence=z['sequence'],full_seconds=f['seconds'],zero_seconds=z['seconds'],
                sequence_changed=int(f['sequence']!=z['sequence'])))
        target=out/'paired_generationAI.csv'
        if not target.exists():
            with target.open('x',newline='') as f:
                w=csv.DictWriter(f,fieldnames=list(pairs[0]));w.writeheader();w.writerows(pairs)
        stats.update(unique_full=len({r['sequence'] for r in full}),
            duplicate_fraction_full=1-len({r['sequence'] for r in full})/a.n,
            mean_seconds_full=float(np.mean([r['seconds'] for r in full])),
            fraction_changed=float(np.mean([r['sequence_changed'] for r in pairs])))
        stats['historical_speedup_ratio']=stats['mean_seconds_full']/stats['mean_seconds_zero']
    assert stats['weights_unchanged']
    atomic(out/'complete.json',stats)
    print(json.dumps(stats,indent=2),flush=True);print('DONE',out,flush=True)

if __name__=='__main__':main()
