#!/usr/bin/env python
"""
组织条件肽段生成脚本
加载冻结的通用 PGD-Diff 骨干 (weights/generators/PGD-Diff.ckpt) 与
联合训练的 K/V prefix + terminal residual MLP 权重 (weights/conditional/Prefix_MLP.pt)，
按组织标签进行条件扩散采样。

默认 paired 模式与 train/run_prefix_MLP.py 的采样逻辑一致：
每个长度同时生成所有选定组织（batch 内共享长度），速度快且可复现。
也支持 --mode per-tissue 为每个组织独立采样长度并单独生成。
"""

# Resolve imports and project paths independently of this entry point location.
import sys as _pgd_sys
from pathlib import Path as _PgdPath
_pgd_base = next(p for p in _PgdPath(__file__).resolve().parents if (p / "util" / "_project_layout.py").is_file())
_pgd_sys.path.insert(0, str(_pgd_base))
from util._project_layout import ROOT as _PGD_ROOT, script_path as _pgd_script_path
import os
import sys
import json
import csv
import time
import hashlib
import argparse
import contextlib
from functools import lru_cache
from pathlib import Path

os.environ.setdefault('USE_TF', '0')
os.environ.setdefault('HF_HUB_OFFLINE', '1')
os.environ.setdefault('TRANSFORMERS_OFFLINE', '1')
os.environ.setdefault('PYTHONDONTWRITEBYTECODE', '1')
try:
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')
    sys.stderr.reconfigure(encoding='utf-8', errors='replace')
except Exception:
    pass

ROOT = Path(_PGD_ROOT)
RUNTIME = ROOT / 'data/06_tissue/mlp_runtime/runtime'
DATA = ROOT / 'data/06_tissue/mlp_reference'
TISSUES = ['blood', 'brain', 'breast', 'cervix', 'liver', 'lung', 'prostate', 'skin']
TISSUE_TO_IDX = {t: i for i, t in enumerate(TISSUES)}

DEFAULT_BACKBONE = ROOT / 'weights/generators/PGD-Diff.ckpt'
DEFAULT_CHECKPOINT = ROOT / 'weights/conditional/Prefix_MLP.pt'
DEFAULT_OUTPUT = ROOT / 'data/output/conditional_peptides'

if not RUNTIME.is_dir():
    raise FileNotFoundError(f'Missing runtime snapshot: {RUNTIME}')
if not DATA.is_dir():
    raise FileNotFoundError(f'Missing mlp_reference data: {DATA}')

# 与 train/run_prefix_MLP.py 保持一致：在 runtime 快照目录工作，
# 以便 util.constant 读取训练时使用的 data/source/fasta/ACP.fasta。
os.chdir(RUNTIME)
sys.path.insert(0, str(RUNTIME))

import numpy as np
import pandas as pd
import torch
from torch import nn

from models.PGD_Diff import PGD_Diff
import util.embed.sequence as features
from util.embed.embedding import sequence_embedding
from util.embed.sequence import index_to_fasta
from util.constant import aa_count_freq

# 训练与采样均使用 zero ESMC（与 run_prefix_MLP.py 相同）。
features.get_esmc_embedding_from_peptide = lambda s: np.zeros((len(s), 1152), np.float32)


class ResidualMLP(nn.Module):
    """与 train/run_prefix_MLP.py 中的 terminal residual MLP 完全一致。"""

    def __init__(self):
        super().__init__()
        self.norm = nn.LayerNorm(128)
        self.mlp = nn.Sequential(nn.Linear(152, 64), nn.SiLU(), nn.Linear(64, 20))
        nn.init.zeros_(self.mlp[-1].weight)
        nn.init.zeros_(self.mlp[-1].bias)

    def forward(self, h, c, t):
        f = 2. ** torch.arange(8, device=h.device, dtype=h.dtype)
        a = t.to(h.dtype)[:, None] / 199 * f[None, :] * np.pi
        return 2 * torch.tanh(self.mlp(torch.cat([
            self.norm(h), c, torch.sin(a), torch.cos(a)], -1)) / 2)


def resolve_path(path):
    """相对路径按项目根目录解析（脚本内部会 chdir 到 runtime 快照目录）。"""
    p = Path(path)
    return p if p.is_absolute() else (ROOT / p)


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1048576), b''):
            h.update(block)
    return h.hexdigest()


def _align_legacy_node_norm(state_dict, model):
    """Expand torch_geometric 2.0.x scalar node_norm params to the model shape.

    torch_geometric 2.0.1 stored LayerNorm weight/bias as shape [1]; newer
    versions use [hidden_dim]. Scalar broadcasting is mathematically identical,
    so expanding the checkpoint value keeps outputs unchanged.
    """
    target = model.state_dict()
    for key, value in list(state_dict.items()):
        if '.node_norm.' in key and key in target and value.numel() == 1:
            expected = target[key]
            if tuple(value.shape) != tuple(expected.shape):
                state_dict[key] = value.reshape(1).expand_as(expected).clone()
    return state_dict


def load_models(backbone_path, checkpoint_path, device):
    """加载冻结骨干、注入并加载每层 K/V prefix 与 residual MLP head。"""
    backbone_path = Path(backbone_path).resolve()
    checkpoint_path = Path(checkpoint_path).resolve()
    if not backbone_path.is_file():
        raise FileNotFoundError(f'Backbone checkpoint not found: {backbone_path}')
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f'Prefix_MLP checkpoint not found: {checkpoint_path}')

    model = PGD_Diff(
        n_timestep=200, beta_schedule='linear', beta_start=1e-7, beta_end=.01,
        temperature=.1, learning_rate_struct=.001, learning_rate_seq=.001, learning_rate_cont=.001)
    original = torch.load(str(backbone_path), map_location='cpu', weights_only=False)
    original_state = original['state_dict'] if isinstance(original, dict) and 'state_dict' in original else original
    original_state = _align_legacy_node_norm(original_state, model)
    model.load_state_dict(original_state, strict=True)
    for p in model.parameters():
        p.requires_grad_(False)

    # 激活原生 prefix 路径，结构与 run_prefix_MLP.py 一致。
    prefix_params = []
    for block in model.transformer.blocks:
        width = block.attn_global.query.in_features
        block.prefix_k = nn.Parameter(torch.zeros(8, 10, width))
        block.prefix_v = nn.Parameter(torch.zeros(8, 10, width))
        prefix_params.extend([block.prefix_k, block.prefix_v])

    saved = torch.load(str(checkpoint_path), map_location='cpu', weights_only=False)
    if not isinstance(saved, dict) or 'prefix' not in saved or 'head' not in saved:
        raise ValueError('Prefix_MLP checkpoint must contain prefix and head entries')
    saved_prefix = saved['prefix']
    named_params = dict(model.named_parameters())
    missing = sorted(set(saved_prefix) - set(named_params))
    if missing:
        raise KeyError(f'Checkpoint prefix keys missing in model: {missing}')
    with torch.no_grad():
        for name, tensor in saved_prefix.items():
            if tuple(named_params[name].shape) != tuple(tensor.shape):
                raise ValueError(f'Shape mismatch for {name}: model {tuple(named_params[name].shape)} vs ckpt {tuple(tensor.shape)}')
            named_params[name].copy_(tensor)

    head = ResidualMLP()
    head.load_state_dict(saved['head'], strict=True)

    model.to(device).eval()
    head.to(device).eval()
    if hasattr(model, 'seq_constant_data') and isinstance(model.seq_constant_data, torch.Tensor):
        model.seq_constant_data = model.seq_constant_data.to(device)

    epoch = int(saved.get('epoch', -1)) if saved.get('epoch') is not None else None
    return model, head, epoch, original_state


def make_logits(model, head, device):
    @lru_cache(maxsize=8192)
    def embed(seq):
        with open(os.devnull, 'w', encoding='utf-8') as sink, contextlib.redirect_stdout(sink):
            return sequence_embedding(fasta=seq).astype(np.float32)

    def logits(seqs, times, labels):
        lengths = torch.tensor([len(s) for s in seqs], device=device)
        batch = torch.repeat_interleave(torch.arange(len(seqs), device=device), lengths)
        tt = torch.repeat_interleave(torch.tensor(times, device=device), lengths)
        ids = torch.tensor(labels, device=device)
        x = torch.tensor(np.concatenate([embed(s) for s in seqs]), device=device)
        with open(os.devnull, 'w', encoding='utf-8') as sink, contextlib.redirect_stdout(sink):
            h = model.transformer(model.projection(x), tt, batch, cancer_idx=ids)
        base = model.seq_ffn(h)
        condition = torch.nn.functional.one_hot(ids, 8).float()[batch]
        delta = head(h, condition, tt)
        return base + delta, batch

    return logits


def sample_batch(logits, model, tissue_ids, length, seed, device, prior):
    """采样 batch 个共享长度的序列；每个样本使用独立的初始噪声与逆 CDF 随机数流。"""
    batch_size = len(tissue_ids)
    g = torch.Generator().manual_seed(int(seed))
    # 每个样本独立的 (num_timestep, length) 均匀随机数，避免同一 batch 内序列完全相同。
    uniforms = torch.rand((batch_size, model.num_timestep, int(length)), generator=g).to(device)
    z = (prior.cumsum(-1)[None, None, :] < uniforms[:, 0, :, None]).sum(-1).clamp(max=19)
    with torch.inference_mode():
        for t in range(model.num_timestep - 1, 0, -1):
            seqs = [index_to_fasta(v) for v in z.view(batch_size, int(length))]
            logits_val, batch = logits(seqs, [t] * batch_size, tissue_ids)
            post = model.q_posterior(
                logits_val.softmax(-1),
                torch.full((batch_size,), t, device=device, dtype=torch.long),
                batch).double()
            post = post / post.sum(-1, keepdim=True)
            z = (post.cumsum(-1) < uniforms[:, model.num_timestep - t, :].reshape(-1, 1)).sum(-1).clamp(max=19).long()
    return [index_to_fasta(v) for v in z.view(batch_size, int(length))]


def sample_one(logits, model, tissue_id, length, seed, device, prior):
    return sample_batch(logits, model, [tissue_id], length, seed, device, prior)[0]


def collect_lengths(fit_df, tissues, n, seed, mode, fixed_length=None):
    rng = np.random.default_rng(seed)
    plan = {}
    if fixed_length is not None:
        for tissue in tissues:
            plan[tissue] = [int(fixed_length)] * n
        return plan
    if mode == 'paired':
        pool = [len(s) for s in fit_df['sequence'].astype(str)]
        if not pool:
            raise RuntimeError('No training sequences available for length sampling')
        lengths = rng.choice(pool, n, replace=len(pool) < n).astype(int).tolist()
        for tissue in tissues:
            plan[tissue] = lengths
    else:
        for tissue in tissues:
            pool = [len(s) for s in fit_df.loc[fit_df['labels'] == tissue, 'sequence'].astype(str)]
            if not pool:
                raise RuntimeError(f'No fit lengths for tissue: {tissue}')
            plan[tissue] = rng.choice(pool, n, replace=len(pool) < n).astype(int).tolist()
    return plan


def parse_args(argv=None):
    p = argparse.ArgumentParser(description='组织条件肽段生成 (PGD-Diff + Prefix_MLP.pt)')
    p.add_argument('--n', type=int, default=20, help='每个组织生成的序列条数 (默认 20)')
    p.add_argument('--seed', type=int, default=42, help='采样随机种子 (默认 42)')
    p.add_argument('--tissues', nargs='+', choices=TISSUES, default=TISSUES, help='目标组织列表')
    p.add_argument('--checkpoint', type=Path, default=DEFAULT_CHECKPOINT, help='Prefix_MLP.pt 路径')
    p.add_argument('--backbone', type=Path, default=DEFAULT_BACKBONE, help='通用 PGD-Diff.ckpt 路径')
    p.add_argument('--output', type=Path, default=DEFAULT_OUTPUT, help='输出目录')
    p.add_argument('--mode', choices=['paired', 'per-tissue'], default='paired',
                   help='paired: 同长度批量生成各组织（与 run_prefix_MLP 一致）; per-tissue: 每组织独立采样长度')
    p.add_argument('--length', type=int, default=None, help='固定生成长度（可选，5-50）')
    p.add_argument('--overwrite', action='store_true', help='允许覆盖已有输出目录')
    return p.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    if args.n < 1:
        raise ValueError('--n 必须大于 0')
    if args.length is not None and not 5 <= args.length <= 50:
        raise ValueError('--length 必须在 5-50 之间')
    if len(set(args.tissues)) != len(args.tissues):
        raise ValueError('--tissues 不允许重复')

    out = resolve_path(args.output)
    backbone_path = resolve_path(args.backbone)
    checkpoint_path = resolve_path(args.checkpoint)
    if out.exists() and any(out.iterdir()) and not args.overwrite:
        raise RuntimeError(f'Output directory is not empty: {out} (use --overwrite to replace)')
    out.mkdir(parents=True, exist_ok=True)

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    torch.set_num_threads(2)
    print(f'Device: {device}')
    print(f'Loading backbone: {backbone_path}')
    print(f'Loading Prefix_MLP: {checkpoint_path}')
    model, head, epoch, backbone_state = load_models(backbone_path, checkpoint_path, device)

    fit = pd.read_csv(DATA / 'train.csv')
    assert all(row_label in TISSUES for row_label in fit['labels'].unique())
    plan = collect_lengths(fit, args.tissues, args.n, args.seed, args.mode, args.length)
    logits = make_logits(model, head, device)
    prior = torch.tensor(aa_count_freq, dtype=torch.float32, device=device)

    config = {
        'backbone': str(backbone_path),
        'backbone_sha256': sha256_file(backbone_path),
        'checkpoint': str(checkpoint_path),
        'checkpoint_sha256': sha256_file(checkpoint_path),
        'checkpoint_epoch': epoch,
        'mode': args.mode,
        'n_per_tissue': args.n,
        'seed': args.seed,
        'tissues': args.tissues,
        'tissue_to_idx': {t: TISSUE_TO_IDX[t] for t in args.tissues},
        'lengths': plan,
        'fixed_length': args.length,
        'ESMC': 'zero (same as run_prefix_MLP training)',
        'CFG': 1,
        'temperature': 1,
        'sampler': 'native posterior / 200 diffusion steps; inverse-CDF categorical draw',
    }
    (out / 'configuration.json').write_text(json.dumps(config, indent=2, ensure_ascii=False), encoding='utf-8')

    rows = []
    if args.mode == 'paired':
        tissue_ids = [TISSUE_TO_IDX[t] for t in args.tissues]
        lengths = plan[args.tissues[0]]
        for i, length in enumerate(lengths):
            length = int(length)
            seed = args.seed + i
            started = time.time()
            seqs = sample_batch(logits, model, tissue_ids, length, seed, device, prior)
            for tissue, seq in zip(args.tissues, seqs):
                row = {'tissue': tissue, 'index': i + 1, 'length': len(seq), 'sequence': seq,
                       'sample_seed': seed, 'seconds': round(time.time() - started, 3)}
                rows.append(row)
            print(f'[{i + 1}/{len(lengths)}] length={length} generated {len(args.tissues)} sequences in {time.time() - started:.2f}s', flush=True)
    else:
        for tissue in args.tissues:
            for i, length in enumerate(plan[tissue]):
                length = int(length)
                seed = args.seed + TISSUES.index(tissue) * 100000 + i
                started = time.time()
                seq = sample_one(logits, model, TISSUE_TO_IDX[tissue], length, seed, device, prior)
                rows.append({'tissue': tissue, 'index': i + 1, 'length': len(seq), 'sequence': seq,
                             'sample_seed': seed, 'seconds': round(time.time() - started, 3)})
                print(f'[{tissue} {i + 1}/{len(plan[tissue])}] length={length} in {time.time() - started:.2f}s', flush=True)

    valid = set('ACDEFGHIKLMNPQRSTVWY')
    for r in rows:
        assert len(r['sequence']) == r['length'] and set(r['sequence']) <= valid, r

    with (out / 'candidates.csv').open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=['tissue', 'index', 'length', 'sequence', 'sample_seed', 'seconds'])
        writer.writeheader()
        writer.writerows(rows)

    for tissue in args.tissues:
        subset = [r for r in rows if r['tissue'] == tissue]
        (out / f'{tissue}.fasta').write_text(
            ''.join(f'>{tissue}_{r["index"]:04d}\n{r["sequence"]}\n' for r in subset), encoding='ascii')

    (out / 'all_generated.fasta').write_text(
        ''.join(f'>{r["tissue"]}_{r["index"]:04d}\n{r["sequence"]}\n' for r in rows), encoding='ascii')

    summary = {
        'completed': True,
        'total': len(rows),
        'unique_sequences': len({r['sequence'] for r in rows}),
        'per_tissue': {t: sum(1 for r in rows if r['tissue'] == t) for t in args.tissues},
        'backbone_sha256': config['backbone_sha256'],
        'checkpoint_sha256': config['checkpoint_sha256'],
        'checkpoint_epoch': epoch,
    }
    (out / 'generation_done.json').write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding='utf-8')
    print(f'DONE: {len(rows)} sequences saved to {out}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
