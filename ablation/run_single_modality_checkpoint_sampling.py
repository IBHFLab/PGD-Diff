"""Isolated modality removal with a geometry-only residue readout for structure."""

# Resolve imports and project paths independently of this entry point location.
import sys as _pgd_sys
from pathlib import Path as _PgdPath
_pgd_base = next(p for p in _PgdPath(__file__).resolve().parents if (p / "util" / "_project_layout.py").is_file())
_pgd_sys.path.insert(0, str(_pgd_base))
from util._project_layout import ROOT as _PGD_ROOT, script_path as _pgd_script_path
from pathlib import Path
import argparse
import contextlib
import csv
import hashlib
import json
import os
import random
import shutil
import sys
import time

ROOT = _PGD_ROOT
sys.path.insert(0, str(ROOT / 'sourceAI'))
os.environ.update(HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', USE_TF='0')
os.chdir(ROOT / 'training_data')

import numpy as np
import torch
import torch.nn.functional as F
import pytorch_lightning as pl
from torch_geometric.nn import radius_graph
import models.PGD_Diff as native
from modules.data_module.dataModule import pgddiffDataModule
from util.embed.sequence import index_to_fasta


KW = dict(n_timestep=200, beta_schedule='linear', beta_start=1e-7,
          beta_end=.01, temperature=.1, learning_rate_struct=.001,
          learning_rate_seq=.001, learning_rate_cont=.001)


def seed(value):
    random.seed(value)
    np.random.seed(value)
    torch.manual_seed(value)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(value)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def dump(path, value):
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, indent=2), encoding='utf-8')
    tmp.replace(path)


class SingleModality(native.PGD_Diff):
    def __init__(self, arm, **kwargs):
        super().__init__(**kwargs)
        self.arm = arm
        # Cross-modal matching has no paired modalities in these two arms.
        self.match_loss = None
        self.graph_predictor = None
        if arm == 'sequence':
            self.edge_attr_mlp = None
            self.structure_encoder = None
            self.struct_ffn = None
            self.struct_attention = None
            self.struct_predictor = None
            # The reference native optimizer does not update this projection.
            self.projection.requires_grad_(False)
        else:
            self.transformer = None
            self.projection = None
            self.seq_ffn = None
            self.seq_attention = None
            self.sentence_predictor = None
            self.seq_predictor = None
            self.residue_readout = torch.nn.Linear(128, 20)

    def geometry_inputs(self, pos, batch_index):
        # No amino-acid identities, AAindex descriptors or pair potentials enter.
        edges = radius_graph(pos[:, 0], r=5, batch=batch_index).long()
        nodes = pos.new_zeros((len(pos), 46))
        edge_features = pos.new_zeros((edges.shape[1], 8))
        lengths = F.pairwise_distance(pos[edges[0], 0], pos[edges[1], 0]).unsqueeze(-1)
        return nodes, edges, edge_features, lengths

    def structure_forward_geometry(self, batch, times, label):
        fasta = batch.fasta if label == 'ACP' else batch.nonacp_fasta
        pos = batch.pos if label == 'ACP' else batch.nonacp_pos
        index = native.get_batch_info(fasta, self.device)
        bar = self.alphas_bar[times][index, None, None]
        noise = torch.randn_like(pos)
        noisy = bar.sqrt() * pos + (1 - bar).sqrt() * noise
        inputs = self.geometry_inputs(noisy, index)
        predicted, hidden = self.struct_pred(*inputs, noisy, index, times)
        predicted = native.clip_norm(predicted).reshape(-1, 4, 3)
        attended, weights = self.struct_attention(hidden, batch=index)
        pooled = torch.cat(native.get_attn_emb(attended, weights, index), dim=0)
        contrast = self.struct_predictor(pooled)
        probabilities = self.residue_readout(hidden).softmax(-1)
        return predicted, noise, probabilities, contrast

    def training_step(self, batch, batch_idx):
        n = len(batch.x)
        times = torch.ones(n, device=self.device, dtype=torch.long) * self.time_sampler.sample()
        if self.arm == 'sequence':
            target, predicted, positive, _ = self.seq_forward(times, batch, n, 'ACP')
            _, _, negative, _ = self.seq_forward(times, batch, n, 'nonACP')
            reconstruction = native.multinomial_kl(predicted, target)
            contrast = self.metric_loss(positive, negative)
            self.log('sequence_KL', reconstruction, on_epoch=True, batch_size=n)
        else:
            predicted_noise, noise, predicted, positive = self.structure_forward_geometry(batch, times, 'ACP')
            _, _, _, negative = self.structure_forward_geometry(batch, times, 'nonACP')
            coordinate = F.mse_loss(predicted_noise, noise)
            residue = native.multinomial_kl(predicted, batch.logit)
            reconstruction = coordinate + residue
            contrast = self.metric_loss(positive, negative)
            self.log('coordinate_MSE', coordinate, on_epoch=True, batch_size=n)
            self.log('residue_readout_KL', residue, on_epoch=True, batch_size=n)
        loss = .9 * reconstruction + .1 * contrast
        self.log('total_loss', loss, on_step=False, on_epoch=True, prog_bar=True, batch_size=n)
        return loss

    def training_epoch_end(self, outputs):
        # The parent hook expects outputs from its two-modality training_step.
        pass

    def configure_optimizers(self):
        return torch.optim.Adam([p for p in self.parameters() if p.requires_grad], lr=.001)

    @torch.no_grad()
    def sample_structure_sequence(self, length):
        index = torch.zeros(length, dtype=torch.long, device=self.device)
        pos = torch.randn(length, 4, 3, device=self.device)
        for t in range(self.num_timestep - 1, 0, -1):
            inputs = self.geometry_inputs(pos, index)
            times = torch.tensor([t], device=self.device)
            predicted, _ = self.struct_pred(*inputs, pos, index, times)
            predicted = predicted.reshape(-1, 4, 3)
            bar, alpha, beta = self.alphas_bar[t], self.alphas[t], self.betas[t]
            mean = alpha.rsqrt() * (pos - beta * predicted / (1 - bar).sqrt())
            pos = mean + beta.sqrt() * torch.randn_like(pos)
            if not torch.isfinite(pos).all():
                raise FloatingPointError('Nonfinite structure sampling trajectory')
        inputs = self.geometry_inputs(pos, index)
        _, hidden = self.struct_pred(*inputs, pos, index, torch.zeros(1, dtype=torch.long, device=self.device))
        probabilities = self.residue_readout(hidden).softmax(-1)
        residues = torch.distributions.Categorical(probabilities).sample()
        return index_to_fasta(residues)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage', choices=['check', 'smoke', 'train', 'generate'], required=True)
    parser.add_argument('--arm', choices=['sequence', 'structure'], required=True)
    parser.add_argument('--epochs', type=int, default=200)
    parser.add_argument('--seed', type=int, default=2025)
    parser.add_argument('--batch-size', type=int, default=32)
    parser.add_argument('--threads', type=int, default=4)
    parser.add_argument('--n', type=int, default=10000)
    parser.add_argument('--sample-seed', type=int, default=2026)
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--checkpoint',type=Path,required=True)
    parser.add_argument('--checkpoint-epoch',type=int,required=True)
    args = parser.parse_args()
    if min(args.epochs, args.batch_size, args.threads, args.n) < 1:
        parser.error('Counts must be positive')
    torch.set_num_threads(args.threads)
    work = ROOT / 'runsAI' / f'seed{args.seed}' / args.arm
    work.mkdir(parents=True, exist_ok=True)
    import fcntl
    active_lock = (work / '.activeAI.lock').open('a')
    fcntl.flock(active_lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    expected_sources = json.loads((ROOT / 'source_manifest.json').read_text())
    for name, expected_hash in expected_sources.items():
        assert sha(ROOT / name) == expected_hash, 'Source/data hash mismatch: ' + name
    data = work / 'data'
    if not data.exists():
        shutil.copytree(ROOT / 'training_data/data', data)
    os.chdir(work)
    seed(args.seed)
    model = SingleModality(args.arm, **KW)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    config = dict(arm=args.arm, epochs=args.epochs, seed=args.seed, batch_size=args.batch_size,
                  hyperparameters=KW, removed_modality='structure' if args.arm == 'sequence' else 'sequence',
                  structure_residue_readout=args.arm == 'structure', structure_input='geometry only; identity features zeroed',
                  native_projection_frozen=args.arm == 'sequence',
                  loss='.9*(coordinate MSE + residue KL) + .1*structure intra-modal contrast' if args.arm == 'structure' else '.9*sequence KL + .1*sequence intra-modal contrast',
                  runner_sha256=sha(Path(__file__)),
                  data_manifest_sha256=sha(ROOT/'data_manifest.csv'), source_manifest_sha256=sha(ROOT/'source_manifest.json'))
    plan = work / 'configuration.json'
    if args.stage != 'generate':
        if plan.exists():
            assert json.loads(plan.read_text()) == config
        else:
            dump(plan, config)
    assert (model.transformer is None) == (args.arm == 'structure')
    assert (model.structure_encoder is None) == (args.arm == 'sequence')
    if args.stage == 'check':
        print(json.dumps(dict(config, parameters=sum(p.numel() for p in model.parameters()), device=device), indent=2))
        return
    import util.embed.sequence as features
    client = None
    if args.arm == 'sequence' and args.stage in ['smoke', 'train']:
        os.environ['PGD_ESMC_LOG'] = str(work / 'ESMC_serviceAI.log')
        from esmc_feature_client import shared_client
        client = shared_client()
        client.max_cache = 8192
        features.get_esmc_embedding_from_peptide = lambda s: np.asarray(client(s), dtype=np.float32)
    elif args.stage == 'generate':
        features.get_esmc_embedding_from_peptide = lambda s: np.zeros((len(s), 1152), dtype=np.float32)
    try:
        if args.stage == 'smoke':
            model = model.to(device)
            model.seq_constant_data = model.seq_constant_data.to(device)
            module = pgddiffDataModule(batch_size=2)
            batch = next(iter(module.train_dataloader())).to(device)
            model.log = lambda *a, **k: None
            optimizer = model.configure_optimizers()
            optimizer.zero_grad()
            started = time.monotonic()
            loss = model.training_step(batch, 0)
            assert torch.isfinite(loss)
            loss.backward()
            gradients = [p.grad for p in model.parameters() if p.requires_grad and p.grad is not None]
            assert gradients and all(torch.isfinite(g).all() for g in gradients)
            head = model.residue_readout if args.arm == 'structure' else model.seq_ffn
            assert any(p.grad is not None and p.grad.abs().max() > 0 for p in head.parameters())
            optimizer.step()
            features.get_esmc_embedding_from_peptide = lambda s: np.zeros((len(s), 1152), dtype=np.float32)
            model.eval()
            with open(os.devnull, 'w', encoding='utf-8') as sink, contextlib.redirect_stdout(sink), contextlib.redirect_stderr(sink), torch.no_grad():
                sampled = model.denoise_seq_sample(n_seq=1, seq_length=[8], fasta_out_statue=False)[0][0] if args.arm == 'sequence' else model.sample_structure_sequence(8)
            assert len(sampled) == 8 and set(sampled) <= set('ACDEFGHIKLMNPQRSTVWY')
            if client is not None:
                features.get_esmc_embedding_from_peptide = lambda s: np.asarray(client(s), dtype=np.float32)
            trainer_model = SingleModality(args.arm, **KW)
            smoke_trainer = pl.Trainer(accelerator='gpu' if device == 'cuda' else 'cpu', devices=1,
                                       fast_dev_run=1, logger=False, enable_checkpointing=False,
                                       enable_progress_bar=False)
            smoke_trainer.fit(trainer_model, module)
            dump(work/'smoke.json', dict(loss=float(loss), forward_backward_seconds=time.monotonic()-started,
                                          removed_branch_verified=True, head_gradient_verified=True,
                                          native_200step_sampling_verified=True, trainer_entry_verified=True,
                                          smoke_sequence=sampled))
            print('SMOKE PASSED', args.arm, float(loss), flush=True)
            return
        weights = work / 'weightsAI'
        weights.mkdir(exist_ok=True)
        checkpoint = args.checkpoint.resolve()
        if args.stage == 'train':
            if (work/'training_done.json').exists():
                print('Training already complete', flush=True)
                return
            if checkpoint.exists() and not args.resume:
                raise RuntimeError('Use --resume to continue existing training')
            if args.resume and not checkpoint.exists():
                raise FileNotFoundError(checkpoint)
            from pytorch_lightning.callbacks import ModelCheckpoint
            last = ModelCheckpoint(dirpath=str(weights), save_last=True, save_top_k=1, monitor='total_loss', mode='min', filename='best-{epoch:03d}')
            periodic = ModelCheckpoint(dirpath=str(weights/'every10AI'), every_n_epochs=10, save_top_k=-1, filename='epoch-{epoch:03d}')
            trainer = pl.Trainer(max_epochs=args.epochs, accelerator='gpu' if device == 'cuda' else 'cpu', devices=1,
                                 logger=pl.loggers.CSVLogger(str(work/'logsAI'), name='trainingAI'), callbacks=[last, periodic])
            trainer.fit(model, pgddiffDataModule(batch_size=args.batch_size), ckpt_path=str(checkpoint) if args.resume else None)
            saved = torch.load(checkpoint, map_location='cpu')
            assert saved['epoch'] == args.epochs - 1
            dump(work/'training_done.json', dict(completed_epochs=args.epochs, checkpoint_sha256=sha(checkpoint)))
            return
        assert (work/'training_done.json').exists()
        expected = json.loads((work/'training_done.json').read_text())
        saved = torch.load(checkpoint,map_location='cpu')
        assert saved['epoch'] + 1 == args.checkpoint_epoch
        expected = dict(expected, selected_completed_epoch=args.checkpoint_epoch, selected_checkpoint_sha256=sha(checkpoint))
        model.load_state_dict(torch.load(checkpoint, map_location='cpu')['state_dict'], strict=True)
        model = model.to(device).eval()
        model.seq_constant_data = model.seq_constant_data.to(device)
        output = work / f'generated_epoch{args.checkpoint_epoch}_n{args.n}_seed{args.sample_seed}AI'
        if output.exists() and not args.resume:
            raise FileExistsError('Use --resume to continue this generation')
        output.mkdir(exist_ok=True)
        with (ROOT/'data_manifest.csv').open(encoding='utf-8-sig') as f:
            lengths = [int(r['length']) for r in csv.DictReader(f) if r['split']=='train' and r['class_label']=='ACP']
        requested = np.random.default_rng(args.sample_seed).choice(lengths, args.n).tolist()
        sample_plan = dict(completed_epoch=args.checkpoint_epoch,checkpoint_path=str(checkpoint),n=args.n, sample_seed=args.sample_seed, checkpoint_sha256=sha(checkpoint), lengths=requested,
                           ESMC='zero during sequence sampling', sampler='native sequence' if args.arm=='sequence' else 'geometry diffusion followed by residue readout')
        if (output/'configuration.json').exists():
            assert json.loads((output/'configuration.json').read_text()) == sample_plan
        else:
            dump(output/'configuration.json', sample_plan)
        sequences = []
        with open(os.devnull, 'w', encoding='utf-8') as sink:
            for i, length in enumerate(requested):
                path = output / f'{i+1:05d}AI.json'
                if path.exists():
                    record = json.loads(path.read_text())
                    assert record['length'] == length and record['seed'] == args.sample_seed+i
                else:
                    seed(args.sample_seed+i)
                    with contextlib.redirect_stdout(sink), torch.no_grad():
                        sequence = model.denoise_seq_sample(n_seq=1, seq_length=[int(length)], fasta_out_statue=False)[0][0] if args.arm=='sequence' else model.sample_structure_sequence(int(length))
                    assert len(sequence)==length and set(sequence)<=set('ACDEFGHIKLMNPQRSTVWY')
                    record = dict(sequence=sequence, length=int(length), seed=args.sample_seed+i)
                    dump(path, record)
                sequences.append(record['sequence'])
                print(args.arm, i+1, '/', args.n, flush=True)
        (output/'candidates.fasta').write_text(''.join(f'>{args.arm}_{i+1:05d}\n{s}\n' for i,s in enumerate(sequences)), encoding='utf-8')
        dump(output/'complete.json', dict(n=len(sequences), unique=len(set(sequences)), checkpoint_sha256=sha(checkpoint)))
    finally:
        if client is not None:
            client.close()


if __name__ == '__main__':
    main()
