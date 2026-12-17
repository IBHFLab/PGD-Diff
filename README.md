# PGD-Diff

PGD-Diff generates anticancer peptides with a dual-path (sequence + structure) diffusion model. This checkout supports two generation modes:

- **General (broad-spectrum) generation** — frozen generator `weights/generators/PGD-Diff.ckpt`
- **Tissue-conditioned generation** — frozen general backbone + per-layer K/V prefixes and a terminal residual MLP, `weights/conditional/Prefix_MLP.pt`

Run all commands from the repository root with the `mmcd` conda environment (PyTorch 2.3, PyTorch Lightning 1.9.5, CUDA GPU):

```powershell
conda activate mmcd
# or call the interpreter explicitly:
# D:\anaconda\envs\mmcd\python.exe ...
```

General training uses an online ESMC feature worker. The separate worker needs its own `esm` environment and local ESMC-600M weights; set `PGD_ESMC_PYTHON` and `PGD_ESMC_WEIGHTS` to override the defaults in `util/runtime/esmc_feature_client.py`.

---

## 1. General (broad-spectrum) generation

Generate peptides with the pretrained general checkpoint. No training is needed.

```powershell
# Quick check (4 sequences)
python generate_general_peptides.py --n 4 --output-dir data/output/general --output-file pgd_diff_4.fasta

# Typical run (100 sequences)
python generate_general_peptides.py --n 100 --output-dir data/output/general --output-file pgd_diff_100.fasta
```

`CONFIG` defaults to 10,000 sequences drawn from four length groups (5-15, 16-25, 26-35, 36-50). Each sequence needs 200 sequential denoising steps, so start with `--n` small.

Options:

| Option | Meaning | Default |
|---|---|---|
| `--n` | Number of sequences | `CONFIG["num_sequences"]` = 10000 |
| `--seed` | Random seed | 2026 |
| `--checkpoint` | Generator checkpoint | `weights/generators/PGD-Diff.ckpt` |
| `--output-dir` | Output directory | `data/output/test` |
| `--output-file` | Output FASTA name | `pgd_diff_10000.fasta` |

---

## 2. Tissue-conditioned generation

Uses the same frozen backbone plus `weights/conditional/Prefix_MLP.pt`. The 8 tissues are `blood`, `brain`, `breast`, `cervix`, `liver`, `lung`, `prostate`, `skin`.

```powershell
# Default: 20 sequences per tissue, all 8 tissues, paired mode
python generate_conditional_peptides.py --n 20 --seed 42

# Smaller test with a fixed length
python generate_conditional_peptides.py --n 2 --seed 7 --tissues blood lung --length 18 --output test/conditional_demo

# Independent length sampling per tissue
python generate_conditional_peptides.py --mode per-tissue --tissues blood lung --n 1 --seed 7 --output test/conditional_pertissue
```

Options:

| Option | Meaning | Default |
|---|---|---|
| `--n` | Sequences per tissue | 20 |
| `--seed` | Sampling seed | 42 |
| `--tissues` | Target tissues | all 8 |
| `--length` | Fixed length 5-50 | sampled from training lengths |
| `--mode` | `paired` (shared length per batch, matches training) or `per-tissue` | `paired` |
| `--output` | Output directory | `data/output/conditional_peptides` |
| `--overwrite` | Allow non-empty output directory | off |

Outputs: `candidates.csv`, one `{tissue}.fasta` per tissue, `all_generated.fasta`, `configuration.json`, `generation_done.json`. Relative paths resolve against the project root even though the script works inside `data/06_tissue/mlp_runtime/runtime`.

---

## 3. Training

### 3.1 General PGD-Diff model

Run from the repository root. Verification stages first:

```powershell
# Prepare data/config only (no training)
python train/run_PGD_Diff.py --stage check --run-name check_demo

# One forward/backward pass (requires CUDA and the ESMC worker)
python train/run_PGD_Diff.py --stage smoke --run-name smoke_demo --batch-size 2
```

Full training (200 epochs, seed 2025):

```powershell
python train/run_PGD_Diff.py --stage train --epochs 200 --batch-size 32 --seed 2025 --run-name general2025
```

- `--epochs` must be a multiple of 20; use a fresh `--run-name` for changed settings.
- Resume an interrupted run with `--resume`.
- Optional `--output <dir>` changes the output root. Default:
  `data/runs/generators/original_flow_diffusion200/<run-name>/PGD_Diff`.
- Training data comes from `data/04_benchmark/original_inputs` (manifest and coordinates); the run directory gets its own generated copy under `data/`.

### 3.2 Tissue prefix + MLP (joint training)

This stage keeps the general backbone frozen and trains only the per-layer K/V prefixes and the terminal residual MLP with zero ESMC. It reads the curated tissue data from `data/06_tissue/mlp_reference` and the frozen runtime snapshot from `data/06_tissue/mlp_runtime` (whose `generic_last.ckpt` matches `weights/generators/PGD-Diff.ckpt`). It does **not** automatically use a newly trained general checkpoint.

```powershell
# Gradient / prefix path check
python train/run_prefix_MLP.py --stage smoke --output test/prefix_smoke

# Train 20 epochs
python train/run_prefix_MLP.py --stage train --epochs 20 --batch-size 8 --output data/runs/conditional/prefix_MLP_joint20

# Sample from the trained epoch-20 prefix+MLP
python train/run_prefix_MLP.py --stage generate --epochs 20 --batch-size 8 --n-per-tissue 20 --sample-seed 42 --output data/runs/conditional/prefix_MLP_joint20

# ESM-2 t-SNE visualization (needs local ESM-2 t6_8M at --esm2-model)
python train/run_prefix_MLP.py --stage plot --epochs 20 --n-per-tissue 20 --output data/runs/conditional/prefix_MLP_joint20
```

- Use a fresh `--output` directory, or the exact same `--epochs` / `--batch-size` as the original training run.
- The checkpoint is saved as `weightsAI/epoch{epoch:03d}_prefix_MLP_AI.pt`; `lastAI.pt` tracks the latest epoch. Use `--resume` to continue.
- To use a newly trained general checkpoint with the prefix route, pass it to `generate_conditional_peptides.py --backbone <new.ckpt>`. Note that the released `Prefix_MLP.pt` was trained against the frozen snapshot `data/06_tissue/mlp_runtime/generic_last.ckpt`, so swapping the backbone without retraining the prefixes is experimental.

See [smoke tests](test/SMOKE_TESTS.md) for additional baseline checks.

---

## 4. Streamlit web app

`app.py` wraps the general and tissue-conditioned generators for interactive use, plus a physicochemical property viewer.

```powershell
streamlit run app.py
```

The app loads both models once per session (`st.cache_resource`), uses `weights/generators/PGD-Diff.ckpt` for broad-spectrum generation and `weights/conditional/Prefix_MLP.pt` for tissue-targeted generation. It needs the same `mmcd` environment (CUDA recommended; CPU works but is slower).

---

## Data preparation

The supplied training inputs are ready to use. To reproduce the splits, point `$tools` to a directory containing `cd-hitAI.exe` and `cd-hit-2dAI.exe` on Windows. Choose new output directories.

```powershell
$tools = 'C:/path/to/CDHIT_toolsAI'
python data/scripts/split_general.py --tools $tools --output data/runs/general_rebuild
python data/scripts/split_tissue.py --tools $tools --output data/runs/tissue_rebuild
```

The general pipeline cleans the recovered pools, groups similar sequences, audits splits and balances classes within each split. It checks ten outputs against `data/04_benchmark`. No synthetic augmentation is applied to this benchmark.

The tissue pipeline reuses the stored ESM2 features and mother groups, performs centroid curation and grouped splitting, then calls `augment.py` for training only. Validation families and their descendants are excluded from fitting. The final files are under `mlp_reference` in the output directory. Curation used test features before splitting, limiting interpretation to this curated distribution.

---

## Results and checkpoints

- `weights/reproducibility/manifest.csv` links the best and last checkpoints for seeds 2025, 2026 and 2027 to six sets of 10,000 sequences. Paths are relative to this root. Best refers to training total loss. The 2025 last checkpoint is shared with the general generator.
- `data/08_candidates/Figure4_MLP_epoch005` records a terminal MLP only. Its checkpoint is `weights/conditional/MLP_epoch005.pt`.
- `data/08_candidates/pilot_Prefix_MLP` records the joint run with `weights/conditional/Prefix_MLP_epoch020.pt`. The paired epoch-30 ablation has its own README under `models/prefix_tuned/prefix_mlp_ablation_epoch30`.
- `data/08_candidates/Prefix_MLP` contains per-tissue FASTA candidates (`blood.fasta` ... `skin.fasta`, plus `unconditional.fasta`).
- `util/runtime` contains the shared training driver, ESMC service and caching helpers, and the epoch-150 sensitivity driver. Keep this directory with the code.

Use Git LFS for large checkpoints. The local `script/` archive is excluded from the release.
