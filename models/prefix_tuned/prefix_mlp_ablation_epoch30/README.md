# Prefix and MLP ablation at epoch 30

Two configurations: MLP only and Prefix + MLP. Each generated 160 candidates (20 per tissue), using seeds 1042–1061 and the same length plan. No filtering or replacement sampling was applied.

weights/ contains the epoch30 adaptation checkpoints. generic_last.ckpt is the shared frozen backbone and is also required for inference. runtime/ contains the model code snapshot. Root CSV files contain the fitting, development and reference data.

scripts/train_mlp_only.py and scripts/train_prefix_mlp.py contain the training code. MLP used its existing epoch30 checkpoint. Prefix + MLP resumed the complete epoch20 training state, including optimizer and random generators, and trained through epoch30. training/ contains the configurations and full learning curves; MLP training continued beyond epoch30, but this comparison uses epoch30.

scripts/generate_epoch30.py generates the paired samples; scripts/evaluate_epoch30.py recomputes reference-centroid agreement. Run from this directory with D:/anaconda/envs/esm/python.exe. The external ESM2 model is E:/huggingface/esm2_t6_8M_UR50D. Generation resumes existing completed groups; to sample afresh, change the output directory in the script. Training should use a fresh output directory.

epoch30_20each/ contains the candidates, FASTA files, predictions, confusion matrices, embedding cache and first-five preview. metrics/ contains the final four-metric comparison and per-tissue classification reports. The Word supplementary table follows the supplied supplementary-materials style. Agreement and Macro-F1 measure reference-centroid correspondence, not experimentally validated tissue selectivity.

The frozen backbone and candidate sequences are unchanged. PyG scalar normalization compatibility is handled before strict checkpoint loading. MANIFEST.csv lists all packaged files with SHA256 checksums.
