"""Project paths shared by reorganized public entry points (standard library only)."""
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[1]
SCRIPT_PATHS = {'Figure2C_evaluate_Figure2C_dual_ablation.py': 'script/Figure2C/Figure2C_evaluate_Figure2C_dual_ablation.py',
 'app.py': 'script/other_analysis/app.py',
 'batch_generate.py': 'batch_generate.py',
 'calibrate_iACP_BN_and_score.py': 'script/other_analysis/calibrate_iACP_BN_and_score.py',
 'continue_AMP_Designer_10000.py': 'models/baselines/AMP_Designer/continue_AMP_Designer_10000.py',
 'esmc_feature_client.py': 'util/runtime/esmc_feature_client.py',
 'esmc_feature_server.py': 'util/runtime/esmc_feature_server.py',
 'esmc_training_cache.py': 'util/runtime/esmc_training_cache.py',
 'evaluator_original_common.py': 'script/other_analysis/evaluator_original_common.py',
 'generate_CL_paired_candidates.py': 'ablation/generate_CL_paired_candidates.py',
 'generate_MPOGAN_10000.py': 'models/baselines/MPOGAN/generate_MPOGAN_10000.py',
 'generate_condition_CFG1_200.py': 'ablation/generate_condition_CFG1_200.py',
 'generate_condition_tissues200.py': 'generate_condition_tissues200.py',
 'generate_conditional_peptides.py': 'generate_conditional_peptides.py',
 'generate_general_peptides.py': 'generate_general_peptides.py',
 'original_flow_common.py': 'util/runtime/original_flow_common.py',
 'original_flow_common_PGD150.py': 'util/runtime/original_flow_common_PGD150.py',
 'prompt_model_generator.py': 'models/baselines/AMP_Designer/prompt_model_generator.py',
 'remote_MMCD_generate.py': 'models/baselines/MMCD/remote_MMCD_generate.py',
 'remote_PGD_ESMC_ablation.py': 'ablation/remote_PGD_ESMC_ablation.py',
 'remote_PGD_ESMC_best_seed2026.py': 'script/other_analysis/historical/remote_PGD_ESMC_best_seed2026.py',
 'retrain_DeepACPred_exact_dedup.py': 'script/other_analysis/retrain_DeepACPred_exact_dedup.py',
 'run_AMP282_positive_pair.py': 'ablation/run_AMP282_positive_pair.py',
 'run_AMP_Designer.py': 'models/baselines/AMP_Designer/run_AMP_Designer.py',
 'run_Figure2C_dual_ablation_local.py': 'ablation/run_Figure2C_dual_ablation_local.py',
 'run_Figure2C_dual_ablation_server.py': 'ablation/run_Figure2C_dual_ablation_server.py',
 'run_Figure2C_pipeline.py': 'ablation/run_Figure2C_pipeline.py',
 'run_MMCD_original.py': 'models/baselines/MMCD/run_MMCD_original.py',
 'run_MPOGAN_original.py': 'models/baselines/MPOGAN/run_MPOGAN_original.py',
 'run_PGD_Diff.py': 'train/run_PGD_Diff.py',
 'run_PGD_Diff_original.py': 'train/run_PGD_Diff.py',
 'run_PGD_Diff_seed2025_epoch150.py': 'ablation/checkpoint_sensitivity/run_PGD_Diff_seed2025_epoch150.py',
 'run_PGD_seed2027_best_sample.py': 'script/other_analysis/historical/run_PGD_seed2027_best_sample.py',
 'run_WAE_PSO_original.py': 'models/baselines/WAE_PSO/run_WAE_PSO_original.py',
 'run_no_contrastive_same_arch.py': 'ablation/run_no_contrastive_same_arch.py',
 'run_prefix_MLP.py': 'train/run_prefix_MLP.py',
 'run_prefix_MLP_joint20.py': 'train/run_prefix_MLP.py',
 'run_single_modality_checkpoint_sampling.py': 'ablation/run_single_modality_checkpoint_sampling.py',
 'run_single_modality_local.py': 'ablation/run_single_modality_local.py',
 'run_single_modality_sampling_server1.py': 'ablation/run_single_modality_sampling_server1.py',
 'run_structure_AB45.py': 'ablation/run_structure_AB45.py',
 'run_structure_AB45_base.py': 'ablation/run_structure_AB45_base.py',
 'sample_seed2025_periodic.py': 'ablation/checkpoint_sensitivity/sample_seed2025_periodic.py',
 'script/FigureS4_S5/FigureS4_S5_structure_evidence_common.py': 'ablation/FigureS4_S5_structure_evidence_common.py',
 'train_AMP_GPT.py': 'models/baselines/AMP_Designer/train_AMP_GPT.py',
 'train_prompt_contrast.py': 'models/baselines/AMP_Designer/train_prompt_contrast.py'}

def script_path(name):
    """Resolve an original entry filename after relocation; fail on unknown names."""
    key = str(name).replace('\\', '/')
    if key in SCRIPT_PATHS:
        return ROOT / SCRIPT_PATHS[key]
    matches = [v for k, v in SCRIPT_PATHS.items() if Path(k).name == key]
    if len(matches) == 1:
        return ROOT / matches[0]
    candidate = ROOT / key
    if candidate.is_file(): return candidate
    raise FileNotFoundError('Unknown project script: ' + key)
def configure():
    # Root first, helpers next; snapshot callers may subsequently prepend native sources.
    folders = [ROOT, ROOT/'util/runtime', ROOT/'ablation',
               ROOT/'models/baselines/AMP_Designer', ROOT/'models/baselines/MMCD',
               ROOT/'models/prefix_tuned', ROOT/'ablation/checkpoint_sensitivity', ROOT/'train', ROOT/'data/scripts']
    for folder in reversed(folders):
        value = str(folder)
        if value not in sys.path: sys.path.insert(0, value)
configure()
