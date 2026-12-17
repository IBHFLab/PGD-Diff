#!/usr/bin/env python
"""
通用抗癌肽序列生成脚本
使用冻结的通用 PGD-Diff 权重 weights/generators/PGD-Diff.ckpt 生成序列。
支持动态长度分布与命令行覆盖参数。
"""

# Resolve imports and project paths independently of this entry point location.
import sys as _pgd_sys
from pathlib import Path as _PgdPath
_pgd_base = next(p for p in _PgdPath(__file__).resolve().parents if (p / "util" / "_project_layout.py").is_file())
_pgd_sys.path.insert(0, str(_pgd_base))
from util._project_layout import ROOT as _PGD_ROOT, script_path as _pgd_script_path
import os
import sys
import argparse
import random
import traceback
import contextlib
from pathlib import Path

os.environ.setdefault('USE_TF', '0')
os.environ.setdefault('HF_HUB_OFFLINE', '1')
os.environ.setdefault('TRANSFORMERS_OFFLINE', '1')
try:
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')
    sys.stderr.reconfigure(encoding='utf-8', errors='replace')
except Exception:
    pass

# util.constant 通过相对路径读取 data/source/fasta/ACP.fasta，固定工作目录到项目根目录。
os.chdir(_PGD_ROOT)

import torch
import numpy as np
from Bio.SeqRecord import SeqRecord
from Bio.Seq import Seq
from Bio import SeqIO
from models.PGD_Diff import PGD_Diff  # 导入模型类

# 配置参数（可用命令行参数覆盖）
CONFIG = {
    "num_sequences": 10000,       # 总生成序列数
    "min_length": 5,             # 最小长度
    "max_length": 50,             # 最大长度
    "target_distribution": {
        "Peptides_5-15": (5, 15, 0.25),   # 短肽组: min, max, 占比
        "Peptides_16-25": (16, 25, 0.25), # 中短肽组
        "Peptides_26-35": (26, 35, 0.25), # 中长肽组
        "Peptides_36-50": (36, 50, 0.25)  # 长肽组
    },
    "checkpoint_path": "weights/generators/PGD-Diff.ckpt",
    "output_dir": "data/output/test",
    "output_file": "pgd_diff_10000.fasta",
    "seed": 2026,                # 随机种子
    "model_config": {
        'n_timestep': 200,
        'beta_schedule': 'linear',
        'beta_start': 1e-7,
        'beta_end': 0.01,
        'temperature': 0.1,
        'learning_rate_struct': 1e-3,
        'learning_rate_seq': 1e-3,
        'learning_rate_cont': 1e-3
    }
}


def resolve_path(path):
    p = Path(path)
    return p if p.is_absolute() else (_PGD_ROOT / p)


def set_seed(seed):
    """设置随机种子确保结果可复现"""
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    print(f"随机种子设置为: {seed}")


def generate_lengths(distribution, num_sequences):
    """根据目标分布生成长度列表"""
    group_counts = {}
    length_list = []

    # 计算每组应得的序列数量（平均分配）
    groups = list(distribution.keys())
    base_count = num_sequences // len(groups)  # 每组基础数量
    remainder = num_sequences % len(groups)    # 余数

    for i, (group, (min_len, max_len, _)) in enumerate(distribution.items()):
        count = base_count + (1 if i < remainder else 0)
        group_counts[group] = {
            "count": count,
            "min": min_len,
            "max": max_len
        }

    # 生成长度列表
    for group, info in group_counts.items():
        for _ in range(info["count"]):
            length = random.randint(info["min"], info["max"])
            length_list.append(length)

    # 打乱顺序
    random.shuffle(length_list)

    # 打印分布信息
    print("长度分布设置:")
    for group, info in group_counts.items():
        print(f" - {group}组 ({info['min']}-{info['max']}残基): {info['count']}条序列")

    return length_list


def _align_legacy_node_norm(state_dict, model):
    """Align torch_geometric LayerNorm affine params across versions.

    torch_geometric 2.0.x stored EGCL node_norm weight/bias as shape [1];
    newer versions expect [hidden_dim]. A scalar is broadcast over channels, so
    expanding it to the model's shape preserves the forward computation.
    """
    target = model.state_dict()
    for key, value in list(state_dict.items()):
        if '.node_norm.' in key and key in target and value.numel() == 1:
            expected = target[key]
            if tuple(value.shape) != tuple(expected.shape):
                state_dict[key] = value.reshape(1).expand_as(expected).clone()
    return state_dict


def load_model(checkpoint_path, model_config):
    """加载预训练通用 PGD-Diff 模型（严格匹配检查点状态字典）"""
    try:
        ckpt_path = resolve_path(checkpoint_path)
        print(f"从 {ckpt_path} 加载模型...")
        if not ckpt_path.is_file():
            print(f"检查点文件不存在: {ckpt_path}")
            return None

        model = PGD_Diff(**model_config)

        checkpoint = torch.load(str(ckpt_path), map_location='cpu', weights_only=False)
        state_dict = checkpoint['state_dict'] if isinstance(checkpoint, dict) and 'state_dict' in checkpoint else checkpoint
        state_dict = _align_legacy_node_norm(state_dict, model)
        model.load_state_dict(state_dict, strict=True)
        model.eval()
        for p in model.parameters():
            p.requires_grad_(False)

        device = 'cuda' if torch.cuda.is_available() else 'cpu'
        model.to(device)
        if hasattr(model, 'seq_constant_data') and isinstance(model.seq_constant_data, torch.Tensor):
            model.seq_constant_data = model.seq_constant_data.to(device)

        print("模型加载成功！")
        print(f"模型参数数量: {sum(p.numel() for p in model.parameters()):,}")
        print(f"使用设备: {device}")
        return model

    except Exception as e:
        print(f"加载模型失败: {str(e)}")
        traceback.print_exc()
        return None


def generate_sequences(model, num_sequences, length_list):
    """使用 PGD-Diff 通用模型生成抗癌肽序列"""
    print(f"\n开始使用 PGD-Diff 通用模型生成 {num_sequences} 条肽序列...")

    try:
        # 屏蔽模型内部每步的调试打印（例如无 prefix 时的 skipped prefix 警告）。
        with open(os.devnull, 'w', encoding='utf-8') as sink, contextlib.redirect_stdout(sink):
            sequences, _, _ = model.denoise_seq_sample(
                n_seq=num_sequences,
                seq_length=length_list,
                fasta_out_statue=False
            )

        print("\n部分生成序列示例:")
        for i, seq in enumerate(sequences[:10]):
            print(f"肽 {i+1}: {seq} (长度: {len(seq)})")

        length_stats = {}
        for seq in sequences:
            length = len(seq)
            length_stats[length] = length_stats.get(length, 0) + 1

        print("\n实际长度分布:")
        for length, count in sorted(length_stats.items()):
            print(f" - {length}个残基: {count}条序列")

        return sequences

    except Exception as e:
        print(f"生成失败: {str(e)}")
        raise RuntimeError("肽序列生成失败，无法继续") from e


def save_sequences(sequences, output_dir, output_file):
    """保存序列到FASTA文件"""
    if not sequences:
        print("\n没有序列需要保存")
        return None

    out_dir = resolve_path(output_dir)
    os.makedirs(out_dir, exist_ok=True)
    output_path = out_dir / output_file

    records = []
    for i, seq in enumerate(sequences):
        records.append(SeqRecord(
            Seq(seq),
            id=f"PGD_Diff_{i+1:05d}",
            description=f"Length={len(seq)}"
        ))

    SeqIO.write(records, str(output_path), "fasta")
    print(f"\n序列已保存至: {output_path}")
    return str(output_path)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="使用 PGD-Diff 通用权重生成抗癌肽序列")
    parser.add_argument('--n', dest='num_sequences', type=int, default=None, help='生成序列总条数（覆盖 CONFIG）')
    parser.add_argument('--seed', type=int, default=None, help='随机种子')
    parser.add_argument('--checkpoint', type=str, default=None, help='模型权重路径，默认 weights/generators/PGD-Diff.ckpt')
    parser.add_argument('--output-dir', type=str, default=None, help='输出目录')
    parser.add_argument('--output-file', type=str, default=None, help='输出 FASTA 文件名')
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    config = dict(CONFIG)
    if args.num_sequences is not None:
        if args.num_sequences < 1:
            raise ValueError('--n 必须大于 0')
        config["num_sequences"] = args.num_sequences
    if args.seed is not None:
        config["seed"] = args.seed
    if args.checkpoint is not None:
        config["checkpoint_path"] = args.checkpoint
    if args.output_dir is not None:
        config["output_dir"] = args.output_dir
    if args.output_file is not None:
        config["output_file"] = args.output_file

    print("\n" + "=" * 60)
    print("抗癌肽序列生成系统 - PGD-Diff 通用生成")
    print("=" * 60)
    print(f"PyTorch版本: {torch.__version__}")
    print(f"CUDA可用: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"使用设备: {torch.cuda.get_device_name(0)}")

    set_seed(config["seed"])

    ckpt_path = resolve_path(config["checkpoint_path"])
    if not ckpt_path.is_file():
        print(f"\n错误: 检查点文件 {ckpt_path} 不存在")
        return 1

    length_list = generate_lengths(config["target_distribution"], config["num_sequences"])

    model = load_model(str(ckpt_path), config["model_config"])
    if not model:
        return 1

    sequences = generate_sequences(model, config["num_sequences"], length_list)
    save_sequences(sequences, config["output_dir"], config["output_file"])

    print("\n序列生成完成！")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
