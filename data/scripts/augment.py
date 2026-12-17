import argparse
import random
import os
from tqdm import tqdm

# ============================================================================
# 1. 氨基酸物理化学性质分组 (基于标准生化性质)
# ============================================================================
AMINO_ACID_GROUPS = {
    'hydrophobic': ['A', 'V', 'L', 'I', 'M', 'F', 'W'],  # 疏水性
    'polar':       ['S', 'T', 'N', 'Q', 'Y', 'C'],       # 极性（不带电）
    'positive':    ['K', 'R', 'H'],                       # 正电荷（碱性）
    'negative':    ['D', 'E'],                            # 负电荷（酸性）
    'special':     ['P', 'G']                             # 特殊构象（脯氨酸、甘氨酸）
}

# 构建反向查找表：氨基酸 -> 所属分组
AA_TO_GROUP = {}
for group, aas in AMINO_ACID_GROUPS.items():
    for aa in aas:
        AA_TO_GROUP[aa] = group


class ConservativeAugmenter:
    """
    保守序列增强器：仅在相同物理化学性质的氨基酸组内进行随机替换。
    """
    def __init__(self, replace_prob=0.15):
        """
        Args:
            replace_prob (float): 每个氨基酸被替换的概率 (0.0 ~ 1.0)。
                                  建议设置在 0.10 ~ 0.20 之间。
        """
        self.replace_prob = replace_prob

    def augment(self, seq):
        """
        对单条序列进行保守替换增强。
        """
        seq = seq.upper()
        new_seq = []
        
        for aa in seq:
            # 如果是标准氨基酸且触发替换概率
            if aa in AA_TO_GROUP and random.random() < self.replace_prob:
                current_group = AA_TO_GROUP[aa]
                # 获取同组内的其他候选氨基酸（排除自身）
                candidates = [a for a in AMINO_ACID_GROUPS[current_group] if a != aa]
                
                if candidates:
                    new_seq.append(random.choice(candidates))
                else:
                    # 如果同组只有自己（理论上不会发生，但作为防御性编程），则保留原样
                    new_seq.append(aa)
            else:
                # 不替换，或遇到非标准氨基酸（如 X, B, Z 等），直接保留
                new_seq.append(aa)
                
        return ''.join(new_seq)


def process_data_file(input_path, output_path, prob, factor):
    """
    读取数据文件，执行增强，并写入新文件。
    """
    augmenter = ConservativeAugmenter(replace_prob=prob)
    
    # 统计信息
    total_original = 0
    total_augmented = 0
    
    # 先读取所有行以计算进度条
    with open(input_path, 'r', encoding='utf-8') as f:
        lines = [line.strip() for line in f if line.strip()]
        
    total_original = len(lines)
    
    with open(output_path, 'w', encoding='utf-8') as f_out:
        for line in tqdm(lines, desc="Augmenting Sequences"):
            # 解析格式: "[Label] Sequence"
            parts = line.split(' ', 1)
            if len(parts) != 2:
                print(f"⚠️ Warning: Skipping malformed line: {line}")
                continue
                
            label, seq = parts
            
            # 1. 写入原始序列
            f_out.write(f"{label} {seq}\n")
            
            # 2. 写入增强后的序列
            for _ in range(factor):
                aug_seq = augmenter.augment(seq)
                f_out.write(f"{label} {aug_seq}\n")
                total_augmented += 1

    print("\n" + "="*50)
    print("✅ Augmentation Complete!")
    print(f"📂 Input:  {input_path}")
    print(f"📂 Output: {output_path}")
    print(f"📊 Original Sequences: {total_original}")
    print(f"📊 Augmented Sequences Added: {total_augmented}")
    print(f"📊 Total Sequences in Output: {total_original + total_augmented}")
    print("="*50)


def main():
    parser = argparse.ArgumentParser(
        description="Conservative Substitution Augmenter for Peptide Sequences",
        formatter_class=argparse.RawTextHelpFormatter
    )
    
    parser.add_argument(
        '-i', '--input', 
        type=str, 
        required=True, 
        help="Path to the input text file (Format: '[Label] Sequence')"
    )
    parser.add_argument(
        '-o', '--output', 
        type=str, 
        default=None, 
        help="Path to the output file. (Default: input_filename_augmented.txt)"
    )
    parser.add_argument(
        '-p', '--prob', 
        type=float, 
        default=0.15, 
        help="Probability of replacing each amino acid (Default: 0.15)"
    )
    parser.add_argument(
        '-f', '--factor', 
        type=int, 
        default=3, 
        help="Number of augmented sequences to generate per original sequence (Default: 3)"
    )
    
    parser.add_argument('--seed',type=int,default=2025)
    args = parser.parse_args()
    random.seed(args.seed)
    
    if not os.path.exists(args.input):
        print(f"❌ Error: Input file '{args.input}' does not exist.")
        return
        
    if args.output is None:
        base_name = os.path.splitext(args.input)[0]
        args.output = f"{base_name}_augmented.txt"
        
    if os.path.exists(args.output): parser.error('Output already exists')
    print(f"🚀 Starting Conservative Augmentation...")
    print(f"🔹 Replace Probability: {args.prob}")
    print(f"🔹 Augmentation Factor: {args.factor}")
    
    process_data_file(args.input, args.output, args.prob, args.factor)


if __name__ == "__main__":
    main()
