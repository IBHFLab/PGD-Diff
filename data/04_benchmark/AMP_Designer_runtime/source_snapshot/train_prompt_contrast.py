import csv
import os
import random
import time
import torch
import argparse
import numpy as np
import pandas as pd
from tqdm.auto import tqdm
from torch.optim import AdamW
from transformers import get_scheduler, GPT2LMHeadModel
from torch.utils.data import Dataset, DataLoader, TensorDataset, RandomSampler, Subset
from torch.nn import CrossEntropyLoss

from early_stop.pytorchtools import EarlyStopping
from soft_prompt_embedding import SoftEmbedding


# ================= 自定义氨基酸分词器 =================
class SimpleTokenizer:
    def __init__(self, vocab_file):
        with open(vocab_file, 'r', encoding='utf-8') as f:
            tokens = [line.strip() for line in f if line.strip()]
        self.token_to_id = {tok: i for i, tok in enumerate(tokens)}
        self.id_to_token = {i: tok for tok, i in self.token_to_id.items()}
        self.vocab_size = len(tokens)

        self.pad_token = '[PAD]'
        self.unk_token = '[UNK]'
        self.cls_token = '[CLS]'
        self.sep_token = '[SEP]'
        self.mask_token = '[MASK]'
        self.bos_token = self.cls_token
        self.eos_token = self.sep_token

        self.pad_token_id = self.token_to_id.get(self.pad_token, 0)
        self.unk_token_id = self.token_to_id.get(self.unk_token, 1)
        self.cls_token_id = self.token_to_id.get(self.cls_token, 2)
        self.sep_token_id = self.token_to_id.get(self.sep_token, 3)
        self.mask_token_id = self.token_to_id.get(self.mask_token, 4)
        self.bos_token_id = self.cls_token_id
        self.eos_token_id = self.sep_token_id

    def encode(self, seq, add_special_tokens=True):
        ids = []
        for ch in seq:
            if ch.isspace():
                continue
            tid = self.token_to_id.get(ch.upper(), self.unk_token_id)
            ids.append(tid)
        if add_special_tokens:
            ids = [self.cls_token_id] + ids + [self.sep_token_id]
        return ids

    def convert_ids_to_tokens(self, ids):
        return [self.id_to_token.get(i, self.unk_token) for i in ids]

    def __len__(self):
        return self.vocab_size

    def save_pretrained(self, directory):
        vocab_path = os.path.join(directory, "vocab.txt")
        with open(vocab_path, 'w', encoding='utf-8') as f:
            for token, _ in sorted(self.token_to_id.items(), key=lambda x: x[1]):
                f.write(token + '\n')


# ================= 数据集加载 =================
def load_and_cache_examples(args, data_dir, tokenizer):
    if not os.path.isdir(data_dir):
        raise NotADirectoryError(f"路径不存在或不是目录: {data_dir}")

    csv_files = [f for f in os.listdir(data_dir) if f.endswith('.csv')]
    if not csv_files:
        raise FileNotFoundError(f"目录 {data_dir} 中没有找到 CSV 文件")
    print(f"找到 CSV 文件: {csv_files}")

    data = []
    for file_name in csv_files:
        file_path = os.path.join(data_dir, file_name)
        file_lower = file_name.lower()
        if 'acp' in file_lower and 'nonacp' not in file_lower:
            label = 1
            print(f"文件 {file_name} -> 正样本 (label=1)")
        elif 'nonacp' in file_lower:
            label = 0
            print(f"文件 {file_name} -> 负样本 (label=0)")
        else:
            raise ValueError(f"文件名 {file_name} 必须包含 'acp' 或 'nonacp' 关键词")

        with open(file_path, 'r', encoding='utf-8') as f:
            first_line = f.readline().strip()
            f.seek(0)
            has_header = any(kw in first_line.lower() for kw in ['id', 'index', 'seq', 'sequence', 'peptide'])
            reader = csv.reader(f)
            if has_header:
                next(reader)
                print(f"  检测到表头，已跳过")

            line_count = 0
            for idx, row in enumerate(reader):
                if not row or all(cell.strip() == '' for cell in row):
                    continue
                sequence = row[1].strip() if len(row) >= 2 else row[0].strip()
                if not sequence:
                    continue
                sample_id = f"{file_name}_{idx}"
                data.append([sequence, sample_id, label])
                line_count += 1
            print(f"  从 {file_name} 读取了 {line_count} 条序列")

    print(f"总共读取 {len(data)} 条序列")
    if len(data) == 0:
        raise ValueError("未从任何 CSV 文件中读取到有效序列")

    if args.balanced:
        pos_data = [d for d in data if d[2] == 1]
        neg_data = [d for d in data if d[2] == 0]
        if len(pos_data) > len(neg_data):
            neg_expand = neg_data * (len(pos_data) // len(neg_data))
            data = pos_data + neg_expand + random.sample(neg_data, len(pos_data) - len(neg_expand))
        elif len(neg_data) > len(pos_data):
            pos_expand = pos_data * (len(neg_data) // len(pos_data))
            data = neg_data + pos_expand + random.sample(pos_data, len(neg_data) - len(pos_expand))
        else:
            data = pos_data + neg_data
        print(f"均衡采样后，总样本数: {len(data)}")

    if args.sup_data_num > 0:
        label_to_data = {}
        for item in data:
            lbl = str(item[2])
            label_to_data.setdefault(lbl, []).append(item)
        sampled = []
        for lbl, items in label_to_data.items():
            if len(items) > args.sup_data_num:
                sampled.extend(random.sample(items, args.sup_data_num))
            else:
                sampled.extend(items)
        data = sampled
        print(f"限制每类样本数后，总样本数: {len(data)}")

    # 编码并截断到 max_seq_length
    max_len = args.max_seq_length
    all_ids = []
    for seq in [item[0] for item in data]:
        tokens = tokenizer.encode(seq)                     # 已包含 [CLS] 和 [SEP]
        if len(tokens) > max_len:
            tokens = tokens[:max_len-1] + [tokenizer.sep_token_id]  # 强制保留结束符
        all_ids.append(tokens)

    # Padding
    real_max = max(len(ids) for ids in all_ids) if all_ids else 0
    padded_ids = [ids + [tokenizer.pad_token_id] * (real_max - len(ids)) for ids in all_ids]
    all_input_ids = torch.tensor(padded_ids, dtype=torch.long)

    all_attention_mask = (all_input_ids != tokenizer.pad_token_id).long()
    all_token_type_ids = torch.zeros_like(all_input_ids)
    all_labels = torch.tensor([item[2] for item in data], dtype=torch.long)

    dataset = TensorDataset(all_input_ids, all_attention_mask, all_token_type_ids, all_labels)
    return dataset


def calculate_loss_and_accuracy_(outputs, labels, device, pad_token_id):
    logits = outputs.logits
    shift_logits = logits[..., 1:-1, :].contiguous()
    shift_labels = labels[..., 2:].contiguous().to(device)

    loss_fct = CrossEntropyLoss(ignore_index=pad_token_id, reduction='none')
    loss = loss_fct(shift_logits.view(-1, shift_logits.size(-1)), shift_labels.view(-1))
    loss = loss.view(-1, shift_logits.shape[1])

    not_ignore = shift_labels.ne(pad_token_id)
    return loss, not_ignore


def evaluate(model, dataloader, device, pad_token_id):
    model.eval()
    total_loss = 0.0
    total_count = 0
    with torch.no_grad():
        for batch in dataloader:
            batch = tuple(t.to(device) for t in batch)
            inputs = {"input_ids": batch[0], "labels": batch[0]}
            outputs = model(**inputs)
            loss, mask = calculate_loss_and_accuracy_(outputs, batch[0], device, pad_token_id)
            total_loss += loss.sum().item()
            total_count += mask.sum().item()
    return total_loss / total_count if total_count > 0 else 0.0


def prompt_contrast_train(args, model, train_dataset, tokenizer):
    n_total = len(train_dataset)
    indices = list(range(n_total))
    random.shuffle(indices)
    split = int(0.9 * n_total)
    train_indices, val_indices = indices[:split], indices[split:]
    train_subset = Subset(train_dataset, train_indices)
    val_subset = Subset(train_dataset, val_indices)

    train_sampler = RandomSampler(train_subset)
    train_dataloader = DataLoader(train_subset, sampler=train_sampler, batch_size=args.batch_size)
    val_dataloader = DataLoader(val_subset, batch_size=args.batch_size, shuffle=False)

    num_training_steps = args.epochs * len(train_dataloader)

    for param in model.transformer.parameters():
        param.requires_grad = False
    for param in model.lm_head.parameters():
        param.requires_grad = False
    model.transformer.wte.learned_embedding.requires_grad = True

    optimizer = AdamW([model.transformer.wte.learned_embedding], lr=args.lr)
    lr_scheduler = get_scheduler(
        name="linear", optimizer=optimizer,
        num_warmup_steps=args.warmup_steps,
        num_training_steps=num_training_steps
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    model.train()

    early_stopping = EarlyStopping(patience=5, verbose=False)
    batch_steps = 0

    # 清理旧保存目录
    for old_dir in [args.save_model_path, args.final_model_path]:
        if os.path.exists(old_dir):
            import shutil
            shutil.rmtree(old_dir)

    for epoch in range(args.epochs):
        epoch_loss_list = []
        print(f"\n--- Epoch {epoch+1}/{args.epochs} lr={optimizer.param_groups[0]['lr']:.2e} ---")
        for batch in tqdm(train_dataloader, desc=f"Epoch {epoch+1}", leave=False):
            batch_steps += 1
            batch = tuple(t.to(device) for t in batch)
            batch_0, _, _, batch_labels = batch

            pt_id = tokenizer.unk_token_id   # 1
            nt_id = tokenizer.mask_token_id  # 4

            pt_token = (torch.ones(batch_0.shape[0], 1) * pt_id).type_as(batch_0)
            nt_token = (torch.ones(batch_0.shape[0], 1) * nt_id).type_as(batch_0)

            seq_a = torch.cat((pt_token, batch_0), 1)
            seq_b = torch.cat((nt_token, batch_0), 1)

            inputs_neg = {"input_ids": seq_a, "labels": seq_a}
            inputs_pos = {"input_ids": seq_b, "labels": seq_b}

            outputs_a = model(**inputs_neg)
            loss_a, loss_mask = calculate_loss_and_accuracy_(outputs_a, seq_a, device, tokenizer.pad_token_id)
            loss_lengths = torch.sum(loss_mask, 1, keepdim=True).clamp(min=1)

            outputs_b = model(**inputs_pos)
            loss_b, _ = calculate_loss_and_accuracy_(outputs_b, seq_b, device, tokenizer.pad_token_id)

            gen_loss_a = (batch_labels == 0).to(torch.float32).unsqueeze(1) * loss_a / loss_lengths
            gen_loss_b = (batch_labels == 1).to(torch.float32).unsqueeze(1) * loss_b / loss_lengths
            gen_loss = torch.sum(gen_loss_a + gen_loss_b) / batch_0.shape[0]

            if args.sum_loss:
                loss_a_scalar = loss_a.sum(dim=1)
                loss_b_scalar = loss_b.sum(dim=1)
            else:
                loss_a_scalar = (loss_a / loss_lengths).sum(dim=1)
                loss_b_scalar = (loss_b / loss_lengths).sum(dim=1)

            class_logits = torch.stack((-loss_a_scalar, -loss_b_scalar), dim=1)
            class_labels = batch_labels

            if args.logit_scale:
                scale = model.logit_scale if not isinstance(model, (torch.nn.DataParallel, torch.nn.parallel.DistributedDataParallel)) else model.module.logit_scale
                class_logits *= scale
            if args.outbias:
                bias = model.bias if not isinstance(model, (torch.nn.DataParallel, torch.nn.parallel.DistributedDataParallel)) else model.module.bias
                class_logits += bias

            loss_fn = CrossEntropyLoss(ignore_index=tokenizer.pad_token_id)
            loss = loss_fn(class_logits, class_labels) * (1 - args.gen_weight) + args.gen_weight * gen_loss

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.max_grad_norm)
            optimizer.step()
            lr_scheduler.step()
            optimizer.zero_grad()

            if batch_steps % args.log_step == 0:
                print(f"train epoch {epoch+1}/{args.epochs}, batch {batch_steps}/{num_training_steps}, loss {loss.item():.4f}")

            epoch_loss_list.append(loss.item())

        val_loss = evaluate(model, val_dataloader, device, tokenizer.pad_token_id)
        print(f"Epoch {epoch+1} validation loss: {val_loss:.4f}")
        early_stopping(val_loss, model, args.save_model_path)

        if early_stopping.early_stop:
            print("Early stopping triggered")
            break

    # 保存最终模型
    output_dir = args.final_model_path
    os.makedirs(output_dir, exist_ok=True)
    if not early_stopping.early_stop:
        model_to_save = model.module if hasattr(model, "module") else model
        model_to_save.save_pretrained(output_dir)
        tokenizer.save_pretrained(output_dir)
        print(f"Final model saved to {output_dir}")
    else:
        # 将早停保存的最佳模型复制到 final_model_path
        for file_name in os.listdir(args.save_model_path):
            import shutil
            full_src = os.path.join(args.save_model_path, file_name)
            full_dst = os.path.join(output_dir, file_name)
            if os.path.isfile(full_src):
                shutil.copy2(full_src, full_dst)
        print(f"Best model copied to {output_dir}")


def setup_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model_path', default="", type=str)
    parser.add_argument('--vocab_path', default="", type=str)
    parser.add_argument('--save_model_path', default="prompt_model", type=str)
    parser.add_argument('--final_model_path', default="final_prompt_model", type=str)
    parser.add_argument('--train_raw_path', default='train_raw_data.txt', type=str)
    parser.add_argument('--eval_raw_path', default='test_raw_data.txt', type=str)
    parser.add_argument('--batch_size', default=64, type=int)
    parser.add_argument('--epochs', default=200, type=int)
    parser.add_argument('--warmup_steps', default=500, type=int)
    parser.add_argument('--lr', default=1e-4, type=float)
    parser.add_argument('--max_grad_norm', default=1.0, type=float)
    parser.add_argument('--log_step', default=10, type=int)
    parser.add_argument('--n_tokens', default=10, type=int)
    parser.add_argument("--max_seq_length", default=48, type=int,   # 设为 48 以留出前缀和位置嵌入余量
                        help="最大序列长度（含 CLS/SEP）")
    parser.add_argument('--sup_data_num', default=0, type=int)
    parser.add_argument("--balanced", action="store_true")
    parser.add_argument("--dropout", default=0.1, type=float)
    parser.add_argument("--gen_weight", default=0.9, type=float)
    parser.add_argument("--logit_scale", action="store_true")
    parser.add_argument("--threeway", action="store_true")
    parser.add_argument("--sum_loss", action="store_true")
    parser.add_argument("--outbias", action="store_true")
    return parser.parse_args()


if __name__ == '__main__':
    args = setup_args()
    args.vocab_path = './voc/vocab.txt'
    args.train_raw_path = 'D:/jupyter_code/AMP-Designer-main/data/prompt_data/'
    args.amp_gpt_path = 'D:/jupyter_code/AMP-Designer-main/small_final_model'

    tokenizer = SimpleTokenizer(args.vocab_path)

    # 测试 tokenizer
    test_ids = tokenizer.encode("ACDEFGHIKLMNPQRSTVWY")
    print("Tokenizer test:", tokenizer.convert_ids_to_tokens(test_ids))
    if tokenizer.unk_token_id in test_ids:
        print("⚠️ 仍有 [UNK]！请检查词表文件。")
        exit(1)

    model = GPT2LMHeadModel.from_pretrained(args.amp_gpt_path)
    s_wte = SoftEmbedding(model.get_input_embeddings(),
                          n_tokens=args.n_tokens,
                          initialize_from_vocab=False)
    model.set_input_embeddings(s_wte)

    train_dataset = load_and_cache_examples(args, args.train_raw_path, tokenizer)
    prompt_contrast_train(args, model, train_dataset, tokenizer)