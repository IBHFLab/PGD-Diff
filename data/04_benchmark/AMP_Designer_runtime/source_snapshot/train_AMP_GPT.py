import os
import random
import time
import csv
import torch
import argparse
import numpy as np
import pandas as pd
from tqdm.auto import tqdm
from torch.optim import AdamW
from transformers import get_scheduler, GPT2Config
from torch.utils.data import Dataset, DataLoader
from transformers.models.gpt2 import GPT2LMHeadModel
from torch.nn import CrossEntropyLoss

from early_stop.pytorchtools import EarlyStopping


# ================= 自定义简易分词器 =================
class SimpleTokenizer:
    """针对氨基酸字符级词表（每行一个token）的简易tokenizer"""
    def __init__(self, vocab_file):
        with open(vocab_file, 'r', encoding='utf-8') as f:
            tokens = [line.strip() for line in f if line.strip()]
        self.token_to_id = {tok: i for i, tok in enumerate(tokens)}
        self.id_to_token = {i: tok for tok, i in self.token_to_id.items()}
        self.vocab_size = len(tokens)

        # 特殊token属性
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
        """将氨基酸序列转换为token id列表，忽略空格，小写自动转大写"""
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


# ================= 数据集与工具函数 =================
class MyDataset(Dataset):
    def __init__(self, data_list):
        self.data_list = data_list

    def __getitem__(self, index):
        return self.data_list[index]

    def __len__(self):
        return len(self.data_list)


def setup_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model_path', default="", type=str, help='')
    parser.add_argument('--vocab_path', default="", type=str, help='')
    parser.add_argument('--save_model_path', default="small_save_model", type=str, help='')
    parser.add_argument('--final_model_path', default="small_final_model", type=str, help='')
    parser.add_argument('--train_raw_path', default='train_raw_data.txt', type=str, help='')
    parser.add_argument('--eval_raw_path', default='test_raw_data.txt', type=str, help='')
    parser.add_argument('--batch_size', default=64, type=int, required=False, help='batch size')
    parser.add_argument('--epochs', default=100, type=int, required=False, help='epochs')
    parser.add_argument('--warmup_steps', default=1000, type=int, required=False, help='warm up steps')
    parser.add_argument('--lr', default=5e-3, type=float, required=False, help='learn rate')
    parser.add_argument('--max_grad_norm', default=1.0, type=float, required=False)
    parser.add_argument('--log_step', default=10, type=int, required=False, help='print log steps')
    parser.add_argument('--steps_per_epoch', default=200, type=int,
                        help='每个epoch最多训练的batch数，设为-1则训练整个数据集')
    return parser.parse_args()


def calculate_loss_and_accuracy(outputs, labels, device, pad_token_id):
    logits = outputs.logits
    shift_logits = logits[..., :-1, :].contiguous()
    shift_labels = labels[..., 1:].contiguous().to(device)

    loss_fct = CrossEntropyLoss(ignore_index=pad_token_id, reduction='sum')
    loss = loss_fct(shift_logits.view(-1, shift_logits.size(-1)), shift_labels.view(-1))

    _, preds = shift_logits.max(dim=-1)
    not_ignore = shift_labels.ne(pad_token_id)
    num_targets = not_ignore.long().sum().item()

    correct = (shift_labels == preds) & not_ignore
    correct = correct.float().sum()

    accuracy = correct / num_targets
    loss = loss / num_targets
    return loss, accuracy


def collate_fn(batch, pad_token_id):
    input_ids = []
    input_lens_list = [len(w) for w in batch]
    max_input_len = max(input_lens_list)
    for btc_idx in range(len(batch)):
        input_len = len(batch[btc_idx])
        padded = batch[btc_idx] + [pad_token_id] * (max_input_len - input_len)
        input_ids.append(padded)
    return torch.tensor(input_ids, dtype=torch.long)


def data_loader(args, train_data_path, tokenizer, shuffle):
    data_list = []
    eval_data_list = []

    with open(train_data_path, "r") as f:
        reader = csv.reader(f)
        data = list(reader)
    print("数据总行数:{}".format(len(data)))

    random.shuffle(data)
    split_id = len(data) // 10
    train_data = data[split_id:]
    eval_data = data[:split_id]

    for data_i in tqdm(train_data):
        seq = data_i[0].strip()
        token_ids = tokenizer.encode(seq)          # 直接编码，无需加空格
        data_list.append(token_ids)

    dataset = MyDataset(data_list)
    # 使用 partial 固定 pad_token_id 参数
    from functools import partial
    custom_collate = partial(collate_fn, pad_token_id=tokenizer.pad_token_id)
    dataloader = DataLoader(dataset=dataset,
                            batch_size=args.batch_size,
                            shuffle=shuffle,
                            collate_fn=custom_collate)

    for data_i in tqdm(eval_data):
        seq = data_i[0].strip()
        token_ids = tokenizer.encode(seq)
        eval_data_list.append(token_ids)

    eval_dataset = MyDataset(eval_data_list)
    eval_dataloader = DataLoader(dataset=eval_dataset,
                                 batch_size=args.batch_size,
                                 shuffle=shuffle,
                                 collate_fn=custom_collate)

    # 打印第一个样本用于确认
    if data_list:
        print("第一个训练样本 token IDs:", data_list[0])
        print("解码:", tokenizer.convert_ids_to_tokens(data_list[0]))

    return dataloader, eval_dataloader


def train(args, model, dataloader, eval_dataloader, tokenizer):
    num_training_steps = args.epochs * len(dataloader)
    optimizer = AdamW(model.parameters(), lr=args.lr)
    lr_scheduler = get_scheduler(
        name="linear",
        optimizer=optimizer,
        num_warmup_steps=args.warmup_steps,
        num_training_steps=num_training_steps
    )
    device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
    model.to(device)
    model.train()
    batch_steps = 0
    early_stopping = EarlyStopping(patience=5, verbose=False)

    for epoch in range(args.epochs):
        epoch_loss_list = []
        print("\n***********")
        print(optimizer.state_dict()['param_groups'][0]['lr'])
        print("***********\n")

        epoch_step = 0  # 当前epoch内的步数计数器
        for batch in dataloader:
            epoch_step += 1
            batch_steps += 1

            inputs = {"input_ids": batch.to(device)}
            outputs = model(**inputs, labels=batch.to(device))
            loss, acc = calculate_loss_and_accuracy(outputs, batch.to(device), device,
                                                    pad_token_id=tokenizer.pad_token_id)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.max_grad_norm)
            optimizer.step()
            lr_scheduler.step()
            optimizer.zero_grad()

            if batch_steps % args.log_step == 0:
                print("train epoch {}/{}, batch {}/{}, loss {}, accuracy {}".format(
                    epoch, args.epochs,
                    batch_steps,
                    num_training_steps,
                    loss, acc,
                ))

            epoch_loss_list.append(loss.cpu().detach().numpy())

            # 如果设置了 steps_per_epoch，且当前epoch步数达到限制，则跳出本epoch
            if args.steps_per_epoch > 0 and epoch_step >= args.steps_per_epoch:
                print(f"Epoch {epoch} 提前结束，已完成 {args.steps_per_epoch} 个 batch")
                break

        epoch_loss = evaluate(model, eval_dataloader, device, tokenizer.pad_token_id)
        early_stopping(epoch_loss, model, args.save_model_path)

        model_to_save = model.module if hasattr(model, 'module') else model
        model_to_save.save_pretrained(args.final_model_path)


def evaluate(model, dataloader, device, pad_token_id):
    model.to(device)
    model.eval()
    loss_list, acc_list = [], []
    with torch.no_grad():
        for batch in dataloader:
            inputs = {"input_ids": batch.to(device)}
            outputs = model(**inputs, labels=batch.to(device))
            loss, acc = calculate_loss_and_accuracy(outputs, batch.to(device), device,
                                                    pad_token_id=pad_token_id)
            loss_list.append(float(loss))
            acc_list.append(float(acc))

    avg_loss = np.mean(loss_list)
    print("loss: {},".format(avg_loss),
          "accuracy: {}.".format(np.mean(acc_list)))
    return avg_loss


# ================= 主程序 =================
if __name__ == '__main__':
    args = setup_args()
    args.model_path, args.vocab_path = '', './voc/vocab.txt'
    args.train_raw_path = './data/uniprot/uniport_seq.csv'

    # 使用自定义 tokenizer
    tokenizer = SimpleTokenizer(args.vocab_path)

    # 简单测试 tokenizer
    print("========== Tokenizer Test ==========")
    test_seq = "AVDMTQTSTMIAGTPGYIDP"
    ids = tokenizer.encode(test_seq)
    tokens = tokenizer.convert_ids_to_tokens(ids)
    print("Test sequence:", test_seq)
    print("Encoded IDs:", ids)
    print("Decoded tokens:", tokens)
    if tokenizer.unk_token_id in ids:
        print("❌ ERROR: Tokenizer still produces [UNK]!")
    else:
        print("✅ SUCCESS: No [UNK] detected.")
    print("====================================\n")

    # 模型配置（直接使用 tokenizer 中的特殊 token id）
    model_config = GPT2Config(
        architectures=["GPT2LMHeadModel"],
        model_type="GPT2LMHeadModel",
        vocab_size=tokenizer.vocab_size,
        n_positions=50,
        n_ctx=50,
        n_embd=768,
        n_layer=12,
        n_head=8,
        bos_token_id=tokenizer.bos_token_id,
        eos_token_id=tokenizer.eos_token_id,
        pad_token_id=tokenizer.pad_token_id,
        mask_token_id=tokenizer.mask_token_id,
        task_specific_params={
            "text-generation": {
                "do_sample": True,
                "max_length": 34
            }
        }
    )
    model = GPT2LMHeadModel(config=model_config)

    # 加载数据
    train_dataloader, eval_dataloader = data_loader(args, args.train_raw_path, tokenizer=tokenizer, shuffle=True)

    # 开始训练
    train(args, model, train_dataloader, eval_dataloader, tokenizer)