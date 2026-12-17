import time
import torch
import argparse
import numpy as np
import pandas as pd
import os
from transformers import GPT2LMHeadModel
import torch.nn.functional as F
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
        if isinstance(ids, torch.Tensor):
            ids = ids.tolist()
        return [self.id_to_token.get(i, self.unk_token) for i in ids]

    def __len__(self):
        return self.vocab_size


def setup_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model_path', default="", type=str, help='')
    parser.add_argument('--vocab_path', default="./voc/vocab.txt", type=str, help='')
    parser.add_argument('--batch_size', default=128, type=int, help='batch size')
    parser.add_argument('--top_k', default=10, type=int, help='top k sampling')
    parser.add_argument('--top_p', default=1.0, type=float, help='nucleus sampling')
    parser.add_argument('--n_tokens', default=10, type=int, help='soft prompt length')
    return parser.parse_args()


def top_k_top_p_filtering(logits, top_k=0, top_p=1.0, filter_value=-float('Inf'), min_tokens_to_keep=1):
    """
    logits shape: (batch_size, vocab_size) or (batch_size, 1, vocab_size)
    Returns filtered logits of the same shape.
    """
    # 保证输入是三维，处理完再 reshape 回去
    original_ndim = logits.ndim
    if original_ndim == 2:
        logits = logits.unsqueeze(1)  # (batch, 1, vocab)

    top_p = float(top_p)
    if top_k > 0:
        top_k = min(max(top_k, min_tokens_to_keep), logits.size(-1))
        # 计算每个 batch 的 top-k 阈值
        topk_vals, _ = torch.topk(logits, top_k, dim=-1)
        threshold = topk_vals[..., -1, None]  # (batch, 1, 1)
        indices_to_remove = logits < threshold
        logits = logits.masked_fill(indices_to_remove, filter_value)

    if top_p > 0.0 and top_p < 1.0:
        sorted_logits, sorted_indices = torch.sort(logits, descending=True, dim=-1)
        cumulative_probs = sorted_logits.softmax(dim=-1).cumsum(dim=-1)

        # 移除累积概率超过 top_p 的 token
        sorted_indices_to_remove = cumulative_probs > top_p
        if min_tokens_to_keep > 1:
            sorted_indices_to_remove[..., :min_tokens_to_keep - 1] = 0
        # 向右平移，保证第一个超过阈值的 token 也被保留
        sorted_indices_to_remove[..., 1:] = sorted_indices_to_remove[..., :-1].clone()
        sorted_indices_to_remove[..., 0] = 0

        # 将排序后的掩码映射回原始索引
        indices_to_remove = torch.zeros_like(logits, dtype=torch.bool)
        indices_to_remove = indices_to_remove.scatter(
            dim=-1, index=sorted_indices, src=sorted_indices_to_remove
        )
        logits = logits.masked_fill(indices_to_remove, filter_value)

    if original_ndim == 2:
        logits = logits.squeeze(1)
    return logits


def decode(tokens_list):
    """将 token 字符串列表解码为氨基酸序列"""
    chars = []
    for token in tokens_list:
        if token in ['[PAD]', '[CLS]', '[SEP]', '[UNK]', '[MASK]']:
            break
        chars.append(token.upper())
    return "".join(chars)


def predict(args, model, tokenizer, batch_size, text=""):
    device = next(model.parameters()).device
    model.eval()
    time1 = time.time()
    max_length = 34

    # 构造 soft prompt + 起始 token
    prompt_ids = list(range(args.n_tokens))          # [0, ..., 9]
    start_token = tokenizer.cls_token_id
    prompt_ids.append(start_token)                   # [0,...,9, 2]
    input_ids = prompt_ids[:args.n_tokens + 1]

    input_tensor = torch.zeros(batch_size, len(input_ids)).long().to(device)
    for i, tid in enumerate(input_ids):
        input_tensor[:, i] = tid

    Seq_list = []
    finished = torch.zeros(batch_size, 1, dtype=torch.bool).to(device)

    with torch.no_grad():
        for _ in range(max_length):
            outputs = model(input_ids=input_tensor)
            logits = outputs.logits[:, -1, :]        # (batch_size, vocab_size)

            logits = top_k_top_p_filtering(logits, top_k=args.top_k, top_p=args.top_p)
            probs = F.softmax(logits, dim=-1)
            next_token = torch.multinomial(probs, 1) # (batch, 1)

            eos_mask = (next_token == tokenizer.sep_token_id).squeeze(1)
            finished = finished | eos_mask.unsqueeze(1)
            if finished.all():
                break

            next_tokens = tokenizer.convert_ids_to_tokens(next_token.squeeze(1))
            Seq_list.append(next_tokens)
            input_tensor = torch.cat((input_tensor, next_token), dim=1)

    if Seq_list:
        Seq_list = np.array(Seq_list).T
    else:
        Seq_list = np.array([])
    print("time cost: {:.2f}s".format(time.time() - time1))
    return Seq_list


def get_parameter_number(model):
    total_num = sum(p.numel() for p in model.parameters())
    trainable_num = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {'Total': total_num, 'Trainable': trainable_num}


if __name__ == '__main__':
    args = setup_args()
    vocab_path = args.vocab_path if args.vocab_path else './voc/vocab.txt'
    prompt_model_dir = 'D:/jupyter_code/AMP-Designer-main/final_prompt_model'
    n_tokens = args.n_tokens

    tokenizer = SimpleTokenizer(vocab_path)

    # 加载模型
    model = GPT2LMHeadModel.from_pretrained(prompt_model_dir)
    s_wte = SoftEmbedding(model.get_input_embeddings(),
                          n_tokens=n_tokens,
                          initialize_from_vocab=False)
    model.set_input_embeddings(s_wte)

    # 加载权重
    bin_path = os.path.join(prompt_model_dir, 'pytorch_model.bin')
    safetensor_path = os.path.join(prompt_model_dir, 'model.safetensors')
    if os.path.exists(bin_path):
        state_dict = torch.load(bin_path, map_location='cpu')
    elif os.path.exists(safetensor_path):
        from safetensors.torch import load_file
        state_dict = load_file(safetensor_path)
    else:
        raise FileNotFoundError(f"No model weights in {prompt_model_dir}")

    missing, unexpected = model.load_state_dict(state_dict, strict=False)
    print(f"Model loaded. Missing keys: {missing}, Unexpected keys: {unexpected}")
    if 'lm_head.weight' in missing:
        print("Note: lm_head.weight is tied with wte.weight, therefore it's expected to be missing.")

    # 生成
    output = []
    Seq_all = []
    for i in range(100):
        print(f"Batch {i+1}/100")
        Seq_list = predict(args, model, tokenizer, batch_size=args.batch_size)
        Seq_all.extend(Seq_list)

    for seq_tokens in Seq_all:
        output.append(decode(seq_tokens))

    output_df = pd.DataFrame(output)
    output_df.to_csv('amp_prompt_topk.csv', index=False, header=False, sep=' ')
    print(f"Sequences saved to amp_prompt_topk.csv") 