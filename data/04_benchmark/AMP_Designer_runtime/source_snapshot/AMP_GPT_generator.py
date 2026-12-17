import time
import torch
import argparse
import numpy as np
import pandas as pd
from transformers import GPT2LMHeadModel, BertTokenizer
import torch.nn.functional as F


def setup_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model_path', default="D:/jupyter_code/AMP-Designer-main/prompt_model", type=str)
    parser.add_argument('--vocab_path', default="D:/jupyter_code/AMP-Designer-main/voc/vocab.txt", type=str)
    parser.add_argument('--batch_size', default=128, type=int)
    parser.add_argument('--max_length', default=32, type=int, help='max length of generated sequences')
    return parser.parse_args()


def decode(token_sequence, tokenizer):
    """将 token 字符串列表拼接成氨基酸序列，遇到特殊 token 停止"""
    special_tokens = {tokenizer.pad_token, tokenizer.sep_token, 
                      tokenizer.cls_token, tokenizer.unk_token, 
                      tokenizer.eos_token, tokenizer.mask_token}
    chars = []
    for token in token_sequence:
        if token in special_tokens:
            break
        chars.append(token)
    return "".join(chars)


def predict(model, tokenizer, batch_size, max_length, device):
    model.eval()
    time1 = time.time()

    # 用 [CLS] 开头（与你训练时一致）
    start_token = tokenizer.cls_token_id
    if start_token is None:
        start_token = tokenizer.pad_token_id or 0
    print(f"Start token id: {start_token}, token: '{tokenizer.convert_ids_to_tokens(start_token)}'")

    input_tensor = torch.full((batch_size, 1), start_token, dtype=torch.long).to(device)

    finished = torch.zeros(batch_size, 1, dtype=torch.uint8).to(device)
    Seq_list = []
    all_token_ids = []   # 存储 id 用于调试

    with torch.no_grad():
        for step in range(max_length):
            outputs = model(input_tensor)
            logits = outputs.logits[:, -1, :]
            probs = F.softmax(logits, dim=-1)

            next_ids = torch.multinomial(probs, 1)  # [batch, 1]
            all_token_ids.append(next_ids.cpu().numpy())

            # 打印第一批第一个样本的生成信息
            if step < 5:   # 只打印前5步
                token_id = next_ids[0, 0].item()
                token_str = tokenizer.convert_ids_to_tokens(token_id)
                print(f"Step {step}: id={token_id}, token='{token_str}', prob={probs[0, token_id].item():.4f}")

            # 判断结束
            eos_flags = (next_ids == tokenizer.sep_token_id)
            finished = torch.ge(finished + eos_flags, 1)
            if torch.prod(finished) == 1:
                print(f"All sequences finished at step {step+1}")
                break

            # 转为字符串并保存
            next_tokens = tokenizer.convert_ids_to_tokens(next_ids.squeeze().tolist())
            Seq_list.append(next_tokens)
            input_tensor = torch.cat((input_tensor, next_ids.detach()), 1)

    print("Total steps generated:", len(Seq_list))
    # 打印所有 token id 以便分析
    print("All token ids (batch0):", [step_ids[0,0] for step_ids in all_token_ids])
    if Seq_list:
        Seq_list = np.array(Seq_list).T
    else:
        Seq_list = np.array([])
    print("time cost: {:.2f}s".format(time.time() - time1))
    return Seq_list


def main():
    args = setup_args()

    # 1. 加载与训练时完全相同的 tokenizer
    tokenizer = BertTokenizer(vocab_file=args.vocab_path)
    # 设置特殊 token id（如果词表中已有 [PAD], [CLS], [SEP] 等，则自动识别）
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.unk_token or '[PAD]'
    if tokenizer.sep_token is None:
        tokenizer.sep_token = '[SEP]'
    if tokenizer.cls_token is None:
        tokenizer.cls_token = '[CLS]'

    # 2. 加载 AMP‑GPT 模型（只加载权重，config 会自动读取）
    model = GPT2LMHeadModel.from_pretrained(args.model_path)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)

    # 3. 批量生成
    all_seqs = []
    for i in range(100):  # 生成 100 批
        print(f"Generating batch {i+1}/100...")
        seq_tokens = predict(model, tokenizer, args.batch_size, args.max_length, device)
        all_seqs.extend(seq_tokens)

    args.batch_size = 2
    seq_tokens = predict(model, tokenizer, 2, args.max_length, device)

    # 4. 解码并保存
    output = [decode(tokens, tokenizer) for tokens in all_seqs]
    output_df = pd.DataFrame(output)
    output_df.to_csv('generate_seq.csv', index=False, header=False, sep=' ')
    print("Sequences saved to generate_seq.csv")


if __name__ == '__main__':
    main()