import time
import torch
import argparse
import numpy as np
import os
from tqdm import tqdm
import torch.nn.functional as F
from transformers import GPT2LMHeadModel, GPT2Config

from AMP_distiilation import RNN
from utils import top_k_top_p_filtering, unique
from soft_prompt_embedding import SoftEmbedding


# ================= 自定义分词器 =================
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


class VocabWrapper:
    def __init__(self, tokenizer):
        self.vocab_size = tokenizer.vocab_size
        self.cls_token_id = tokenizer.cls_token_id
        self.vocab = tokenizer.token_to_id


def setup_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--batch_size', default=16, type=int)
    parser.add_argument('--lr', default=1e-3, type=float)
    parser.add_argument('--top_k', default=10, type=int)
    parser.add_argument('--top_p', default=1.0, type=float)
    parser.add_argument('--sigma', default=15, type=float)
    parser.add_argument('--n_steps', default=5000, type=int)
    parser.add_argument('--n_tokens', default=10, type=int, help='soft prompt length')
    return parser.parse_args()


def sample(args, model, tokenizer, batch_size, text=""):
    device = next(model.parameters()).device
    model.eval()
    max_length = 34

    # 使用 0 ~ n_tokens-1 作为 soft prompt 的虚拟 token
    prompt_ids = list(range(args.n_tokens))            # [0,1,...,9]
    encoded = tokenizer.encode(text)
    start_token = encoded[0] if encoded else tokenizer.cls_token_id
    prompt_ids.append(start_token)
    input_ids = prompt_ids

    input_tensor = torch.zeros(batch_size, len(input_ids)).long().to(device)
    for i, tid in enumerate(input_ids):
        input_tensor[:, i] = tid

    finished = torch.zeros(batch_size, 1, dtype=torch.uint8).to(device)
    log_probs_list = []
    sequences = []

    with torch.no_grad():
        for _ in range(max_length):
            outputs = model(input_ids=input_tensor)
            logits = outputs.logits

            logits = top_k_top_p_filtering(logits, top_k=args.top_k, top_p=args.top_p)
            probs = F.softmax(logits[:, -1, :], dim=-1)
            log_prob = F.log_softmax(logits[:, -1, :], dim=-1)

            next_token = torch.multinomial(probs, 1)
            sequences.append(next_token.view(-1, 1))
            log_probs_list.append(log_prob)

            eos_flags = (next_token == tokenizer.sep_token_id)
            finished = torch.ge(finished + eos_flags, 1)
            if torch.prod(finished) == 1:
                break

            input_tensor = torch.cat((input_tensor, next_token.detach()), dim=1)

    sequences = torch.cat(sequences, 1)
    return sequences.data, log_probs_list


def load_teacher(model_dir, n_tokens):
    config = GPT2Config.from_pretrained(model_dir)
    model = GPT2LMHeadModel(config)
    original_wte = model.get_input_embeddings()
    s_wte = SoftEmbedding(original_wte, n_tokens=n_tokens, initialize_from_vocab=False)
    model.set_input_embeddings(s_wte)

    bin_path = os.path.join(model_dir, 'pytorch_model.bin')
    safetensor_path = os.path.join(model_dir, 'model.safetensors')
    if os.path.exists(bin_path):
        state_dict = torch.load(bin_path, map_location='cpu')
    elif os.path.exists(safetensor_path):
        from safetensors.torch import load_file
        state_dict = load_file(safetensor_path)
    else:
        raise FileNotFoundError(f"No model weights in {model_dir}")

    missing, unexpected = model.load_state_dict(state_dict, strict=False)
    print(f"Teacher loaded. Missing keys: {missing}, Unexpected keys: {unexpected}")
    return model


if __name__ == '__main__':
    args = setup_args()
    vocab_path = './voc/vocab.txt'
    teacher_dir = './prompt_model'

    tokenizer = SimpleTokenizer(vocab_path)

    Teacher = load_teacher(teacher_dir, args.n_tokens)
    for param in Teacher.parameters():
        param.requires_grad = False

    voc_wrapper = VocabWrapper(tokenizer)
    Student = RNN(voc_wrapper)

    optimizer = torch.optim.Adam(Student.rnn.parameters(), lr=args.lr)
    soft_criterion = torch.nn.KLDivLoss(reduction='batchmean')

    patience = 20
    best_loss = float('inf')
    patience_counter = 0
    best_model_path = 'best_student.bin'
    loss_history = []

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    Teacher.to(device)
    Student.rnn.to(device)

    # 测试 Teacher 生成
    print("Testing teacher generation...")
    test_seqs, _ = sample(args, Teacher, tokenizer, 4)
    for i in range(min(2, test_seqs.size(0))):
        ids = test_seqs[i].tolist()
        tokens = tokenizer.convert_ids_to_tokens(ids)
        print(f"  Sample {i}: {''.join(tokens)}")

    for step in range(args.n_steps):
        seqs, agent_logprobs = sample(args, Teacher, tokenizer, args.batch_size)

        # 获取学生输出
        prior_logprobs, _ = Student.likelihood(seqs)

        # 检查 Student 输出是否含 NaN
        if any(torch.isnan(p).any() for p in prior_logprobs):
            print(f"Step {step}: NaN in student logprobs, skipping.")
            continue

        # 拼接并防溢出
        agent_log = torch.cat(agent_logprobs, 1)
        prior_log = torch.cat(prior_logprobs, 1)
        agent_log = torch.clamp(agent_log, min=-100, max=0)
        prior_log = torch.clamp(prior_log, min=-100, max=0)

        soft_loss = soft_criterion(agent_log, prior_log)

        if torch.isnan(soft_loss) or torch.isinf(soft_loss):
            print(f"Step {step}: loss is {soft_loss}, skipping.")
            continue

        optimizer.zero_grad()
        soft_loss.backward()
        optimizer.step()

        loss_history.append(soft_loss.item())

        if step % 100 == 0:
            avg_loss = np.mean(loss_history[-100:]) if len(loss_history) >= 100 else np.mean(loss_history)
            tqdm.write(f"Step {step:5d} | loss: {soft_loss.item():.4f} | avg: {avg_loss:.4f}")

        current_avg = np.mean(loss_history[-100:]) if len(loss_history) >= 100 else np.mean(loss_history)
        if current_avg < best_loss:
            best_loss = current_avg
            patience_counter = 0
            torch.save(Student.rnn.state_dict(), best_model_path)
            tqdm.write(f"  -> Best model saved at step {step}, avg loss = {best_loss:.4f}")
        else:
            patience_counter += 1

        if patience_counter >= patience:
            print(f"Early stopping at step {step}, best avg loss = {best_loss:.4f}")
            break

    if best_loss == float('inf'):
        print("Training failed: loss never decreased. Check data and model.")
    else:
        print(f"Finished. Best model: {best_model_path}, loss: {best_loss:.4f}")