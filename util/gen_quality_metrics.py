"""
生成序列质量指标（训练中可计算）。

设计原则
--------
1. 不依赖 torch / numpy，只要有序列字符串就能算，因此可以在验证回调里安全调用。
2. 指标面向"生成序列的分布质量"，而非"与某条训练序列的逐 token 一致性"——
   后者（token accuracy）与生成质量的相关性极低。
3. 每个指标都可单独解释，便于写进论文的消融表。

指标分组
--------
A. 理化属性一致性（property fidelity）：生成肽的属性分布 vs 真实抗癌肽的属性分布
B. 多样性 / 新颖性（diversity & novelty）：self-BLEU、k-mer 重复率、最近邻同一性
C. 条件达成（condition adherence）：需要外部分类器，见 callbacks/gen_quality.py
D. 长度分布（length fidelity）：与真实长度分布 KL
E. 有效性（validity）：合法字符、长度区间、连续同残基
F. 训练期免采样代理（sampling-free proxy）：见 bits_per_token / positional_entropy
"""

from __future__ import annotations

import math
from collections import Counter
from typing import Dict, Iterable, List, Sequence, Tuple

AA20 = "ACDEFGHIKLMNPQRSTVWY"

# ---------------------------------------------------------------- 氨基酸标度

# Eisenberg 归一化共识疏水标度（Eisenberg et al. 1984）
# 注意：原项目 encode_prefix.py::calculate_peptide_properties 中的 hydro_map
#      与本文一致，但 'E' 误写为 -1（应为 -0.62），此处已修正。
EISENBERG = {
    'A': 0.25, 'R': -1.80, 'N': -0.64, 'D': -0.90, 'C': 0.04,
    'Q': -0.69, 'E': -0.62, 'G': 0.16, 'H': -0.40, 'I': 0.73,
    'L': 0.53, 'K': -1.10, 'M': 0.26, 'F': 0.61, 'P': -0.07,
    'S': -0.26, 'T': -0.18, 'W': 0.37, 'Y': 0.02, 'V': 0.54,
}

# Boman 蛋白结合势（Boman 2003；APD3 的 Boman index 即取均值）
BOMAN = {
    'A': 0.96, 'R': -1.09, 'N': -0.42, 'D': -0.58, 'C': 0.42,
    'Q': -0.35, 'E': -0.51, 'G': 0.35, 'H': 0.85, 'I': 2.95,
    'L': 2.58, 'K': -1.15, 'M': 1.61, 'F': 2.98, 'P': 0.06,
    'S': -0.20, 'T': 0.77, 'W': 2.33, 'Y': 1.12, 'V': 1.79,
}

# Chou–Fasman 螺旋倾向（沿用 util/constant.py::AA_helix，值越小越倾向形成螺旋）
HELIX_PROPENSITY = {
    'A': 0.00, 'R': 0.21, 'N': 0.65, 'D': 0.69, 'C': 0.68,
    'Q': 0.39, 'E': 0.40, 'G': 1.00, 'H': 0.61, 'I': 0.41,
    'L': 0.21, 'K': 0.26, 'M': 0.24, 'F': 0.54, 'P': 3.16,
    'S': 0.50, 'T': 0.66, 'W': 0.49, 'Y': 0.53, 'V': 0.61,
}

# 侧链 / 末端 pKa（用于 Henderson–Hasselbalch 精确净电荷）
PKA = {
    'N_term': 9.69, 'C_term': 2.34,
    'K': 10.50, 'R': 12.40, 'H': 6.00,
    'D': 3.65, 'E': 4.25, 'C': 8.18, 'Y': 10.07,
}

PROPERTY_NAMES = ("charge", "gravy", "hydrophobic_moment", "boman", "helix_propensity")


def _clean(seq: str) -> str:
    return "".join(c for c in str(seq).strip().upper() if c.isalpha())


# ---------------------------------------------------------------- A. 理化属性

def net_charge(seq: str, ph: float = 7.0) -> float:
    """Henderson–Hasselbalch 净电荷，含 N/C 末端。比固定 charge_map 精确。"""
    s = _clean(seq)
    if not s:
        return 0.0
    pos = 1.0 / (1.0 + 10.0 ** (ph - PKA['N_term']))
    neg = 1.0 / (1.0 + 10.0 ** (PKA['C_term'] - ph))
    for aa in ('K', 'R', 'H'):
        n = s.count(aa)
        if n:
            pos += n / (1.0 + 10.0 ** (ph - PKA[aa]))
    for aa in ('D', 'E', 'C', 'Y'):
        n = s.count(aa)
        if n:
            neg += n / (1.0 + 10.0 ** (PKA[aa] - ph))
    return pos - neg


def gravy(seq: str) -> float:
    """平均疏水性（Eisenberg 归一化共识标度），即常说的 GRAVY 类量。"""
    s = _clean(seq)
    if not s:
        return 0.0
    vals = [EISENBERG.get(c, 0.0) for c in s]
    return sum(vals) / len(vals)


def hydrophobic_moment(seq: str, window: int = 11, angle_deg: float = 100.0) -> float:
    """
    疏水矩 μH（Eisenberg 1984）。α 螺旋取 100°/残基。
    取所有长度为 window 的滑窗中的最大值；序列短于 window 时用全长。
    """
    s = _clean(seq)
    if not s:
        return 0.0
    delta = math.radians(angle_deg)
    n = len(s)
    w = min(window, n)
    best = 0.0
    for start in range(n - w + 1):
        ho = hc = 0.0
        for i in range(w):
            h = EISENBERG.get(s[start + i], 0.0)
            ho += h * math.sin(delta * i)
            hc += h * math.cos(delta * i)
        best = max(best, math.hypot(ho, hc) / w)
    return best


def boman_index(seq: str) -> float:
    s = _clean(seq)
    if not s:
        return 0.0
    return sum(BOMAN.get(c, 0.0) for c in s) / len(s)


def helix_propensity(seq: str) -> float:
    s = _clean(seq)
    if not s:
        return 0.0
    return sum(HELIX_PROPENSITY.get(c, 0.0) for c in s) / len(s)


def property_vector(seq: str) -> Dict[str, float]:
    return {
        "charge": net_charge(seq),
        "gravy": gravy(seq),
        "hydrophobic_moment": hydrophobic_moment(seq),
        "boman": boman_index(seq),
        "helix_propensity": helix_propensity(seq),
    }


def property_matrix(seqs: Iterable[str]) -> List[List[float]]:
    return [[property_vector(s)[k] for k in PROPERTY_NAMES] for s in seqs]


# ---------------------------------------------------------------- 分布距离

def _standardize(X: List[List[float]], Y: List[List[float]]):
    dim = len(X[0])
    means = [sum(r[d] for r in X) / len(X) for d in range(dim)]
    stds = []
    for d in range(dim):
        var = sum((r[d] - means[d]) ** 2 for r in X) / len(X)
        stds.append(math.sqrt(var) or 1.0)
    norm = lambda M: [[(r[d] - means[d]) / stds[d] for d in range(dim)] for r in M]
    return norm(X), norm(Y), means, stds


def _median_pairwise_sqdist(X: List[List[float]]) -> float:
    ds = []
    for i in range(len(X)):
        for j in range(i + 1, len(X)):
            ds.append(sum((a - b) ** 2 for a, b in zip(X[i], X[j])))
    if not ds:
        return 1.0
    ds.sort()
    return ds[len(ds) // 2] or 1.0


def _subsample(M: List[List[float]], cap: int) -> List[List[float]]:
    if len(M) <= cap:
        return M
    stride = len(M) / cap
    return [M[int(i * stride)] for i in range(cap)]


def mmd_rbf(X: List[List[float]], Y: List[List[float]], gamma: float | None = None,
            cap: int = 400) -> float:
    """
    多维 RBF 核 MMD^2（无偏估计的简化形式）。先在 X 上标准化再加权。
    值越接近 0 说明生成属性分布与真实越一致。
    超过 cap 条时等距下采样，保证验证阶段耗时可预期。
    """
    if not X or not Y:
        return float("nan")
    X, Y = _subsample(X, cap), _subsample(Y, cap)
    Xn, Yn, _, _ = _standardize(X, Y)
    if gamma is None:
        gamma = 1.0 / _median_pairwise_sqdist(Xn + Yn)

    def k(a, b):
        return math.exp(-gamma * sum((p - q) ** 2 for p, q in zip(a, b)))

    def mean_k(A, B):
        return sum(k(a, b) for a in A for b in B) / (len(A) * len(B))

    return mean_k(Xn, Xn) + mean_k(Yn, Yn) - 2.0 * mean_k(Xn, Yn)


def _ks_statistic(a: List[float], b: List[float]) -> float:
    a, b = sorted(a), sorted(b)
    n, m = len(a), len(b)
    i = j = 0
    best = 0.0
    while i < n and j < m:
        if a[i] <= b[j]:
            i += 1
        else:
            j += 1
        best = max(best, abs(i / n - j / m))
    return best


def property_fidelity(gen_seqs: Sequence[str], ref_seqs: Sequence[str]) -> Dict[str, float]:
    """
    逐属性比较生成集与真实集。返回：
      <prop>_mmd   多维联合分布距离（整体）
      <prop>_ks    单属性 KS 统计量（越小越一致）
      <prop>_delta 均值差（带符号，便于诊断偏移方向）
    """
    if not gen_seqs or not ref_seqs:
        return {}
    G, R = property_matrix(gen_seqs), property_matrix(ref_seqs)
    out: Dict[str, float] = {}
    out["mmd"] = mmd_rbf(R, G)  # 以真实集为参考标准化
    for d, name in enumerate(PROPERTY_NAMES):
        g = [r[d] for r in G]
        r = [x[d] for x in R]
        out[f"{name}_ks"] = _ks_statistic(g, r)
        out[f"{name}_delta"] = sum(g) / len(g) - sum(r) / len(r)
        out[f"{name}_gen"] = sum(g) / len(g)
        out[f"{name}_ref"] = sum(r) / len(r)
    return out


# ---------------------------------------------------------------- B. 多样性 / 新颖性

def identity(a: str, b: str) -> float:
    """等长时逐位同一性；不等长时按最长公共前缀对齐的逐位同一性。"""
    a, b = _clean(a), _clean(b)
    if not a or not b:
        return 0.0
    if len(a) != len(b):
        n = min(len(a), len(b))
        a, b = a[:n], b[:n]
    return sum(1 for x, y in zip(a, b) if x == y) / len(a)


def max_identity_to_reference(seq: str, refs: Sequence[str],
                              exclude_exact: bool = True) -> float:
    """
    与参考集的最大同一性。exclude_exact=True 时跳过完全相同的序列——
    否则"自己就是参考集成员"会直接得 0，使真实数据在自检里无法被正确标定。
    """
    s = _clean(seq)
    best = 0.0
    for r in refs:
        r = _clean(r)
        if exclude_exact and r == s:
            continue
        v = identity(s, r)
        if v > best:
            best = v
            if best >= 1.0:
                break
    return best


def novelty(gen_seqs: Sequence[str], ref_seqs: Sequence[str], bucket: float = 0.05,
            exclude_exact: bool = True) -> Dict[str, float]:
    """
    新颖性 = 1 − 与最近参考序列的同一性。
    低于 bucket 的序列视为"复述"，novel_frac 给出其比例。
    """
    ni = [1.0 - max_identity_to_reference(s, ref_seqs, exclude_exact)
          for s in gen_seqs]
    if not ni:
        return {}
    return {
        "mean": sum(ni) / len(ni),
        "min": min(ni),
        "novel_frac": sum(1 for v in ni if v > bucket) / len(ni),
    }


def internal_diversity(gen_seqs: Sequence[str], max_pairs: int = 4000) -> float:
    """内部多样性 = 1 − 平均两两同一性。低值意味着模式坍缩。"""
    n = len(gen_seqs)
    if n < 2:
        return 0.0
    tot = cnt = 0.0
    for i in range(n):
        for j in range(i + 1, n):
            tot += identity(gen_seqs[i], gen_seqs[j])
            cnt += 1
            if cnt >= max_pairs:
                break
        if cnt >= max_pairs:
            break
    return 1.0 - tot / cnt


def unique_fraction(gen_seqs: Sequence[str]) -> float:
    clean = [_clean(s) for s in gen_seqs]
    return len(set(clean)) / len(clean) if clean else 0.0


def kmer_repeat_rate(gen_seqs: Sequence[str], k: int = 5) -> Dict[str, float]:
    """
    k-mer 重复率——直接检测"高频基序坍缩"。
      distinct_ratio : 不同 k-mer / 全部 k-mer，越低越坍缩
      top1_share     : 出现最多的 k-mer 占比
    """
    cnt: Counter = Counter()
    total = 0
    for s in gen_seqs:
        s = _clean(s)
        for i in range(max(0, len(s) - k + 1)):
            cnt[s[i:i + k]] += 1
            total += 1
    if not total:
        return {"distinct_ratio": 0.0, "top1_share": 0.0, "total_kmers": 0}
    top = cnt.most_common(1)[0][1]
    return {
        "distinct_ratio": len(cnt) / total,
        "top1_share": top / total,
        "total_kmers": total,
    }


def self_bleu(gen_seqs: Sequence[str], k: int = 3) -> float:
    """
    逐序列：其 k-mer 在**其余生成序列**中出现的比例（越接近 1 说明越互相抄袭）。
    简化版，用 k-mer 命中率代替完整 BLEU。
    """
    seqs = [_clean(s) for s in gen_seqs]
    if len(seqs) < 2:
        return 0.0
    kmers = [Counter(s[i:i + k] for i in range(max(0, len(s) - k + 1))) for s in seqs]
    global_cnt = Counter()
    for c in kmers:
        global_cnt.update(c)
    scores = []
    for c in kmers:
        if not c:
            scores.append(0.0)
            continue
        hit = sum(v for key, v in c.items() if global_cnt[key] - v > 0)
        scores.append(hit / sum(c.values()))
    return sum(scores) / len(scores)


# ---------------------------------------------------------------- D. 长度分布

def length_kl(gen_seqs: Sequence[str], ref_seqs: Sequence[str], alpha: float = 1.0) -> float:
    """生成长度分布相对真实长度分布的 KL 散度（拉普拉斯平滑）。"""
    if not gen_seqs or not ref_seqs:
        return float("nan")
    gc = Counter(len(_clean(s)) for s in gen_seqs)
    rc = Counter(len(_clean(s)) for s in ref_seqs)
    keys = sorted(set(gc) | set(rc))
    n_ref = sum(rc.values())
    kl = 0.0
    for kk in keys:
        q = (rc.get(kk, 0) + alpha) / (n_ref + alpha * len(keys))
        p = (gc.get(kk, 0) + alpha * 1e-9) / (sum(gc.values()) + alpha * 1e-9 * len(keys))
        kl += p * math.log(p / q)
    return kl


# ---------------------------------------------------------------- E. 有效性

def validity_rate(gen_seqs: Sequence[str], min_len: int = 5, max_len: int = 50,
                  max_homopolymer: int = 3) -> Dict[str, float]:
    ok = 0
    bad_char = bad_len = bad_homo = 0
    for s in gen_seqs:
        raw = str(s).strip().upper()
        if any(c not in AA20 for c in raw):
            bad_char += 1
            continue
        if not (min_len <= len(raw) <= max_len):
            bad_len += 1
            continue
        run = 1
        homo = False
        for i in range(1, len(raw)):
            run = run + 1 if raw[i] == raw[i - 1] else 1
            if run > max_homopolymer:
                homo = True
                break
        if homo:
            bad_homo += 1
            continue
        ok += 1
    n = len(gen_seqs) or 1
    return {
        "valid_rate": ok / n,
        "bad_char_rate": bad_char / n,
        "bad_len_rate": bad_len / n,
        "homopolymer_rate": bad_homo / n,
    }


# ---------------------------------------------------------------- F. 免采样代理

def bits_per_token(probs: Sequence[Sequence[float]], targets: Sequence[int]) -> float:
    """
    每 token 的负对数似然（bit 计）。probs: 每 token 的类分布, targets: 真实类索引。
    均匀分布基线 = log2(20) ≈ 4.32 bit。这是最像"困惑度"的稳定指标。
    """
    tot, n = 0.0, 0
    for p_row, t in zip(probs, targets):
        p = max(float(p_row[t]), 1e-12)
        tot += -math.log2(p)
        n += 1
    return tot / n if n else float("nan")


def positional_entropy(probs: Sequence[Sequence[float]]) -> Dict[str, float]:
    """
    按位置聚合的边际分布熵（bit）。用于捕捉"某些位置坍缩"。
    probs: [L, C] 单条序列，或 [N, L, C] 取批次平均后按位置统计。
    """
    if not probs:
        return {}
    if isinstance(probs[0][0], (list, tuple)):
        L = len(probs[0])
        C = len(probs[0][0])
        mean_p = [[sum(b[l][c] for b in probs) / len(probs) for c in range(C)] for l in range(L)]
    else:
        mean_p = [list(row) for row in probs]
    ents = []
    for row in mean_p:
        z = sum(row) or 1.0
        ents.append(-sum((v / z) * math.log2(max(v / z, 1e-12)) for v in row))
    n_class = len(mean_p[0])
    return {
        "mean": sum(ents) / len(ents),
        "min": min(ents),
        "max": max(ents),
        "uniform_baseline": math.log2(n_class),
    }


# ---------------------------------------------------------------- 聚类切分

def _kmer_set(seq: str, k: int = 3):
    s = _clean(seq)
    return {s[i:i + k] for i in range(max(0, len(s) - k + 1))}


def cluster_sequences(seqs: Sequence[str], jaccard: float = 0.6, k: int = 3) -> List[int]:
    """
    贪心单链接聚类（k-mer Jaccard）。返回每个序列的簇号。

    为什么需要：data/processed/prefix_training_data_final_augmented.txt 里的
    1620 行是对少数母序列做单点突变扩增得到的（只有 1449 条唯一序列）。
    若按行随机划分验证集，验证序列会与训练序列高度相似，指标虚高。
    必须按簇切分。
    """
    n = len(seqs)
    sets = [_kmer_set(s, k) for s in seqs]
    parent = list(range(n))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    for i in range(n):
        si = sets[i]
        a = len(si)
        if not a:
            continue
        for j in range(i + 1, n):
            sj = sets[j]
            b = len(sj)
            # 剪枝：Jaccard >= τ 要求交集至少 τ(a+b)/(1+τ)，且不超过 min(a,b)
            if not b or min(a, b) < jaccard * (a + b) / (1.0 + jaccard):
                continue
            inter = len(si & sj)
            if inter and inter / (a + b - inter) >= jaccard:
                union(i, j)

    roots = {}
    labels = []
    for i in range(n):
        r = find(i)
        if r not in roots:
            roots[r] = len(roots)
        labels.append(roots[r])
    return labels


def split_by_cluster(seqs: Sequence[str], labels: Sequence | None = None,
                     val_frac: float = 0.15, seed: int = 0,
                     jaccard: float = 0.6, k: int = 3
                     ) -> Tuple[List[int], List[int], List[int]]:
    """
    按**整簇**切分 train/val，返回 (train_idx, val_idx, cluster_labels)。

    必须整簇切分：扩增数据里的序列是同族单点突变，只要同族有成员留在训练集，
    验证集成员就会被"复述"出来，指标虚高。若提供 labels（如癌种），
    在簇内按主标签分层，尽量让每个癌种在两侧都有代表。
    """
    import random

    cl = cluster_sequences(seqs, jaccard=jaccard, k=k)
    rng = random.Random(seed)

    buckets: Dict[int, List[int]] = {}
    for i, c in enumerate(cl):
        buckets.setdefault(c, []).append(i)

    items = list(buckets.items())
    rng.shuffle(items)
    items.sort(key=lambda kv: -len(kv[1]))

    # 有标签时优先让"单例簇"覆盖不同标签，避免某个癌种在验证集里完全缺席
    if labels is not None:
        covered = set()
        items.sort(key=lambda kv: (
            -len({labels[i] for i in kv[1] if labels[i] is not None} - covered),
            -len(kv[1]),
        ))

    target = max(1, int(len(seqs) * val_frac))
    val_idx: List[int] = []
    train_idx: List[int] = []
    for _, idxs in items:
        if len(val_idx) < target:
            val_idx.extend(idxs)
            if labels is not None:
                covered.update(labels[i] for i in idxs if labels[i] is not None)
        else:
            train_idx.extend(idxs)
    return sorted(train_idx), sorted(val_idx), cl


# ---------------------------------------------------------------- 综合评分

def reference_baseline(ref_seqs: Sequence[str], n_gen: int | None = None,
                       val_frac: float = 0.15, seed: int = 0,
                       jaccard: float = 0.6, n_boot: int = 5) -> Dict[str, float]:
    """
    构造"完美生成器"的参考基准：把参考集自己按整簇切分，用留出部分当完美生成结果。

    两个必须注意的点
    ----------------
    1. 缺一不可地整簇切分：否则同族序列跨训练/留出，novelty 与 mmd 都会虚低。
    2. **样本量必须对齐**：`kmer/distinct_ratio`、`self_bleu3`、`div/internal`
       都随集合大小单调变化（集合越大，5-mer 去重率越低）。若拿 200 条生成肽
       去比 30 条留出肽，会得出"生成肽过于多样"的假结论。
       因此传入 n_gen 后，这些**规模敏感**的指标改用与 n_gen 等量的重采样基准
       （n_boot 次取平均）。

    nov_mean 与 mmd 是均值/分布距离，规模不敏感，仍用整簇留出集计算。
    """
    seqs = list(dict.fromkeys(_clean(s) for s in ref_seqs if _clean(s)))
    if len(seqs) < 20:
        return {}

    tr, va, _ = split_by_cluster(seqs, None, val_frac=val_frac, seed=seed, jaccard=jaccard)
    tr_s = [seqs[i] for i in tr]
    va_s = [seqs[i] for i in va]

    base: Dict[str, float] = {
        "nov_mean": novelty(va_s, tr_s).get("mean", 0.0),
        "mmd": property_fidelity(va_s, tr_s).get("mmd", 0.0),
        "div_internal": internal_diversity(va_s),
        "kmer_distinct_ratio": kmer_repeat_rate(va_s, k=5).get("distinct_ratio", 0.0),
        "self_bleu3": self_bleu(va_s, k=3),
        "n_ref": len(seqs),
        "n_val": len(va_s),
        "size_matched": 0.0,
    }

    if n_gen:
        import random

        rng = random.Random(seed)
        m = min(n_gen, len(seqs))
        ratios, sbls, divs = [], [], []
        for _ in range(n_boot):
            pool = seqs if m == len(seqs) else rng.sample(seqs, m)
            ratios.append(kmer_repeat_rate(pool, k=5).get("distinct_ratio", 0.0))
            sbls.append(self_bleu(pool, k=3))
            divs.append(internal_diversity(pool))
        base["kmer_distinct_ratio"] = sum(ratios) / len(ratios)
        base["self_bleu3"] = sum(sbls) / len(sbls)
        base["div_internal"] = sum(divs) / len(divs)
        base["size_matched"] = 1.0 if m == n_gen else 0.0
        base["n_matched"] = float(m)
    return base


def _match_score(value: float, target: float, tol: float = 0.15) -> float:
    """
    值越接近 target 越高（1.0 表示完全吻合）。tol 是相对容差。
    避免"越高越好"的单向假设。
    """
    if target <= 1e-9:
        return 1.0 if abs(value) < tol else 1.0 / (1.0 + abs(value) / max(tol, 1e-6))
    rel = abs(value - target) / target
    return 1.0 / (1.0 + (rel / max(tol, 1e-6)) ** 2)


def composite_score(
    fidelity: Dict[str, float],
    novelty_stats: Dict[str, float],
    diversity: float,
    repeat: Dict[str, float],
    length_kl_value: float,
    valid: Dict[str, float],
    baseline: Dict[str, float] | None = None,
    weights: Dict[str, float] | None = None,
) -> Dict[str, float]:
    """
    把各分项压成一个可监控的标量（越大越好）。用于 ModelCheckpoint / EarlyStopping。

    无 baseline 时退化为单调模式（仅适合横向比较同为坍缩/正常的两种情况）；
    有 baseline 时用"向参考基准对齐"模式，这是推荐用法。

      prop  = 1/(1+mmd)                     属性分布接近真实
      ks    = 1/(1+mean_ks)                 单属性边际分布接近
      len   = 1/(1+length_kl)               长度分布接近
      valid = valid_rate                    合法序列比例
      nov   = 新颖性对齐参考基准
      div   = 内部多样性对齐参考基准
      kmer  = 5-mer 去重率对齐参考基准
    """
    w = {
        "prop": 0.25, "ks": 0.10, "len": 0.10, "valid": 0.15,
        "nov": 0.15, "div": 0.10, "kmer": 0.15,
    }
    if weights:
        w.update(weights)

    ks_vals = [v for k, v in fidelity.items() if k.endswith("_ks")]
    mean_ks = sum(ks_vals) / len(ks_vals) if ks_vals else 1.0

    nov = novelty_stats.get("mean", 0.0)
    div = diversity
    kmer = repeat.get("distinct_ratio", 0.0)

    if baseline:
        parts = {
            "prop": 1.0 / (1.0 + max(0.0, fidelity.get("mmd", 1.0))),
            "ks": 1.0 / (1.0 + mean_ks),
            "len": 1.0 / (1.0 + max(0.0, length_kl_value)),
            "valid": valid.get("valid_rate", 0.0),
            "nov": _match_score(nov, baseline.get("nov_mean", nov)),
            "div": _match_score(div, baseline.get("div_internal", div)),
            "kmer": _match_score(kmer, baseline.get("kmer_distinct_ratio", kmer), tol=0.30),
        }
        mode = "match"
    else:
        parts = {
            "prop": 1.0 / (1.0 + max(0.0, fidelity.get("mmd", 1.0))),
            "ks": 1.0 / (1.0 + mean_ks),
            "len": 1.0 / (1.0 + max(0.0, length_kl_value)),
            "valid": valid.get("valid_rate", 0.0),
            "nov": nov,
            "div": div,
            "kmer": kmer,
        }
        mode = "monotone"

    total = sum(w[k] * parts[k] for k in parts)
    out = {f"part_{k}": v for k, v in parts.items()}
    out["gen_quality"] = total
    out["composite_mode"] = 1.0 if mode == "match" else 0.0
    return out


def evaluate_generation(gen_seqs: Sequence[str], ref_seqs: Sequence[str],
                        baseline: Dict[str, float] | None = None,
                        max_ref_for_identity: int = 2000) -> Dict[str, float]:
    """
    一次性算出全部免模型指标。

    gen_seqs : 待评测的生成序列
    ref_seqs : 与生成条件对应的真实肽（按癌种传入）
    baseline : 由 reference_baseline() 得到；传入后各分项按"对齐基准"打分。
               不传则退化为单调模式（仅建议用于快速排查）。
    """
    gen = [_clean(s) for s in gen_seqs if _clean(s)]
    ref = [_clean(s) for s in ref_seqs if _clean(s)]
    ref_small = ref[:max_ref_for_identity]

    fid = property_fidelity(gen, ref)
    nov = novelty(gen, ref_small)
    div = internal_diversity(gen)
    rep = kmer_repeat_rate(gen, k=5)
    sbl = self_bleu(gen, k=3)
    lkl = length_kl(gen, ref)
    val = validity_rate(gen)

    res: Dict[str, float] = {}
    for k, v in fid.items():
        res[f"fid/{k}"] = v
    for k, v in nov.items():
        res[f"nov/{k}"] = v
    res["div/internal"] = div
    res["div/uniq_frac"] = unique_fraction(gen)
    for k, v in rep.items():
        res[f"kmer/{k}"] = v
    res["repeat/self_bleu3"] = sbl
    res["len/kl"] = lkl
    for k, v in val.items():
        res[f"valid/{k}"] = v

    if baseline:
        res["base/nov_mean"] = baseline.get("nov_mean", 0.0)
        res["base/div_internal"] = baseline.get("div_internal", 0.0)
        res["base/kmer_distinct_ratio"] = baseline.get("kmer_distinct_ratio", 0.0)
        res["base/self_bleu3"] = baseline.get("self_bleu3", 0.0)
        res["base/mmd"] = baseline.get("mmd", 0.0)

    res.update(composite_score(fid, nov, div, rep, lkl, val, baseline=baseline))
    return res
