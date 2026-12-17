# -*- coding: utf-8 -*-
"""最终版数据处理：完整池恢复、冲突/长度清洗、CD-HIT90%、分组划分、1:1平衡。

直接运行：python data/scripts/split_general.py --tools CDHIT_toolsAI
依赖：biopython；同目录CDHIT_toolsAI中的cd-hitAI.exe和cd-hit-2dAI.exe。
不执行旧notebook中的写文件单元，避免覆盖旧数据；读取其完整池留存快照：
ACP旧train/valid/test合并恢复2898条，负样本完整池4684条。
这些旧集合仅用于恢复输入，不保留旧划分。新划分按相似性分组完成。
顺序与已确认最终版完全一致：清洗→90%去冗余→分组划分及双向审计→集合内平衡。
输出到新目录；拒绝覆盖已有目录。不会训练模型。
"""
from pathlib import Path
import argparse, csv, json, hashlib, platform, shutil
from datetime import datetime
import Bio

def recover_and_clean(work):
    """恢复原notebook完整池，记录每条来源；删除双方标签冲突和非法长度。"""
    from pathlib import Path
    from collections import defaultdict, Counter
    import csv, json, hashlib, re, random
    from Bio import SeqIO
    BASE = work
    OUT = BASE / 'data_merge_rebuildAI'
    ROOT = Path(__file__).resolve().parents[1]/'01_sources/merge_inputs'
    AA = set('ACDEFGHIKLMNPQRSTVWY')

    def csvwrite(p, rr, fields=None):
        with p.open('x', encoding='utf-8-sig', newline='') as f:
            w = csv.DictWriter(f, fieldnames=fields or list(rr[0]))
            w.writeheader()
            w.writerows(rr)

    def fasta(p, rr):
        p.write_text(''.join((f">{r['id']}|{r['label']}\n{r['sequence']}\n" for r in rr)), encoding='utf-8')
    OUT.mkdir(exist_ok=False)
    records = []
    files = []
    inputs = [(1, ROOT / n) for n in ['ACP_train.fasta', 'ACP_valid.fasta', 'ACP_test.fasta']] + [(0, ROOT / 'filtered_combined_neg.fasta')]
    for (label, p) in inputs:
        rr = list(SeqIO.parse(p, 'fasta'))
        files.append(dict(path=str(p), label=label, records=len(rr), sha256=hashlib.sha256(p.read_bytes()).hexdigest()))
        for r in rr:
            raw = str(r.seq)
            s = re.sub('<br\\s*/?>|\\s', '', raw, flags=re.I).upper()
            records.append(dict(source_file=str(p), original_id=r.id, raw_sequence=raw, sequence=s, label=label, normalization_changed=raw != s))
    assert Counter((r['label'] for r in records)) == Counter({1: 2898, 0: 4684})
    csvwrite(OUT / 'original_records.csv', records)
    by = defaultdict(list)
    for r in records:
        by[r['sequence']].append(r)
    conflicts = {s for (s, rs) in by.items() if len({r['label'] for r in rs}) > 1}
    exclusions = []
    clean = []
    stages = {}
    for label in [1, 0]:
        source = [r for r in records if r['label'] == label]
        unique = {r['sequence'] for r in source}
        nonconflict = unique - conflicts
        standard = {s for s in nonconflict if s and set(s) <= AA}
        eligible = {s for s in standard if 5 <= len(s) <= 50}
        stages[str(label)] = dict(raw_records=len(source), unique_after_normalization=len(unique), within_class_duplicate_records=len(source) - len(unique), cross_class_conflicting_unique=len(unique & conflicts), after_conflict_removal=len(nonconflict), nonstandard_unique_removed=len(nonconflict - standard), length_below5=sum((len(s) < 5 for s in standard)), length_above50=sum((len(s) > 50 for s in standard)), final_clean_unique=len(eligible))
        for s in sorted(unique):
            reason = 'cross_class_label_conflict' if s in conflicts else 'nonstandard_or_empty' if s not in standard else 'length_below5' if len(s) < 5 else 'length_above50' if len(s) > 50 else 'retained'
            row = dict(id='SEQ_' + hashlib.sha256(s.encode()).hexdigest()[:20], sequence=s, label=label, length=len(s), reason=reason, source_record_count=sum((r['label'] == label for r in by[s])))
            if reason == 'retained':
                clean.append(row)
            else:
                exclusions.append(row)
    csvwrite(OUT / 'exclusions.csv', exclusions)
    csvwrite(OUT / 'clean_full_manifest.csv', clean)
    for (label, name) in [(1, 'ACP'), (0, 'nonACP')]:
        fasta(OUT / (name + '_clean_fullAI.fasta'), [r for r in clean if r['label'] == label])
    summary = dict(input_files=files, stages=stages, conflicting_unique_sequences=len(conflicts), source_recovery='Read-only union of old ACP split backups (2898 records) and full negative pool (4684 records); not a rerun of all historical notebook cells.')
    (OUT / 'cleanup_summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    print('Clean full pool:', Counter((r['label'] for r in clean)), flush=True)

def dereplicate_and_group(work, tools):
    """类内90%去冗余，联合聚类及明确的NW比对分组，再作初步分组划分。"""
    from pathlib import Path
    from collections import Counter, defaultdict
    import csv, json, subprocess, hashlib, random, re
    from Bio import SeqIO, Align
    from Bio.Align import substitution_matrices
    BASE = work
    ROOT = BASE / 'CDHIT_70_90_rebuildAI'
    SOURCE = BASE / 'data_merge_rebuildAI'
    EXE = tools / 'cd-hitAI.exe'

    def write(p, rr):
        with p.open('x', encoding='utf-8-sig', newline='') as f:
            w = csv.DictWriter(f, fieldnames=list(rr[0]))
            w.writeheader()
            w.writerows(rr)

    def fasta(p, rr):
        p.write_text(''.join((f">{r['id']}\n{r['sequence']}\n" for r in rr)), encoding='utf-8')

    def clusters(p):
        groups = []
        for line in p.read_text().splitlines():
            if line.startswith('>Cluster'):
                groups.append([])
            elif line.strip():
                groups[-1].append(re.search('>(.*?)\\.\\.\\.', line).group(1))
        return groups

    def main():
        ROOT.mkdir(exist_ok=False)
        with (SOURCE / 'clean_full_manifest.csv').open(encoding='utf-8-sig', newline='') as f:
            raw = list(csv.DictReader(f))
        assert Counter((r['label'] for r in raw)) == Counter({'1': 2452, '0': 4337})
        lookup = {r['id']: r for r in raw}
        reports = {}
        for threshold in [0.9]:
            folder = ROOT / ('identity' + str(round(threshold * 100)) + 'AI')
            folder.mkdir()
            commands = []
            kept = []

            def run(inp, out):
                cmd = [str(EXE), '-i', inp, '-o', out, '-c', str(threshold), '-n', '2', '-l', '4', '-G', '1', '-aS', '0.8', '-aL', '0.8', '-g', '1', '-T', '1', '-M', '4000', '-d', '0']
                with (folder / (out + '_logAI.txt')).open('w') as f:
                    subprocess.run(cmd, cwd=folder, stdout=f, stderr=subprocess.STDOUT, check=True)
                commands.append(cmd)
            mapping = []
            for (label, name) in [('1', 'ACP'), ('0', 'nonACP')]:
                rr = sorted([r for r in raw if r['label'] == label], key=lambda r: r['id'])
                fasta(folder / (name + '_inputAI.fasta'), rr)
                run(name + '_inputAI.fasta', name + '_representativesAI.fasta')
                reps = list(SeqIO.parse(folder / (name + '_representativesAI.fasta'), 'fasta'))
                members = clusters(folder / (name + '_representativesAI.fasta.clstr'))
                assert sum(map(len, members)) == len(rr), 'Unexpected short-sequence exclusion'
                for group in members:
                    representative = next((i for i in group if i in {r.id for r in reps}))
                    for i in group:
                        mapping.append(dict(original_id=i, representative_id=representative, label=label, sequence=lookup[i]['sequence']))
                kept.extend((dict(lookup[r.id]) for r in reps))
            write(folder / 'original_to_representative.csv', mapping)
            write(folder / 'representatives_manifest.csv', kept)
            fasta(folder / 'all_representatives.fasta', kept)
            run('all_representatives.fasta', 'joint_grouping.fasta')
            joint = clusters(folder / 'joint_grouping.fasta.clstr')
            ids = {r['id']: i for (i, r) in enumerate(kept)}
            parent = list(range(len(kept)))

            def find(i):
                while parent[i] != i:
                    parent[i] = parent[parent[i]]
                    i = parent[i]
                return i

            def union(a, b):
                (a, b) = (find(a), find(b))
                if a != b:
                    parent[max(a, b)] = min(a, b)
            mixed = 0
            for group in joint:
                if len({lookup[i]['label'] for i in group}) > 1:
                    mixed += 1
                for i in group[1:]:
                    union(ids[group[0]], ids[i])
            aligner = Align.PairwiseAligner()
            aligner.mode = 'global'
            aligner.substitution_matrix = substitution_matrices.load('BLOSUM62')
            aligner.open_gap_score = -10
            aligner.extend_gap_score = -0.5
            aa = [Counter(r['sequence']) for r in kept]
            edges = 0
            aligned = 0
            for (i, r) in enumerate(kept):
                s = r['sequence']
                for j in range(i):
                    t = kept[j]['sequence']
                    short = min(len(s), len(t))
                    long = max(len(s), len(t))
                    if short < 0.8 * long:
                        continue
                    if sum((aa[i] & aa[j]).values()) + 1e-09 < threshold * short:
                        continue
                    a = aligner.align(s, t)[0]
                    c = a.counts()
                    aligned += 1
                    overlap = c.identities + c.mismatches
                    if c.identities / short + 1e-09 >= threshold and overlap / short + 1e-09 >= 0.8 and (overlap / long + 1e-09 >= 0.8):
                        union(i, j)
                        edges += 1
                if i % 1000 == 0:
                    print('NW similarity audit', threshold, i, len(kept), flush=True)
            groups = defaultdict(list)
            for (i, r) in enumerate(kept):
                groups[find(i)].append(r)
            items = list(groups.items())
            random.Random(42).shuffle(items)
            items.sort(key=lambda x: -len(x[1]))
            roles = ['train', 'validation', 'test']
            ratios = [0.8, 0.1, 0.1]
            total = Counter((r['label'] for r in kept))
            counts = {role: Counter() for role in roles}
            assigned = []
            for (root, rr) in items:
                gc = Counter((r['label'] for r in rr))

                def cost(k):
                    return sum(((counts[role][y] + (gc[y] if j == k else 0) - ratios[j] * total[y]) ** 2 / max(1, ratios[j] * total[y]) for (j, role) in enumerate(roles) for y in ['0', '1']))
                role = roles[min(range(3), key=cost)]
                counts[role].update(gc)
                fid = 'GROUP_' + hashlib.sha256(kept[root]['sequence'].encode()).hexdigest()[:16]
                for r in rr:
                    assigned.append(dict(r, split=role, similarity_group=fid))
            write(folder / 'split_manifest.csv', assigned)
            for role in roles:
                sub = folder / role
                sub.mkdir()
                for (label, name) in [('1', 'ACP'), ('0', 'nonACP')]:
                    fasta(sub / (name + 'AI.fasta'), [r for r in assigned if r['split'] == role and r['label'] == label])
            assert len(assigned) == len(kept)
            for a in roles:
                for b in roles:
                    if a != b:
                        assert not {r['similarity_group'] for r in assigned if r['split'] == a} & {r['similarity_group'] for r in assigned if r['split'] == b}
            report = dict(identity_threshold=threshold, original_clean_counts=dict(Counter((r['label'] for r in raw))), CDHIT_representatives=dict(total), split_counts={k: dict(v) for (k, v) in counts.items()}, groups=len(groups), largest_group=max(map(len, groups.values())), joint_CDHIT_mixed_label_clusters=mixed, NW_pairs_aligned=aligned, NW_above_threshold_edges=edges, commands=commands, protocol='Classwise CD-HIT reduction; all representatives retained for grouping; joint CD-HIT clusters PLUS global NW audit edges grouped before approx80/10/10 split, seed42', audit_definition='NW BLOSUM62 gapopen10 extend0.5; identical aligned residues / shorter full length; nongap aligned coverage>=80% of both sequences. Separate explicit audit, not identical CD-HIT alignment engine.', short_peptide_options='word size2, discard length4 =>5..50 retained; global CD-HIT identity,80% coverage on both sequences; no label assigned to a cross-class cluster', caveats=['CD-HIT is greedy; different thresholds do not necessarily produce nested representative sets.', 'Global alignment audit adds conservative group constraints; percentages are not normalized edit similarity.', 'This is a revised split, not proof that earlier model checkpoints never saw its test sequences. No training started.'], binary_sha256=hashlib.sha256(EXE.read_bytes()).hexdigest())
            (folder / 'summary.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
            reports[str(threshold)] = report
            print('Completed threshold', threshold, json.dumps(dict(total)), flush=True)
    main()

def audit_initial_split(work, tools):
    """训练/验证/测试六个有向组合按CD-HIT-2D审计。"""
    import csv, json, subprocess, itertools
    from pathlib import Path
    root = work
    base = root / 'CDHIT_70_90_rebuildAI' / 'identity90AI'
    out = base / 'cross_split_audit'
    out.mkdir(exist_ok=False)
    rows = list(csv.DictReader((base / 'split_manifest.csv').open(encoding='utf-8-sig')))
    names = ['train', 'validation', 'test']
    counts = {}
    for name in names:
        selected = [r for r in rows if r['split'] == name]
        counts[name] = len(selected)
        (out / (name + 'AI.fasta')).write_text(''.join(('>' + r['id'] + '\n' + r['sequence'] + '\n' for r in selected)))
    results = []
    for (a, b) in itertools.permutations(names, 2):
        output = a + '_vs_' + b + 'AI.fasta'
        cmd = [str(tools / 'cd-hit-2dAI.exe'), '-i', a + 'AI.fasta', '-i2', b + 'AI.fasta', '-o', output, '-c', '0.9', '-n', '2', '-l', '4', '-G', '1', '-aS', '0.8', '-aL', '0.8', '-s2', '0', '-S2', '999999', '-g', '1', '-T', '1', '-M', '4000', '-d', '0']
        proc = subprocess.run(cmd, cwd=str(out), stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        (out / (a + '_vs_' + b + '_logAI.txt')).write_bytes(proc.stdout)
        if proc.returncode:
            raise RuntimeError(proc.stdout.decode(errors='replace'))
        remaining = sum((line.startswith('>') for line in (out / output).read_text().splitlines()))
        result = dict(reference=a, query=b, query_count=counts[b], matched_queries=counts[b] - remaining, command=cmd)
        results.append(result)
        print(a, b, result['matched_queries'], flush=True)
    (out / 'summary.json').write_text(json.dumps(results, indent=2), encoding='utf-8')

def refine_split(work, tools):
    """合并跨集合相似组后重新分配，迭代至六方向均无90%匹配。"""
    import csv, json, subprocess, itertools, re, random
    from pathlib import Path
    from collections import Counter, defaultdict
    root = work
    base = root / 'CDHIT_70_90_rebuildAI' / 'identity90AI'
    output = base / 'verified_split'
    output.mkdir(exist_ok=False)
    rows = list(csv.DictReader((base / 'split_manifest.csv').open(encoding='utf-8-sig')))
    parent = {r['id']: r['id'] for r in rows}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a, b):
        (a, b) = (find(a), find(b))
        if a != b:
            parent[max(a, b)] = min(a, b)

    def merge_file(path):
        cluster = []
        for line in path.read_text().splitlines() + ['>Cluster end']:
            if line.startswith('>Cluster'):
                for x in cluster[1:]:
                    union(cluster[0], x)
                cluster = []
            elif line.strip():
                cluster.append(re.search('>(.*?)\\.\\.\\.', line).group(1))
    groups = defaultdict(list)
    for r in rows:
        groups[r['similarity_group']].append(r['id'])
    for ids in groups.values():
        for x in ids[1:]:
            union(ids[0], x)
    for path in (base / 'cross_split_audit').glob('*.clstr'):
        merge_file(path)
    roles = ['train', 'validation', 'test']
    ratios = [0.8, 0.1, 0.1]
    total = Counter((r['label'] for r in rows))
    history = []
    for iteration in range(1, 21):
        groups = defaultdict(list)
        for r in rows:
            groups[find(r['id'])].append(r)
        items = list(groups.items())
        random.Random(42).shuffle(items)
        items.sort(key=lambda x: -len(x[1]))
        counts = {role: Counter() for role in roles}
        assigned = []
        for (gid, rr) in items:
            gc = Counter((r['label'] for r in rr))

            def cost(k):
                return sum(((counts[role][y] + (gc[y] if j == k else 0) - ratios[j] * total[y]) ** 2 / max(1, ratios[j] * total[y]) for (j, role) in enumerate(roles) for y in ['0', '1']))
            k = min(range(3), key=cost)
            role = roles[k]
            counts[role].update(gc)
            assigned.extend((dict(r, split=role, similarity_group=gid) for r in rr))
        folder = output / ('round' + str(iteration) + 'AI')
        folder.mkdir()
        for role in roles:
            (folder / (role + 'AI.fasta')).write_text(''.join(('>' + r['id'] + '\n' + r['sequence'] + '\n' for r in assigned if r['split'] == role)))
        results = []
        for (a, b) in itertools.permutations(roles, 2):
            name = a + '_vs_' + b + 'AI.fasta'
            cmd = [str(tools / 'cd-hit-2dAI.exe'), '-i', a + 'AI.fasta', '-i2', b + 'AI.fasta', '-o', name, '-c', '0.9', '-n', '2', '-l', '4', '-G', '1', '-aS', '0.8', '-aL', '0.8', '-s2', '0', '-S2', '999999', '-g', '1', '-T', '1', '-M', '4000', '-d', '0']
            proc = subprocess.run(cmd, cwd=str(folder), stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
            (folder / (a + '_vs_' + b + '_logAI.txt')).write_bytes(proc.stdout)
            if proc.returncode:
                raise RuntimeError(proc.stdout.decode(errors='replace'))
            remaining = sum((x.startswith('>') for x in (folder / name).read_text().splitlines()))
            results.append(dict(reference=a, query=b, matched_queries=sum(counts[b].values()) - remaining, command=cmd))
            merge_file(folder / (name + '.clstr'))
        hits = sum((r['matched_queries'] for r in results))
        history.append(dict(round=iteration, matched_queries_directional_sum=hits, counts={k: dict(v) for (k, v) in counts.items()}, audits=results))
        print('round', iteration, 'directional hits', hits, flush=True)
        (folder / 'audit_summary.json').write_text(json.dumps(history[-1], indent=2))
        if hits == 0:
            break
    else:
        raise RuntimeError('Not converged; do not use as final')
    with (output / 'split_manifest.csv').open('x', newline='', encoding='utf-8-sig') as f:
        w = csv.DictWriter(f, fieldnames=list(assigned[0]))
        w.writeheader()
        w.writerows(assigned)
    for role in roles:
        sub = output / role
        sub.mkdir()
        for (label, name) in [('1', 'ACP'), ('0', 'nonACP')]:
            (sub / (name + 'AIV2.fasta')).write_text(''.join(('>' + r['id'] + '\n' + r['sequence'] + '\n' for r in assigned if r['split'] == role and r['label'] == label)))
    report = dict(main_threshold=0.9, coverage_both=0.8, retained_counts=dict(total), final_split_counts={k: dict(v) for (k, v) in counts.items()}, CDHIT2D_final_cross_split_hits=0, history=history, groups=len(groups), seed=42, training_started=False, main_directory=str(output), secondary_70_status='reference archive only; no deletion', supersedes='identity90AI/train, validation, test preliminary split; retain for provenance', literature=['https://www.sciencedirect.com/science/article/pii/S2162253119300988', 'https://pmc.ncbi.nlm.nih.gov/articles/PMC7658571/'])
    (output / 'summary.json').write_text(json.dumps(report, indent=2))
    (root / 'CDHIT_70_90_rebuildAI' / 'main_protocolAI.json').write_text(json.dumps(report, indent=2))
    print(json.dumps(report['final_split_counts']), flush=True)

def balance_within_splits(work):
    """保留所有ACP，固定种子分别在各集合中下采样负样本。"""
    from pathlib import Path
    import csv, json, random, hashlib
    from collections import Counter
    ROOT = work
    SOURCE = ROOT / 'CDHIT_70_90_rebuildAI' / 'identity90AI' / 'verified_split'
    OUT = ROOT / 'CDHIT90_balanced_dataset'
    SEED = 42

    def write_csv(path, rows, fields):
        with path.open('x', newline='', encoding='utf-8-sig') as f:
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader()
            w.writerows(rows)

    def main():
        source = SOURCE / 'split_manifest.csv'
        rows = list(csv.DictReader(source.open(encoding='utf-8-sig')))
        assert len({r['sequence'] for r in rows}) == len(rows)
        assert set((r['label'] for r in rows)) == {'0', '1'}
        OUT.mkdir(exist_ok=False)
        kept = []
        excluded = []
        counts = {}
        for (i, role) in enumerate(['train', 'validation', 'test']):
            rr = [r for r in rows if r['split'] == role]
            pos = [r for r in rr if r['label'] == '1']
            neg = sorted([r for r in rr if r['label'] == '0'], key=lambda r: r['id'])
            assert len(neg) >= len(pos)
            sampled = random.Random(SEED + i).sample(neg, len(pos))
            chosen = {r['id'] for r in pos + sampled}
            selected = [r for r in rr if r['id'] in chosen]
            kept.extend(selected)
            excluded.extend((dict(r, selection_reason='negative_not_selected_for_balancing') for r in rr if r['id'] not in chosen))
            folder = OUT / role
            folder.mkdir()
            for (label, name) in [('1', 'ACP'), ('0', 'nonACP')]:
                sub = [r for r in selected if r['label'] == label]
                (folder / (name + '_balanced.fasta')).write_text(''.join(('>' + r['id'] + '\n' + r['sequence'] + '\n' for r in sub)), encoding='utf-8')
            counts[role] = {'ACP': len(pos), 'nonACP': len(sampled), 'total': len(selected), 'original_nonACP': len(neg), 'unselected_nonACP': len(neg) - len(sampled)}
        assert {r['id'] for r in kept if r['label'] == '1'} == {r['id'] for r in rows if r['label'] == '1'}
        original = {r['id']: r for r in rows}
        assert all((original[r['id']]['split'] == r['split'] for r in kept))
        for field in ['sequence', 'similarity_group']:
            group_splits = {}
            for r in kept:
                group_splits.setdefault(r[field], set()).add(r['split'])
            assert all((len(s) == 1 for s in group_splits.values()))
        assert len(kept) + len(excluded) == len(rows)
        write_csv(OUT / 'balanced_manifest.csv', kept, list(rows[0]))
        write_csv(OUT / 'unselected_negative_manifest.csv', excluded, list(rows[0]) + ['selection_reason'])
        for (label, name) in [('1', 'ACP'), ('0', 'nonACP')]:
            (OUT / (name + '_balanced_full.fasta')).write_text(''.join(('>' + r['id'] + '\n' + r['sequence'] + '\n' for r in kept if r['label'] == label)), encoding='utf-8')
        report = {'method': 'Random negative undersampling independently within existing splits; all ACPs retained; no reassignment between splits', 'seed_by_split': {'train': 42, 'validation': 43, 'test': 44}, 'counts': counts, 'total_ACP': sum((r['label'] == '1' for r in kept)), 'total_nonACP': sum((r['label'] == '0' for r in kept)), 'source_manifest': str(source), 'source_sha256': hashlib.sha256(source.read_bytes()).hexdigest(), 'similarity_control': 'Subset of verified 90% identity / both-sequence 80% coverage split; inherits cross-split exclusion because sequences are removed only', 'caveats': ['Negative sample diversity is reduced by undersampling.', 'This balances labels, not peptide lengths or other biological properties.', 'Unselected negatives are saved in the audit manifest; do not reintroduce them into a different split.', 'Full FASTAs are for inventory, not a new random split.', 'Previous trained checkpoints have not been retrained on this dataset.']}
        (OUT / 'balance_summary.json').write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
        (OUT / '使用说明.txt').write_text('本目录为90%序列一致性控制后的1:1平衡版本。保留所有正样本，在原划分内按固定种子随机抽取负样本。请直接使用train、validation、test子目录，不要将full文件重新随机划分。原始非平衡数据未修改。未选负样本保存在unselected_negative_manifest.csv，不得跨集合重新引入。长度分布未额外匹配。尚未重训模型。', encoding='utf-8')
        print(json.dumps(report, ensure_ascii=False, indent=2))
    main()

def verify_final(work, reference):
    """逐文件核对最终版；不以数量一致代替序列和集合归属一致。"""
    final = work / 'CDHIT90_balanced_dataset'
    names = ['balanced_manifest.csv', 'unselected_negative_manifest.csv', 'ACP_balanced_full.fasta', 'nonACP_balanced_full.fasta']
    names += [f'{role}/{name}_balanced.fasta' for role in ['train', 'validation', 'test'] for name in ['ACP', 'nonACP']]
    comparisons = []
    for name in names:
        p = final / name
        digest = hashlib.sha256(p.read_bytes()).hexdigest()
        item = dict(file=name, sha256=digest)
        if reference is not None:
            q = reference / name
            if not q.is_file():
                raise FileNotFoundError(q)
            item['matches_frozen_final'] = digest == hashlib.sha256(q.read_bytes()).hexdigest()
        comparisons.append(item)
    result = dict(files=comparisons, reference_directory=str(reference) if reference else None, byte_identical_to_frozen_final=all((x.get('matches_frozen_final', True) for x in comparisons)) if reference else None)
    (work / 'reproduction_verification.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
    if reference is not None and (not result['byte_identical_to_frozen_final']):
        raise RuntimeError('Reproduction mismatch: see reproduction_verification.json; original final dataset was not modified.')
    return result

def main():
    base = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=base / ('final_pipeline_runAI_' + datetime.now().strftime('%Y%m%d_%H%M%S')))
    parser.add_argument('--tools', type=Path, default=base / 'CDHIT_toolsAI')
    parser.add_argument('--reference', type=Path, default=base.parent / '04_benchmark', help='Frozen final dataset to compare; never read as processing input')
    parser.add_argument('--no-reference-check', action='store_true', help='For a genuinely new input version only; still executes every processing stage')
    args = parser.parse_args()
    tools = args.tools.resolve()
    for name in ['cd-hitAI.exe', 'cd-hit-2dAI.exe']:
        if not (tools / name).is_file():
            raise FileNotFoundError(tools / name)
    work = args.output.resolve()
    work.mkdir(parents=True, exist_ok=False)
    provenance = dict(python=platform.python_version(), biopython=Bio.__version__, script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), binary_sha256={name: hashlib.sha256((tools / name).read_bytes()).hexdigest() for name in ['cd-hitAI.exe', 'cd-hit-2dAI.exe']}, limitations=['Input pools are recovered historical snapshots, not proof of historical byte identity.', 'Uppercasing follows the original convention and does not adjudicate stereochemistry.', 'Sampling balances labels, not length distribution; no model training is performed.'])
    (work / 'provenanceAI.json').write_text(json.dumps(provenance, ensure_ascii=False, indent=2), encoding='utf-8')
    recover_and_clean(work)
    dereplicate_and_group(work, tools)
    audit_initial_split(work, tools)
    refine_split(work, tools)
    balance_within_splits(work)
    verification = verify_final(work, None if args.no_reference_check else args.reference.resolve())
    print('Finished:', work / 'CDHIT90_balanced_dataset', flush=True)
    print('Byte-identical reproduction:', verification['byte_identical_to_frozen_final'], flush=True)
if __name__ == '__main__':
    main()
