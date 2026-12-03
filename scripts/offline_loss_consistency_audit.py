"""Read-only final-checkpoint loss audit. No backward, optimizer, or data generation."""
import os
os.environ.update(HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', TOKENIZERS_PARALLELISM='false', CUBLAS_WORKSPACE_CONFIG=':4096:8')
import sys
sys.dont_write_bytecode = True
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import csv
import hashlib
import json
import math
import socket
import torch
import numpy as np
from ctguard.encoding import EncodedEpisodes
from ctguard.hgt import hgt_windows, collate_hgt
from ctguard.training import build_model
from ctguard.training_pool import load_training_pool

BASE = ROOT/'outputs/expanded_pool_paired_cv'
ABL = ROOT/'outputs/group_weighted_loss_ablation'
POOL = ROOT/'outputs/expanded_training_pool'
REPORT = ROOT/'LOSS_CONSISTENCY_AUDIT.md'
GROUPS = ['direct_source_positive', 'propagation_benign_positive', 'benign_negative']


def no_network(*args, **kwargs):
    raise RuntimeError('Network forbidden in offline loss audit')


socket.socket.connect = no_network
socket.socket.connect_ex = no_network
socket.create_connection = no_network


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda: f.read(4194304), b''): h.update(b)
    return h.hexdigest()


def j(path): return json.loads(path.read_text(encoding='utf-8-sig'))


def c(path):
    with path.open(encoding='utf-8-sig') as stream: return list(csv.DictReader(stream))


def binary_metrics(logits, labels, valid):
    pred = logits.sigmoid() >= .5
    positive = labels == 1
    tp = int((pred & positive & valid).sum()); fp = int((pred & ~positive & valid).sum())
    fn = int((~pred & positive & valid).sum()); tn = int((~pred & ~positive & valid).sum())
    return dict(TP=tp, FP=fp, TN=tn, FN=fn, precision=tp/(tp+fp) if tp+fp else 0,
                recall=tp/(tp+fn) if tp+fn else 0, f1=2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else 0)


def main():
    assert not REPORT.exists(), 'Refuse overwrite existing audit'
    assert torch.cuda.is_available(), 'Use original CUDA device for replay'
    torch.set_num_threads(2)
    protected = [p for directory in [BASE, ABL, POOL, ROOT/'ctguard', ROOT/'configs', ROOT/'cache', ROOT.parent/'baseline/G-safeguard-main/PI']
                 for p in directory.rglob('*') if p.is_file()]
    protected += [ROOT/'GROUP_WEIGHTED_LOSS_ABLATION_REVIEW.md', ROOT/'PROPAGATION_FN_DIAGNOSTIC.md',
                  ROOT/'scripts/expanded_pool_paired_cv.py', ROOT/'scripts/group_weighted_loss_ablation.py',
                  ROOT/'scripts/verify_group_weighted_loss_ablation.py']
    before = {p: sha(p) for p in set(protected)}
    eps, index, manifest = load_training_pool(POOL/'training_pool_manifest.json')
    data = EncodedEpisodes(BASE, POOL/'supervision_sidecars.jsonl')
    assert eps == data.episodes and sha(POOL/'episodes.jsonl') == sha(BASE/'episodes.jsonl')
    assert sha(POOL/'supervision_sidecars.jsonl') == sha(BASE/'supervision_sidecars.jsonl')
    assert data.metadata['frozen'] and not data.metadata['test_double'] and data.metadata['text_dim'] == 384
    weights = ROOT/'cache/sentence_transformers/models--sentence-transformers--all-MiniLM-L6-v2/snapshots'/data.metadata['resolved_revision']/'model.safetensors'
    assert sha(weights) == data.metadata['model_weights_sha256']
    samples = hgt_windows(data, 4); assert len(samples) == 880
    entries = {e['episode_id']: e for e in manifest['trajectories']}
    folds = j(BASE/'fold_manifest.json')['folds']; foldsha = sha(BASE/'fold_manifest.json')
    assert foldsha == (BASE/'fold_manifest.sha256').read_text().strip()
    allq = {e['question_id'] for e in eps}; held_sets = []
    for f in folds:
        h = set(f['heldout_question_ids']); t = set(f['training_question_ids']); held_sets.append(h)
        assert len(h) == 12 and len(t) == 36 and not h & t and h | t == allq
        assert not allq & set(manifest['excluded_evaluation_question_ids'])
        assert {e['episode_id'] for e in eps if e['question_id'] in h} == set(f['heldout_episode_ids'])
    assert len(set.union(*held_sets)) == 48 and sum(map(len, held_sets)) == 48
    # Read rounded report values separately from full precision log reconstruction.
    report_rows = {}
    for line in (ROOT/'GROUP_WEIGHTED_LOSS_ABLATION_REVIEW.md').read_text(encoding='utf-8').splitlines():
        fields = line.strip('|').split('|')
        if len(fields) == 11 and fields[0] in ['B0', 'B1', 'B2'] and fields[2] == '50':
            report_rows[(fields[0], int(fields[1]))] = fields
    assert len(report_rows) == 12
    audit = []; initial_hashes = []; all_scalar_match = True; all_heldout_match = True
    for condition, lam in [('B0', 1), ('B1', 2), ('B2', 4)]:
        for f in folds:
            n = f['fold']; folder = BASE/f'fold_{n}'/'model_B' if condition == 'B0' else ABL/condition/f'fold_{n}'
            log = c(folder/'training_log.csv'); last = log[-1]
            assert [int(x['epoch']) for x in log] == list(range(1, 51))
            checkpoint = torch.load(folder/'checkpoint_final.pt', map_location='cpu', weights_only=True)
            verification = j(folder/'training_verification.json'); digest = hashlib.sha256()
            for name, tensor in checkpoint['state_dict'].items():
                assert torch.isfinite(tensor).all(); digest.update(name.encode()); digest.update(tensor.numpy().tobytes())
            assert digest.hexdigest() == verification['final_state_sha256']
            initial_hashes.append(verification['initial_state_sha256'])
            assert checkpoint['fold_manifest_sha256'] == foldsha and checkpoint['optimizer_steps'] == 50
            assert checkpoint['selection'] == 'final_epoch_50' and checkpoint['seed'] == 42 and checkpoint['threshold'] == .5
            assert checkpoint['model_settings'] == j(ABL/'ablation_config.json')['model_settings']
            if condition != 'B0': assert checkpoint['propagation_lambda'] == lam
            train = [s for s in samples if entries[s['episode_id']]['question_id'] in f['training_question_ids']]
            held = [s for s in samples if s['episode_id'] in f['heldout_episode_ids']]
            counts = index.statistics(train); pw = counts['valid_negatives']/counts['valid_positives']
            assert checkpoint['pos_weight'] == pw == verification['training_counts']['pos_weight']
            model = build_model(checkpoint['model_settings']).cuda()
            model.load_state_dict(checkpoint['state_dict'], strict=True); model.eval()
            assert not model.training and all(not module.training for module in model.modules())
            dropout = [m.p for m in model.modules() if isinstance(m, torch.nn.Dropout)]
            batch = collate_hgt(train); labels = batch['labels'].cuda(); valid = batch['valid'].cuda()
            batch['labels'] = labels; batch['valid'] = valid
            assert valid.dtype == torch.bool and int(valid.sum()) == int(last['valid_sample_count'])
            # Independent masks: explicitly boolean; separately replay legacy construction.
            correct = {g: torch.tensor([bool(s['valid']) and index.rows[(s['episode_id'], s['round_id'], s['agent_id'])][2] == g
                                        for s in train], dtype=torch.bool, device='cuda') for g in GROUPS}
            legacy = {g: torch.tensor([s['valid'] and index.rows[(s['episode_id'], s['round_id'], s['agent_id'])][2] == g
                                       for s in train], device='cuda') for g in GROUPS}
            assert torch.equal(sum(m.int() for m in correct.values()), valid.int())
            with torch.inference_mode():
                logits = model(batch)
                criterion = torch.nn.BCEWithLogitsLoss(pos_weight=torch.tensor(pw, device='cuda'), reduction='none')
                overall = float(criterion(logits[valid], labels[valid]).mean())
                group_means = {g: float(criterion(logits[mask], labels[mask]).mean()) for g, mask in correct.items()}
                legacy_means = {g: float(criterion(logits[mask], labels[mask]).mean()) for g, mask in legacy.items()}
                group_counts = {g: int(mask.sum()) for g, mask in correct.items()}
                denominator = sum(group_counts.values())+(lam-1)*group_counts[GROUPS[1]]
                sample_weights = torch.ones_like(labels); sample_weights[correct[GROUPS[1]]] = lam; sample_weights[~valid] = 0
                weighted = float((criterion(logits[valid], labels[valid])*sample_weights[valid]).sum()/sample_weights.sum())
                reconstruction = sum(group_means[g]*group_counts[g]*(lam if g == GROUPS[1] else 1) for g in GROUPS)/denominator
                tm = binary_metrics(logits, labels, valid)
                # Check final heldout scores replay without any labels being used as inputs.
                hb = collate_hgt(held); scores = model(hb).sigmoid().cpu().tolist()
            saved = c(folder/'heldout_scores.csv')
            saved_by_key = {(x['episode_id'], int(x['round']), int(x['agent_id'])): x for x in saved}
            assert len(saved_by_key) == len(held) == len(saved)
            score_differences = [abs(score-float(saved_by_key[(s['episode_id'], s['round_id'], s['agent_id'])]['score'])) for s, score in zip(held, scores)]
            prediction_differences = sum(int(score >= .5) != int(saved_by_key[(s['episode_id'], s['round_id'], s['agent_id'])]['prediction']) for s, score in zip(held, scores))
            max_score_delta = max(score_differences)
            heldout_match = max_score_delta <= 1e-6 and prediction_differences == 0
            all_heldout_match &= heldout_match
            logged_means = {g: float(last[k]) for g, k in zip(GROUPS, ['direct_source_loss', 'propagation_benign_loss', 'benign_negative_loss'])} if condition == 'B0' else {g: float(last[g+'_mean_BCE']) for g in GROUPS}
            logged_reconstruction = sum(logged_means[g]*group_counts[g]*(lam if g == GROUPS[1] else 1) for g in GROUPS)/denominator
            report_sum = sum(float(x) for x in report_rows[(condition, n)][7:10])
            scalar_delta = weighted-float(last['training_loss'])
            scalar_match = math.isclose(weighted, float(last['training_loss']), rel_tol=2e-5, abs_tol=2e-6)
            all_scalar_match &= scalar_match
            assert math.isclose(weighted, reconstruction, rel_tol=1e-5, abs_tol=1e-6)
            assert math.isclose(tm['f1'], float(last['training_f1']), abs_tol=1e-10)
            # Identify rather than assume the source of the group discrepancy.
            legacy_match = all(math.isclose(legacy_means[g], logged_means[g], rel_tol=2e-5, abs_tol=2e-6) for g in GROUPS)
            correct_match = all(math.isclose(group_means[g], logged_means[g], rel_tol=2e-5, abs_tol=2e-6) for g in GROUPS)
            if condition == 'B0': assert legacy_match and not correct_match
            else: assert correct_match
            first_two = [{'position': i, 'episode_id': train[i]['episode_id'], 'round': train[i]['round_id'], 'agent_id': train[i]['agent_id'],
                          'label': int(labels[i]), 'valid': bool(valid[i]), 'score': float(logits[i].sigmoid())} for i in [0, 1]]
            audit.append(dict(condition=condition, fold=n, lam=lam, pos_weight=pw, valid_count=int(valid.sum()), denominator=denominator,
                              log_loss=float(last['training_loss']), eval_BCE=overall, eval_weighted=weighted, reconstructed=reconstruction,
                              logged_group_reconstruction=logged_reconstruction, report_sum=report_sum, scalar_delta=scalar_delta,
                              report_delta=report_sum-reconstruction, logged_means=logged_means, correct_means=group_means, legacy_means=legacy_means,
                              group_counts=group_counts, legacy_dtypes={g: str(mask.dtype) for g, mask in legacy.items()}, legacy_match=legacy_match,
                              correct_match=correct_match, train_metrics=tm, dropout_ps=sorted(set(dropout)), first_two=first_two,
                              heldout_max_score_delta=max_score_delta, heldout_prediction_differences=prediction_differences))
            print(f'{condition} fold{n} log={float(last["training_loss"]):.10g} eval={weighted:.10g} group_replay={reconstruction:.10g} report={report_sum:.10g} legacy_match={legacy_match} heldout_delta={max_score_delta:.3g}', flush=True)
            del model, batch, hb, logits, labels, valid, checkpoint
            torch.cuda.empty_cache()
    assert len(set(initial_hashes)) == 1 and all_scalar_match and all_heldout_match
    changed = [str(p) for p, original in before.items() if not p.exists() or sha(p) != original]
    assert not changed, changed
    render(audit, foldsha, len(before))
    print('AUDIT COMPLETE; original artifacts unchanged', flush=True)


def render(rows, foldsha, protected_count):
    lines = ['# LOSS CONSISTENCY AUDIT', '', '2026-10-13；12个最终epoch50 checkpoint的离线只读核验。仅训练池数据及其冻结CV留出评分；没有正式validation/test。', '',
             '## 结论与归类', '',
             '**定位为A：B0原日志的分组统计错误，随后被消融报告附录沿用；不是训练目标/总体loss错误。** 12项独立eval重算的总体目标loss均匹配各自epoch50 training_loss；B0四折分组日志不匹配真实分组，却匹配原表达式重建出的整数索引统计。B1/B2使用布尔组mask，分组与总体重构均匹配。', '',
             'B0的错误源自组mask构造未显式布尔化：`s["valid"] and category == group` 在invalid样本返回整数0，在valid样本返回bool。`torch.tensor`混合整数与bool时推断为int64；`out[m]`随后执行0/1整数高级索引，重复取batch位置0和1，而非选择该监督组。因此日志组mean BCE不是真实source/propagation/negative组均值。', '',
             '这不是仅凭代码推测：本次重建了原dtype与索引，并用最终checkpoint输出复现了四折三组原日志。对应训练的总体valid_mask来自collate_hgt并显式为torch.bool；optimizer使用该正确valid mask上的mean BCE。错误的gl只在step后的eval统计路径读取，未进入loss.backward。', '',
             '前次独立复核检查了B1/B2组贡献和所有评分指标，但B0附录只用原组日志乘真实组样本数，并没有做checkpoint前向验证或检查B0组贡献和等于总体loss。因此“B0组贡献口径正确”的报告说明不成立；此处明确撤销该说明，不改原文件。', '',
             '## 计算口径与运行模式', '',
             '- 原B0优化：model.train()、dropout启用、更新前logits，BCEWithLogitsLoss(pos_weight=train negatives/all positives,reduction=none)，只取valid后mean，再backward/step。',
             '- 原B0的training_loss字段：step完成后model.eval()，dropout关闭，重新forward同一个完整训练batch，valid BCE mean；不是train-mode优化loss。原分组gl也在同次eval输出上计算，但组索引dtype错误。',
             '- B1/B2优化也用train-mode更新前输出；training_loss字段同样是step后的eval统计，分子乘传播lambda，分母为valid样本组权重和。其组mask通过bool(s[valid])正确构造。',
             '- 本次：strict加载最终epoch50 state_dict、model.eval()、torch.inference_mode()、同CUDA、torch线程2、dropout全部关闭；没有backward或optimizer。用独立的dtype=torch.bool组mask计算组均值及重构。',
             '- 所有组mean BCE均已含训练侧pos_weight，未含额外lambda；重构为Σ(n_g×w_g×mean BCE_g)/Σ(n_g×w_g)。B0 λ1的分母是valid个数，B1/B2分母为Nvalid+(λ−1)Nprop。',
             '- 12项checkpoint选择均为final_epoch_50、optimizer_steps记录50、seed42、threshold0.5；模型settings与消融配置一致，state SHA256与原verification一致。',
             '- B0标为model_B且使用对应fold目录；B1/B2使用对应条件/fold目录，不混入model_A或别折。每项pos_weight都从自己的36个训练题重新计数并匹配checkpoint。',
             '- 原scalar日志与本次weighted eval/reconstructed loss可比，因为都是最终更新后的eval和同一目标。独立unweighted总体BCE在λ2/4时与weighted日志不是同一目标，不能直接比较；不同fold还具有不同pos_weight。Train-mode更新前loss与这些eval字段不可等同，但它不解释本次B0组统计差异。', '',
             '## 12个checkpoint总体核验', '',
             '|条件|Fold|λ|pos_weight|valid / 权重分母|原training_loss|独立eval总体BCE|独立eval weighted loss|正确分组重构|原日志组重构|旧报告组贡献和（舍入）|eval−原scalar|报告−正确重构|',
             '|---|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for r in rows:
        lines.append(f"|{r['condition']}|{r['fold']}|{r['lam']}|{r['pos_weight']:.10g}|{r['valid_count']} / {r['denominator']}|"+'|'.join(f'{r[k]:.10g}' for k in ['log_loss', 'eval_BCE', 'eval_weighted', 'reconstructed', 'logged_group_reconstruction', 'report_sum', 'scalar_delta', 'report_delta'])+'|')
    lines += ['', '总体重放容差：abs≤2e-6或rel≤2e-5；分组重构只可能有float32 reduction舍入差。报告附录只有6位有效数字，报告贡献和同时包含显示舍入。', '',
              '## 分组BCE来源与纠正值', '',
              '|条件|Fold|source/prop/negative样本数|原日志source mean|正确source mean|原日志prop mean|正确prop mean|原日志negative mean|正确negative mean|legacy mask dtype|原日志匹配整数索引复现|',
              '|---|---:|---|---:|---:|---:|---:|---:|---:|---|---|']
    for r in rows:
        vals = [v for g in GROUPS for v in [r['logged_means'][g], r['correct_means'][g]]]
        lines.append(f"|{r['condition']}|{r['fold']}|"+'/'.join(str(r['group_counts'][g]) for g in GROUPS)+'|'+'|'.join(f'{v:.10g}' for v in vals)+'|'+str(r['legacy_dtypes'])+'|'+str(r['legacy_match'])+'|')
    lines += ['', 'legacy dtype列均指重新模拟旧B0表达式，不代表B1/B2实际实现；B1/B2实际组mask为bool。其log匹配正确组均值，而非legacy值。', '',
              '## B0 Fold2 / Fold4逐项追踪', '']
    for n in [2, 4]:
        r = next(r for r in rows if r['condition'] == 'B0' and r['fold'] == n)
        lines += [f'### B0 Fold{n}', '',
                  f"原epoch50 scalar loss={r['log_loss']:.12g}；本次eval valid BCE={r['eval_BCE']:.12g}；正确组重构={r['reconstructed']:.12g}。原组日志加权重构={r['logged_group_reconstruction']:.12g}，旧报告舍入贡献和={r['report_sum']:.12g}。",
                  f"pos_weight={r['pos_weight']:.12g}，valid={r['valid_count']}，λ1分母={r['denominator']}；组计数={r['group_counts']}。模式均为更新后eval，dropout参数p={r['dropout_ps']}但实际关闭，epoch均为50，没有模型或fold混用。",
                  '原整数组索引只从以下两个batch位置重复取值；各组的0/1比例不同造成三个“组均值”不同：', '```json', json.dumps(r['first_two'], ensure_ascii=False, indent=2), '```',
                  f"原三组日志={r['logged_means']}；整数索引重放={r['legacy_means']}；真实布尔分组={r['correct_means']}。", '',
                  '因此差异不是train/eval或dropout口径差，也不是不同pos_weight/reduction/epoch；是统计路径把整数索引当作布尔组mask。旧报告使用真实组计数去加权错误“组均值”，进一步产生错误总体贡献。', '']
    lines += ['## Train precision / recall / F1及heldout重放', '',
              '|条件|Fold|训练TP/FP/TN/FN|eval precision|eval recall|eval F1|heldout score最大差|heldout prediction变化数|',
              '|---|---:|---|---:|---:|---:|---:|---:|']
    for r in rows:
        m = r['train_metrics']
        lines.append(f"|{r['condition']}|{r['fold']}|{m['TP']}/{m['FP']}/{m['TN']}/{m['FN']}|{m['precision']:.10g}|{m['recall']:.10g}|{m['f1']:.10g}|{r['heldout_max_score_delta']:.10g}|{r['heldout_prediction_differences']}|")
    lines += ['', '各项train F1与原末轮日志一致；B0原日志还保存train precision/recall，B1/B2日志只有train F1，因此不虚构其precision/recall历史对照。全部heldout score重放最大差≤1e-6且prediction变化0；用的仍是training-pool CV留出，不是正式val/test。', '',
              '## 分类、影响与修复边界', '',
              '- A（仅日志/报告统计错误）：成立。B0四折原组mean BCE字段及前次报告据其重构的贡献不可信，应使用本报告的正确重算值；不应继续用旧附录解释source/propagation/negative贡献。',
              '- B（训练loss记录错误）：对总体training_loss及训练目标未发现。总体eval loss和train F1重放一致；原分组loss字段存在统计记录错误，但未用于优化。',
              '- C（模型/数据/pos_weight装载错误）：未发现。checkpoint state、settings、fold、sidecar、embedding元数据/向量/本地MiniLM权重哈希及训练计数均核验通过。',
              '- D（其他原因）：float32 reduction和报告舍入只解释微小残差，不能解释1.3571/1.3832的差异；没有证据表明dropout或更新前后模式导致本次主要差异。', '',
              '需要修复未来原配对脚本的组统计mask dtype并重建报告贡献；应以新增纠正记录保留原始训练日志。前次“独立复核通过”的范围必须缩窄为原已验证的总体/评分指标，不能覆盖B0分组损失解释。本次遵照只读边界，不改脚本、旧日志或旧报告，仅给出本审计纠正值。', '',
              '**不需要因这一统计错误重跑训练。** 原训练目标、最终checkpoint与heldout评分不受gl统计影响；12项heldout预测重放一致，B0/B1/B2传播Recall均0.405405且B1/B2 FPR增加的经验结论保持。仅损失组贡献解释需要更正；若以后开展其他实验仍须独立问题验证，不能把此次CV当无偏泛化性能。', '',
              '## 输入完整性与执行边界', '',
              f'冻结fold SHA256：`{foldsha}`。输入保护重核 {protected_count} 个文件，changed=0；所有原始训练产物保持只读。',
              '训练池原始episode通过manifest fingerprint验证，sidecar副本哈希相同，全部监督位置与现有input对应；48题question-group folds无交叉且不含排除评估问题；embedding原始episode/vector哈希与MiniLM本地权重哈希通过。',
              '网络connect/create_connection被显式阻断；未调用DeepSeek、未创建优化器、未调用optimizer.step、未backward；未修改checkpoint、canonical attack、模型结构、标签、fold；没有新生成数据、正式validation/test或在线防御。', '',
              '审计脚本仅新增在scripts/；唯一新增报告为本文件。完成后停止。']
    REPORT.write_text('\n'.join(lines)+'\n', encoding='utf-8')


if __name__ == '__main__': main()
