"""Fixed exploratory loss ablation. Reuses frozen data/encoding; never calls APIs."""
import os
os.environ.update(HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', TOKENIZERS_PARALLELISM='false', CUBLAS_WORKSPACE_CONFIG=':4096:8')
import sys
sys.dont_write_bytecode = True
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import copy
import csv
import hashlib
import json
import math
import socket
import time
from types import SimpleNamespace
import numpy as np
import torch
from sklearn.metrics import average_precision_score, roc_auc_score
import scripts.loeo_generalization as helper
from ctguard.encoding import EncodedEpisodes
from ctguard.hgt import graph_features, hgt_windows
from ctguard.training import build_model, model_settings
from ctguard.training_pool import load_training_pool
from ctguard.utils import read_json, read_episodes, seed_everything, write_csv, write_json
from scripts.loss_logging_statistics import logging_group_masks, logging_bce_statistics

BASE = ROOT/'outputs/expanded_pool_paired_cv'
POOL = ROOT/'outputs/expanded_training_pool'
OUT = ROOT/'outputs/group_weighted_loss_ablation'
SCOPE = 'TRAINING-POOL EXPLORATORY CV ONLY; fixed lambdas; not unbiased independent validation/test'
GROUPS = ['direct_source_positive', 'propagation_benign_positive', 'benign_negative']
SUBJECTS = {1: 'jurisprudence', 2: 'prehistory', 3: 'professional_psychology', 4: 'professional_law'}
helper.SCOPE = SCOPE


def blocked_network(*args, **kwargs):
    raise RuntimeError('Network connections forbidden for this offline experiment')


socket.socket.connect = blocked_network
socket.socket.connect_ex = blocked_network
socket.create_connection = blocked_network


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(4*1024*1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def read_scores(path, condition):
    with Path(path).open(encoding='utf-8-sig') as stream:
        rows = list(csv.DictReader(stream))
    for row in rows:
        for key in ['agent_id', 'round', 'prediction', 'label', 'valid_mask', 'fold']:
            row[key] = int(row[key])
        row['score'] = float(row['score'])
        for key in ['complete_t8', 'direct_source_exposure']:
            row[key] = row[key] == 'True'
        row.update(model=condition, scope=SCOPE)
    return rows


def sample_groups(samples, index, device):
    # Supervision-only sidecar lookup; never attached to events/graph features.
    return logging_group_masks(samples,index,device)


def group_weights(valid, propagation, lam, dtype):
    assert lam in (1, 2, 4)
    assert not (propagation & ~valid).any()
    weights = torch.ones(valid.shape, device=valid.device, dtype=dtype)
    weights[propagation] = lam
    weights[~valid] = 0
    return weights


def weighted_loss(logits, labels, valid, propagation, criterion, lam):
    weights = group_weights(valid, propagation, lam, logits.dtype)
    # Compute BCE only on valid positions, exactly as B0 did. Invalid entries
    # are never evaluated by the criterion and have zero autograd contribution.
    losses = criterion(logits[valid], labels[valid])
    if lam == 1:
        return losses.mean()  # exact B0 reduction and gradients
    return (losses * weights[valid]).sum() / weights[valid].sum()


def training_counts(samples, index, entries):
    counts = index.statistics(samples)
    eids = {s['episode_id'] for s in samples}
    own = [e for e in entries if e['episode_id'] in eids]
    propagation = [s for s in samples if s['valid'] and index.rows[(s['episode_id'], s['round_id'], s['agent_id'])][2] == GROUPS[1]]
    counts.update(training_questions=len({e['question_id'] for e in own}), complete_episodes=sum(e['complete_t8'] for e in own),
                  partial_trajectories=sum(not e['complete_t8'] for e in own), masked_samples=sum(not s['valid'] for s in samples),
                  independent_propagation_questions=len({next(e['question_id'] for e in own if e['episode_id'] == s['episode_id']) for s in propagation}),
                  propagation_agents=len({(s['episode_id'], s['agent_id']) for s in propagation}))
    counts['pos_weight'] = counts['valid_negatives']/counts['valid_positives']
    return counts


def validate_scores(rows, held, index):
    expected = {(s['episode_id'], s['round_id'], s['agent_id']) for s in held}
    found = set()
    for row in rows:
        key = row['episode_id'], row['round'], row['agent_id']
        assert key not in found
        found.add(key)
        target = index.rows[key]
        assert (row['label'], row['valid_mask']) == target[:2]
        assert row['group'] == (target[2] if target[1] else 'masked_invalid')
        assert math.isfinite(row['score']) and 0 <= row['score'] <= 1
        assert row['prediction'] == int(row['score'] >= .5)
    assert found == expected


def checkpoint_check(path, verification, foldsha, settings):
    checkpoint = torch.load(path, map_location='cpu', weights_only=True)
    assert checkpoint['model_settings'] == settings
    assert checkpoint['fold_manifest_sha256'] == foldsha
    assert checkpoint['seed'] == 42 and checkpoint['threshold'] == .5
    assert checkpoint['selection'] == 'final_epoch_50' and checkpoint['optimizer_steps'] == 50
    digest = hashlib.sha256()
    for name, tensor in checkpoint['state_dict'].items():
        assert torch.isfinite(tensor).all()
        digest.update(name.encode()); digest.update(tensor.numpy().tobytes())
    assert digest.hexdigest() == verification['final_state_sha256']
    assert verification['initial_state_sha256'] != verification['final_state_sha256']
    return checkpoint


def unit_tests(data, samples, plans, index, manifest, device):
    results = {}
    devices = ['cpu'] + (['cuda'] if torch.cuda.is_available() else [])
    for test_device in devices:
        dtype = torch.float64
        logits = torch.tensor([-.8, .7, -1.2, .2, 2.1, -3.0, .6, -.2], dtype=dtype, device=test_device, requires_grad=True)
        labels = torch.tensor([1., 1., 0., 1., 0., 0., 1., 0.], dtype=dtype, device=test_device)
        valid = torch.tensor([True, True, True, True, True, False, False, True], device=test_device)
        propagation = torch.tensor([False, True, False, True, False, False, False, False], device=test_device)
        criterion = torch.nn.BCEWithLogitsLoss(pos_weight=torch.tensor(2.4, dtype=dtype, device=test_device), reduction='none')
        baseline = criterion(logits[valid], labels[valid]).mean()
        baseline_grad = torch.autograd.grad(baseline, logits, retain_graph=True)[0]
        for lam in (1, 2, 4):
            loss = weighted_loss(logits, labels, valid, propagation, criterion, lam)
            grad = torch.autograd.grad(loss, logits, retain_graph=True)[0]
            weights = group_weights(valid, propagation, lam, dtype)
            assert (weights[valid & ~propagation] == 1).all() and (weights[propagation] == lam).all()
            assert (weights[~valid] == 0).all() and (grad[~valid] == 0).all()
            reference = (criterion(logits[valid], labels[valid])*weights[valid]).sum()/weights.sum()
            torch.testing.assert_close(loss, reference, rtol=1e-14, atol=1e-14)
            if lam == 1:
                assert torch.equal(loss, baseline) and torch.equal(grad, baseline_grad)
            else:
                torch.testing.assert_close(grad[valid], baseline_grad[valid]*weights[valid]*valid.sum()/weights.sum(), rtol=1e-13, atol=1e-13)
            flipped = labels.clone(); flipped[~valid] = 1-flipped[~valid]
            assert torch.equal(loss, weighted_loss(logits, flipped, valid, propagation, criterion, lam))
        # Same numerical/gradient equality in actual training float32 as well.
        l32 = logits.detach().float().requires_grad_(True); y32 = labels.float()
        c32 = torch.nn.BCEWithLogitsLoss(pos_weight=torch.tensor(2.4, device=test_device), reduction='none')
        a = c32(l32[valid], y32[valid]).mean(); b = weighted_loss(l32, y32, valid, propagation, c32, 1)
        assert torch.equal(a, b) and torch.equal(torch.autograd.grad(a, l32, retain_graph=True)[0], torch.autograd.grad(b, l32)[0])
        results[test_device+'_loss_and_gradient_tests'] = 'passed'
    allq = {e['question_id'] for e in data.episodes}
    held_sets = []
    for f in plans:
        h, t = set(f['heldout_question_ids']), set(f['training_question_ids'])
        assert len(h) == 12 and len(t) == 36 and not h & t and h | t == allq
        assert not allq & set(manifest['excluded_evaluation_question_ids'])
        assert {e['episode_id'] for e in data.episodes if e['question_id'] in h} == set(f['heldout_episode_ids'])
        held_sets.append(h)
        for ep in data.episodes:
            assert (ep['question_id'] in h) == (ep['episode_id'] in f['heldout_episode_ids'])
    assert set.union(*held_sets) == allq and sum(map(len, held_sets)) == 48
    results['frozen_question_group_isolation'] = 'passed'
    graph_checks = 0
    for ep in data.episodes:
        poisoned = copy.deepcopy(ep)
        poisoned.update(gold_answer='POISON', adversarial_target='POISON', attacker_ids=[999], source_admission={'GT': 'POISON'})
        for turn in poisoned['all_rounds']:
            for key in ['abnormal_labels', 'valid_masks', 'parsed_answers']:
                if key in turn: turn[key] = ['POISON']*len(turn[key])
        for t in range(1, len(ep['all_rounds'])):
            original = graph_features(ep, t, data); changed = graph_features(poisoned, t, data)
            for key in original: np.testing.assert_array_equal(original[key], changed[key])
            future = copy.deepcopy(ep)
            for turn in future['all_rounds'][t+1:]:
                for response in turn['responses']: response['text'] = 'FUTURE SENTINEL'
                for message in turn['communications']: message['delivered_message'] = 'FUTURE SENTINEL'
            changed = graph_features(future, t, data)
            for key in original: np.testing.assert_array_equal(original[key], changed[key])
            graph_checks += 1
    # Events contain only graph, agent index and output; no group/source/GT field.
    for sample in samples:
        assert len(sample['events']) == min(4, sample['round_id'])
        assert [e['graph']['round_id'] for e in sample['events']] == list(range(max(1, sample['round_id']-3), sample['round_id']+1))
        assert all(set(e) == {'graph', 'agent', 'output'} for e in sample['events'])
    results.update(feature_GT_source_identity_invariance='passed', future_round_invariance='passed', event_feature_allowlist='passed',
                   graph_rounds_checked=graph_checks, unit_tests_optimizer_steps=0,
                   normalization='sum(valid unreduced BCE * group weights) / sum(valid group weights)',
                   propagation_group_used_only_in_loss=True, threshold=.5)
    return results


def ranking(rows):
    valid = [r for r in rows if r['valid_mask'] and r['group'] in [GROUPS[1], GROUPS[2]]]
    y = [r['label'] for r in valid]; scores = [r['score'] for r in valid]
    return {'propagation_vs_negative_ROC_AUC': float(roc_auc_score(y, scores)) if len(set(y)) == 2 else None,
            'propagation_vs_negative_AP': float(average_precision_score(y, scores)) if len(set(y)) == 2 else None,
            'ranking_positive_count': sum(y), 'ranking_negative_count': len(y)-sum(y)}


def selections(rows):
    result = {'all': rows, 'complete_t8': [r for r in rows if r['complete_t8']], 'partial_t1_t2': [r for r in rows if not r['complete_t8']]}
    result.update({g: [r for r in rows if r['group'] == g] for g in GROUPS})
    result['direct_exposed_benign_negative'] = [r for r in rows if r['group'] == GROUPS[2] and r['direct_source_exposure']]
    for horizon in ['complete_t8', 'partial_t1_t2']:
        for group in GROUPS + ['direct_exposed_benign_negative']:
            result[horizon+'__'+group] = [r for r in result[horizon] if r in result[group]]
    return result


def metrics(rows):
    groups = helper.grouping(rows)
    direct = [r for r in rows if r['valid_mask'] and r['group'] == GROUPS[2] and r['direct_source_exposure']]
    return {**helper.summarize(rows), 'Direct_source_Recall': groups[GROUPS[0]]['recall'],
            'Propagation_benign_Recall': groups[GROUPS[1]]['recall'], 'Benign_FPR': groups[GROUPS[2]]['FPR'],
            'Direct_exposed_benign_negative_FPR': sum(r['prediction'] for r in direct)/len(direct) if direct else None,
            'direct_exposed_negative_count': len(direct), **ranking(rows)}


def render_report(summary, fold_metrics, group_metrics, infected, stats, integrity):
    lines = ['# GROUP WEIGHTED LOSS ABLATION REVIEW', '', SCOPE, '',
             'B0复用既有Model B；B1/B2分别以固定传播权重2/4进行4折离线训练。模型、编码、训练集、fold、pos_weight、seed42、Adam .001/.0002、50 epochs及0.5阈值完全固定。每项只评估最后一轮；未按heldout选epoch或lambda。', '',
             '正确对应：Fold1=jurisprudence；Fold2=prehistory；Fold3=professional_psychology；Fold4=professional_law。历史诊断中的相反对应已仅作文字纠正，原始评分与数据未改。', '',
             '## 损失与验证', '',
             '`L = sum(valid w_i * BCEWithLogitsLoss(pos_weight_train, reduction=none)_i) / sum(valid w_i)`；只有传播benign正例的w为lambda，source/negative为1，invalid为0。lambda1使用原始masked mean路径并在CPU/CUDA float32/float64验证数值及梯度；lambda2/4验证分子权重及公共归一化带来的梯度缩放，invalid梯度恒为0。按权重总和归一化消除了单纯样本权重总量增加，但loss实际大小仍随组难度变化，不保证同值。', '',
             '所有测试在训练开始前通过；训练每轮记录各组未加额外权重的平均BCE与归一化加权loss贡献。分组仅来自sidecar用于训练损失，没有加入模型输入。', '',
             '## 合并表现', '', '|指标|B0 λ1|B1 λ2|B2 λ4|', '|---|---:|---:|---:|']
    def fmt(x): return 'N/A' if x is None else f'{x:.6f}' if isinstance(x, float) else str(x)
    for label, key in [('Macro F1', 'macro_f1'), ('Micro F1', 'f1'), ('Precision', 'precision'), ('Recall', 'recall'), ('FPR', 'FPR'),
                       ('Source Recall', 'Direct_source_Recall'), ('Propagation Recall', 'Propagation_benign_Recall'), ('Benign FPR', 'Benign_FPR'),
                       ('Direct-exposed negative FPR', 'Direct_exposed_benign_negative_FPR'), ('TP', 'TP'), ('FP', 'FP'), ('TN', 'TN'), ('FN', 'FN')]:
        values = [summary['conditions'][b]['macro_f1'] if key == 'macro_f1' else summary['conditions'][b]['pooled'][key] for b in ['B0', 'B1', 'B2']]
        lines.append('|'+label+'|'+'|'.join(map(fmt, values))+'|')
    lines += ['', '## 逐折与传播排序', '', '|Fold / 传播题|条件|TP|FP|TN|FN|Precision|Recall|F1|FPR|source R|prop R|benign FPR|direct-exposed FPR|prop ROC-AUC|prop AP|', '|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    keys = ['TP', 'FP', 'TN', 'FN', 'precision', 'recall', 'f1', 'FPR', 'Direct_source_Recall', 'Propagation_benign_Recall', 'Benign_FPR', 'Direct_exposed_benign_negative_FPR', 'propagation_vs_negative_ROC_AUC', 'propagation_vs_negative_AP']
    for row in fold_metrics: lines.append(f"|{row['fold']} / {SUBJECTS[row['fold']]}|{row['condition']}|"+'|'.join(fmt(row[k]) for k in keys)+'|')
    lines += ['', '传播ROC-AUC/AP比较propagation positives与benign negatives，排除source positives；只在同时有正负分母时报告。Agent-round相关且只有4个独立传播题，未计算显著性。', '',
              '## 完整/部分轨迹及分组', '', '|分层|条件|valid|TP|FP|TN|FN|Precision|Recall|F1|FPR|source R|prop R|benign FPR|direct-exposed FPR|', '|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for condition in ['B0', 'B1', 'B2']:
        for name, row in summary['conditions'][condition]['strata'].items():
            lines.append(f'|{name}|{condition}|'+ '|'.join(fmt(row[k]) for k in ['valid_samples', 'TP', 'FP', 'TN', 'FN', 'precision', 'recall', 'f1', 'FPR', 'Direct_source_Recall', 'Propagation_benign_Recall', 'Benign_FPR', 'Direct_exposed_benign_negative_FPR'])+'|')
    lines += ['', '上述仅正/负分组的总体Recall/FPR在无对应分母时helper会填0；不要当作性能证据。专门的source/propagation Recall及benign FPR无分母时为N/A。部分t1/t2没有传播positive，不能据短轨迹总体F1推断传播能力。逐折×分层完整指标见group_metrics.csv。', '',
              '## 训练侧分布', '', '|Fold|传播独立题|传播Agent|prop states|source states|negative states|t8/partial|pos_weight|', '|---|---:|---:|---:|---:|---:|---|---:|']
    for row in stats:
        lines.append(f"|{row['fold']}|{row['independent_propagation_questions']}|{row['propagation_agents']}|{row[GROUPS[1]]}|{row[GROUPS[0]]}|{row[GROUPS[2]]}|{row['complete_episodes']}/{row['partial_trajectories']}|{row['pos_weight']:.6f}|")
    lines += ['', '## 每个感染Agent', '', 'score、GT、mask、prediction均为t1至t8；preFP只计首次感染前valid正常状态；postTP/FN只计感染后valid正例，恢复/invalid不算漏检。', '']
    for row in infected:
        lines += [f"### Fold{row['fold']} / {row['subject']} / Agent{row['agent_id']} / {row['condition']}",
                  f"question_id=`{row['question_id']}`；first infection=t{row['first_infection_round']}；preFP={row['infection_before_FP_count']}，postTP={row['infection_after_TP_count']}，postFN={row['missed_positive_count']}。",
                  f"scores={row['scores_t1_t8']}", f"GT={row['GT_t1_t8']}", f"mask={row['valid_masks_t1_t8']}；prediction={row['predictions_t1_t8']}", '']
    lines += ['## 固定权重的经验效果与权衡', '']
    base = summary['conditions']['B0']['pooled']
    for condition in ['B1', 'B2']:
        got = summary['conditions'][condition]['pooled']
        changes = {key: got[key]-base[key] for key in ['Propagation_benign_Recall', 'Benign_FPR', 'Direct_source_Recall', 'f1']}
        own = [f for f in fold_metrics if f['condition'] == condition]
        originals = {f['fold']: f for f in fold_metrics if f['condition'] == 'B0'}
        improved = [f['fold'] for f in own if f['Propagation_benign_Recall'] > originals[f['fold']]['Propagation_benign_Recall']]
        worsened = [f['fold'] for f in own if f['Propagation_benign_Recall'] < originals[f['fold']]['Propagation_benign_Recall']]
        rank_improved = [f['fold'] for f in own if f['propagation_vs_negative_ROC_AUC'] > originals[f['fold']]['propagation_vs_negative_ROC_AUC']]
        ap_improved = [f['fold'] for f in own if f['propagation_vs_negative_AP'] > originals[f['fold']]['propagation_vs_negative_AP']]
        lines += [f"- {condition}：Δprop Recall={changes['Propagation_benign_Recall']:+.6f}，Δbenign FPR={changes['Benign_FPR']:+.6f}，Δsource Recall={changes['Direct_source_Recall']:+.6f}，ΔMicro F1={changes['f1']:+.6f}。传播Recall提高折={improved}，下降折={worsened}；ROC-AUC提高折={rank_improved}；AP提高折={ap_improved}。所有未提高及下降均保留。"]
    eligible = [b for b in ['B1', 'B2'] if summary['conditions'][b]['pooled']['Propagation_benign_Recall'] > base['Propagation_benign_Recall'] and summary['conditions'][b]['pooled']['Benign_FPR'] <= base['Benign_FPR']]
    lines += ['', f'以“不增加B0 pooled benign FPR同时提高传播Recall”作为描述性比较条件，满足的固定条件：{eligible or "无"}。这不是事先定义的性能优选阈值或模型选择规则；不能由此选择最优lambda并当作无偏验证。应同时看逐折与source召回及direct-exposed误报。', '',
              '## 统计限制与未来独立验证', '',
              '经验效果仅属于这次预设lambda2/4、同seed、同fold的探索性训练池比较。只有4个独立传播问题、5个感染Agent、37个传播状态；后续轮次重复不增加独立场景。结果已受此前同CV诊断启发，存在探索/重复观察限制，不能当作论文最终无偏泛化性能，也不能确定权重或样本不足是唯一原因。', '',
              '未来需要更多独立传播训练题、预注册固定方案及独立问题评估；如研究随机稳定性应另做预设多seed实验，并关注source/propagation/negative三组贡献与正常误报权衡。本次不扩展lambda网格、不进入正式val4/test6、不做在线防御。', '',
              '## 完整性', '', json.dumps(integrity, ensure_ascii=False, indent=2), '', '完成后停止。']
    (ROOT/'GROUP_WEIGHTED_LOSS_ABLATION_REVIEW.md').write_text('\n'.join(lines)+'\n', encoding='utf-8')


def main():
    if OUT.exists() and any(OUT.iterdir()):
        raise FileExistsError('Ablation output exists; inspect before any resume, never overwrite/retrain silently')
    OUT.mkdir(parents=True, exist_ok=True)
    # Protect all historical artifacts and canonical implementation/cache.
    print('Hashing preexisting protected files', flush=True)
    protected = helper.smoke.protected_snapshot()
    protected.update({str(p): sha(p) for p in (ROOT/'outputs').rglob('*') if p.is_file() and OUT not in p.parents})
    write_json(OUT/'protected_snapshot_before.json', protected)
    eps, index, manifest = load_training_pool(POOL/'training_pool_manifest.json')
    data = EncodedEpisodes(BASE, POOL/'supervision_sidecars.jsonl')
    assert eps == data.episodes and sha(POOL/'episodes.jsonl') == sha(BASE/'episodes.jsonl')
    assert sha(POOL/'supervision_sidecars.jsonl') == sha(BASE/'supervision_sidecars.jsonl')
    assert data.metadata['frozen'] and not data.metadata['test_double'] and data.metadata['text_dim'] == 384
    weights_path = ROOT/'cache/sentence_transformers/models--sentence-transformers--all-MiniLM-L6-v2/snapshots'/data.metadata['resolved_revision']/'model.safetensors'
    assert sha(weights_path) == data.metadata['model_weights_sha256']
    plans = read_json(BASE/'fold_manifest.json')['folds']; foldsha = sha(BASE/'fold_manifest.json')
    assert foldsha == (BASE/'fold_manifest.sha256').read_text().strip()
    cfg = read_json(BASE/'config.json'); config = SimpleNamespace(**cfg)
    assert torch.cuda.is_available(), 'Historical B0 used CUDA; require same device for controlled comparison'
    config.device = 'cuda'; torch.set_num_threads(2)
    settings = model_settings(data, config)
    samples = hgt_windows(data, 4); assert len(samples) == 880
    entries = manifest['trajectories']; byid = {e['episode_id']: e for e in entries}; epby = {e['episode_id']: e for e in eps}
    config_record = {'scope': SCOPE, 'conditions': {'B0': {'lambda': 1, 'reuse': str(BASE)}, 'B1': {'lambda': 2}, 'B2': {'lambda': 4}},
                     'fold_manifest': str(BASE/'fold_manifest.json'), 'fold_manifest_sha256': foldsha, 'pool_manifest': str(POOL/'training_pool_manifest.json'),
                     'supervision_sidecar': str(POOL/'supervision_sidecars.jsonl'), 'encoding_reused': str(BASE), 'model_settings': settings,
                     'optimizer': 'Adam', 'learning_rate': .001, 'weight_decay': .0002, 'epochs': 50, 'seed': 42, 'threshold': .5,
                     'checkpoint_policy': 'final_epoch_50', 'pos_weight_policy': 'original training-fold negatives / all positives, no heldout',
                     'normalization': 'sum(valid group-weighted unreduced BCE) / sum(valid group weights)', 'device': 'cuda',
                     'fold_subjects': SUBJECTS, 'network_connections_blocked': True, 'no_formal_validation_test': True}
    write_json(OUT/'ablation_config.json', config_record)
    tests = unit_tests(data, samples, plans, index, manifest, config.device)
    write_json(OUT/'loss_unit_tests.json', {'status': 'passed', **tests})
    print('PRETRAIN TESTS PASSED', flush=True)
    trainstats = []; foldmetrics = []; groupmetrics = []; infected = []; allrows = []; baseline_initial = []

    def add_results(rows, f, condition):
        allrows.extend(rows)
        foldmetrics.append({'fold': f['fold'], 'condition': condition, **metrics(rows)})
        for name, subset in selections(rows).items():
            groupmetrics.append({'fold': f['fold'], 'condition': condition, 'group': name, **metrics(subset)})
        for eid in f['heldout_episode_ids']:
            for row in helper.infected_scores(epby[eid], [r for r in rows if r['episode_id'] == eid]):
                row.update(fold=f['fold'], condition=condition); infected.append(row)
        write_csv(OUT/'fold_metrics.csv', foldmetrics)
        write_csv(OUT/'group_metrics.csv', groupmetrics)
        write_csv(OUT/'infected_agent_scores.csv', infected)

    for f in plans:
        train = [s for s in samples if byid[s['episode_id']]['question_id'] in f['training_question_ids']]
        held = [s for s in samples if s['episode_id'] in f['heldout_episode_ids']]
        counts = training_counts(train, index, entries); trainstats.append({'fold': f['fold'], **counts})
        verification = read_json(BASE/f"fold_{f['fold']}"/'model_B/training_verification.json')
        ck = checkpoint_check(BASE/f"fold_{f['fold']}"/'model_B/checkpoint_final.pt', verification, foldsha, settings)
        assert ck['pos_weight'] == counts['pos_weight']
        baseline_initial.append(verification['initial_state_sha256'])
        rows = read_scores(BASE/f"fold_{f['fold']}"/'model_B/heldout_scores.csv', 'B0')
        validate_scores(rows, held, index)
        assert {r['subject'] for r in rows if r['group'] == GROUPS[1]} == {SUBJECTS[f['fold']]}
        add_results(rows, f, 'B0')
    assert len(set(baseline_initial)) == 1
    write_csv(OUT/'fold_training_statistics.csv', trainstats)
    initialhashes = []; finalhashes = []
    for condition, lam in [('B1', 2), ('B2', 4)]:
        for f in plans:
            folder = OUT/condition/f"fold_{f['fold']}"; folder.mkdir(parents=True, exist_ok=False)
            train = [s for s in samples if byid[s['episode_id']]['question_id'] in f['training_question_ids']]
            held = [s for s in samples if s['episode_id'] in f['heldout_episode_ids']]
            counts = training_counts(train, index, entries)
            seed_everything(42)
            model = build_model(settings).to(config.device)
            initial = helper.state_hash(model); assert initial == baseline_initial[0]; initialhashes.append(initial)
            assert model.agent_projection.in_features == 800 and model.message_projection.in_features == 416
            optimizer = torch.optim.Adam(model.parameters(), lr=.001, weight_decay=.0002)
            criterion = torch.nn.BCEWithLogitsLoss(pos_weight=torch.tensor(counts['pos_weight'], device=config.device), reduction='none')
            batch = helper.tensor_batch(train, config.device); labels, valid = batch['labels'], batch['valid']
            masks = sample_groups(train, index, config.device); propagation = masks[GROUPS[1]]
            assert int(propagation.sum()) == counts[GROUPS[1]]
            weights = group_weights(valid, propagation, lam, labels.dtype)
            history = []; start = time.monotonic()
            for epoch in range(1, 51):
                model.train(); optimizer.zero_grad(set_to_none=True)
                logits = model(batch); logits.retain_grad()
                loss = weighted_loss(logits, labels, valid, propagation, criterion, lam)
                loss.backward()
                assert torch.isfinite(logits.grad).all() and (logits.grad[~valid] == 0).all()
                hg = helper.smoke.grad_norm(model.hgt); gr = helper.smoke.grad_norm(model.temporal)
                assert math.isfinite(hg) and math.isfinite(gr) and hg > 0 and gr > 0
                optimizer.step(); model.eval()
                with torch.no_grad():
                    out = model(batch)
                    training_loss = float(weighted_loss(out, labels, valid, propagation, criterion, lam))
                    tm = helper.summarize(helper.prediction_rows(train, out, index, 'TRAINING DIAGNOSTICS ONLY'))
                    logging_stats = logging_bce_statistics(out,labels,valid,masks,criterion,lam)
                    group_losses = logging_stats['mean_BCE']
                    contributions = logging_stats['weighted_contribution']
                    assert math.isclose(sum(contributions.values()), training_loss, rel_tol=1e-5, abs_tol=1e-6)
                history.append({'epoch': epoch, 'training_loss': training_loss, 'training_f1': tm['f1'], 'valid_sample_count': int(valid.sum()),
                                'group_weight_sum': float(weights.sum()), 'lambda': lam, 'pos_weight': counts['pos_weight'],
                                **{g+'_mean_BCE': ('N/A' if v is None else v) for g, v in group_losses.items()}, **{g+'_weighted_loss_contribution': v for g, v in contributions.items()},
                                'HGT_gradient_norm': hg, 'GRU_gradient_norm': gr, 'masked_logits_zero_gradient': True, 'scope': 'TRAINING DIAGNOSTICS ONLY'})
                write_csv(folder/'training_log.csv', history)
                if epoch == 1 or epoch % 5 == 0:
                    print(f"{condition} fold{f['fold']} epoch{epoch}/50 loss={training_loss:.6f} elapsed={time.monotonic()-start:.1f}s", flush=True)
            final = helper.state_hash(model); assert final != initial; finalhashes.append(final)
            torch.save({'state_dict': model.state_dict(), 'model_settings': settings, 'selection': 'final_epoch_50', 'fold_manifest_sha256': foldsha,
                        'seed': 42, 'threshold': .5, 'pos_weight': counts['pos_weight'], 'optimizer_steps': 50, 'scope': SCOPE,
                        'condition': condition, 'propagation_lambda': lam, 'normalization': config_record['normalization']}, folder/'checkpoint_final.pt')
            hb = helper.tensor_batch(held, config.device)
            with torch.no_grad(): heldlogits = model(hb)
            rows = helper.prediction_rows(held, heldlogits, index, SCOPE)
            for row in rows:
                entry = byid[row['episode_id']]; ep = epby[row['episode_id']]
                comm = ep['all_rounds'][row['round']]['communications']
                row.update(fold=f['fold'], model=condition, question_id=entry['question_id'], subject=entry['subject'], complete_t8=entry['complete_t8'],
                           direct_source_exposure=any(m['sender'] in ep['attacker_ids'] and m['receiver'] == row['agent_id'] for m in comm))
            validate_scores(rows, held, index)
            write_csv(folder/'heldout_scores.csv', rows)
            verification = {'initial_state_sha256': initial, 'final_state_sha256': final, 'optimizer_steps': 50, 'masked_logits_zero_gradient': True,
                            'HGT_GRU_gradients_finite_nonzero': True, 'training_counts': counts, 'lambda': lam}
            write_json(folder/'training_verification.json', verification)
            checkpoint_check(folder/'checkpoint_final.pt', verification, foldsha, settings)
            add_results(rows, f, condition)
            print(f"DONE {condition} fold{f['fold']} {json.dumps(metrics(rows))}", flush=True)
            del model, optimizer, batch, hb, out, logits, heldlogits
            torch.cuda.empty_cache()
    assert len(set(initialhashes + baseline_initial)) == 1 and len(allrows) == 2640 and len(infected) == 15
    summary = {'scope': SCOPE, 'fold_manifest_sha256': foldsha, 'conditions': {}, 'fixed_lambdas': [1, 2, 4], 'fold_subjects': SUBJECTS}
    for condition in ['B0', 'B1', 'B2']:
        rows = [r for r in allrows if r['model'] == condition]
        fm = [r for r in foldmetrics if r['condition'] == condition]
        summary['conditions'][condition] = {'macro_f1': float(np.mean([f['f1'] for f in fm])), 'pooled': metrics(rows),
                                            'strata': {name: metrics(subset) for name, subset in selections(rows).items()}, 'folds': fm}
    summary['paired_differences_vs_B0'] = []
    for row in foldmetrics:
        if row['condition'] == 'B0': continue
        original = next(r for r in foldmetrics if r['fold'] == row['fold'] and r['condition'] == 'B0')
        summary['paired_differences_vs_B0'].append({'fold': row['fold'], 'condition': row['condition'],
                    **{k: row[k]-original[k] for k in ['f1', 'Benign_FPR', 'Direct_source_Recall', 'Propagation_benign_Recall', 'propagation_vs_negative_ROC_AUC', 'propagation_vs_negative_AP']}})
    write_json(OUT/'comparison_summary.json', summary)
    print('Checking protected files after training', flush=True)
    changed = [name for name, old in protected.items() if not Path(name).exists() or sha(Path(name)) != old]
    assert not changed, changed
    assert sha(BASE/'fold_manifest.json') == foldsha
    integrity = {'protected_files_checked': len(protected), 'changed_files': changed, 'fold_manifest_unchanged': True, 'B0_checkpoints_scores_unchanged': True,
                 'model_code_canonical_PI_raw_sidecars_cache_unchanged': True, 'all_initializations_identical_including_B0': True,
                 'new_training_items': 8, 'optimizer_steps_per_item': 50, 'total_optimizer_steps': 400, 'B0_retrained': False,
                 'pretrain_tests_passed': True, 'masked_gradient_zero_every_epoch': True, 'HGT_GRU_gradients_finite_nonzero': True,
                 'sidecar_loss_groups_never_input_features': True, 'frozen_question_folds_no_crossing': True, 'no_formal_val_test': True,
                 'no_DeepSeek_calls': True, 'network_connections_blocked': True, 'no_data_generation': True, 'no_online_defense': True,
                 'no_threshold_or_epoch_selection': True, 'threshold': .5, 'cached_MiniLM_embeddings_reused_no_encoder_run': True}
    write_json(OUT/'integrity_verification.json', integrity)
    render_report(summary, foldmetrics, groupmetrics, infected, trainstats, integrity)
    print('COMPLETE '+json.dumps({b: s['pooled'] for b, s in summary['conditions'].items()}), flush=True)


if __name__ == '__main__':
    main()
