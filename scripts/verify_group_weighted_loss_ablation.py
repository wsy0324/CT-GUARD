"""Independent read-only artifact verification, plus descriptive report appendix."""
import sys
sys.dont_write_bytecode = True
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import csv
import hashlib
import json
import math
import torch
from ctguard.training_pool import load_training_pool
from scripts.group_weighted_loss_ablation import BASE, OUT, GROUPS, SUBJECTS, metrics, selections, sha, read_scores, checkpoint_check, validate_scores


def read_csv(path):
    with path.open(encoding='utf-8-sig') as stream:
        return list(csv.DictReader(stream))


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def assert_metric(record, calculated):
    for key, want in calculated.items():
        if key == 'scope': continue
        got = record[key]
        if want is None:
            assert got is None or got == '', (key, got)
        else:
            assert math.isclose(float(got), float(want), rel_tol=1e-9, abs_tol=1e-10), (key, got, want)


def main():
    config = read_json(OUT/'ablation_config.json')
    summary = read_json(OUT/'comparison_summary.json')
    integrity = read_json(OUT/'integrity_verification.json')
    unit = read_json(OUT/'loss_unit_tests.json')
    assert unit['status'] == 'passed' and unit['unit_tests_optimizer_steps'] == 0
    assert integrity['total_optimizer_steps'] == 400 and not integrity['changed_files']
    eps, index, pool = load_training_pool(ROOT/'outputs/expanded_training_pool/training_pool_manifest.json')
    byid = {e['episode_id']: e for e in pool['trajectories']}
    plans = read_json(BASE/'fold_manifest.json')['folds']
    assert sha(BASE/'fold_manifest.json') == config['fold_manifest_sha256'] == summary['fold_manifest_sha256']
    foldmetrics = read_csv(OUT/'fold_metrics.csv'); groupmetrics = read_csv(OUT/'group_metrics.csv')
    assert len(foldmetrics) == 12 and len({(x['condition'], x['fold']) for x in foldmetrics}) == 12
    infected = read_csv(OUT/'infected_agent_scores.csv'); assert len(infected) == 15
    initial = []; contributions = []
    for condition, lam in [('B0', 1), ('B1', 2), ('B2', 4)]:
        allrows = []
        for f in plans:
            folder = BASE/f"fold_{f['fold']}"/'model_B' if condition == 'B0' else OUT/condition/f"fold_{f['fold']}"
            rows = read_scores(folder/'heldout_scores.csv', condition)
            held = [{'episode_id': e['episode_id'], 'round_id': t['round_id'], 'agent_id': a}
                    for e in eps if e['episode_id'] in f['heldout_episode_ids'] for t in e['all_rounds'][1:] for a in range(e['num_agents'])]
            validate_scores(rows, held, index)
            assert {x['subject'] for x in rows if x['group'] == GROUPS[1]} == {SUBJECTS[f['fold']]}
            allrows.extend(rows)
            verification = read_json(folder/'training_verification.json')
            ck = checkpoint_check(folder/'checkpoint_final.pt', verification, config['fold_manifest_sha256'], config['model_settings'])
            initial.append(verification['initial_state_sha256'])
            train = [e for e in eps if e['question_id'] in f['training_question_ids']]
            keys = [(e['episode_id'], t['round_id'], a) for e in train for t in e['all_rounds'][1:] for a in range(e['num_agents'])]
            pos = sum(index.rows[k][0] and index.rows[k][1] for k in keys)
            neg = sum(not index.rows[k][0] and index.rows[k][1] for k in keys)
            assert ck['pos_weight'] == neg/pos
            if condition != 'B0': assert ck['propagation_lambda'] == lam
            log = read_csv(folder/'training_log.csv')
            assert [int(x['epoch']) for x in log] == list(range(1, 51))
            assert all(math.isfinite(float(x[k])) and float(x[k]) > 0 for x in log for k in ['HGT_gradient_norm', 'GRU_gradient_norm'])
            record = next(x for x in foldmetrics if x['condition'] == condition and int(x['fold']) == f['fold'])
            assert_metric(record, metrics(rows))
            assert {x['group'] for x in groupmetrics if x['condition'] == condition and int(x['fold']) == f['fold']} == set(selections(rows))
            for name, own in selections(rows).items():
                record = next(x for x in groupmetrics if x['condition'] == condition and int(x['fold']) == f['fold'] and x['group'] == name)
                assert_metric(record, metrics(own))
            counts = {g: sum(index.rows[k][1] and index.rows[k][2] == g for k in keys) for g in GROUPS}
            weight_sum = sum(counts.values())+(lam-1)*counts[GROUPS[1]]
            for row in log:
                if condition != 'B0':
                    assert float(row['group_weight_sum']) == weight_sum
                    assert row['masked_logits_zero_gradient'] == 'True'
                    total = sum(float(row[g+'_weighted_loss_contribution']) for g in GROUPS)
                    assert math.isclose(total, float(row['training_loss']), rel_tol=1e-5, abs_tol=1e-6)
            for row in [log[0], log[-1]]:
                if condition == 'B0':
                    means = [float(row[k]) for k in ['direct_source_loss', 'propagation_benign_loss', 'benign_negative_loss']]
                    values = [v*counts[g]/weight_sum for v, g in zip(means, GROUPS)]
                else:
                    means = [float(row[g+'_mean_BCE']) for g in GROUPS]
                    values = [float(row[g+'_weighted_loss_contribution']) for g in GROUPS]
                total = sum(values)
                contributions.append({'condition': condition, 'fold': f['fold'], 'epoch': int(row['epoch']),
                                      'group_weight_sum': weight_sum, 'mean_BCE': means, 'weighted_contribution': values,
                                      'propagation_contribution_share': values[1]/total if total else None})
        assert len(allrows) == 880
        assert_metric(summary['conditions'][condition]['pooled'], metrics(allrows))
        for name, own in selections(allrows).items(): assert_metric(summary['conditions'][condition]['strata'][name], metrics(own))
        expected_macro = sum(float(x['f1']) for x in foldmetrics if x['condition'] == condition)/4
        assert math.isclose(summary['conditions'][condition]['macro_f1'], expected_macro)
    assert len(set(initial)) == 1
    snapshot = read_json(OUT/'protected_snapshot_before.json')
    changed = [name for name, want in snapshot.items() if not Path(name).is_file() or sha(Path(name)) != want]
    assert not changed, changed
    report = ROOT/'GROUP_WEIGHTED_LOSS_ABLATION_REVIEW.md'
    text = report.read_text(encoding='utf-8')
    marker = '## 损失贡献补充与独立复核'
    assert marker not in text, 'Refuse duplicate appendix'
    lines = ['', marker, '',
             '下面比较相同的训练后eval模式组平均BCE及其归一化贡献（已含原始pos_weight）。B0贡献从原日志组BCE×训练组样本数/valid总数重构；B1/B2取新日志。第1轮是第一次更新后，第50轮是最终更新后，不是初始化loss。', '',
             '|条件|Fold|epoch|权重和|source mean BCE|prop mean BCE|negative mean BCE|source贡献|prop贡献|negative贡献|prop贡献占比|',
             '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for row in contributions:
        vals = row['mean_BCE']+row['weighted_contribution']+[row['propagation_contribution_share']]
        lines.append(f"|{row['condition']}|{row['fold']}|{row['epoch']}|{row['group_weight_sum']}|"+'|'.join('N/A' if v is None else f'{v:.6g}' for v in vals)+'|')
    lines += ['', '传播权重增大只改变训练目标的相对压力；实际贡献还受组数量及组难度影响，不保证单调的heldout收益。归一化后source/negative的相对权重仍为1，但各位置绝对梯度因公共分母变化而缩放；这不是实现错误。', '',
              f'独立复核通过：12项（B0复用4项、新训练8项）完整日志/权重/评分；全部fold及分层CSV指标与逐行评分重算一致；3条件各880 heldout位置；各折pos_weight只来自训练侧；初始化与B0一致；{len(snapshot)}个历史保护文件SHA256再次保持一致。']
    report.write_text(text+'\n'.join(lines)+'\n', encoding='utf-8')
    print('INDEPENDENT VERIFICATION PASSED', flush=True)


if __name__ == '__main__': main()
