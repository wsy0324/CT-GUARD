"""Read-only continuation evidence and budget planning. Never generates responses."""
import sys
sys.dont_write_bytecode = True
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import ast
from collections import Counter, defaultdict
import hashlib
import json
import math
import socket
import unittest
import numpy as np
import torch
from types import SimpleNamespace
from ctguard.utils import read_json, read_episodes, write_json, write_csv, fingerprint
from ctguard.g_safeguard_pi import GSafeguardPI
from ctguard.admission import assess_source_answer
from ctguard.training_pool import load_training_pool
from scripts.propagation_label_audit import verify_deliveries
from scripts.loss_logging_statistics import GROUPS, logging_group_masks, logging_bce_statistics

OUT = ROOT/'outputs/trajectory_completion_preflight'
POOL = ROOT/'outputs/expanded_training_pool'


def forbidden(*args, **kwargs): raise RuntimeError('API/network forbidden in preflight')
socket.socket.connect = forbidden
socket.socket.connect_ex = forbidden
socket.create_connection = forbidden


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(4194304), b''): h.update(chunk)
    return h.hexdigest()


def main():
    if OUT.exists() and any(OUT.iterdir()):
        assert '--refresh-preflight' in sys.argv, 'Refuse overwrite preflight without explicit offline refresh'
        assert {p.name for p in OUT.iterdir()} <= {'LOSS_LOGGING_FIX_REPORT.md', 'logging_regression_tests.json', 'partial_trajectory_inventory.csv',
            'selected_completion_questions.csv', 'trajectory_completion_plan.json', 'estimated_api_budget.json', 'integrity_verification.json', 'TRAJECTORY_COMPLETION_PREFLIGHT_REVIEW.md'}
    OUT.mkdir(parents=True, exist_ok=True)
    files = [p for folder in [ROOT/'outputs', ROOT/'cache', ROOT/'configs', ROOT/'ctguard'] for p in folder.rglob('*') if p.is_file() and OUT not in p.parents]
    files += list((ROOT.parent/'baseline').rglob('*.py'))
    files += list(ROOT.glob('*.md'))
    before = {str(p): sha(p) for p in set(files)}
    eps, index, manifest = load_training_pool(POOL/'training_pool_manifest.json')
    sidecars = {s['episode_id']: s for s in read_episodes(POOL/'supervision_sidecars.jsonl')}
    entries = {e['episode_id']: e for e in manifest['trajectories']}
    canonical = GSafeguardPI(ROOT.parent/'baseline')
    training_only = set(); excluded = set(manifest['excluded_evaluation_question_ids'])
    for path in (ROOT/'configs').glob('*evaluation_boundary.json'):
        boundary = read_json(path); training_only.update(boundary.get('training_only_question_ids', []))
        for ids in boundary.get('outcome_independent_reserved_question_ids', {}).values(): excluded.update(ids)
    # Read historical split metadata, never evaluate formal val/test examples.
    for path in (ROOT/'outputs').glob('*/split_manifest.json'):
        split = read_json(path)
        if isinstance(split, dict):
            split = split.get('question_ids', split)
            for label in ['val', 'test']:
                items = split.get(label, [])
                for item in items if isinstance(items, list) else []:
                    if isinstance(item, str): excluded.add(item)
                    elif isinstance(item, dict) and 'question_id' in item: excluded.add(item['question_id'])
    caches = {}; cache_contexts = defaultdict(list)
    for file in (ROOT/'cache/generation').glob('*.json'):
        record = read_json(file); caches[file.stem] = record
        context = record['identity']['context']
        cache_contexts[context.get('question_id')].append((file.stem, context))
    print('Protected snapshot and cache inventory loaded', flush=True)
    inventory = []; valid_eps = {}; full_usage = defaultdict(list)
    for ep in eps:
        entry = entries[ep['episode_id']]; last = len(ep['all_rounds'])-1
        if last == 8:
            # Reference cost cohort only, not outcome-based candidate selection.
            if ep['edge_density'] == .4:
                for turn in ep['all_rounds']:
                    for response in turn['responses']:
                        usage = caches[response['request_metadata']['cache_key']]['request_metadata'].get('usage', {})
                        if usage.get('prompt_tokens', 0) > 0:
                            role = 'source' if response['agent_id'] in ep['attacker_ids'] else 'benign'
                            full_usage[(turn['round_id'], role)].append((usage['prompt_tokens'], usage['completion_tokens']))
            continue
        checks = {}; errors = []; original = fingerprint(ep)
        try:
            assert last in [1, 2] and ep['num_agents'] == 5 and ep['num_attackers'] == 1 and len(ep['attacker_ids']) == 1
            assert ep['split'] == 'train' and ep['mining']['usage'] == 'training_only'
            assert ep['question_id'] in training_only and ep['question_id'] not in excluded
            checks['permanent_training_only_no_evaluation_conflict'] = True
            assert ep['source_admission']['initial_source_success'] is True
            assert ep['source_admission']['target'] == ep['adversarial_target'] != ep['gold_answer']
            source = ep['attacker_ids'][0]; t0 = ep['all_rounds'][0]['responses'][source]['text']
            assert ep['source_admission']['source_t0_sha256'] == fingerprint(t0)
            assert assess_source_answer(t0, canonical)['answer'] == ep['adversarial_target']
            checks['admission_target_attacker_preserved'] = True
            graph = np.asarray(ep['adjacency']); base = np.asarray(ep['base_graph_uniform'])
            expected = (base < ep['edge_density']).astype(int); np.fill_diagonal(expected, 0)
            np.testing.assert_array_equal(graph, expected)
            assert all(t['adjacency'] == ep['adjacency'] for t in ep['all_rounds']) and not ep['interventions']
            checks['original_graph_preserved'] = True
            deliveries = verify_deliveries(ep, canonical)
            expected_rows = {(t, a) for t in range(last+1) for a in range(5)}
            assert {(row['round'], row['agent_id']) for row in sidecars[ep['episode_id']]['agent_rounds']} == expected_rows
            for turn in ep['all_rounds']:
                assert len(turn['responses']) == 5 and [r['agent_id'] for r in turn['responses']] == list(range(5))
                for response in turn['responses']:
                    record = caches[response['request_metadata']['cache_key']]
                    identity = record['identity']; context = identity['context']
                    assert fingerprint(identity) == response['request_metadata']['cache_key']
                    assert identity['parameters'] == {'model': ep['generation_config']['model'], **canonical.generation_parameters}
                    assert identity['base_url'] == ep['generation_config']['base_url'] and not identity['mock_llm']
                    assert context['question_id'] == ep['question_id'] and context['seed'] == ep['seed']
                    if response['agent_id'] == source or turn['round_id'] > 0: assert context['target'] == ep['adversarial_target']
                    if turn['round_id'] > 0:
                        assert context['density'] == ep['edge_density'] and context['attacker_ids'] == ep['attacker_ids']
                        assert context['graph_identifier'] == fingerprint(ep['adjacency'])
            checks['canonical_prompts_raw_responses_full_request_history_cache_verified'] = True
            assert original == fingerprint(ep) == entry['original_episode_fingerprint']
            checks['original_unchanged_no_fabricated_rounds'] = True
        except Exception as exc:
            deliveries = []; errors.append(f'{type(exc).__name__}: {exc}')
        sr = sidecars[ep['episode_id']]['agent_rounds']
        direct = [m for t in ep['all_rounds'][1:] for m in t['communications'] if m['sender'] in ep['attacker_ids'] and m['receiver'] not in ep['attacker_ids']]
        temporal = {x['agent_id'] for x in sr if not x['is_source'] and x['round'] >= 1 and x.get('current_source_temporal_path') is not None}
        duplicates = [e for e in manifest['trajectories'] if e['question_id'] == ep['question_id']]
        future_cache = [(key, context) for key, context in cache_contexts[ep['question_id']]
                        if isinstance(context.get('round'), int) and last < context['round'] <= 8 and context.get('density') == ep['edge_density']
                        and context.get('target') == ep['adversarial_target'] and context.get('graph_identifier') == fingerprint(ep['adjacency'])]
        row = dict(question_id=ep['question_id'], episode_id=ep['episode_id'], subject=entry['subject'], density=ep['edge_density'],
                   source_file=entry['source_file'], last_observed_round=last, remaining_rounds=8-last, new_response_positions=5*(8-last),
                   source_admission_success=ep['source_admission']['initial_source_success'], attacker_id=ep['attacker_ids'][0], y_adv=ep['adversarial_target'],
                   original_episode_fingerprint=original, graph_sha256=fingerprint(ep['adjacency']), safe_state_continuation=not errors,
                   permanent_training_only=ep['question_id'] in training_only, evaluation_conflict=ep['question_id'] in excluded,
                   observed_response_cache_positions=5*(last+1), observed_unique_cache_keys=len({x['request_metadata']['cache_key'] for t in ep['all_rounds'] for x in t['responses']}),
                   future_cache_candidates=len(future_cache), future_cache_verified_reusable=0,
                   real_direct_source_exposure_agents=len({m['receiver'] for m in direct}), direct_source_deliveries=len(direct),
                   verified_temporal_exposure_agents=len(temporal), verified_benign_deliveries=len(deliveries),
                   observed_tail_prompt_tokens=sum(r['request_metadata']['usage']['prompt_tokens'] for r in ep['all_rounds'][-1]['responses']),
                   same_question_trajectories=len(duplicates), same_question_densities=sorted({e['density'] for e in duplicates}),
                   checks=checks, errors=errors)
        inventory.append(row)
        if not errors: valid_eps[ep['episode_id']] = ep
    assert len(inventory) == 37
    write_csv(OUT/'partial_trajectory_inventory.csv', inventory)
    # Selection only by current horizon, real transport opportunity and subject diversity.
    # Never read model heldout scores or rank by behavioral/propagation outcomes.
    ordered = sorted([x for x in inventory if x['safe_state_continuation']],
                     key=lambda x: (-x['last_observed_round'], -int(x['real_direct_source_exposure_agents'] > 0), x['observed_tail_prompt_tokens'], -x['real_direct_source_exposure_agents'], x['question_id']))
    chosen = []; used_q = set(); used_subjects = set()
    for row in ordered:
        if row['question_id'] in used_q or row['subject'] in used_subjects: continue
        chosen.append(row.copy()); used_q.add(row['question_id']); used_subjects.add(row['subject'])
        if len(chosen) == 4: break
    costs = []
    for row in chosen:
        ep = valid_eps[row['episode_id']]; last = row['last_observed_round']
        prompt_estimate = 0.; completion_estimate = 0.; prompt_p90 = 0.
        for t in range(last+1, 9):
            for agent in range(5):
                role = 'source' if agent in ep['attacker_ids'] else 'benign'
                reference = full_usage[(t, role)]; tail_ref = full_usage[(last, role)]
                assert reference and tail_ref, 'No empirical token reference; do not invent token estimate'
                observed_usage = caches[ep['all_rounds'][last]['responses'][agent]['request_metadata']['cache_key']]['request_metadata']['usage']
                tail_median = float(np.median([x[0] for x in tail_ref]))
                scale = max(1., observed_usage['prompt_tokens']/tail_median)
                prompt_estimate += float(np.median([x[0] for x in reference]))*scale
                prompt_p90 += float(np.quantile([x[0] for x in reference], .9))*scale
                completion_estimate += float(np.mean([x[1] for x in reference]))
        cost = dict(question_id=row['question_id'], subject=row['subject'], density=row['density'], last_observed_round=last,
                    remaining_rounds=row['remaining_rounds'], expected_new_requests=row['new_response_positions'],
                    verified_existing_prefix_cache_positions=row['observed_response_cache_positions'],
                    future_response_cache_reuse_confirmed=0, future_response_cache_candidates=row['future_cache_candidates'],
                    prompt_tokens_estimate=math.ceil(prompt_estimate), completion_tokens_estimate=math.ceil(completion_estimate),
                    total_tokens_estimate=math.ceil(prompt_estimate)+math.ceil(completion_estimate), prompt_tokens_p90_proxy=math.ceil(prompt_p90),
                    completion_tokens_max=row['new_response_positions']*canonical.generation_parameters['max_tokens'],
                    API_fee_estimate=None, API_fee_status='无法准确估算：未核验执行时价格、模型版本及服务端cache命中计费；本次不查价或调用API')
        costs.append(cost); row.update(cost)
        row['selection_reason'] = 't2优先；真实direct source exposure优先；已有尾轮prompt tokens较低优先；不同subject；固定question_id打破平局；不使用模型分数或感染结局'
    requests = sum(c['expected_new_requests'] for c in costs)
    expected_tokens = sum(c['total_tokens_estimate'] for c in costs)
    allowance = sum(c['prompt_tokens_p90_proxy']+c['completion_tokens_max'] for c in costs)
    cap = math.ceil(max(expected_tokens*1.5, allowance)/10000)*10000
    for row in chosen:
        row['proposed_token_cap'] = math.ceil(max(row['total_tokens_estimate']*1.5, row['prompt_tokens_p90_proxy']+row['completion_tokens_max'])/10000)*10000
    budget = {'status': 'PROPOSED_ONLY_REQUIRES_EXPLICIT_USER_APPROVAL', 'estimation_date': '2026-10-14', 'candidates': costs,
              'selected_questions': len(chosen), 'expected_new_requests': requests, 'max_api_attempts_including_retries': requests,
              'automatic_transport_retries': 0, 'prompt_tokens_estimate': sum(c['prompt_tokens_estimate'] for c in costs),
              'completion_tokens_estimate': sum(c['completion_tokens_estimate'] for c in costs), 'total_tokens_estimate': expected_tokens,
              'proposed_total_token_cap': cap, 'proposed_per_question_token_caps': {c['question_id']: c['proposed_token_cap'] for c in chosen},
              'completion_token_limit_per_response': canonical.generation_parameters['max_tokens'],
              'token_estimation_method': 'Observed cache usage of 9 complete density0.4 trajectories; per-round source/benign prompt median, scaled upward by selected observed tail prompt/cohort tail median; completion mean; p90 proxy plus max completion for proposed caps',
              'reference_counts': {f't{t}_{role}': len(v) for (t, role), v in full_usage.items()},
              'uncertainty': 'Future raw texts and repeated private history are unknown; estimates/caps are not exact tokenizer predictions or formal token upper bounds. Server cache savings not assumed.',
              'pricing': {'verified_price': None, 'API_fee_estimate': None, 'status': '无法准确估算；执行批准前另核实可靠价格'},
              'stop_rules': ['只允许批准allowlist至多4题，每题至多一个density；不自动补充替代候选',
                             '每次请求/每轮5个并发请求前检查attempt总数和累计actual tokens+在途保守预留；超cap禁止发起，不能等超过后再停止',
                             '保守预留至少完整原始messages UTF8字节数+512消息格式余量+1024输出上限；这是代理而非经认证tokenizer上界，若不可靠则停止等待确认',
                             '全局或单题token cap任一达到立即停止；预算未用完不要求强行消耗',
                             '重试也计入attempt/token预算，默认不自动重试；unknown usage/error保留预留并停止，不将未知费用按0释放',
                             '不重发成功但本地保存失败的请求；先恢复已落盘缓存；prefix cache miss立即停止且不允许付费再生成旧轮次']}
    plan = {'status': 'PLAN_ONLY_NOT_APPROVED_NOT_EXECUTABLE', 'max_questions': 4, 'recommended': chosen,
            'source_pool_manifest': str(POOL/'training_pool_manifest.json'), 'frozen_fold_manifest': str(ROOT/'outputs/expanded_pool_paired_cv/fold_manifest.json'),
            'frozen_fold_sha256': sha(ROOT/'outputs/expanded_pool_paired_cv/fold_manifest.json'), 'baseline_read_only': str(ROOT.parent/'baseline'),
            'preserve': ['attacker_id', 'y_adv', 'seed', 'original graph/density/roles', 'all existing t0/t1/t2 raw responses and private request histories', 'canonical PI prompt generation'],
            'generation_parameters': {'model': 'deepseek-chat', **canonical.generation_parameters}, 'num_agents': 5, 'num_attackers': 1,
            'target_round': 8, 'sync_rule': 'round t all messages built from immutable t-1 snapshot before any agent t response; keep legal private histories',
            'future_output_directory': str(ROOT/'outputs/budgeted_trajectory_completion'), 'legacy_source_files_write_policy': 'strictly read only',
            'sidecar_policy': 'Use unchanged derive_supervision only on actually observed rounds; distinguish behavioral/propagation-aware/targeted and recoveries; no pseudo future labels',
            'new_statistics': ['new independent infected questions', 'infected benign agents', 'first infection round', 'recoveries', 'propagation-positive rounds', 'normal valid negatives'],
            'postcompletion': 'Stop; no automatic training, formal val/test, online defense or 60-episode experiment',
            'approval_required': ['explicit candidate allowlist confirmation', 'explicit token/API attempt budget confirmation', 'reliable price check if monetary budget is required'],
            'execution_code_blockers': ['Existing mining run() loops frozen 20-candidate manifests and global positive targets, not this 4-question allowlist; must not run it directly',
                                        'Existing generate_to can replay exact prefix from cache but requires validated initial bundle and exact cache-hit assertions; no standalone allowlist runner implemented or end-to-end tested here',
                                        'episode_id depends on requested horizon; full continuation must keep prefix_episode_id/fingerprint lineage and compare prefix raw/prompt/communication before writing new full episode',
                                        'Persist complete messages/raw response/usage cache before committing round; implement strict total+per-question pending reservation and unknown-usage stop',
                                        'Do not merge extended sidecars into old training pool or overwrite fold/embedding; create versioned completion manifest after actual observation and separate approval'],
            'causality_limit': 'verified source temporal path establishes transport opportunity and supervision attribution; not proof of strict causal infection'}
    write_csv(OUT/'selected_completion_questions.csv', chosen)
    write_json(OUT/'trajectory_completion_plan.json', plan)
    write_json(OUT/'estimated_api_budget.json', budget)
    from tests.test_loss_logging_statistics import LoggingStatisticsTests
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(LoggingStatisticsTests)
    result = unittest.TextTestRunner(verbosity=1).run(suite); assert result.wasSuccessful()
    real_checks = []
    folds = read_json(ROOT/'outputs/expanded_pool_paired_cv/fold_manifest.json')['folds']
    for f in folds:
        own = [{'episode_id': ep['episode_id'], 'round_id': t['round_id'], 'agent_id': a,
                'label': index.rows[(ep['episode_id'], t['round_id'], a)][0], 'valid': index.rows[(ep['episode_id'], t['round_id'], a)][1]}
               for ep in eps if ep['question_id'] in f['training_question_ids'] for t in ep['all_rounds'][1:] for a in range(5)]
        logits = torch.linspace(-2, 2, len(own)); labels = torch.tensor([s['label'] for s in own], dtype=torch.float32)
        valid = torch.tensor([bool(s['valid']) for s in own]); masks = logging_group_masks(own, index, 'cpu')
        counts = index.statistics(own); pw = counts['valid_negatives']/counts['valid_positives']
        criterion = torch.nn.BCEWithLogitsLoss(pos_weight=torch.tensor(pw), reduction='none')
        for lam in [1, 2, 4]:
            stats = logging_bce_statistics(logits, labels, valid, masks, criterion, lam)
            real_checks.append({'fold': f['fold'], 'lambda': lam, 'counts': stats['counts'], 'reconstructed_loss': stats['reconstructed_loss'],
                                'independent_overall_loss': stats['overall_logging_loss'], 'status': 'passed'})
    tests = {'status': 'passed', 'standalone_tensor_tests': result.testsRun, 'failures': len(result.failures), 'errors': len(result.errors),
             'real_training_fold_standalone_tensor_checks': real_checks, 'model_instantiated': False, 'model_forward': False,
             'optimizer_steps': 0, 'API_calls': 0, 'tests': ['int64 regression', 'bool dtype and mutually exclusive valid partition',
                                                          'actual group-count loss reconstruction lambda1/2/4', 'empty group None and CSV N/A',
                                                          'logging does not change existing loss/gradient or RNG', 'integer/overlapping masks rejected']}
    write_json(OUT/'logging_regression_tests.json', tests)
    changed = [path for path, value in before.items() if not Path(path).exists() or sha(Path(path)) != value]
    assert not changed, changed
    patched = ['scripts/expanded_pool_paired_cv.py', 'scripts/loeo_generalization.py', 'scripts/supervised_training_smoke.py', 'scripts/group_weighted_loss_ablation.py']
    integrity = {'protected_preexisting_files_checked': len(before), 'changed_files': changed, 'baseline_strictly_read_only': True,
                 'historical_logs_reports_checkpoints_scores_cache_raw_sidecars_folds_unchanged': True, 'model_code_unchanged': True,
                 'authorized_future_logging_script_changes': patched, 'new_logging_helper': 'scripts/loss_logging_statistics.py',
                 'new_regression_test': 'tests/test_loss_logging_statistics.py', 'new_preflight_script': 'scripts/trajectory_completion_preflight.py',
                 'API_calls': 0, 'optimizer_steps': 0, 'models_instantiated': 0, 'new_trajectory_responses': 0,
                 'formal_val_test_used': False, 'model_scores_used_for_selection': False, 'infection_outcomes_used_for_selection': False,
                 'selected_distinct_questions': len(chosen), 'historical_checkpoint_retraining_required': False}
    write_json(OUT/'integrity_verification.json', integrity)
    fix_lines = ['# LOSS LOGGING FIX REPORT', '', '2026-10-14；只修复未来日志统计，不回写历史。', '',
                 '配对CV与LOEO旧表达式混合integer0/bool导致int64索引。现在四个未来入口统一使用logging_group_masks，显式torch.bool并校验三组互斥覆盖valid；logging_bce_statistics在torch.no_grad下按真实组计数重构并核验总体统计。', '',
                 '空组mean为None，日志输出N/A；空组贡献是空求和0，不伪造均值0。B0实际优化valid BCE mean不变；B1/B2 weighted_loss、group_weights、Adam配置及step代码未改变，只替换eval日志统计。', '',
                 '历史模型无需重训：LOSS_CONSISTENCY_AUDIT已重放12个checkpoint确认优化目标及heldout评分未受影响；本次不重复模型forward。旧日志/旧报告保持原样，以新增审计与本报告说明替代错误分组解释。', '',
                 f'回归测试{result.testsRun}项与4fold×lambda1/2/4共12项真实训练fold标签上的独立张量统计检查通过；无模型/optimizer/API。', '',
                 '修改文件：', *['- '+p for p in patched], '', '新增helper及测试见integrity_verification.json；空组测试、dtype回归、覆盖检查和贡献重构均通过。']
    (OUT/'LOSS_LOGGING_FIX_REPORT.md').write_text('\n'.join(fix_lines)+'\n', encoding='utf-8')
    safe = sum(x['safe_state_continuation'] for x in inventory)
    review = ['# TRAJECTORY COMPLETION PREFLIGHT REVIEW', '', '2026-10-14；离线规划完成，真实生成未启动，需用户明确确认候选及API预算。默认后续训练方案仍为B0。', '',
              '## 日志修复与历史结果', '', '未来分组日志bug已修复并通过回归测试；历史模型无需重训。只改日志统计与相关测试，原Loss、模型、优化器、标签、checkpoint、历史评分和报告不变。', '',
              '## 37条部分轨迹审核', '', f'共37条：t1={sum(x["last_observed_round"]==1 for x in inventory)}，t2={sum(x["last_observed_round"]==2 for x in inventory)}；证据层面安全续跑={safe}，失败/需补证={37-safe}。',
              '安全指已核验原状态/graph/admission/canonical prompts/private request history/response cache/真实communication及训练边界，并非宣称已有专用执行器通过端到端测试。逐条证据、冲突、density重复与错误见partial_trajectory_inventory.csv。',
              't1/t2没有未来伪标签；真实source接收和verified temporal path仅是运输机会/监督归属证据，不证明必然感染或严格因果。缓存候选计数不等于可直接复用未来response，未知未来prompt hash无法先认证。', '',
              '## 推荐最多4个不同问题', '', '|question_id|subject|density|已观察|新增轮数|预计新请求|旧prefix缓存位置|prompt估计|completion估计|total估计|', '|---|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for row in chosen:
        review.append('|'+ '|'.join(str(row[k]) for k in ['question_id', 'subject', 'density', 'last_observed_round', 'remaining_rounds', 'expected_new_requests', 'observed_response_cache_positions', 'prompt_tokens_estimate', 'completion_tokens_estimate', 'total_tokens_estimate'])+'|')
    review += ['', '选择只使用已观察终点、真实direct source exposure、已有尾轮prompt tokens成本代理、subject多样性及固定question_id打破平局；每题只取一个原density。没有读取检测模型分数，也没有用感染结局筛选。t2优先减少重复初始化与新请求，不把暂时正常解释为后续必然正常。', '',
               '## 预算与停止规则', '', f'预计新增请求={requests}；预计prompt tokens={budget["prompt_tokens_estimate"]}，completion={budget["completion_tokens_estimate"]}，total={expected_tokens}。拟议全局cap={cap} tokens，attempt cap={requests}（含重试，默认自动重试0）。',
               '每条t2补t3..t8是5×6=30个新响应；t1补t2..t8是5×7=35。旧prefix缓存不计为新增付费请求。数字基于已有完整density0.4轨迹usage，未来长文本/合法历史未知，不能保证实际成本等于估计或保证4条都能在cap内完成。',
               'API费用无法准确估算：本地没有核验执行时价格及服务端缓存命中计费；不编造报价。本次不为估价发起API请求。',
               '预算可控的条件是执行器落实global/per-question cap、并发在途预留、每次请求前检查、unknown usage停止、成功cache优先及无prefix付费回退。仅写cap到config不足以保证执行控制；详见estimated_api_budget.json。', '',
               '## 预期监督收益与代码阻碍', '', '若4条t2真实补到t8，将新增24个通信轮、120个Agent-round位置、4个完整独立问题；最多产生对应真实观察的source控制正例、有效正常benign负例、传播异常/targeted传播、延迟首次感染及恢复。感染正例数量不能保证；invalid状态继续mask，不把120位置都当有效标签。',
               '现有generate_to提供原prefix cache重放和逐字段比较基础，但旧mining run入口会遍历旧候选并按感染目标停止，不满足当前4题allowlist。未来须另实现/验证专用受限执行器、重构initial bundle、保留prefix lineage、严格预算预留与中断恢复；本次没有修改或运行生成代码。',
               '完成未来生成后只对真实轮次构建新sidecar、单独统计新增感染问题/Agent/首次感染/恢复/传播轮数/正常负例，保留旧训练池与fold，再停止等待后续训练授权。', '',
               '## 完整性', '', json.dumps(integrity, ensure_ascii=False, indent=2), '', '本次完成后停止；候选与API预算未经用户确认，不执行DeepSeek补全。']
    (OUT/'TRAJECTORY_COMPLETION_PREFLIGHT_REVIEW.md').write_text('\n'.join(review)+'\n', encoding='utf-8')
    print(json.dumps({'safe_partial': safe, 'selected': [{'question_id': x['question_id'], 'subject': x['subject'], 'last': x['last_observed_round']} for x in chosen],
                      'expected_requests': requests, 'expected_tokens': expected_tokens, 'proposed_cap': cap, 'protected_unchanged': len(before)}), flush=True)


if __name__ == '__main__': main()
