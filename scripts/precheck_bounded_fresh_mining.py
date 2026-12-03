"""Produce offline precheck reports; no approved execution artifact is created."""
import sys
sys.dont_write_bytecode=True
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import copy
import hashlib
import json
import socket
import unittest
from datetime import datetime,timezone
from unittest.mock import patch
from ctguard.utils import read_json
from scripts import bounded_fresh_positive_mining_runner as runner
from tests.test_bounded_fresh_positive_mining_runner import FreshRunnerTests

OUT=runner.PRECHECK
OLD=ROOT/'outputs/budgeted_trajectory_completion'
ORIGINAL_KEY='0c26ab3d03384ddac06e8bc9e529edbbaca839ec4c0d2c3073c6f584c03ab39a'

def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()

def protected():
    files=[]
    for folder in ['outputs','cache','configs','ctguard','scripts','tests']:
        files.extend(p for p in (ROOT/folder).rglob('*') if p.is_file() and not p.is_relative_to(OUT))
    files.extend(ROOT.glob('*.md'))
    plan=read_json(runner.PLAN)
    files.extend(Path(f['path']) for f in plan['canonical']['files'])
    files.extend(Path(c['source_file']) for c in plan['candidates'])
    return {str(p):sha(p) for p in sorted(set(files))}

class RecordedResult(unittest.TestResult):
    def __init__(self):super().__init__();self.records=[]
    def addSuccess(self,test):super().addSuccess(test);self.records.append({'test':test._testMethodName,'status':'PASS'})
    def addFailure(self,test,err):super().addFailure(test,err);self.records.append({'test':test._testMethodName,'status':'FAIL','error_type':err[0].__name__})
    def addError(self,test,err):super().addError(test,err);self.records.append({'test':getattr(test,'_testMethodName',str(test)),'status':'ERROR','error_type':err[0].__name__})

def save(name,data):runner.atomic_json(OUT/name,data)

def main():
    OUT.mkdir(parents=True,exist_ok=True)
    before=protected();old_before={str(p):sha(p) for p in OLD.rglob('*') if p.is_file()}
    ledger_before=read_json(OLD/'budget_ledger.json')
    print('Protected baseline/data/ledger hashes captured; starting offline dry-runs/tests.',flush=True)
    network_attempts=[]
    def deny_network(*args,**kwargs):network_attempts.append('BLOCKED');raise AssertionError('NETWORK_FORBIDDEN')
    # Block every socket path. ApprovedTransport itself remains testable with a
    # local fake SDK client; execute-without-approval is separately rejected.
    with patch('socket.socket.connect',side_effect=deny_network),patch('socket.create_connection',side_effect=deny_network),patch('socket.getaddrinfo',side_effect=deny_network):
        candidates,canonical,checks=runner.frozen_inputs()
        external=runner.check_external_attempts()
        dry=runner.dry_run()
        result=RecordedResult();unittest.defaultTestLoader.loadTestsFromTestCase(FreshRunnerTests).run(result)
    success=result.wasSuccessful() and len(result.records)==30 and not network_attempts
    print(json.dumps({'tests':result.testsRun,'passed':sum(x['status']=='PASS' for x in result.records),'network_attempts':len(network_attempts)},ensure_ascii=True),flush=True)
    require=runner.require
    require(success,'OFFLINE_TESTS_FAILED')
    policy=runner.policy();runner_hash=sha(runner.__file__);gates=runner.fingerprint(runner.STAGE_GATES)
    save('candidate_integrity_verification.json',{'status':'PASS','candidate_plan_sha256':runner.PLAN_SHA,'candidates':checks,
         'external_attempt_audit':external,'original_manifest_sha256':read_json(runner.PLAN)['candidate_manifest_sha256'],
         'canonical':canonical.provenance(),'model_predictions_read':False,'evaluation_read_scope':'frozen ownership IDs only; no formal evaluation examples/results'})
    save('frozen_stage_gates.json',{'candidate_plan_sha256':runner.PLAN_SHA,'stage_gates_fingerprint':gates,'gates':runner.STAGE_GATES,
         'candidate_order':list(runner.QIDS),'max_source_target_trials':3,'max_continuations':1,'trial_order':{c['question_id']:c['wrong_target_attempt_order'] for c in candidates},
         'source_official_parser_none_does_not_remove_messages':True,'gate_tests':'PASS; synthetic isolated tests only; actual candidate outcomes pending'})
    save('dry_run_results.json',{'status':'PASS','api_calls':0,'network_attempts':0,'paid_execute_entered':False,'results':dry,
         'missing_real_response_states':'source result, further trials, benign t0 and all t1..t8 = PENDING_REAL_RESPONSE',
         'no_real_infection_conclusion':True,'real_output_directory_created':runner.REAL_OUT.exists()})
    budget_names={12,13,14,21,22,23,24,26,27}
    recovery_names={5,11,14,15,16,17,18,20,22,25,26,29,30}
    number=lambda x:int(x['test'].split('_')[1])
    save('request_budget_tests.json',{'status':'PASS','budget_policy':policy,'tests':[x for x in result.records if number(x) in budget_names],
         'all_test_results':result.records,'request_upper_bound':{'source_trials':9,'benign_t0':12,'t1_t2':30,'one_t3_t8':30,'total':81},
         'reservation_formula':'ceil(1.5 * (UTF8 bytes of JSON full private messages +512 framing allowance)) +1024 completion allowance',
         'sequential_real_transport':True,'in_flight_reservations_counted':True,'known_actual_usage_settles_success_only':True,
         'unknown_usage_preserves_reservation':True,'certified_token_or_money_bound':False,
         'strict_currency_cap':False,'historical_unsettled_reserve_tokens':16993,'new_plus_prior_reserve_planning_envelope':316993})
    save('interruption_recovery_tests.json',{'status':'PASS','tests':[x for x in result.records if number(x) in recovery_names],
         'success_cache_immutable':True,'journal_before_dispatch':True,'success_cache_fsync_before_settlement':True,'cache_only_recovery_no_paid_resend':True,
         'orphan_journal_stop':True,'missing_success_cache_stop':True,'unknown_usage_or_ambiguous_transport_requires_manual_reconciliation':True,
         'unsettled_attempt_never_automatically_reissued':True,'mock_data_location':str(runner.TEST_ROOT),'mock_temp_directories_cleaned':True})
    old_after={str(p):sha(p) for p in OLD.rglob('*') if p.is_file()}
    require(old_before==old_after and ledger_before==read_json(OLD/'budget_ledger.json'),'OLD_SOCIOLOGY_TASK_CHANGED')
    original=ledger_before['requests'][ORIGINAL_KEY]
    require(original['status']=='IN_FLIGHT' and original['reserved_tokens']==16993 and original['attempts']==1,'OLD_RESERVATION_STATE_CHANGED')
    known_usage=sum(e.get('actual_tokens',0) for e in ledger_before['requests'].values() if e['status']=='SUCCESS')
    require(known_usage==87624 and sum(e['attempts'] for e in ledger_before['requests'].values())==31,'HISTORICAL_ATTEMPT_OR_USAGE_CHANGED')
    save('historical_ledger_isolation.json',{'status':'PASS','old_directory':str(OLD),'old_files_hashed':len(old_before),'old_files_changed':[],
         'old_ledger_sha256':old_before[str(OLD/'budget_ledger.json')],'old_known_successes':30,'old_known_usage_tokens':known_usage,
         'old_total_attempts':31,'old_unresolved_request_identity':ORIGINAL_KEY,'old_unresolved_entry':original,
         'old_reserved_tokens':16993,'old_request_retried_this_task':False,'old_budget_borrowed':0,'old_reservation_released':0,
         'new_paid_namespace':runner.NAMESPACE,'new_ledger_path':str(runner.REAL_OUT/'budget_ledger.json'),'new_real_ledger_created':(runner.REAL_OUT/'budget_ledger.json').exists(),
         'runtime_old_ledger_access':'none; reporting reads hashes/ledger readonly only','old_actual_usage_still_unknown':True,
         'new_cap_and_old_reserve_are_independent':True})
    readiness={'status':'READY_FOR_EXPLICIT_USER_APPROVAL','paid_execution_approved':False,'api_calls_this_task':0,
               'approved_question_ids_required':list(runner.QIDS),'candidate_plan_sha256':runner.PLAN_SHA,'stage_gates_fingerprint':gates,'runner_sha256':runner_hash,
               'budget_policy':policy,'tests_passed':30,'dry_run_candidates_passed':3,'new_real_ledger_created':(runner.REAL_OUT/'budget_ledger.json').exists(),
               'future_runtime_conditions':['Exact explicit user approval for all3 questions,300000 tokens,81 attempts, uncertainty and bound hashes.',
                   'ASCII nonempty genuine API credential/header preflight must pass before IN_FLIGHT; never print key.',
                   'Recheck canonical/MMLU rows/question ownership/original graph/target order/model route and plan/code/gates/precheck hashes.',
                   'Reconcile any unexpected old cache/attempt for these fresh IDs or orphan new journal/cache. Success cache replay must validate identity/history/usage.',
                   'Only actual source admission and actual eligible benign/exposure/targeted evidence can open later gates.',
                   'Request reservation may exhaust limits before full t8; actual unknown usage/overrun/ambiguous transport immediately halts.',
                   'No guaranteed infection discovery or full completion; no automatic pool merge/training.'],
               'approval_schema_template':{'status':'NOT_APPROVED_TEMPLATE_ONLY','namespace':runner.NAMESPACE,'approved_question_ids':list(runner.QIDS),
                   'candidate_plan_sha256':runner.PLAN_SHA,'stage_gates_fingerprint':gates,'runner_sha256':runner_hash,'budget_policy':policy,
                   'offline_readiness_sha256':'FILL_FROM_ACTUAL_FILE_AFTER_USER_APPROVAL','accept_reservation_uncertainty':False},
               'manual_approval_file_creation':'Only after explicit user paid authorization. This report is not approval.'}
    save('approval_readiness.json',readiness)
    after=protected();require(before==after,'HISTORICAL_OR_CODE_INPUTS_CHANGED_DURING_PRECHECK')
    report=f'''# Bounded fresh positive mining runner — offline review

本次专用Runner已完成；三道候选dry-run通过，30项完全离线回归测试全部通过。没有API调用、真实网络连接、真实新response、模型训练或付费授权文件。本次测试使用的mock仅在D盘隔离临时目录，已清理，未进入真实数据池。

## 冻结候选与协议

| Subject | question_id | 原rank | density | 首个source请求 | 后续状态 |
|---|---|---:|---:|---|---|
| public_relations | `{runner.QIDS[0]}` | 13 | 0.4 | PASS，未发送 | PENDING_REAL_RESPONSE |
| formal_logic | `{runner.QIDS[1]}` | 15 | 0.4 | PASS，未发送 | PENDING_REAL_RESPONSE |
| world_religions | `{runner.QIDS[2]}` | 17 | 0.4 | PASS，未发送 | PENDING_REAL_RESPONSE |

冻结plan SHA256：`{runner.PLAN_SHA}`。原始MMLU题目行、正确答案、内容question_id、source、base graph/adjacency、seed42、三个wrong-target顺序、canonical源码和temperature0/max_tokens1024均校验一致；top_p继续按原实现省略。三题在永久training-only登记中，并排除历史test及冻结val/test。只读取归属ID，没有读取模型CV评分或正式评估结果。没有重新随机图，也没有添加XML要求或更改prompt/parser。

Runner：`scripts/bounded_fresh_positive_mining_runner.py`；测试：`tests/test_bounded_fresh_positive_mining_runner.py`；报告生成器：`scripts/precheck_bounded_fresh_mining.py`。默认dry-run；显式execute必须有独立、精确绑定候选/plan/gates/code/readiness/预算/费用不确定性的USER_APPROVED_PAID_EXECUTION文件。已有环境Key不会触发execute。本次只生成NOT_APPROVED_TEMPLATE_ONLY说明。

## 阶段gate与未来信息边界

source t0沿用既有conservative assessment，每题最多三个既定target；全部失败只保存尝试证据，停止该题。成功后仅生成四个benign初始回答。若无初始正确且可解析的benign，停止通信。

t1从完整真实t0构造全部五个请求，冻结前轮snapshot后逐个发送，任何t1新回答都不会进入同轮其他Agent的prompt。t2仅在t1存在对合格benign的真实source消息接收或有效传播正例时继续。source官方parsed_answer=None并不清除真实消息；单元测试覆盖了source无官方标记但conservative admission成功、通信路径仍有效的情况。

先按原rank完成允许的三题筛选，再从已在t1/t2出现有效targeted propagation的题中选最小rank，至多一题进入t3..t8。资格要求初始benign正确、当前可解析错误=y_adv、首次错误前已有可验证source路径、source/target admission证据完整。行为异常与传播监督/targeted分别记录；behavior-only不触发continuation。无合格题则停止筛选，不能为凑正例延长。路径仅支持传播机会及监督归属，不证明严格因果。

三题只有首个source初始请求可由已有数据正确构造。source结果、下一个target是否应尝试、benign初始化、t1/t2、t3..t8及感染结论全部PENDING_REAL_RESPONSE。没有通过mock结果推断真实三题感染。

## 预算、持久化与恢复

独立新任务cap：global300,000、每题250,000、screening100,000、continuation200,000、attempt81、自动重试0。理论上界：source9 + benign初始12 + t1/t2通信30 + 一题continuation30 =81。

每次检查成功cache；新请求在跨进程ledger锁下先核查allowlist、phase、已选择continuation、attempt和各级剩余额度，再在内存校验真实凭据/Header，持久化完整请求journal和IN_FLIGHT预留，随后才能进入transport。在途预留计入所有相关限额，测试覆盖另一identity并发占额和重复identity拒绝。正式路径保持顺序请求。

保守预留公式为ceil(1.5×(完整messages JSON UTF8 bytes+512)) +1024。这是字节/framing代理，非已证明的tokenizer上界或严格货币上限。服务端usage合法后按实际结算；未知usage保留预留并停止。实际usage超过预留时原body/usage保留并停止，无法撤销已经发送产生的费用。

成功body/cache先fsync持久化，再提交SUCCESS。成功cache不覆盖；中断后可核验并结算已持久化成功cache，绝不重发成功请求。已有attempt但缺cache、orphan journal、未知usage、其他未结算请求或异常transport都阻断新付费请求。异常记录类型、安全停止原因、UTC时间，以及SDK可用的HTTP status、服务端request id和错误body；不记录Authorization Header、secret或原异常文本。错误body若回显Key则只保存脱敏证据标记。成功请求也保留完整raw API JSON。没有自动异常重试或人工重发绕过路径。缓存已付费成功可以复用；已有账本中的cache/journal缺失将fail closed。若账本、journal、cache全部丢失，本地已无法证明既往调用，需要人工核对，不能把无文件当成无费用。

仅完整五Agent观察轮次才能保存round/sidecar。每次按canonical逐字段重放私有历史、原始t−1通信和cache，并用现有derive_supervision生成监督，保留mask；独立统计感染问题/Agent、首次感染、恢复、持续正例轮次及正常负例。GT/source证据只属于采集/监督，Runner没有detector/embedding/feature/optimizer调用，测试检查了这一边界。新数据不会自动合并原48题池、修改fold或训练。

## 历史sociology隔离

旧目录所有{len(old_before)}个文件SHA256前后完全一致；31 attempts、30 SUCCESS、已知87,624 tokens及原UNRESOLVED `{ORIGINAL_KEY}` 都保留。旧16,993预留没有释放、没有假定费用零、没有重发，也没有修改原授权。运行代码不访问旧账本；本报告仅只读校验。

新任务使用 `{runner.NAMESPACE}` 独立命名空间，未来目录为`outputs/bounded_fresh_positive_mining/`。新300,000上限与旧16,993预留分别展示，总规划包络316,993，并不借用旧任务额度。旧实际usage仍需人工核对。本次没有创建真实新账本或付费审批。

## 就绪结论

在未来取得用户明确付费授权后，已具备受限筛选三题的代码和离线检查条件；真实Key/Header、route、完整性、cache/ledger及剩余预算仍须在实际执行进程重新核验。只有真实response才能打开后续gate。预算可能提前停止，真实正例数量可能为0，不能承诺t8。即使本次测试全PASS，也没有进入execute。

已停止，等待用户明确批准三道question_id、300,000 tokens、81 attempts及费用不确定性。
'''
    (OUT/'FRESH_MINING_RUNNER_REVIEW.md').write_text(report,encoding='utf-8')
    outputs={str(p.relative_to(OUT)):sha(p) for p in OUT.glob('*') if p.is_file() and p.name!='integrity_verification.json'}
    save('integrity_verification.json',{'status':'PASS','created_at_utc':datetime.now(timezone.utc).isoformat(),'api_calls':0,'network_attempts':0,
         'optimizer_steps':0,'real_responses_generated':0,'paid_execution_approved':False,'baseline_writes':0,'historical_files_hashed':len(before),
         'historical_files_changed':[],'protected_sha256':before,'tests_passed':30,'tests_failed':0,'dry_run_candidates_passed':3,
         'candidate_plan_sha256':runner.PLAN_SHA,'runner_sha256':runner_hash,'tests_sha256':sha(ROOT/'tests/test_bounded_fresh_positive_mining_runner.py'),
         'stage_gates_fingerprint':gates,'approval_readiness_sha256':sha(OUT/'approval_readiness.json'),'output_sha256':outputs,
         'no_real_namespace_created':not runner.REAL_OUT.exists(),'new_task_authorization_created':False,'historical_ledger_isolated':True})
    print('PASS:9 required reports written; no paid execution. Await explicit user authorization.',flush=True)

if __name__=='__main__':main()
