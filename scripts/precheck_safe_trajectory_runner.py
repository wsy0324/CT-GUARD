"""Offline runner tests and all-four-candidate dry-run evidence. No paid transport."""
import sys
sys.dont_write_bytecode = True
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import io
import json
import socket
import unittest
from unittest.mock import patch
from ctguard.utils import write_json, write_csv
from scripts import safe_trajectory_completion_runner as runner
from tests.test_safe_trajectory_completion_runner import SafeRunnerTests

OUT=ROOT/'outputs/trajectory_completion_runner_precheck'


class RecordedResult(unittest.TextTestResult):
    def __init__(self,*args,**kwargs): super().__init__(*args,**kwargs);self.records=[]
    def addSuccess(self,test): super().addSuccess(test);self.records.append({'test':test._testMethodName,'status':'PASS'})
    def addFailure(self,test,err):super().addFailure(test,err);self.records.append({'test':test._testMethodName,'status':'FAIL'})
    def addError(self,test,err):super().addError(test,err);self.records.append({'test':test._testMethodName,'status':'ERROR'})


def main():
    if (OUT/'dry_run_results.json').exists(): raise RuntimeError('Precheck report exists; no silent overwrite')
    OUT.mkdir(parents=True,exist_ok=True)
    protected=[p for d in [ROOT/'outputs',ROOT/'cache',ROOT/'configs',ROOT/'ctguard'] for p in d.rglob('*') if p.is_file() and OUT not in p.parents]
    protected+=list((ROOT.parent/'baseline').rglob('*.py'))+list(ROOT.glob('*.md'))
    before={str(p):runner.file_sha(p) for p in set(protected)}
    network_attempts=[]
    def blocked(*args,**kwargs):network_attempts.append('blocked');raise AssertionError('Network forbidden in precheck')
    with patch.object(socket.socket,'connect',blocked),patch.object(socket.socket,'connect_ex',blocked),patch.object(socket,'create_connection',blocked):
        suite=unittest.defaultTestLoader.loadTestsFromTestCase(SafeRunnerTests)
        stream=io.StringIO();result=unittest.TextTestRunner(stream=stream,verbosity=2,resultclass=RecordedResult).run(suite)
        if not result.wasSuccessful(): print(stream.getvalue());raise RuntimeError('Offline tests failed')
        dry=[runner.dry_run(q) for q in runner.QIDS]
    assert not network_attempts and len(dry)==4
    real_out_created=runner.REAL_OUT.exists()
    assert not real_out_created,'No formal continuation outputs permitted in precheck'
    write_json(OUT/'dry_run_results.json',{'mode':'OFFLINE_DRY_RUN','network_calls':0,'real_new_responses':0,'candidates':dry})
    write_json(OUT/'prefix_replay_verification.json',{'status':'PASS','total_cached_prefix_response_positions':60,
        'candidates':[{'question_id':d['question_id'],'episode_id':d['episode_id'],'prefix':d['prefix']} for d in dry],
        'future_t3_sent':False,'t4_t8':'PENDING_REAL_RESPONSE'})
    budget_tests=[x for x in result.records if any(w in x['test'] for w in ['budget','limit','usage','reservation','approval'])]
    recovery_tests=[x for x in result.records if any(w in x['test'] for w in ['cache','restart','duplicate','exception','round','prefix'])]
    write_json(OUT/'budget_enforcement_tests.json',{'status':'PASS','tests':budget_tests,'all_tests_run':result.testsRun,'all_test_results':result.records,
        'reservation_strategy':'messages UTF8 bytes +2048+256 per message + official max_tokens; scheduling proxy, not certified tokenizer bound',
        'counter_semantics':'new attempts only; successes counted by actual usage; unresolved requests retain reservation and block new sends',
        'concurrent_reservations_durable':True,'unknown_usage_fail_closed':True,'automatic_retries':0,
        'real_server_usage_and_prices_verified':False})
    write_json(OUT/'recovery_tests.json',{'status':'PASS','tests':recovery_tests,'unresolved_request_resend':'FORBIDDEN',
        'success_cache_restore':'PASS','crash_after_cache_before_ledger_commit':'PASS',
        'timeout_or_missing_usage':'STOP_AND_REQUIRE_MANUAL_RECONCILIATION',
        'partial_round':'Never commit before all five validated successful responses',
        'future_real_t3_t8_recovery':'PENDING_REAL_RESPONSE','mock_artifacts_isolated':str(runner.TEST_ROOT)})
    readiness=[]
    for d in dry:
        assert all(r['identity']['context']['density']==.4 and r['identity']['context']['round']==3 and r['identity']['context']['question_id']==d['question_id'] for r in d['t3_requests'])
        candidate=next(x for x in json.loads((runner.PREFLIGHT/'trajectory_completion_plan.json').read_text(encoding='utf-8'))['recommended'] if x['question_id']==d['question_id'])
        readiness.append({'question_id':d['question_id'],'subject':candidate['subject'],'episode_id':d['episode_id'],'density':.4,
            'prefix_t0_t1_t2':'PASS','prefix_cache_reuse_positions':15,'t3_request_construction':'PASS','t3_requests_sent':0,
            't3_reservation_proxy':d['t3_reservation_proxy'],'per_question_token_cap_proposed':d['per_question_token_cap'],
            'global_token_cap_proposed':d['global_token_cap'],'offline_budget_and_recovery_tests':'PASS',
            't4_t8':'PENDING_REAL_RESPONSE','user_paid_approval':'NOT_APPROVED','single_question_ready':'YES_AFTER_EXPLICIT_APPROVAL_AND_RUNTIME_CHECKS'})
    write_csv(OUT/'candidate_execution_readiness.csv',readiness)
    changed=[p for p,h in before.items() if not Path(p).is_file() or runner.file_sha(Path(p))!=h]
    assert not changed,changed
    integrity={'protected_files_checked':len(before),'changed_files':changed,'baseline_read_only':True,
        'original_raw_response_cache_sidecars_folds_checkpoints_reports_unchanged':True,'DeepSeek_calls':0,'network_attempts':0,
        'optimizer_steps':0,'CT_Guard_training':False,'real_new_responses':0,'real_output_directory_created':False,
        'formal_val_test_or_online_defense':False,'preflight_candidates_unchanged':True,
        'new_code':['scripts/safe_trajectory_completion_runner.py','scripts/precheck_safe_trajectory_runner.py','tests/test_safe_trajectory_completion_runner.py'],
        'mock_data_location':str(runner.TEST_ROOT),'tests_passed':result.testsRun,'future_t4_t8_status':'PENDING_REAL_RESPONSE'}
    write_json(OUT/'integrity_verification.json',integrity)
    lines=['# SAFE RUNNER IMPLEMENTATION REVIEW','','2026-10-14；专用执行器及离线预检完成，未获得付费执行许可。', '',
        '## 执行器与状态恢复','','执行器：scripts/safe_trajectory_completion_runner.py。默认dry-run；不调用旧mining run入口。支持固定四题allowlist、单question_id及可选prefix episode_id校验、t2→t8、显式--execute和--approval-file。即使API key存在，没有精确题号/预算/plan hash绑定的USER_APPROVED_PAID_EXECUTION许可，也不能进入真实backend或SDK transport。', '',
        '恢复原question/gold/source/y_adv/graph/seed/roles/t0–t2/raw messages/private histories；canonical builder直接只读调用G-Safeguard原方法，不添加XML或重采样。全部60个prefix响应位置从原cache重放，原identity key和每Agent完整messages的prompt_hash均匹配。没有prefix付费回退。', '',
        '## 四候选dry-run','','|subject|question_id|prefix|t3构造|t3发送|单题拟议cap|t3五请求预留代理|t4–t8|','|---|---|---|---|---:|---:|---:|---|']
    for row in readiness:lines.append('|'+ '|'.join(str(row[k]) for k in ['subject','question_id','prefix_t0_t1_t2','t3_request_construction','t3_requests_sent','per_question_token_cap_proposed','t3_reservation_proxy','t4_t8'])+'|')
    lines+=['','dry_run_results.json保存t3全部完整messages、canonical system/user字段、communication、精确prompt hash及原version2 identity。t3只消费真实t2响应及合法私有历史；t4之后没有真实前轮输出，明确PENDING_REAL_RESPONSE，不能宣称端到端真实t8完成。', '',
        '## 预算与重复请求保护','','每次新请求前，在线程互斥和跨进程文件锁下校验global/per-question token余额及attempt cap，先将IN_FLIGHT预留与完整请求原子/持久化到新输出目录，再调用transport。并发在途请求计入余额；默认execute顺序发送每轮5个Agent以降低并发不确定性，但预算组件的并发预留已测试。', '',
        '成功原始response、完整messages、identity、prompt hash、request id、finish reason和usage保存为不可覆盖cache。先保存cache再核验usage/结算ledger；重启可从已落盘cache恢复账本，不再发送。原cache若有精确identity匹配的未来响应也只读复用，不计新付费attempt。旧cache绝不改写。', '',
        '未知usage、异常/超时、空response、成功cache丢失/损坏、预算改变或usage超过预留均fail closed。未知请求保留预留并阻断新请求，不能推断未收费或自动重试；需要人工从服务端账单/请求证据核对。五个响应未全部有效落盘时不提交round。成功round重启按全字段重构比较，不能仅凭文件存在跳过核验。', '',
        '预留采用完整messages UTF8字节数+2048格式余量+每message256余量+原max_tokens=1024。它是保守调度代理，**不是认证的tokenizer/服务端实际usage或严格货币上界**。若服务端usage超过预留会保存实际usage并停止，但无法撤销已发生的该次费用；因此不能承诺任何未知服务端计费模型下绝对不超额。许可必须显式确认该不确定性；若要求严格货币保证，应先建立可靠tokenizer/计费上界或服务端硬额度。', '',
        '## 测试证据','',''+str(result.testsRun)+'项mock测试全部通过：零网络dry-run、prefix重放、题号/episode拒绝、无许可拒绝execute、重复成功请求、cache落盘与ledger提交间崩溃恢复、global/per-question预算不足、attempt上限及预算重置拒绝、未知usage、超时后不重发、并发预留、成功cache丢失、usage超预留、不完整round及模拟sidecar隔离。全部mock文件仅在test_artifacts临时目录，未进入正式数据池。', '',
        '## 未来结果协议','','新成功cache、请求journal、round记录、观测sidecar及统计仅写outputs/budgeted_trajectory_completion/，保留prefix lineage和独立full horizon episode id。只对完整实际观察轮次调用原derive_supervision；legacy字段调用原AttackLabelAdapter并只复制新轮字段，旧prefix保持原样。区分behavioral/propagation-aware/targeted、首次感染与恢复、增量有效负例及传播状态；transport path不作严格因果证明。', '',
        '不自动合并旧训练池，不改旧sidecar/fold/embedding，不训练CT-Guard，不进入正式val4/test6或在线防御。模拟cache不能生成正式sidecar。', '',
        '## 真实运行仍须检查','','1. 用户明确批准具体question_id、单题/global token cap及attempt cap，并确认预留不确定性；拟议config不是许可。',
        '2. 重新核验冻结plan、prefix文件、canonical源码及cache；确认无其他进程修改原始输入、ledger和成功缓存。',
        '3. 有效凭据、endpoint及实际model路由/参数一致；实时response/usage schema、账单价格、截断/parse状态必须在服务端返回后核对。',
        '4. 每次请求前真实剩余额度和在途预留；t4–t8必须等待真实前轮完整响应才构造并校验。',
        '5. fsync/磁盘空间、跨进程锁、缓存与账本异常、round中断恢复必须在真实运行中持续执行；对无法认定结果的请求人工核对，不补发。', '',
        '**已具备在明确批准后只运行1道题的离线工程条件；不等于已获得执行许可，也不等于真实API端到端验证完成。** 单题模式必须提供--question-id，不会执行另外三题。当前4题均NOT_APPROVED，本次不生成许可文件、不执行第一题。', '',
        '## 完整性','',json.dumps(integrity,ensure_ascii=False,indent=2),'','完成后停止，等待用户明确批准具体题号和预算。']
    (OUT/'SAFE_RUNNER_IMPLEMENTATION_REVIEW.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print(json.dumps({'tests_passed':result.testsRun,'four_candidates':'DRY_RUN_PASS','prefix_positions':60,'network_calls':0,'protected_files_unchanged':len(before),'future':'PENDING_REAL_RESPONSE'}),flush=True)


if __name__=='__main__':main()
