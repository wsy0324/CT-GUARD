"""Offline credential format and unresolved-attempt evidence audit. No network."""
import sys
sys.dont_write_bytecode=True
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import os
import io
import json
import hashlib
import inspect
import traceback
import socket
import unittest
from datetime import datetime,timezone,timedelta
from unittest.mock import patch
import httpx
import openai
from openai._base_client import BaseClient,SyncAPIClient
from ctguard.utils import fingerprint
from scripts import safe_trajectory_completion_runner as runner
from tests.test_safe_trajectory_completion_runner import SafeRunnerTests

Q='mmlu:89d2b4546dd14cffe941c76f'
OUT=ROOT/'outputs/sociology_auth_transport_reconciliation'
REPORT=ROOT/'SOCIOLOGY_AUTH_TRANSPORT_RECONCILIATION.md'


def credential_format(value):
    # Never return a value, substring, byte/character count or exception message.
    result={'present_nonempty':isinstance(value,str) and value!='','non_ascii':False,'illegal_controls':False,
            'header_construction':'NOT_ATTEMPTED','format_acceptable':False,'provenance':'NOT_AUTHENTICATED'}
    if not result['present_nonempty']:result['reason']='MISSING';return result
    result['non_ascii']=not value.isascii()
    result['illegal_controls']=any(ord(c)<32 or ord(c)==127 for c in value)
    result['whitespace_present']=any(c.isspace() for c in value)
    result['known_placeholder']=value.lower() in {'test_not_real','placeholder','your-api-key','your_api_key','test-key','sk-your-api-key'}
    try:
        httpx.Headers({'Authorization':'Bearer '+value})
        result['header_construction']='PASS'
    except Exception as error:
        result['header_construction']='FAIL';result['exception_type']=type(error).__name__
        result['sanitized_stack']=[{'file':f.filename,'line':f.lineno,'function':f.name}
                                   for f in traceback.extract_tb(error.__traceback__)]
    result['format_acceptable']=(result['header_construction']=='PASS' and not result['non_ascii'] and not result['illegal_controls']
                                 and not result['whitespace_present'] and not result['known_placeholder'])
    result['reason']='FORMAT_ONLY_NOT_PROVIDER_AUTHENTICATED' if result['format_acceptable'] else 'USER_MUST_RECONFIGURE_OR_VERIFY_CREDENTIAL'
    return result


class HeaderTests(unittest.TestCase):
    def test_ascii_header_local_fixture_only(self):
        status=credential_format('offline-fixture-token')
        self.assertEqual(status['header_construction'],'PASS')
        self.assertEqual(status['provenance'],'NOT_AUTHENTICATED')
    def test_non_ascii_rejected_before_network(self):
        with patch.object(socket.socket,'connect',side_effect=AssertionError('NETWORK')) as connect:
            result=credential_format('offline-fixture-非ASCII')
            self.assertFalse(result['format_acceptable']);self.assertEqual(result['exception_type'],'UnicodeEncodeError')
            connect.assert_not_called()
    def test_missing_controls_placeholder_fail_closed(self):
        for value in [None,'','offline\r\nfixture','offline\x00fixture','TEST_NOT_REAL','placeholder']:
            self.assertFalse(credential_format(value)['format_acceptable'])
    def test_exception_outputs_contain_no_secret(self):
        secret='offline-local-private-fixture-非ASCII'
        status=credential_format(secret)
        self.assertNotIn(secret,json.dumps(status,ensure_ascii=False))
        self.assertNotIn('offline-local-private-fixture',json.dumps(status,ensure_ascii=False))


def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda:f.read(4194304),b''):h.update(chunk)
    return h.hexdigest()


def main():
    assert not REPORT.exists(),'Refuse overwrite reconciliation report'
    OUT.mkdir(parents=True,exist_ok=True)
    protected=[p for folder in [ROOT/'outputs',ROOT/'cache',ROOT/'ctguard',ROOT/'configs'] for p in folder.rglob('*')
               if p.is_file() and OUT not in p.parents and runner.TEST_ROOT not in p.parents]
    protected+=list((ROOT.parent/'baseline').rglob('*.py'))+list(ROOT.glob('*.md'))
    before={str(p):sha(p) for p in set(protected)}
    calls=[]
    def blocked(*args,**kwargs):calls.append('BLOCKED');raise AssertionError('Network forbidden')
    with patch.object(socket.socket,'connect',blocked),patch.object(socket.socket,'connect_ex',blocked),patch.object(socket,'create_connection',blocked):
        current=credential_format(os.environ.get('DEEPSEEK_API_KEY'))
        suite=unittest.TestSuite();suite.addTests(unittest.defaultTestLoader.loadTestsFromTestCase(HeaderTests))
        for name in ['test_execute_requires_user_approval_even_if_key_present','test_duplicate_success_and_restart_no_resend',
                     'test_recover_cache_written_before_ledger_commit','test_unknown_usage_persist_and_fail_closed_on_restart',
                     'test_request_exception_is_ambiguous_no_retry','test_success_cache_loss_never_resends']:
            suite.addTest(SafeRunnerTests(name))
        stream=io.StringIO();result=unittest.TextTestRunner(stream=stream,verbosity=2).run(suite)
        assert result.wasSuccessful(),stream.getvalue()
    assert not calls
    ledger=runner.read_json(runner.REAL_OUT/'budget_ledger.json')
    assert len(ledger['requests'])==1
    key,entry=next(iter(ledger['requests'].items()));assert entry['question_id']==Q
    request_path=runner.REAL_OUT/'request_records'/(key+'.json');request=runner.read_json(request_path)
    error_path=runner.REAL_OUT/'request_errors'/(key+'.json');error=runner.read_json(error_path)
    assert fingerprint(request['identity'])==key==request['request_key']
    assert fingerprint(request['messages'])==entry['prompt_hash']==request['identity']['prompt_hash']
    identity=request['identity'];assert identity['context']['question_id']==Q and identity['context']['round']==3 and identity['context']['agent_id']==0
    success=list((runner.REAL_OUT/'success_cache').glob('*.json'))
    assert not success,'Unexpected success cache; requires additional read-only reconciliation'
    source_headers,headers_start=inspect.getsourcelines(BaseClient._build_headers)
    source_build,build_start=inspect.getsourcelines(BaseClient._build_request)
    source_request=inspect.getsource(SyncAPIClient.request)
    assert source_request.index('self._build_request(')<source_request.index('self._send_request(')
    sdk={'openai_version':openai.__version__,'httpx_version':httpx.__version__,
         'headers_file':inspect.getsourcefile(BaseClient._build_headers),'headers_function_line':headers_start,
         'httpx_headers_call_line':headers_start+next(i for i,x in enumerate(source_headers) if 'httpx.Headers(' in x),
         'build_request_file':inspect.getsourcefile(BaseClient._build_request),'build_request_line':build_start,
         'build_headers_before_send_verified':True}
    zone=timezone(timedelta(hours=8));times={}
    for label,path in [('ledger',runner.REAL_OUT/'budget_ledger.json'),('request_journal',request_path),('transport_error_record',error_path)]:
        times[label]={'mtime_Asia_Shanghai':datetime.fromtimestamp(path.stat().st_mtime,zone).isoformat(),
                      'mtime_UTC':datetime.fromtimestamp(path.stat().st_mtime,timezone.utc).isoformat(),'sha256':sha(path)}
    audit={'classification':'UNRESOLVED','original_status':entry['status'],'local_attempts':entry['attempts'],
           'request_identity':key,'prompt_hash':entry['prompt_hash'],'context':identity['context'],
           'reserved_tokens_retained':entry['reserved_tokens'],'success_cache_count':0,'server_request_id':None,'server_usage':None,
           'original_exception_type':error['error_type'],'original_traceback_saved':False,'original_transport_events_saved':False,
           'original_network_transmission_proven_absent':False,'http_transport_actual_call_evidence':'NOT_RECORDED',
           'original_authorization_encoding_stage':'NOT_PROVEN_FROM_ORIGINAL_STACK',
           'current_offline_header_check':current,'sdk_order_evidence':sdk,'file_times':times,
           'ledger_modified':False,'budget_reservation_released':False,'automatic_retry':False,
           'human_billing_check_required_if_no_additional_original_runtime_evidence':True,
           'remaining_nominal_token_budget_after_reservation':240000-entry['reserved_tokens'],'remaining_attempt_slots':30-entry['attempts'],
           'operational_permission_for_next_paid_call':'BLOCKED_UNRESOLVED_AND_REQUIRES_USER_CONFIRMATION'}
    changed=[p for p,h in before.items() if not Path(p).exists() or sha(Path(p))!=h]
    assert not changed,changed
    runner.atomic_json(OUT/'credential_format_check.json',current)
    runner.atomic_json(OUT/'attempt_reconciliation.json',audit)
    runner.atomic_json(OUT/'offline_regression_tests.json',{'status':'PASS','tests':result.testsRun,'network_connections':0,'paid_API_calls':0,
                        'scope':'local Header fixtures and isolated runner mocks; no test credentials or mock responses in real output'})
    runner.atomic_json(OUT/'integrity_verification.json',{'protected_files_checked':len(before),'changed_files':changed,'ledger_unchanged':True,
                        'API_calls':0,'network_connections':0,'optimizer_steps':0,'baseline_original_pool_caches_sidecars_checkpoints_unchanged':True})
    lines=['# SOCIOLOGY AUTH TRANSPORT RECONCILIATION','','2026-10-14；仅离线核验，不调用DeepSeek，不结算账本或重试。', '',
        '## 当前凭据检查','',f'存在且非空={current["present_nonempty"]}；含非ASCII={current["non_ascii"]}；非法控制字符={current["illegal_controls"]}；Header构造={current["header_construction"]}；格式可接受={current["format_acceptable"]}。',
        '读取方式与正式执行一致：Process变量不可用时从User/Machine变量只读载入同一Python进程。没有strip、删除、截断、转码或回写凭据；未打印/保存内容、片段、长度、哈希或异常message。检查只涉及格式，不能证明服务端认证有效；测试fixture从未作为真实凭据或写入真实数据目录。',
        '当前格式不合格时需要用户重新安全配置；即使已经修正且Header通过，仍不得自动恢复付费执行。', '',
        '## 原attempt事实','',f'question_id=`{Q}`；round=t3；Agent0；density=0.4。',f'唯一request identity：`{key}`。',f'prompt hash：`{entry["prompt_hash"]}`。',
        f'原ledger状态={entry["status"]}，attempts={entry["attempts"]}，预留={entry["reserved_tokens"]} tokens。完整journal包含8条messages及原model/temperature/max_tokens/graph/source/target context；identity与prompt fingerprint复核一致。',
        '原异常记录只有UnicodeEncodeError和UNRESOLVED_NO_AUTOMATIC_RETRY。没有原堆栈、阶段标记、httpx send事件、socket connect事件、网络抓包或服务端response。没有成功cache、server request id或usage，也没有成功cache待结算。', '',
        '## 异常位置与transport证据的边界','',
        '当前完全本地Header重现的异常位于httpx._models._normalize_header_value → value.encode(encoding or "ascii")；sanitize后的文件/行号/函数信息见credential_format_check.json，不记录异常对象或message。',
        f'本地SDK：openai={openai.__version__}，httpx={httpx.__version__}；OpenAI BaseClient._build_headers在{sdk["headers_file"]}:{sdk["httpx_headers_call_line"]}调用httpx.Headers；_build_request构造headers早于SyncAPIClient._send_request。对于确知由这一位置抛出的错误，逻辑上属于发送前失败。',
        '**但原attempt没有保存准确异常堆栈或transport阶段事件，且没有保留原凭据内容（也不应保留）。后续重现和源码顺序支持认证Header失败的解释，却不足以严格证明原attempt实际异常位置及从未进入网络。** 不用当前凭据状态或usage缺失替代原事件证据；原准确异常位置仍不可恢复。',
        '是否进入connect/send/服务端response：没有已记录的正面证据，也没有足够负面证据证明不存在；因此classification=UNRESOLVED，不能正式结算PRE_TRANSPORT_ABORT或宣称没有收费。', '',
        '## 账本与预算处理','',
        f'账本仍保持IN_FLIGHT（逻辑UNRESOLVED）；保留{entry["reserved_tokens"]} tokens；不删除记录、不释放预留、不改变attempt计数。名义剩余240000−16993=223007 tokens，attempt余量29，但不能用于新请求，因为未结算状态阻止后续发送。',
        '若未来补充原运行完整stack、明确HEADER_BUILD_ABORTED且transport_send_entered=False的可信持久化事件，或其他足以证明未发送的证据，可在另获批准后追加PRE_TRANSPORT_ABORT审计事件：保留原attempt和请求，登记proof/hash/time、结算known actual=0、追加释放预留的预算变化记录，禁止直接清空ledger。当前不具备该证明，方案不能执行。',
        '即使以后证明pre-transport abort，原attempt是否计入30次quota及同identity的重新尝试需显式批准与可审计规则；不能静默重置预算。保留原attempt计数会只剩29次，而完成30个新响应位置可能需明确追加或重新定义已证实未发送claim的计数，不能自行扩大30次cap。', '',
        '## 需要用户人工核对的范围','']
    for label,record in times.items():lines.append(f'- {label}文件mtime：{record["mtime_Asia_Shanghai"]}（Asia/Shanghai）；UTC={record["mtime_UTC"]}。')
    lines+=['','这些是文件mtime，不是服务端请求/计费时间；建议围绕2026-10-14 10:05:45–10:05:51（Asia/Shanghai）并考虑时钟偏差扩展几分钟，由用户在对应账户的控制台/账单/提供商日志人工核对deepseek-chat、该窗口的请求/费用与usage。',
        '没有server request id可以直接定位；上述本地identity/prompt hash不是服务端request id。必要时用户向服务商提供时间窗口、账户归属、模型、endpoint与本地证据范围；无需在报告或聊天公开Key。当前无法只凭账户aggregate usage唯一对应到此请求。本次不访问账单网页或API。', '',
        '## 安全回归测试','',f'{result.testsRun}项完全本地/隔离mock测试通过：ASCII Header、非ASCII网络前拒绝、缺失/控制字符/占位凭据fail closed、sanitize异常无secret、无许可拒绝execute、成功cache不重发、cache先落盘崩溃恢复、unknown usage与异常attempt阻止重试/后续调用、成功cache丢失拒绝重发。network_calls=0；未改变真实ledger。', '',
        '## 是否可以继续','',
        '目前不具备付费继续条件：必须先有格式合格且由用户安全配置的真实凭据，并解决或明确核对当前UNRESOLVED请求；凭据修正本身不解决原attempt。当前单题授权范围不扩大，本任务要求新的明确“继续付费”确认，账本处理与任何quota变更也须明确批准。本次不自动恢复执行。', '',
        '原训练池、trajectory、canonical PI、sidecar、模型、fold、checkpoint及账本保持只读；未训练、未optimizer.step、未正式val/test或在线防御。',
        f'输入SHA256重核{len(before)}个文件，changed=0。结果JSON独立存于outputs/sociology_auth_transport_reconciliation/。', '', '完成后停止。']
    REPORT.write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print(json.dumps({'credential_format_acceptable':current['format_acceptable'],'original_attempt':'UNRESOLVED','reservation_retained':entry['reserved_tokens'],
                      'tests_passed':result.testsRun,'network_calls':0,'ledger_modified':False,'protected_unchanged':len(before)}),flush=True)


if __name__=='__main__':main()
