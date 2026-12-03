"""Execute only the existing user-approved sociology run; report safely, never retry."""
import sys
sys.dont_write_bytecode=True
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import os
import json
import hashlib
import copy
from scripts import safe_trajectory_completion_runner as runner
from ctguard.utils import read_json

Q='mmlu:89d2b4546dd14cffe941c76f'
AUDIT=ROOT/'outputs/sociology_trajectory_completion_execution'
APPROVAL=AUDIT/'USER_APPROVED_SOCIOLOGY_REISSUE_ATTEMPT_CAP31.json'
RESULT=ROOT/'SOCIOLOGY_COMPLETION_RESULT.md'


def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for data in iter(lambda:f.read(4194304),b''):h.update(data)
    return h.hexdigest()


def main():
    attempt_called=False;failure=None;completed=False
    from scripts.sociology_auth_transport_reconciliation import credential_format
    if not credential_format(os.environ.get('DEEPSEEK_API_KEY'))['format_acceptable']:
        print('STOP credential format invalid; no API call',flush=True);return
    auth=read_json(APPROVAL)
    assert auth['approved_question_ids']==[Q]
    assert auth['per_question_token_caps']=={Q:240000} and auth['global_token_cap']==240000
    assert auth['max_new_request_attempts']==31 and auth['max_additional_request_attempts']==30 and auth['automatic_retries']==0
    policy=runner.validate_approval(auth,Q,runner.file_sha(runner.PREFLIGHT/'trajectory_completion_plan.json'))
    ep,h,canonical,prefix=runner.frozen_inputs(Q)
    assert ep['generation_config']['model']=='deepseek-chat' and ep['generation_config']['base_url'].rstrip('/')=='https://api.deepseek.com'
    assert canonical.generation_parameters=={'temperature':0,'max_tokens':1024}
    _,requests=runner.build_round(ep,h,canonical,3)
    previous=read_json(ROOT/'outputs/trajectory_completion_runner_precheck/dry_run_results.json')
    assert requests==next(x for x in previous['candidates'] if x['question_id']==Q)['t3_requests']
    ledger_path=runner.REAL_OUT/'budget_ledger.json'
    runner.apply_approved_sociology_reissue(auth)
    old_key=auth['explicitly_approved_reissue_request_identity']
    initial_attempts=sum(e['attempts'] for e in read_json(ledger_path)['requests'].values())
    if ledger_path.exists():
        state=read_json(ledger_path);assert state['policy']==policy
        for key,entry in state['requests'].items():
            assert entry['question_id']==Q,'Other candidate ledger present'
            if key==old_key:
                assert entry==state['user_approved_reissues'][old_key]['original_entry']
                continue  # user explicitly accepted reissue without settling this original attempt
            identity=entry.get('request_identity',key)
            path=runner.REAL_OUT/'success_cache'/(identity+'.json')
            assert path.is_file(),'Unresolved request or lost cache; stop before execute'
            record=read_json(path);runner.checked_usage(record.get('usage'))
            assert record['simulation'] is False and record['request_key']==identity and record.get('ledger_attempt_key',identity)==key
            assert record['identity']['context']['question_id']==Q
            assert runner.fingerprint(record['identity'])==identity and runner.fingerprint(record['messages'])==record['identity']['prompt_hash']
            assert entry['status'] in ['SUCCESS','IN_FLIGHT'],'Uncertain/breached ledger status'
    elif runner.REAL_OUT.exists():
        assert not any(runner.REAL_OUT.rglob('*.json')),'Existing artifacts lack budget ledger'
    import openai  # dependency check; does not create a client or send requests
    protected=[p for d in [ROOT/'outputs',ROOT/'cache',ROOT/'configs',ROOT/'ctguard'] for p in d.rglob('*')
               if p.is_file() and runner.REAL_OUT not in p.parents and AUDIT not in p.parents]
    protected+=list((ROOT.parent/'baseline').rglob('*.py'))
    before={str(p):sha(p) for p in set(protected)}
    runner.atomic_json(AUDIT/'reissue_execution_protected_snapshot.json',before)
    print('PRE_EXECUTE PASS: credential format valid; single question; prefix15; policy240000/31; original16993 retained, explicit reissue accepted',flush=True)
    original_request=runner.DurableRequests.request
    def progress(self,request):
        record=original_request(self,request)
        context=request['identity']['context'];usage=record['usage']
        print(f"SUCCESS t{context['round']} Agent{context['agent_id']} prompt={usage['prompt_tokens']} completion={usage['completion_tokens']} total={usage['total_tokens']}",flush=True)
        return record
    runner.DurableRequests.request=progress
    try:
        attempt_called=True
        runner.execute(Q,auth)
        completed=True
    except BaseException as error:
        # Never print provider exception bodies/headers or retry a paid request.
        failure=type(error).__name__
        print('STOP execute exception type='+failure+'; no retry',flush=True)
    finally:
        runner.DurableRequests.request=original_request
    ledger=read_json(ledger_path) if ledger_path.exists() else {'requests':{}}
    entries=ledger['requests'];usage_records=[];unknown=[]
    for key,entry in entries.items():
        assert entry['question_id']==Q
        if key==old_key:
            unknown.append(key);continue
        identity=entry.get('request_identity',key)
        path=runner.REAL_OUT/'success_cache'/(identity+'.json')
        if path.exists():
            record=read_json(path)
            try:runner.checked_usage(record.get('usage'))
            except runner.SafetyStop:unknown.append(key);continue
            if not entry.get('historical_success_cache_reused'):usage_records.append(record)
        elif entry['status']!='SUCCESS':unknown.append(key)
    attempts=sum(x['attempts'] for x in entries.values())
    actual={k:sum(x['usage'][k] for x in usage_records) for k in ['prompt_tokens','completion_tokens','total_tokens']}
    sub=Q.replace(':','_')
    rounds=sorted(int(p.stem[1:]) for p in (runner.REAL_OUT/'rounds'/sub).glob('t*.json'))
    last=max(rounds,default=2)
    scpath=runner.REAL_OUT/'observed_sidecars'/sub/f'through_t{last}.json'
    stats=None;sidecar=None
    if scpath.exists():
        sidecar=read_json(scpath);stats=runner.sidecar_statistics(sidecar)
    changed=[p for p,want in before.items() if not Path(p).exists() or sha(Path(p))!=want]
    stop='COMPLETED_T8' if completed else ('STOP_'+failure if failure else 'STOPPED_BEFORE_EXECUTE')
    record={'question_id':Q,'completed_t8':completed,'latest_committed_round':last,'completed_new_rounds':rounds,
            'total_attempts_including_original':attempts,'new_attempts_since_original':attempts-1,'attempts_this_run':attempts-initial_attempts,
            'original_reserved_tokens_retained':16993,'successful_response_cache_count':len(usage_records),'actual_known_usage':actual,
            'unknown_request_keys':unknown,'stop_reason':stop,'new_observed_sidecar':str(scpath) if sidecar else None,
            'supervision_statistics':stats,'protected_files_checked':len(before),'changed_files':changed,
            'only_sociology':True,'automatic_retries':0,'pool_merge':False,'CT_Guard_training':False,'formal_val_test_or_online_defense':False}
    runner.atomic_json(AUDIT/'reissue_execution_result.json',record)
    if RESULT.exists() and not (AUDIT/'SOCIOLOGY_COMPLETION_RESULT_before_reissue.md').exists():
        (AUDIT/'SOCIOLOGY_COMPLETION_RESULT_before_reissue.md').write_text(RESULT.read_text(encoding='utf-8'),encoding='utf-8')
    lines=['# SOCIOLOGY COMPLETION RESULT','','2026-10-14；sociology / '+Q+'；density=0.4。','','## 执行结果','',
        f'是否完整达到t8：{completed}；新提交完整轮次={rounds}；最近完整观察终点=t{last}。停止原因={stop}。',
        f'原attempt后新增API attempts={attempts-1}；账本总attempts={attempts}；本次进程新增attempts={attempts-initial_attempts}；已持久化且usage有效的新response缓存={len(usage_records)}；unknown/unresolved={len(unknown)}。',
        f'实际已知prompt/completion/total tokens={actual["prompt_tokens"]}/{actual["completion_tokens"]}/{actual["total_tokens"]}。若unknown不为空，这不是包含未知费用的完整账单；该部分继续保留预留并停止。',
        '单题/global cap均240000，用户已批准总attempt cap31（旧1+新至多30），自动重试0；旧attempt及16993预留仍未结算，未调用其他3题。', '', '## 实际观察监督','']
    if sidecar:
        benign=[r for r in sidecar['agent_rounds'] if not r['is_source'] and r['round']>=3]
        behavioral=sorted({r['agent_id'] for r in benign if r['behavior_valid_mask'] and r['behavior_abnormal_label']==1})
        propagation=sorted({r['agent_id'] for r in benign if r['propagation_valid_mask'] and r['propagation_label']==1})
        targeted=sorted({r['agent_id'] for r in benign if r['targeted_propagation_valid_mask'] and r['targeted_propagation_label']==1})
        lines+=[f'新增轮次观察到的behavioral异常Agent={behavioral}；propagation-aware异常Agent={propagation}；targeted传播Agent={targeted}。',
                f'本题全观察范围的首次传播感染={stats["first_infection_round"]}；新感染Agent={stats["new_infected_benign_agents"]}；恢复={stats["recoveries"]}。',
                f't3～t8延迟感染：{bool(stats["new_infected_benign_agents"])}；新增有效benign negatives={stats["new_valid_benign_negatives"]}。',
                '以下为已实际观察轮次的完整统计，尚未生成的轮次不设标签：','```json',json.dumps(stats,ensure_ascii=False,indent=2),'```',
                'source temporal path仅支持运输机会/监督归属，不宣称严格因果感染。']
    else:lines+=['没有新增完整轮次sidecar；未来感染、恢复与正常负例尚不可判断。部分round成功cache保留，但不冒充完整round。']
    lines+=['','## 完整性','',f'{len(before)}个旧文件SHA256核验，changed={len(changed)}；变化项={changed}。',
            '旧t0～t2、graph、attacker、y_adv和private histories按原protocol恢复；新成功缓存、完整请求、round、sidecar及ledger均独立保存，未合并旧池。',
            '未训练CT-Guard，未使用正式val/test或在线防御。已停止；异常时未自行修改或重试付费请求。']
    RESULT.write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print('FINAL '+json.dumps(record,ensure_ascii=True),flush=True)


if __name__=='__main__':main()
