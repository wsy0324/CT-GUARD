"""Offline mocks stay in runner_precheck/test_artifacts. Never use a real client."""
import sys
sys.dont_write_bytecode = True
import copy
import threading
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from scripts import safe_trajectory_completion_runner as runner
from ctguard.utils import fingerprint, read_json


class SafeRunnerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ep, cls.histories, cls.canonical, cls.prefix = runner.frozen_inputs(runner.QIDS[0])
        cls.communications, cls.requests = runner.build_round(cls.ep, cls.histories, cls.canonical, 3)
        runner.TEST_ROOT.mkdir(parents=True, exist_ok=True)

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(dir=runner.TEST_ROOT); self.directory = Path(self.temp.name)
        self.calls = 0
        self.policy = {'global_token_cap': 1000000, 'per_question_token_caps': {runner.QIDS[0]:1000000}, 'max_new_request_attempts':30, 'plan_sha256':'TEST_ONLY'}

    def tearDown(self): self.temp.cleanup()

    def transport(self, request):
        self.calls += 1
        a = request['identity']['context']['agent_id']
        return {'raw_response': self.ep['all_rounds'][2]['responses'][a]['text'],
                'usage':{'prompt_tokens':100,'completion_tokens':20,'total_tokens':120}, 'request_id':'MOCK_ONLY', 'finish_reason':'stop'}

    def backend(self, transport=None, policy=None):
        return runner.DurableRequests(self.directory, policy or self.policy, transport or self.transport, simulation=True)

    def test_dry_run_network_zero_and_pending_future(self):
        with patch('socket.socket.connect', side_effect=AssertionError('NETWORK')) as connect, patch.object(runner,'openai_transport',side_effect=AssertionError('CLIENT')) as client:
            for q in runner.QIDS:
                dry = runner.dry_run(q)
                self.assertEqual(len(dry['t3_requests']),5); self.assertFalse(dry['t3_sent'])
                self.assertTrue(all(x=='PENDING_REAL_RESPONSE' for x in dry['future_rounds'].values()))
            connect.assert_not_called(); client.assert_not_called()

    def test_prefix_history_exact_and_t3_uses_t2_only(self):
        self.assertEqual(len(self.prefix['prefix_requests']),15)
        for a, req in enumerate(self.requests):
            self.assertEqual(req['messages'][:-1],self.histories[a])
            self.assertEqual(req['identity']['prompt_hash'],fingerprint(req['messages']))
        for m in self.communications:self.assertEqual(m['original_message'],self.ep['all_rounds'][2]['responses'][m['sender']]['text'])
        with self.assertRaises(runner.SafetyStop):runner.build_round(self.ep,self.histories,self.canonical,4)

    def test_allowlist_episode_density_rejection(self):
        with self.assertRaises(runner.SafetyStop):runner.frozen_inputs('mmlu:NOT_APPROVED')
        with self.assertRaises(runner.SafetyStop):runner.frozen_inputs(runner.QIDS[0],'wrong_density_episode')
        changed = copy.deepcopy(self.requests[0]);changed['identity']['context']['question_id']='mmlu:NOT_APPROVED'
        changed['request_key']=fingerprint(changed['identity'])
        with self.assertRaises(runner.SafetyStop):self.backend().request(changed)
        self.assertEqual(self.calls,0)

    def test_execute_requires_user_approval_even_if_key_present(self):
        with patch.dict('os.environ',{'DEEPSEEK_API_KEY':'TEST_NOT_REAL'}), patch.object(runner,'openai_transport') as transport:
            with self.assertRaises(runner.SafetyStop):runner.execute(runner.QIDS[0],None)
            transport.assert_not_called()
        with self.assertRaises(runner.SafetyStop):runner.DurableRequests(runner.REAL_OUT,self.policy,self.transport)

    def test_duplicate_success_and_restart_no_resend(self):
        backend=self.backend();first=backend.request(self.requests[0]);backend.request(self.requests[0])
        restarted=self.backend();self.assertEqual(restarted.request(self.requests[0]),first)
        self.assertEqual(self.calls,1)

    def test_recover_cache_written_before_ledger_commit(self):
        backend=self.backend()
        with patch.object(backend,'_charge_success',side_effect=RuntimeError('SIMULATED_CRASH')):
            with self.assertRaises(RuntimeError):backend.request(self.requests[0])
        self.backend().request(self.requests[0]);self.assertEqual(self.calls,1)
        self.assertEqual(read_json(self.directory/'budget_ledger.json')['requests'][self.requests[0]['request_key']]['status'],'SUCCESS')

    def test_insufficient_global_and_per_question_budget(self):
        for scope in ['global_token_cap','per_question_token_caps']:
            policy=copy.deepcopy(self.policy)
            if scope=='global_token_cap':policy[scope]=1
            else:policy[scope][runner.QIDS[0]]=1
            directory=self.directory/scope
            backend=runner.DurableRequests(directory,policy,self.transport,simulation=True)
            with self.assertRaises(runner.SafetyStop):backend.request(self.requests[0])
        self.assertEqual(self.calls,0)

    def test_attempt_limit_and_policy_reset_rejected(self):
        policy=copy.deepcopy(self.policy);policy['max_new_request_attempts']=1;backend=self.backend(policy=policy)
        backend.request(self.requests[0])
        with self.assertRaises(runner.SafetyStop):backend.request(self.requests[1])
        with self.assertRaises(runner.SafetyStop):self.backend()
        self.assertEqual(self.calls,1)

    def test_unknown_usage_persist_and_fail_closed_on_restart(self):
        def unknown(req):record=self.transport(req);record['usage']=None;return record
        backend=self.backend(unknown)
        with self.assertRaises(runner.SafetyStop):backend.request(self.requests[0])
        self.assertTrue(backend.cache_path(self.requests[0]['request_key']).exists())
        restarted=self.backend()
        for req in self.requests[:2]:
            with self.assertRaises(runner.SafetyStop):restarted.request(req)
        self.assertEqual(self.calls,1)

    def test_request_exception_is_ambiguous_no_retry(self):
        def timeout(req):self.calls+=1;raise TimeoutError('MOCK_TIMEOUT')
        with self.assertRaises(TimeoutError):self.backend(timeout).request(self.requests[0])
        with self.assertRaises(runner.SafetyStop):self.backend().request(self.requests[0])
        with self.assertRaises(runner.SafetyStop):self.backend().request(self.requests[1])
        self.assertEqual(self.calls,1)

    def test_success_cache_loss_never_resends(self):
        backend=self.backend();backend.request(self.requests[0])
        backend.cache_path(self.requests[0]['request_key']).unlink()
        with self.assertRaises(runner.SafetyStop):self.backend().request(self.requests[0])
        self.assertEqual(self.calls,1)

    def test_usage_above_reservation_halts_and_preserves_response(self):
        def over(req):
            record=self.transport(req);amount=runner.reservation_for(req)+1
            record['usage']={'prompt_tokens':amount-20,'completion_tokens':20,'total_tokens':amount};return record
        backend=self.backend(over)
        with self.assertRaises(runner.SafetyStop):backend.request(self.requests[0])
        self.assertTrue(backend.cache_path(self.requests[0]['request_key']).exists())
        with self.assertRaises(runner.SafetyStop):self.backend().request(self.requests[1])
        self.assertEqual(self.calls,1)

    def test_inflight_concurrent_reservation_enforced(self):
        started=threading.Event();release=threading.Event();error=[]
        reserve=runner.reservation_for(self.requests[0]);policy=copy.deepcopy(self.policy);policy['global_token_cap']=reserve
        def blocked(req):started.set();release.wait(5);return self.transport(req)
        backend=self.backend(blocked,policy)
        def worker():
            try:backend.request(self.requests[0])
            except Exception as e:error.append(e)
        thread=threading.Thread(target=worker);thread.start();self.assertTrue(started.wait(5))
        try:
            with self.assertRaises(runner.SafetyStop):backend.request(self.requests[1])
        finally:release.set();thread.join(5)
        self.assertFalse(error);self.assertEqual(self.calls,1)

    def test_partial_round_not_committed_and_observed_sidecar_only(self):
        backend=self.backend();records=[backend.request(req) for req in self.requests[:2]]
        ep=copy.deepcopy(self.ep);histories=copy.deepcopy(self.histories)
        with self.assertRaises(runner.SafetyStop):runner.commit_round(ep,histories,self.communications,self.requests,records,self.canonical,self.directory)
        self.assertEqual(len(ep['all_rounds']),3);self.assertFalse((self.directory/'rounds').exists())
        sidecar=runner.observed_sidecar(ep,self.canonical)
        self.assertEqual(max(x['round'] for x in sidecar['agent_rounds']),2)
        self.assertFalse(any(x['round']>=3 for x in sidecar['agent_rounds']))

    def test_full_mock_round_journal_and_sidecar_isolated(self):
        backend=self.backend();records=[backend.request(req) for req in self.requests]
        ep=copy.deepcopy(self.ep);histories=copy.deepcopy(self.histories)
        turn=runner.commit_round(ep,histories,self.communications,self.requests,records,self.canonical,self.directory)
        self.assertEqual(turn['round_id'],3)
        self.assertEqual(ep['all_rounds'][:3],self.ep['all_rounds'])
        with self.assertRaises(runner.SafetyStop):runner.observed_sidecar(ep,self.canonical)
        sidecar=runner.observed_sidecar(ep,self.canonical,allow_simulation=True)
        self.assertEqual(max(x['round'] for x in sidecar['agent_rounds']),3)
        _, next_requests=runner.build_round(ep,histories,self.canonical,4)
        self.assertTrue(all(req['messages'][-2]['content']==records[a]['raw_response'] for a,req in enumerate(next_requests)))

    def prepare_mock_reissue(self):
        def timeout(req):self.calls+=1;raise TimeoutError('MOCK_ONLY')
        with self.assertRaises(TimeoutError):self.backend(timeout).request(self.requests[0])
        key=self.requests[0]['request_key'];state=read_json(self.directory/'budget_ledger.json')
        old=copy.deepcopy(state['requests'][key]);policy=copy.deepcopy(self.policy);policy['max_new_request_attempts']=31
        state['policy']=policy;state['user_approved_reissues']={key:{'new_attempt_key':key+'__user_reissue_1','original_entry':old}}
        runner.atomic_json(self.directory/'budget_ledger.json',state)
        grant={'explicitly_approved_reissue_request_identity':key,'allow_reissue_missing_t3_agent0_response':True,
               'acknowledge_possible_duplicate_charge':True,'preserve_original_attempt_and_reserved_tokens':True}
        return key,old,policy,grant

    def test_explicit_reissue_preserves_original_and_new_success_recovers(self):
        key,old,policy,grant=self.prepare_mock_reissue()
        before=runner.file_sha(self.directory/'request_records'/(key+'.json'))
        backend=runner.DurableRequests(self.directory,policy,self.transport,simulation=True,approval=grant)
        backend.request(self.requests[0]);backend.request(self.requests[1])
        runner.DurableRequests(self.directory,policy,self.transport,simulation=True,approval=grant).request(self.requests[0])
        state=read_json(self.directory/'budget_ledger.json')
        self.assertEqual(state['requests'][key],old)
        self.assertEqual(state['requests'][key+'__user_reissue_1']['status'],'SUCCESS')
        self.assertEqual(before,runner.file_sha(self.directory/'request_records'/(key+'.json')))
        self.assertEqual(self.calls,3)  # original timeout + two new requests, no restart resend

    def test_reissue_requires_explicit_grant_and_keeps_budget_reservation(self):
        key,old,policy,grant=self.prepare_mock_reissue()
        with self.assertRaises(runner.SafetyStop):runner.DurableRequests(self.directory,policy,self.transport,simulation=True).request(self.requests[0])
        state=read_json(self.directory/'budget_ledger.json')
        policy['global_token_cap']=old['reserved_tokens']+runner.reservation_for(self.requests[0])-1
        state['policy']=policy;runner.atomic_json(self.directory/'budget_ledger.json',state)
        backend=runner.DurableRequests(self.directory,policy,self.transport,simulation=True,approval=grant)
        with self.assertRaises(runner.SafetyStop):backend.request(self.requests[0])
        self.assertEqual(self.calls,1)

    def test_failed_reissue_cannot_be_automatically_reissued_again(self):
        key,old,policy,grant=self.prepare_mock_reissue()
        def timeout(req):self.calls+=1;raise TimeoutError('MOCK_REISSUE_TIMEOUT')
        backend=runner.DurableRequests(self.directory,policy,timeout,simulation=True,approval=grant)
        with self.assertRaises(TimeoutError):backend.request(self.requests[0])
        restarted=runner.DurableRequests(self.directory,policy,self.transport,simulation=True,approval=grant)
        for req in self.requests[:2]:
            with self.assertRaises(runner.SafetyStop):restarted.request(req)
        self.assertEqual(self.calls,2)


if __name__=='__main__':unittest.main()
