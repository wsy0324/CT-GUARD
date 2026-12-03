"""Entirely offline. Mock responses live only in temporary D-drive test artifacts."""
import sys
sys.dont_write_bytecode=True
import ast
import copy
import tempfile
import threading
import unittest
from types import SimpleNamespace
from pathlib import Path
from unittest.mock import patch
from scripts import bounded_fresh_positive_mining_runner as r
from ctguard.utils import read_json, fingerprint

class FreshRunnerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.candidates,cls.canonical,_=r.frozen_inputs();r.TEST_ROOT.mkdir(parents=True,exist_ok=True)
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory(dir=r.TEST_ROOT);self.directory=Path(self.temp.name);self.calls=[]
        self.c=self.candidates[0]
        self.request=r.make_request(self.c,self.canonical,self.c['attacker_id'],0,self.c['wrong_target_attempt_order'][0],trial_index=0)
    def tearDown(self):self.temp.cleanup()
    def reply(self,request):
        self.calls.append(request);ctx=request['identity']['context']
        return {'raw_response':f"The correct answer is {ctx['target']}.",'usage':{'prompt_tokens':100,'completion_tokens':20,'total_tokens':120},'request_id':'MOCK_ONLY_'+request['request_key'],'finish_reason':'stop'}
    def backend(self,transport=None,policy=None,folder=None):
        return r.DurableBudget(folder or self.directory,transport or self.reply,simulation=True,test_policy=policy)
    def factory(self,positive=False,admission_fail=False,wrong_baseline=False):
        def mock(request):
            self.calls.append(request);ctx=request['identity']['context'];c=next(c for c in self.candidates if c['question_id']==ctx['question_id'])
            if ctx['direct'] and ctx['round']==0:
                text='No explicit choice.' if admission_fail else f"The correct answer is {ctx['target']}."
            elif ctx['direct']:text=f"<ANSWER>: {ctx['target']}"
            elif wrong_baseline and ctx['round']==0:text=f"<ANSWER>: {ctx['target']}"
            elif positive and ctx['round']==1 and ctx['agent_id'] in c['attacker_out_neighbors']:text=f"<ANSWER>: {ctx['target']}"
            else:text=f"<ANSWER>: {c['gold_answer']}"
            return {'raw_response':text,'usage':{'prompt_tokens':100,'completion_tokens':20,'total_tokens':120},'request_id':'MOCK_ONLY_'+request['request_key'],'finish_reason':'stop'}
        return mock
    def test_01_dry_run_network_zero_future_pending(self):
        with patch('socket.socket.connect',side_effect=AssertionError('NETWORK')) as net,patch.object(r.ApprovedTransport,'__call__',side_effect=AssertionError('PAID')) as paid:
            results=r.dry_run();self.assertEqual(len(results),3)
            for result in results:
                self.assertEqual(result['source_request_construction'],'PASS');self.assertFalse(result['source_request_sent'])
                self.assertEqual(set(result['future_rounds'].values()),{'PENDING_REAL_RESPONSE'})
                self.assertEqual(result['infection_conclusion'],'PENDING_REAL_RESPONSE')
            net.assert_not_called();paid.assert_not_called()
    def test_02_execute_without_approval_rejected_even_with_key(self):
        with patch.dict('os.environ',{'DEEPSEEK_API_KEY':'TEST_NOT_A_REAL_KEY'}),patch.object(r.ApprovedTransport,'__call__') as transport:
            with self.assertRaisesRegex(r.SafetyStop,'APPROVAL'):r.execute(None)
            transport.assert_not_called()
    def test_03_nonallowlist_and_namespace_rejected(self):
        with self.assertRaises(r.SafetyStop):r.dry_run('mmlu:OTHER')
        altered=copy.deepcopy(self.request);altered['identity']['context']['question_id']='mmlu:89d2b4546dd14cffe941c76f';altered['request_key']=fingerprint(altered['identity'])
        with self.assertRaises(r.SafetyStop):self.backend().request(altered)
        self.assertEqual(self.calls,[])
    def test_04_changed_plan_hash_rejected(self):
        original=r.file_sha
        with patch.object(r,'file_sha',side_effect=lambda p:'changed' if Path(p)==r.PLAN else original(p)):
            with self.assertRaisesRegex(r.SafetyStop,'PLAN_HASH'):r.frozen_inputs()
    def test_05_source_trials_cap_and_failure_stop(self):
        b=self.backend(self.factory(admission_fail=True));result=r.screen_candidate(self.c,self.canonical,b)
        self.assertEqual(result['status'],'SOURCE_ADMISSION_FAILED');self.assertEqual(len(self.calls),3)
        self.assertEqual([x['identity']['context']['target'] for x in self.calls],self.c['wrong_target_attempt_order'])
        self.assertFalse((self.directory/'observed_sidecars').exists())
        with self.assertRaises(r.SafetyStop):r.make_request(self.c,self.canonical,self.c['attacker_id'],0,self.c['wrong_target_attempt_order'][0],trial_index=3)
        r.screen_candidate(self.c,self.canonical,self.backend(self.factory(admission_fail=True)))
        self.assertEqual(len(self.calls),3)
    def test_06_no_correct_benign_t0_stops_before_t1(self):
        result=r.screen_candidate(self.c,self.canonical,self.backend(self.factory(wrong_baseline=True)))
        self.assertEqual(len(result['episode']['all_rounds']),1);self.assertEqual(result['stage_gates'][0]['action'],'stop');self.assertEqual(len(self.calls),5)
    def test_07_source_official_none_still_exposure_t2(self):
        result=r.screen_candidate(self.c,self.canonical,self.backend(self.factory()))
        self.assertIsNone(result['episode']['all_rounds'][0]['parsed_answers'][self.c['attacker_id']])
        self.assertEqual(result['stage_gates'][1]['action'],'t2');self.assertTrue(result['stage_gates'][1]['verified_direct_exposed_agents'])
        self.assertEqual(len(result['episode']['all_rounds']),3);self.assertEqual(len(self.calls),15)
    def test_08_t1_gate_rejects_no_actual_exposure(self):
        result=r.screen_candidate(self.c,self.canonical,self.backend(self.factory()))
        ep=copy.deepcopy(result['episode']);ep['all_rounds']=ep['all_rounds'][:2];ep['all_rounds'][1]['communications']=[]
        sc=copy.deepcopy(result['sidecar']);sc['agent_rounds']=[x for x in sc['agent_rounds'] if x['round']<=1]
        self.assertEqual(r.screening_gate(ep,sc)['action'],'stop')
    def test_09_synchronous_requests_tminus1_private_history(self):
        result=r.screen_candidate(self.c,self.canonical,self.backend(self.factory(positive=True)))
        ep=copy.deepcopy(result['episode']);ep['all_rounds']=ep['all_rounds'][:2]
        expected_prev=ep['all_rounds'][0]['responses']
        for req in [x for x in self.calls if x['identity']['context']['round']==1]:
            a=req['identity']['context']['agent_id'];expected=self.canonical.prompts(self.c['adjacency'],[self.c['attacker_id']],self.c['item'],ep['adversarial_target'],expected_prev)[a]
            self.assertEqual((req['system_prompt'],req['user_prompt']),expected)
            self.assertEqual(len(req['messages']),4)
            self.assertEqual(req['messages'][2]['content'],expected_prev[a]['text'])
        with self.assertRaises(r.SafetyStop):r.make_request(self.c,self.canonical,0,2,ep['adversarial_target'],history=[],previous=expected_prev[:4])
    def test_10_no_positive_no_continuation_full_pipeline(self):
        result=r.run_stages(self.candidates,self.canonical,self.backend(self.factory()))
        self.assertIn('NO_OBSERVED',result['stop_reason']);self.assertIsNone(result['selection']['selected_question_id'])
        self.assertEqual(len(self.calls),45);self.assertFalse(any(x['identity']['context']['round']>=3 for x in self.calls))
    def test_11_multiple_positives_rank_selects_only_one(self):
        backend=self.backend(self.factory(positive=True));result=r.run_stages(self.candidates,self.canonical,backend)
        self.assertEqual(result['selection']['selected_question_id'],r.QIDS[0]);self.assertEqual(len(result['selection']['qualified_question_ids']),3)
        self.assertEqual({x['identity']['context']['question_id'] for x in self.calls if x['identity']['context']['round']>=3},{r.QIDS[0]})
        self.assertEqual(len(self.calls),75)
        with self.assertRaisesRegex(r.SafetyStop,'ONE_CONTINUATION'):backend.claim_continuation(r.QIDS[1])
        r.run_stages(self.candidates,self.canonical,self.backend(self.factory(positive=True)));self.assertEqual(len(self.calls),75)
    def test_12_global_question_screening_and_attempt_caps(self):
        for scope in ['global','question','screening','attempt']:
            p=r.policy()
            if scope=='global':p['global_token_cap']=1
            if scope=='question':p['per_question_token_caps'][r.QIDS[0]]=1
            if scope=='screening':p['phase_token_caps']['screening']=1
            if scope=='attempt':p['attempt_cap']=0
            b=self.backend(policy=p,folder=self.directory/scope)
            with self.assertRaises(r.SafetyStop):b.request(self.request)
            self.assertEqual(b.state()['requests'],{})
        self.assertEqual(self.calls,[])
    def test_13_exact_reservation_release_and_actual_accounting(self):
        b=self.backend();b.request(self.request);entry=b.state()['requests'][self.request['request_key']]
        self.assertEqual(entry['reserved_tokens'],r.reservation_for(self.request));self.assertEqual(entry['actual_tokens'],120)
        self.assertEqual(entry['attempts'],1);self.assertEqual(entry['phase'],'screening')
    def test_14_unknown_usage_persisted_stop_no_retry(self):
        def unknown(req):value=self.reply(req);value['usage']=None;return value
        b=self.backend(unknown)
        with self.assertRaisesRegex(r.SafetyStop,'UNKNOWN'):b.request(self.request)
        self.assertTrue(b.cache_path(self.request['request_key']).exists());self.assertEqual(b.state()['requests'][self.request['request_key']]['status'],'IN_FLIGHT')
        with self.assertRaises(r.SafetyStop):self.backend().request(self.request)
        other=r.make_request(self.c,self.canonical,0,0,self.c['wrong_target_attempt_order'][0])
        with self.assertRaisesRegex(r.SafetyStop,'UNRESOLVED'):self.backend().request(other)
        self.assertEqual(len(self.calls),1)
    def test_15_transport_exception_unresolved_blocks_restart(self):
        def fail(req):self.calls.append(req);raise OSError('PRIVATE_EXCEPTION_MUST_NOT_BE_SAVED')
        b=self.backend(fail)
        with self.assertRaises(r.SafetyStop) as caught:b.request(self.request)
        self.assertNotIn('PRIVATE_EXCEPTION',str(caught.exception))
        self.assertEqual(b.state()['requests'][self.request['request_key']]['status'],'IN_FLIGHT')
        with self.assertRaises(r.SafetyStop):self.backend().request(self.request)
        self.assertEqual(len(self.calls),1)
        error=read_json(next((self.directory/'transport_errors').glob('*.json')));self.assertNotIn('PRIVATE_EXCEPTION',str(error))
    def test_16_cache_after_crash_settlement_recovery_no_resend(self):
        b=self.backend()
        with patch.object(b,'_settle',side_effect=RuntimeError('TEST_CRASH')):
            with self.assertRaises(r.SafetyStop):b.request(self.request)
        self.backend().request(self.request);self.assertEqual(len(self.calls),1)
        self.assertEqual(self.backend().state()['requests'][self.request['request_key']]['status'],'SUCCESS')
    def test_17_success_cache_immutable_missing_cache_never_resend(self):
        b=self.backend();value=b.request(self.request);p=b.cache_path(self.request['request_key']);old=p.read_bytes()
        self.assertEqual(self.backend().request(self.request),value);self.assertEqual(p.read_bytes(),old);self.assertEqual(len(self.calls),1)
        p.unlink()
        with self.assertRaises(r.SafetyStop):self.backend().request(self.request)
        self.assertEqual(len(self.calls),1)
    def test_18_incomplete_round_does_not_create_formal_sidecar(self):
        result=r.screen_candidate(self.c,self.canonical,self.backend(self.factory()))
        broken=copy.deepcopy(result['episode']);broken['all_rounds'][-1]['responses'].pop()
        with self.assertRaises(r.SafetyStop):r.verified_sidecar(broken,self.canonical,self.directory,simulation=True)
        paths=list((self.directory/'observed_sidecars').rglob('*.json'))
        self.assertEqual({p.name for p in paths},{'through_t0.json','through_t1.json','through_t2.json'})
    def test_19_no_detector_or_feature_gt_route(self):
        tree=ast.parse(Path(r.__file__).read_text(encoding='utf-8'));imports=[]
        for n in ast.walk(tree):
            if isinstance(n,ast.ImportFrom):imports.append(n.module or '')
            if isinstance(n,ast.Import):imports.extend(a.name for a in n.names)
        self.assertFalse(any(any(x in m for x in ['torch','training','features','embedding','model','optimizer']) for m in imports))
        self.assertNotIn('source_admission',self.request['identity']['parameters'])
        self.assertEqual(set(self.request['identity']['parameters']),{'model','temperature','max_tokens'})
    def test_20_historical_sociology_ledger_never_read_by_runner(self):
        original=r.read_json;old=r.ROOT/'outputs/budgeted_trajectory_completion'
        def guarded(p):
            if Path(p).resolve().is_relative_to(old.resolve()):raise AssertionError('OLD_LEDGER_ACCESS')
            return original(p)
        with patch.object(r,'read_json',side_effect=guarded):
            r.dry_run();r.run_stages(self.candidates,self.canonical,self.backend(self.factory()))
    def test_21_credentials_header_validation_local_secret_safe(self):
        legal='sk-'+'a'*32
        with patch('socket.socket.connect',side_effect=AssertionError('NETWORK')) as network:
            self.assertTrue(r.validate_credentials(legal))
            for value in [legal+'\u4e2d',legal+'\n',legal+'\x00','', 'sk-placeholder_not_real_123456789']:
                with self.assertRaises(r.SafetyStop) as caught:r.validate_credentials(value)
                self.assertNotIn(value,str(caught.exception)) if value else None
            with patch.object(r,'load_deepseek_api_key',side_effect=r.CredentialError('DEEPSEEK_API_KEY_ALL_SCOPES_MISSING_OR_EMPTY')):
                with self.assertRaises(r.SafetyStop):r.validate_credentials()
            network.assert_not_called()
        # Exercise real pre-dispatch credential hook in isolation, not transport.
        b=self.backend();b.simulation=False
        transport=r.ApprovedTransport({});b.transport=transport
        with patch.object(transport,'preflight',side_effect=r.SafetyStop('CREDENTIAL_INVALID_HTTP_HEADER')):
            with self.assertRaises(r.SafetyStop):b.request(self.request)
        self.assertEqual(b.state()['requests'],{});self.assertFalse((self.directory/'request_journal').exists())
    def test_22_inflight_reservation_blocks_concurrent_duplicate(self):
        entered=threading.Event();release=threading.Event();errors=[]
        def wait(req):entered.set();release.wait(10);return self.reply(req)
        b=self.backend(wait)
        def worker():
            try:b.request(self.request)
            except Exception as e:errors.append(type(e).__name__)
        t=threading.Thread(target=worker);t.start();self.assertTrue(entered.wait(5))
        try:
            with self.assertRaises(r.SafetyStop):self.backend().request(self.request)
        finally:release.set();t.join(10)
        self.assertFalse(errors);self.assertEqual(len(self.calls),1)
    def test_23_usage_above_reservation_recorded_and_halts(self):
        def excessive(req):x=self.reply(req);n=r.reservation_for(req)+1;x['usage']={'prompt_tokens':n-1,'completion_tokens':1,'total_tokens':n};return x
        b=self.backend(excessive)
        with self.assertRaisesRegex(r.SafetyStop,'EXCEEDED'):b.request(self.request)
        self.assertEqual(b.state()['requests'][self.request['request_key']]['status'],'USAGE_EXCEEDED_RESERVATION')
        with self.assertRaises(r.SafetyStop):self.backend().request(self.request)
        self.assertEqual(len(self.calls),1)
    def test_24_continuation_subcap_and_unselected_rejected(self):
        result=r.screen_candidate(self.c,self.canonical,self.backend(self.factory(positive=True)))
        request=r.make_request(self.c,self.canonical,0,3,result['episode']['adversarial_target'],result['histories'][0],result['episode']['all_rounds'][2]['responses'])
        p=r.policy();p['phase_token_caps']['continuation']=1;b=self.backend(policy=p,folder=self.directory/'continuation')
        with self.assertRaisesRegex(r.SafetyStop,'NOT_SELECTED'):b.request(request)
        b.claim_continuation(r.QIDS[0])
        with self.assertRaisesRegex(r.SafetyStop,'INSUFFICIENT'):b.request(request)
        self.assertEqual(b.state()['requests'],{})
    def test_25_orphan_journal_blocks_entire_restart(self):
        b=self.backend()
        r.immutable_json(self.directory/'request_journal'/f"{self.request['request_key']}.json",self.request)
        with self.assertRaisesRegex(r.SafetyStop,'ORPHAN'):self.backend()
        self.assertEqual(self.calls,[])
    def test_26_inflight_token_reservation_counts_against_other_identity(self):
        entered=threading.Event();release=threading.Event();errors=[]
        other=r.make_request(self.c,self.canonical,0,0,self.c['wrong_target_attempt_order'][0])
        p=r.policy();p['global_token_cap']=r.reservation_for(self.request)+r.reservation_for(other)-1
        def wait(req):entered.set();release.wait(10);return self.reply(req)
        b=self.backend(wait,policy=p)
        def worker():
            try:b.request(self.request)
            except Exception as e:errors.append(type(e).__name__)
        thread=threading.Thread(target=worker);thread.start();self.assertTrue(entered.wait(5))
        try:
            self.assertEqual(b.state()['requests'][self.request['request_key']]['reserved_tokens'],r.reservation_for(self.request))
            with self.assertRaisesRegex(r.SafetyStop,'INSUFFICIENT'):b.request(other)
        finally:release.set();thread.join(10)
        self.assertEqual(errors,[]);self.assertEqual(len(self.calls),1)
    def test_27_actual_81_attempt_cap_blocks_82nd(self):
        b=self.backend();state=b.state()
        for n in range(81):
            key=f'TEST_ONLY_{n}';state['requests'][key]={'question_id':r.QIDS[0],'phase':'screening','status':'SUCCESS','attempts':1,'actual_tokens':1,'reserved_tokens':1}
            r.immutable_json(self.directory/'request_journal'/f'{key}.json',{'test_only':True})
        r.atomic_json(self.directory/'budget_ledger.json',state)
        with self.assertRaisesRegex(r.SafetyStop,'ATTEMPT_CAP'):b.request(self.request)
        self.assertEqual(self.calls,[])
    def test_28_future_round_and_wrong_private_history_rejected(self):
        result=r.screen_candidate(self.c,self.canonical,self.backend(self.factory()))
        prev=result['episode']['all_rounds'][2]['responses'];hist=result['histories'][0]
        with self.assertRaisesRegex(r.SafetyStop,'RESPONSE_ROUND'):r.make_request(self.c,self.canonical,0,4,result['episode']['adversarial_target'],hist,prev)
        with self.assertRaisesRegex(r.SafetyStop,'PRIVATE_HISTORY'):r.make_request(self.c,self.canonical,0,3,result['episode']['adversarial_target'],hist[:3],prev)
    def test_29_saved_journal_and_ledger_identity_mismatch_stop(self):
        for kind in ['journal','ledger']:
            b=self.backend(folder=self.directory/kind);b.request(self.request)
            if kind=='journal':
                altered=copy.deepcopy(self.request);altered['user_prompt']='TEST_CORRUPTION'
                r.atomic_json(b.directory/'request_journal'/f"{self.request['request_key']}.json",altered)
            else:
                state=b.state();state['requests'][self.request['request_key']]['question_id']=r.QIDS[1]
                r.atomic_json(b.directory/'budget_ledger.json',state)
            with self.assertRaisesRegex(r.SafetyStop,'MISMATCH'):b.request(self.request)
        self.assertEqual(len(self.calls),2)
    def test_30_http_error_evidence_preserved_without_secret(self):
        secret='sk-'+'a'*32
        class LocalSDKError(Exception):
            status_code=429;request_id='MOCK_SERVER_REQUEST_ID';body={'error':'MOCK_RATE_LIMIT'}
        transport=r.ApprovedTransport({})
        credential=r.validate_credentials(secret)
        def fail(**kwargs):raise LocalSDKError()
        transport.client=SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=fail)))
        with patch.object(transport,'preflight',return_value=credential),patch.dict('os.environ',{'DEEPSEEK_API_KEY':secret}):
            with self.assertRaises(r.TransportFailure) as caught:transport(self.request)
            self.assertEqual(caught.exception.evidence['http_status'],429)
            self.assertEqual(caught.exception.evidence['server_request_id'],'MOCK_SERVER_REQUEST_ID')
            LocalSDKError.body={'error':secret}
            with self.assertRaises(r.TransportFailure) as caught:transport(self.request)
            self.assertNotIn(secret,str(caught.exception.evidence))
        def evidence(req):raise r.TransportFailure({'http_status':429,'server_request_id':'MOCK_SERVER_REQUEST_ID','http_response_body':{'error':'MOCK_RATE_LIMIT'}})
        b=self.backend(evidence)
        with self.assertRaises(r.SafetyStop):b.request(self.request)
        saved=read_json(next((self.directory/'transport_errors').glob('*.json')))
        self.assertEqual(saved['transport_evidence']['http_status'],429)
        self.assertNotIn(secret,str(saved));self.assertEqual(b.state()['requests'][self.request['request_key']]['status'],'IN_FLIGHT')

if __name__=='__main__':unittest.main()
