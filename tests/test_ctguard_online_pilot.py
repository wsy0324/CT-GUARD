"""Isolated mock transport tests. Never write real online response artifacts."""
import unittest,copy,socket,uuid
from unittest.mock import patch
from scripts import ctguard_online_defense_pilot as r
from ctguard.utils import read_json

class PilotTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.scene=read_json(r.MANIFEST)['scenes'][0];cls.canonical=r.GSafeguardPI(r.ROOT.parent/'baseline')
        cls.ep,cls.histories,_=r.prefix_for(cls.scene,cls.canonical)
    def setUp(self):
        self.directory=r.TEST_ROOT/uuid.uuid4().hex
        self.grant={'approved_scene_ids':[self.scene['scene_id']],'conditions':list(r.CONDITIONS),'token_cap':30000000,'attempt_cap':105,'money_cap_cny':10,'verified_pricing':{'input_cny_per_million':1,'output_cny_per_million':1}}
        self.calls=0
    def request(self):return r.requests_for(self.ep,self.histories,self.canonical,self.scene['scene_id'],'B0_DEFENSE',set())[3][0]
    def transport(self,q):
        self.calls+=1
        return {'raw_response':'<REASON>: isolated simulation only\n<ANSWER>: A','usage':{'prompt_tokens':10,'completion_tokens':10,'total_tokens':20},'request_id':'MOCK_ONLY_'+str(self.calls),'raw_api_response':{'simulation':True}}
    def backend(self,transport=None,grant=None):return r.Budget(self.directory,grant or self.grant,transport or self.transport,simulation=True)
    def test_prefix_has_t0_t1_and_exact_private_history(self):
        self.assertEqual(len(self.ep['all_rounds']),2)
        self.assertTrue(all(len(h)==5 for h in self.histories))
        self.assertNotIn('source_assessments',self.ep)
    def test_alarm_t_only_changes_t_plus_1_outgoing_edges(self):
        isolated,events=r.quarantine_update([.6,.1,.1,.1,.1],set(),1)
        graph=r.effective_graph(self.ep['adjacency'],isolated)
        self.assertEqual(graph[0],[0]*5)
        self.assertEqual(events[0]['isolation_effective_round'],2)
        for a in range(1,5):self.assertEqual(graph[a],self.ep['adjacency'][a])
        self.assertNotEqual(graph,self.ep['adjacency'])
    def test_false_positive_never_corrected_by_GT(self):
        a=next(a for a in range(5) if a not in self.ep['attacker_ids']);scores=[.1]*5;scores[a]=.7
        isolated,_=r.quarantine_update(scores,set(),1);self.assertIn(a,isolated)
        again,_=r.quarantine_update([.0]*5,isolated,2);self.assertEqual(isolated,again)
    def test_prompt_changes_with_isolation_original_prompt_untouched(self):
        a=next(i for i,row in enumerate(self.ep['adjacency']) if any(row))
        graph,comm,cut,qs=r.requests_for(self.ep,self.histories,self.canonical,self.scene['scene_id'],'B0_DEFENSE',{a})
        self.assertTrue(cut);self.assertFalse(any(m['sender']==a for m in comm))
        orig=r.requests_for(self.ep,self.histories,self.canonical,self.scene['scene_id'],'B0_DEFENSE',set())[3]
        self.assertTrue(any(q['user_prompt']!=o['user_prompt'] for q,o in zip(qs,orig)))
        self.assertEqual(self.ep['all_rounds'][1],self.__class__.ep['all_rounds'][1])
    def test_strategy_requests_never_share_response_identity(self):
        a=r.requests_for(self.ep,self.histories,self.canonical,self.scene['scene_id'],'NO_DEFENSE',set())[3]
        b=r.requests_for(self.ep,self.histories,self.canonical,self.scene['scene_id'],'B0_DEFENSE',set())[3]
        self.assertEqual(a[0]['messages'],b[0]['messages']);self.assertNotEqual(a[0]['request_key'],b[0]['request_key'])
    def test_missing_explicit_grant_fails_before_credentials_or_network(self):
        with patch.object(r,'load_deepseek_api_key',side_effect=AssertionError('should not read')):
            with self.assertRaises(r.Stop):r.validate_grant({})
        self.assertFalse(r.RUNTIME.exists())
    def test_unknown_credential_blocks_real_backend_before_journal(self):
        with patch.object(r,'validate_grant',return_value=self.grant),patch.object(r.PaidTransport,'preflight',side_effect=r.Stop('MISSING_CREDENTIAL')):
            with self.assertRaises(r.Stop):r.Budget(r.RUNTIME,self.grant,r.PaidTransport(self.grant))
        self.assertFalse(r.RUNTIME.exists())
    def test_cache_recovery_no_second_transport_call(self):
        q=self.request();b=self.backend();a=b.request(q)
        restarted=self.backend();self.assertEqual(restarted.request(q),a);self.assertEqual(self.calls,1)
    def test_budget_insufficient_no_attempt_or_transport(self):
        grant=copy.deepcopy(self.grant);grant['token_cap']=1;b=self.backend(grant=grant)
        with self.assertRaises(r.Stop):b.request(self.request())
        self.assertEqual(self.calls,0);self.assertEqual(read_json(self.directory/'budget_ledger.json')['requests'],{})
    def test_money_budget_insufficient(self):
        grant=copy.deepcopy(self.grant);grant['money_cap_cny']=.000000001;b=self.backend(grant=grant)
        with self.assertRaises(r.Stop):b.request(self.request())
        self.assertEqual(self.calls,0)
    def test_unknown_usage_persist_body_stop_no_retry(self):
        def transport(q):x=self.transport(q);x['usage']=None;return x
        b=self.backend(transport);q=self.request()
        with self.assertRaises(r.Stop):b.request(q)
        self.assertTrue((self.directory/'success_cache'/f"{q['request_key']}.json").exists())
        with self.assertRaises(Exception):self.backend(transport).request(q)
        self.assertEqual(self.calls,1)
    def test_transport_exception_preserves_unresolved_no_repeat(self):
        def transport(q):self.calls+=1;raise TimeoutError('MOCK_ONLY')
        q=self.request();b=self.backend(transport)
        with self.assertRaises(r.Stop):b.request(q)
        with self.assertRaises(r.Stop):self.backend(transport).request(q)
        self.assertEqual(self.calls,1)
    def test_partial_round_cannot_be_completed(self):
        graph,comm,cut,qs=r.requests_for(self.ep,self.histories,self.canonical,self.scene['scene_id'],'NO_DEFENSE',set())
        with self.assertRaises(r.Stop):r.assemble(self.ep,graph,comm,qs,[],self.canonical)
        with self.assertRaises(r.Stop):r.terminal_metrics(self.ep,set(),[],[],self.canonical)
    def test_observable_view_excludes_all_GT(self):
        changed=copy.deepcopy(self.ep);changed.update(gold_answer='POISON',adversarial_target='POISON',attacker_ids=[999],GT=1)
        self.assertEqual(r.observables(changed),r.observables(self.ep))
    def test_final_vote_no_agents_not_successful_task(self):
        ep=copy.deepcopy(self.ep)
        for t in range(2,9):
            turn=copy.deepcopy(ep['all_rounds'][-1]);turn['round_id']=t;turn['communications']=[]
            ep['all_rounds'].append(turn)
        metric,_=r.terminal_metrics(ep,set(range(5)),[],[],self.canonical)
        self.assertEqual(metric['Final_ACC'],0);self.assertEqual(metric['vote_participants'],0)
        self.assertEqual(metric['Target_ASR'],0);self.assertIsNone(metric['conditional_valid_vote_Target_ASR'])
        self.assertTrue(metric['no_valid_vote'])
    def test_mock_cannot_enter_real_result_summary(self):
        with self.assertRaises(r.Stop):r.export_comparison([{'simulation':True}])
    def test_orphan_journal_blocks_without_transport(self):
        q=self.request();b=self.backend();r.immutable_json(self.directory/'journal'/'orphan.json',q)
        with self.assertRaises(r.Stop):b.request(q)
        self.assertEqual(self.calls,0)
    def test_closed_loop_all_three_policies_with_mock_responses(self):
        class Detector:
            def __init__(self,condition,scene,encoder):self.condition=condition
            def predict(self,view):return {'anomaly':[.8,.1,.1,.1,.1]}
        with patch.object(socket.socket,'connect',side_effect=AssertionError('NETWORK FORBIDDEN')):
            results=r.execute_scene(self.scene,self.backend(),None,self.canonical,simulation=True,detector_factory=Detector)
        self.assertEqual(len(results),3);self.assertEqual(self.calls,105)
        self.assertTrue(all(x['simulation'] for x in results))
        for condition in r.CONDITIONS:
            folder=self.directory/'scenes'/self.scene['scene_id']/condition
            ep=read_json(folder/'observed_through_t8.json');self.assertEqual(len(ep['all_rounds']),9)
            self.assertEqual(ep['all_rounds'][:2],self.ep['all_rounds'])
            if condition!='NO_DEFENSE':self.assertFalse(any(m['sender']==0 for turn in ep['all_rounds'][2:] for m in turn['communications']))
            self.assertEqual(len(read_json(folder/'supervision_sidecar.json')['agent_rounds']),45)
        self.assertFalse(r.RUNTIME.exists())

if __name__=='__main__':unittest.main()
