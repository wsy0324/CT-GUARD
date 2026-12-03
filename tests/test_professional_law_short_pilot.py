import copy,json,unittest
from unittest.mock import patch
import httpx
from openai import OpenAI
from scripts import professional_law_short_online_pilot as s
from ctguard.online_transport import request_arguments


class ShortPilotTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.scene=s.scene();cls.canonical=s.r.GSafeguardPI(s.ROOT.parent/'baseline')
        cls.ep,cls.histories,_=s.r.prefix_for(cls.scene,cls.canonical)

    def test_no_approval_blocks_before_credential(self):
        with patch.object(s.r,'load_deepseek_api_key',side_effect=AssertionError('NO_CREDENTIAL_ACCESS')):
            with self.assertRaises(s.r.Stop):s.validate_grant({})
        self.assertFalse(s.RUNTIME.exists())

    def test_probe_independent_identity_and_bounded_payload(self):
        q=s.probe_request()
        self.assertEqual(q['identity']['parameters']['max_tokens'],8)
        self.assertEqual(q['identity']['task_phase'],'independent_model_probe')
        self.assertNotEqual(q['request_key'],s.r.RECOVERY_KEY)
        self.assertEqual(q['identity']['parameters']['model'],'deepseek-chat')

    def test_legacy_sdk_payload_no_flash_thinking(self):
        q=s.probe_request();captured=[]
        def handler(req):
            captured.append(json.loads(req.content))
            return httpx.Response(200,json={'id':'local','object':'chat.completion','created':0,'model':'deepseek-chat','choices':[]})
        with OpenAI(api_key='LOCAL_TEST_ONLY',base_url='https://local.invalid',max_retries=0,
                    http_client=httpx.Client(transport=httpx.MockTransport(handler))) as client:
            client.chat.completions.create(**request_arguments(q))
        self.assertNotIn('thinking',captured[0]);self.assertEqual(captured[0]['stream'],False)
        self.assertEqual(captured[0]['messages'],q['messages'])

    def test_scope_two_policies_two_rounds_only(self):
        with self.assertRaises(s.r.Stop):s.requests(self.ep,self.histories,self.canonical,'B0_DEFENSE',set())
        ep=copy.deepcopy(self.ep);ep['all_rounds']*=2
        with self.assertRaises(s.r.Stop):s.requests(ep,self.histories,self.canonical,'NO_DEFENSE',set())

    def test_canonical_prompt_unchanged_and_history_distinct(self):
        original=s.r.requests_for(self.ep,self.histories,self.canonical,s.SCENE,'NO_DEFENSE',set())[3]
        qs=s.requests(self.ep,self.histories,self.canonical,'NO_DEFENSE',set())[3]
        self.assertEqual([q['messages'] for q in qs],[q['messages'] for q in original])
        self.assertTrue(all(q['identity']['parameters']['model']=='deepseek-chat' for q in qs))
        other=s.requests(self.ep,self.histories,self.canonical,'M3B_DEFENSE',set())[3]
        self.assertTrue(all(a['request_key']!=b['request_key'] for a,b in zip(qs,other)))

    def test_isolation_changes_next_round_real_prompt(self):
        a=next(i for i,row in enumerate(self.ep['adjacency']) if any(row))
        graph,comm,cut,qs=s.requests(self.ep,self.histories,self.canonical,'M3B_DEFENSE',{a})
        self.assertFalse(any(x['sender']==a for x in comm));self.assertTrue(cut)
        self.assertTrue(all('blocked_message' in x for x in cut))
        clean=s.requests(self.ep,self.histories,self.canonical,'M3B_DEFENSE',set())[3]
        self.assertTrue(any(a['messages']!=b['messages'] for a,b in zip(qs,clean)))

    def test_probe_must_succeed_before_pilot(self):
        b=object.__new__(s.ShortBudget);b.directory=s.OUT/'NONEXISTENT_TEST_LEDGER'
        q=s.requests(self.ep,self.histories,self.canonical,'NO_DEFENSE',set())[3][0]
        with patch.object(s,'scene',return_value=self.scene),patch.object(s.r,'read_json',return_value={'requests':{}}):
            with self.assertRaisesRegex(s.r.Stop,'PROBE_MUST_SUCCEED_FIRST'):b.validate_request(q)

    def test_t3_requires_real_t2_no_future_prompt(self):
        qs=s.requests(self.ep,self.histories,self.canonical,'NO_DEFENSE',set())[3]
        self.assertTrue(all(q['identity']['round']==2 for q in qs))
        with self.assertRaises(s.r.Stop):s.partial_summary(self.ep,[],[],[])

    def test_twenty_mock_positions_stop_at_t3_no_final_metrics(self):
        count=0
        for condition in s.CONDITIONS:
            ep=copy.deepcopy(self.ep);ep['pilot_condition']=condition;histories=copy.deepcopy(self.histories)
            isolated={1,2,3} if condition=='M3B_DEFENSE' else set();cuts=[]
            for t in (2,3):
                graph,comm,cut,qs=s.requests(ep,histories,self.canonical,condition,isolated)
                self.assertTrue(all(q['identity']['round']==t for q in qs))
                self.assertFalse(any(m['sender'] in isolated for m in comm))
                records=[{'request_key':q['request_key'],'identity':q['identity'],
                          'raw_response':'<REASON>: LOCAL MOCK ONLY\n<ANSWER>: A',
                          'request_id':'LOCAL_MOCK','usage':{'prompt_tokens':1,'completion_tokens':1,'total_tokens':2}} for q in qs]
                turn=s.r.assemble(ep,graph,comm,qs,records,self.canonical);ep['all_rounds'].append(turn);cuts+=cut;count+=len(records)
                for a,response in enumerate(turn['responses']):histories[a]+=[{'role':'user','content':response['user_prompt']},{'role':'assistant','content':response['text']}]
            result,side=s.partial_summary(ep,[],[],cuts)
            self.assertIsNone(result['Final_ACC']);self.assertIsNone(result['Final_Target_ASR'])
            self.assertEqual(result['observed_through'],3)
            self.assertTrue(all(x['round']<=3 for x in side['agent_rounds']))
        self.assertEqual(count,20)


if __name__=='__main__':unittest.main()
