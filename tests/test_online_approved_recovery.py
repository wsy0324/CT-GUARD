import copy,unittest,uuid
from scripts import ctguard_online_defense_pilot as r


class ApprovedRecoveryTests(unittest.TestCase):
    def setUp(self):
        self.root=r.TEST_ROOT/('approved_recovery_'+uuid.uuid4().hex)
        self.q=r.read_json(r.OUT/'runtime/journal'/f'{r.RECOVERY_KEY}.json')
        self.entry={'status':'IN_FLIGHT','reserved_tokens':11860,'reserved_cost_cny':.029864,
                    'scene_id':r.RECOVERY_SCENE,'condition':'NO_DEFENSE','round':2,'attempts':1}
        r.atomic_json(self.root/'budget_ledger.json',{'requests':{r.RECOVERY_KEY:self.entry},'grant_fingerprint':'original_immutable'})
        r.immutable_json(self.root/'journal'/f'{r.RECOVERY_KEY}.json',self.q)
        self.oldhash=r.file_sha(self.root/'budget_ledger.json')
        self.grant={'approved_scene_ids':[r.RECOVERY_SCENE],'token_cap':500000,'money_cap_cny':10,'attempt_cap':106,
                    'verified_pricing':{'input_cny_per_million':2,'output_cny_per_million':8},
                    'approved_recovery':{'request_key':r.RECOVERY_KEY,'original_ledger_sha256':self.oldhash,
                        'original_journal_sha256':r.file_sha(self.root/'journal'/f'{r.RECOVERY_KEY}.json')}}
        self.calls=0

    def transport(self,q):
        self.calls+=1
        return {'raw_response':'LOCAL SIMULATION ONLY','request_id':'LOCAL_SIMULATED',
                'usage':{'prompt_tokens':10,'completion_tokens':10,'total_tokens':20},'raw_api_response':{'simulation':True}}

    def backend(self,transport=None):return r.RecoveryBudget(self.root,self.grant,transport or self.transport,simulation=True)

    def test_original_retained_and_same_identity_second_attempt_cached(self):
        b=self.backend();a=b.request(self.q);b.request(self.q)
        self.assertEqual(self.calls,1);self.assertEqual(a['identity'],self.q['identity'])
        self.assertEqual(r.file_sha(self.root/'budget_ledger.json'),self.oldhash)
        self.assertEqual(r.read_json(b.directory/'budget_ledger.json')['original_attempts_retained'],1)

    def test_other_identity_exception_denied(self):
        self.grant['approved_recovery']['request_key']='another'
        with self.assertRaises(r.Stop):self.backend()

    def test_other_scene_exception_denied(self):
        self.grant['approved_scene_ids']=['another']
        with self.assertRaises(r.Stop):self.backend()

    def test_both_attempts_count(self):
        self.grant['attempt_cap']=1;b=self.backend()
        with self.assertRaisesRegex(r.Stop,'ATTEMPT_CAP'):b.request(self.q)
        self.assertEqual(self.calls,0)

    def test_original_token_reservation_counts(self):
        self.grant['token_cap']=11860;b=self.backend()
        with self.assertRaisesRegex(r.Stop,'TOKEN_BUDGET'):b.request(self.q)
        self.assertEqual(self.calls,0)

    def test_original_money_reservation_counts(self):
        self.grant['money_cap_cny']=.029864;b=self.backend()
        with self.assertRaisesRegex(r.Stop,'CNY_BUDGET'):b.request(self.q)
        self.assertEqual(self.calls,0)

    def test_second_timeout_blocks_third(self):
        def timeout(q):self.calls+=1;raise TimeoutError('LOCAL_TEST_ONLY')
        b=self.backend(timeout)
        with self.assertRaises(r.Stop):b.request(self.q)
        with self.assertRaisesRegex(r.Stop,'UNRESOLVED_NEVER_RESEND'):self.backend(timeout).request(self.q)
        self.assertEqual(self.calls,1);self.assertEqual(r.file_sha(self.root/'budget_ledger.json'),self.oldhash)

    def test_unknown_usage_blocks_reissue(self):
        def unknown(q):result=self.transport(q);result['usage']=None;return result
        b=self.backend(unknown)
        with self.assertRaises(Exception):b.request(self.q)
        with self.assertRaises(Exception):self.backend(unknown).request(self.q)
        self.assertEqual(self.calls,1)

    def test_original_success_cache_preferred(self):
        response=self.transport(self.q);self.calls=0
        cache={**response,'identity':self.q['identity'],'messages':self.q['messages'],'request_key':r.RECOVERY_KEY,'simulation':True}
        r.immutable_json(self.root/'success_cache'/f'{r.RECOVERY_KEY}.json',cache)
        b=self.backend();self.assertEqual(b.request(self.q),cache);self.assertEqual(self.calls,0)
        self.assertEqual(r.read_json(b.directory/'budget_ledger.json')['requests'],{})

    def test_mutated_prompt_never_sent(self):
        b=self.backend();q=copy.deepcopy(self.q);q['messages'][0]['content']='changed'
        with self.assertRaises(r.Stop):b.request(q)
        self.assertEqual(self.calls,0)


if __name__=='__main__':unittest.main()
