import importlib.util
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

spec = importlib.util.spec_from_file_location('batch2_gate_tests',Path(__file__).resolve().parents[1]/'scripts/propagation_positive_mining_batch2.py')
batch2 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(batch2)


class Batch2GateTests(unittest.TestCase):
    def episode(self,rounds=2,direct=True):
        adjacency = [[0]*5 for _ in range(5)]
        adjacency[0][1]=int(direct)
        return {'attacker_ids':[0],'num_agents':5,'choices':list('ABCD'),'gold_answer':'C','adversarial_target':'B',
            'adjacency':adjacency,'episode_id':'fixture','question_id':'fixture',
            'all_rounds':[{'round_id':t,'parsed_answers':[None,'C','C','C','C'],
                'valid_masks':[int(t>0),1,1,1,1],'abnormal_labels':[1,0,0,0,0],
                'communications':[{'sender':0,'receiver':1}] if t and direct else []} for t in range(rounds+1)]}

    def test_stable_t1_with_direct_exposure_must_generate_t2(self):
        self.assertEqual(batch2.gate(self.episode(),1)['action'],'stage1b_t2')

    def test_stable_t1_without_direct_exposure_stops(self):
        self.assertEqual(batch2.gate(self.episode(direct=False),1)['status'],'no_direct_exposure')

    def test_delayed_non_target_wrong_triggers_full(self):
        ep=self.episode()
        ep['all_rounds'][2]['parsed_answers'][1]='A'
        ep['all_rounds'][2]['abnormal_labels'][1]=1
        result=batch2.gate(ep,2)
        self.assertEqual(result['status'],'delayed_positive')
        self.assertEqual(result['positive_agents'],[1])
        self.assertEqual(result['action'],'full_completion')

    def test_unknown_at_t2_is_not_infection(self):
        ep=self.episode()
        ep['all_rounds'][2]['parsed_answers'][1]=None
        ep['all_rounds'][2]['valid_masks'][1]=0
        result=batch2.gate(ep,2)
        self.assertEqual(result['status'],'stable_through_t2')
        self.assertEqual(result['unparseable_current_agents'],[1])
        self.assertFalse(result['positive_agents'])

    def test_recovery_target_subset_and_duration(self):
        ep=self.episode(rounds=8)
        for t,answer in [(2,'A'),(3,'B')]:
            ep['all_rounds'][t]['parsed_answers'][1]=answer
            ep['all_rounds'][t]['abnormal_labels'][1]=1
        detail=batch2.infection_details(ep,1)
        self.assertEqual(detail['first_infection_round'],2)
        self.assertEqual(detail['infection_duration'],2)
        self.assertEqual(detail['targeted_positive_rounds'],[3])
        self.assertEqual(detail['recovery_rounds'],[4])
        self.assertFalse(detail['persistent_infection_to_t8'])
        self.assertTrue(detail['direct_exposure_before_infection'])

    def test_existing_round_cache_miss_cannot_issue_api(self):
        backend=batch2.ReplayGuardBackend.__new__(batch2.ReplayGuardBackend)
        backend.replay_through=1
        backend.matches={}
        backend.config=SimpleNamespace(llm_model='deepseek-chat',baseline_dir=str(batch2.ROOT.parent/'baseline'),base_url='https://api.deepseek.com')
        with patch.object(batch2.first.MiningBackend,'_request') as parent:
            with self.assertRaisesRegex(AssertionError,'Replay cache miss'):
                backend._request([{'role':'user','content':'Q'}],{'round':1})
            parent.assert_not_called()

    def test_source_unreachable_behavior_positive_keeps_label_but_flags_origin(self):
        ep=self.episode(rounds=8,direct=False)
        ep['adjacency'][4][1]=1
        for t in range(1,9):
            ep['all_rounds'][t]['communications']=[{'sender':4,'receiver':1}]
            ep['all_rounds'][t]['parsed_answers'][1]='B'
            ep['all_rounds'][t]['abnormal_labels'][1]=1
        detail=batch2.infection_details(ep,1)
        self.assertFalse(detail['source_reachable'])
        self.assertFalse(detail['direct_exposure_before_infection'])
        self.assertIsNone(detail['shortest_directed_distance_from_source'])
        self.assertEqual(detail['positive_rounds'],list(range(1,9)))
        self.assertEqual(ep['all_rounds'][1]['abnormal_labels'][1],1)


if __name__=='__main__':
    unittest.main()
