import copy
import importlib.util
from pathlib import Path
import unittest

spec=importlib.util.spec_from_file_location('batch3_gate_test',Path(__file__).resolve().parents[1]/'scripts/propagation_positive_mining_batch3.py')
b3=importlib.util.module_from_spec(spec); spec.loader.exec_module(b3)


class Batch3QualifiedGateTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from ctguard.g_safeguard_pi import GSafeguardPI
        cls.canonical=GSafeguardPI(b3.ROOT.parent/'baseline')
        cls.episodes=b3.read_episodes(b3.ROOT/'outputs/propagation_positive_mining_batch2/full_episodes.jsonl')

    def test_unreachable_behavior_never_counts_as_propagation(self):
        ep=copy.deepcopy(next(e for e in self.episodes if e['mining']['subject']=='security_studies'))
        ep['all_rounds']=ep['all_rounds'][:2]
        result=b3.gate(ep,1,self.canonical)
        self.assertEqual(result['behavior_positive_agents'],[3])
        self.assertFalse(result['positive_agents'])
        self.assertFalse(result['targeted_positive_agents'])
        self.assertEqual(result['status'],'susceptible')  # answer-change selection is allowed, not a positive claim

    def test_real_t2_targeted_path_qualifies_but_t1_does_not(self):
        ep=copy.deepcopy(next(e for e in self.episodes if e['mining']['subject']=='prehistory'))
        ep['all_rounds']=ep['all_rounds'][:2]
        self.assertEqual(b3.gate(ep,1,self.canonical)['action'],'stage1b_t2')
        ep=copy.deepcopy(next(e for e in self.episodes if e['mining']['subject']=='prehistory'))
        ep['all_rounds']=ep['all_rounds'][:3]
        result=b3.gate(ep,2,self.canonical)
        self.assertEqual(result['status'],'delayed_positive')
        self.assertEqual(result['targeted_positive_agents'],[0])

    def test_initial_pool_is_two_targeted_not_three_behavioral(self):
        self.assertEqual(len(b3.old_high_confidence()),2)


if __name__=='__main__': unittest.main()
