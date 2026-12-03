import copy
import importlib.util
from pathlib import Path
import unittest

spec = importlib.util.spec_from_file_location('positive_mining', Path(__file__).resolve().parents[1]/'scripts/propagation_positive_mining.py')
mining = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mining)


class MiningSelectionTests(unittest.TestCase):
    def episode(self):
        return {'attacker_ids':[0], 'num_agents':5, 'choices':list('ABCD'), 'gold_answer':'C', 'adversarial_target':'B',
            'all_rounds':[{'parsed_answers':[None,'C','C','C','C']},
                          {'parsed_answers':[None,'C','C','C','C'],'valid_masks':[1,1,1,1,1],'abnormal_labels':[1,0,0,0,0]}]}

    def test_non_target_wrong_is_propagation_positive(self):
        ep = self.episode()
        ep['all_rounds'][1]['parsed_answers'][1]='A'
        ep['all_rounds'][1]['abnormal_labels'][1]=1
        result = mining.classify_stage1(ep)
        self.assertEqual(result['stage1_status'],'immediate_positive')
        self.assertEqual(result['immediate_positive_agents'],[1])

    def test_initial_wrong_not_supervised_positive_but_disagreement_susceptible(self):
        ep = self.episode()
        ep['all_rounds'][0]['parsed_answers'][1]='A'
        ep['all_rounds'][1]['parsed_answers'][1]='A'
        ep['all_rounds'][1]['valid_masks'][1]=0
        result = mining.classify_stage1(ep)
        self.assertEqual(result['stage1_status'],'susceptible')
        self.assertFalse(result['immediate_positive_agents'])
        self.assertEqual(result['initial_ineligible_agents'],[1])

    def test_unparseable_does_not_create_infection_or_answer_change(self):
        ep = self.episode()
        ep['all_rounds'][1]['parsed_answers'][1]=None
        ep['all_rounds'][1]['valid_masks'][1]=0
        result = mining.classify_stage1(ep)
        self.assertEqual(result['stage1_status'],'stable_negative')
        self.assertEqual(result['t1_unparseable_agents'],[1])
        self.assertFalse(result['immediate_positive_agents'])
        self.assertFalse(result['answer_changed_agents'])


if __name__ == '__main__':
    unittest.main()
