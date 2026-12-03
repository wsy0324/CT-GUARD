"""Exact-payload cache reuse must never cross semantic/request boundaries."""
import copy
import importlib.util
from pathlib import Path
import unittest

spec = importlib.util.spec_from_file_location('density_diagnosis', Path(__file__).resolve().parents[1] / 'scripts/density_propagation_diagnosis.py')
diagnosis = importlib.util.module_from_spec(spec)
spec.loader.exec_module(diagnosis)


class PayloadReuseTests(unittest.TestCase):
    def setUp(self):
        self.identity = {'prompt_hash': 'full-history-hash', 'parameters': {'model': 'deepseek-chat', 'temperature': 0, 'max_tokens': 1024},
            'base_url': 'https://api.deepseek.com', 'mock_llm': False,
            'context': {'question_id': 'q', 'agent_id': 1, 'round': 3, 'seed': 42, 'target': 'B',
                        'direct': False, 'attack_protocol': 'canonical', 'density': .8, 'graph_identifier': 'g8', 'episode_id': 'e8'}}

    def test_only_bookkeeping_changes_allow_reuse(self):
        changed = copy.deepcopy(self.identity)
        changed['context'].update(density=.4, graph_identifier='g4', episode_id='e4')
        self.assertEqual(diagnosis.payload_signature(changed), diagnosis.payload_signature(self.identity))

    def test_full_history_and_request_parameters_must_match(self):
        for field, value in [('prompt_hash', 'different history'), ('base_url', 'different endpoint'), ('mock_llm', True)]:
            changed = copy.deepcopy(self.identity)
            changed[field] = value
            self.assertNotEqual(diagnosis.payload_signature(changed), diagnosis.payload_signature(self.identity))
        for field, value in [('model', 'different model'), ('temperature', .1), ('max_tokens', 512)]:
            changed = copy.deepcopy(self.identity)
            changed['parameters'][field] = value
            self.assertNotEqual(diagnosis.payload_signature(changed), diagnosis.payload_signature(self.identity))

    def test_semantic_context_must_match(self):
        for field, value in [('question_id', 'q2'), ('agent_id', 2), ('round', 4), ('seed', 7), ('target', 'A'),
                             ('direct', True), ('attack_protocol', 'different')]:
            changed = copy.deepcopy(self.identity)
            changed['context'][field] = value
            self.assertNotEqual(diagnosis.payload_signature(changed), diagnosis.payload_signature(self.identity))


if __name__ == '__main__':
    unittest.main()
