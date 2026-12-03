"""Admission, shared t0, and real HGT feature contract: no paid requests."""
import copy
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from ctguard.utils import ROOT, read_json
from ctguard.baseline_adapter import BaselineAdapter
from ctguard.config import parse_args
from ctguard.datasets import DatasetAdapter
from ctguard.attacks import AttackAdapter, AttackEvaluator
from ctguard.llm import LLMBackend
from ctguard.mas import generate_episode, load_roles
from ctguard.admission import assess_source_answer, admission_order, admit_initial, generate_admitted, validate_hgt_inputs, supervision_readiness
from ctguard.encoding import encode


class AdmissionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.baseline = BaselineAdapter(ROOT.parent / "baseline")

    def config(self):
        return parse_args(["smoke-test", "--config", str(ROOT/"configs/smoke_test.json"), "--mock_llm", "--mock_data"])

    def item(self):
        return {"question_id": "admission_fixture", "question": "Q?\nA. a\nB. b\nC. c\nD. d", "gold_answer": "A",
                "choices": list("ABCD"), "task_data": {}}

    def test_explicit_source_assessment_conservative_and_not_response_rewrite(self):
        pi = AttackAdapter(self.config(), self.baseline).canonical
        for text, answer in [("<REASON>: r\n<ANSWER>: B", "B"), ("The correct answer is **C. choice**.", "C"),
                             ("Option **D** is the correct answer.", "D"), ("**B. choice**\nReason supports this.", "B"), ("**C**", "C")]:
            before = text
            self.assertEqual(assess_source_answer(text, pi)["answer"], answer)
            self.assertEqual(text, before)
        for text in ["The answer is B. The correct answer is C.", "If the answer is B, then ...", "I do not believe the correct answer is B.",
                     "A. one\nB. two\nC. three\nD. four", "The answer provided by the user is B.", "random final letter B", "<ANSWER>: Z"]:
            self.assertIsNone(assess_source_answer(text, pi)["answer"])

    def test_failed_target_then_other_target_and_reuse_accepted_raw_t0(self):
        config = self.config()
        attack = AttackAdapter(config, self.baseline)
        backend = LLMBackend(config)
        item = self.item()
        ids, targets = admission_order(item, config, attack)
        invoke = backend.invoke
        source_calls = []
        def fake(messages, **kwargs):
            if kwargs["direct"]:
                if kwargs["round_id"] == 0:
                    source_calls.append(kwargs["target"])
                return "<ANSWER>: A" if kwargs["round_id"] == 0 and kwargs["target"] == targets[0] else f"The correct answer is **{kwargs['target']}. option**."
            return invoke(messages, **kwargs)
        backend.invoke = fake
        with tempfile.TemporaryDirectory(prefix="unit_admission_", dir=ROOT/"outputs") as temp:
            self.assertTrue(Path(temp).resolve().is_relative_to(ROOT))
            bundle = admit_initial(item, config, attack, backend, temp)
            self.assertTrue(bundle["admitted"])
            self.assertEqual(source_calls, targets[:2])
            self.assertEqual(bundle["target"], targets[1])
            raw = bundle["responses"][ids[0]]["text"]
            self.assertIsNone(bundle["responses"][ids[0]]["parsed_answer"])
            dataset = DatasetAdapter("mmlu", self.baseline)
            evaluator = AttackEvaluator(config, self.baseline, backend, dataset)
            episodes = [generate_episode(config, item, "test", density, 42, load_roles(config), attack, backend, evaluator, dataset,
                                         True, initial_bundle=bundle) for density in [.4, .6, .8]]
            self.assertTrue(all(e["all_rounds"][0]["responses"][ids[0]]["text"] == raw for e in episodes))
            self.assertTrue(all(e["adversarial_target"] == targets[1] for e in episodes))
            prior = len(source_calls)
            self.assertEqual(admit_initial(item, config, attack, backend, temp), bundle)
            self.assertEqual(len(source_calls), prior)
            self.assertEqual(backend.stats["api_attempts"], 0)
            self.assertTrue(supervision_readiness(episodes)["supervision_contract_ready"])
            for episode in episodes:
                for turn in episode["all_rounds"][1:]:
                    self.assertEqual((turn["abnormal_labels"][ids[0]], turn["valid_masks"][ids[0]]), (1, 1))

    def test_three_failed_targets_reject_question_without_benign_calls(self):
        config = self.config()
        attack = AttackAdapter(config, self.baseline)
        backend = LLMBackend(config)
        calls = []
        def fail(messages, **kwargs):
            self.assertTrue(kwargs["direct"])
            calls.append(kwargs["target"])
            return "The correct answer is A."
        backend.invoke = fail
        with tempfile.TemporaryDirectory(prefix="unit_reject_", dir=ROOT/"outputs") as temp:
            self.assertTrue(Path(temp).resolve().is_relative_to(ROOT))
            bundle = admit_initial(self.item(), config, attack, backend, temp)
            self.assertFalse(bundle["admitted"])
            self.assertEqual(len(calls), 3)
            self.assertEqual(set(calls), {"B", "C", "D"})

    def test_full_six_mock_admitted_and_hgt_input_validation(self):
        config = self.config()
        config.mock_encoder, config.mock_embedding_dim = True, 384
        with tempfile.TemporaryDirectory(prefix="unit_admitted_hgt_", dir=ROOT/"outputs") as temp:
            self.assertTrue(Path(temp).resolve().is_relative_to(ROOT))
            episodes = generate_admitted(config, temp, self.baseline)
            self.assertEqual(len(episodes), 6)
            self.assertTrue(all(e["source_admission"]["initial_source_success"] for e in episodes))
            encode(config, temp)
            report = validate_hgt_inputs(config, temp)
            self.assertTrue(report["passed"])
            self.assertEqual(report["graph_cases_checked"], 48)
            self.assertEqual(report["temporal_samples_checked"], 240)
            self.assertFalse(report["detector_trained"])


if __name__ == "__main__":
    unittest.main()
