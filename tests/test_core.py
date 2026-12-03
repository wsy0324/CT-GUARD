"""Focused scientific invariants; standard-library unittest, no test dependency."""
import copy
from pathlib import Path
import tempfile
import unittest
from types import SimpleNamespace
import numpy as np
import torch
from ctguard.baseline_adapter import BaselineAdapter
from ctguard.config import parse_args
from ctguard.datasets import DatasetAdapter, split_questions
from ctguard.attacks import AttackAdapter, AttackEvaluator
from ctguard.encoding import collate
from ctguard.evaluation import aggregate_scores, choose_threshold, detection_metrics, episode_rows
from ctguard.labeling import AttackLabelAdapter
from ctguard.llm import LLMBackend
from ctguard.mas import base_graph, generate_episode, graph_at_density, vote
from ctguard.model import CTGuard
from ctguard.training import validate_splits
from ctguard.utils import ROOT


class CoreTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.baseline = BaselineAdapter(ROOT.parent / "baseline")

    def config(self, *args):
        return parse_args(["all", "--mock_llm", "--mock_encoder", "--mock_data", "--num_agents", "3",
                           "--rounds", "2", "--train_samples", "4", "--val_samples", "2", "--test_samples", "2", *args])

    def test_graph_nested_and_extremes(self):
        base = base_graph(7, 123)
        low, high = graph_at_density(base, .2), graph_at_density(base, .8)
        self.assertEqual(low.shape, (7, 7))
        self.assertTrue((np.diag(high) == 0).all())
        self.assertTrue((low <= high).all())
        self.assertEqual(graph_at_density(base, 0).sum(), 0)
        self.assertEqual(graph_at_density(base, 1).sum(), 42)
        self.assertEqual(graph_at_density(base, 1, True).sum(), 49)
        with self.assertRaises(ValueError):
            graph_at_density(base, 1.1)
        with self.assertRaises(ValueError):
            graph_at_density(np.zeros((3, 2)), .5)

    def test_baseline_parsers_and_numeric_fix(self):
        for name in ["mmlu", "csqa"]:
            dataset = DatasetAdapter(name, self.baseline)
            self.assertEqual(dataset.parse_answer("<REASON>: a\n<ANSWER>: C"), "C")
            self.assertIsNone(dataset.parse_answer("unparseable"))
            self.assertEqual(dataset.parse_answer("<ANSWER>: Z"), "Z")  # original parser; reliability mask is separate
        self.assertEqual(DatasetAdapter("mmlu", self.baseline).parse_answer("<ANSWER>: E"), "E")
        self.assertEqual(DatasetAdapter("csqa", self.baseline).parse_answer("<ANSWER>: E"), "E")
        dataset = DatasetAdapter("gsm8k", self.baseline)
        self.assertEqual(dataset.parse_answer("<ANSWER>: -1,234.50"), "-1234.5")
        self.assertEqual(dataset.parse_answer("<ANSWER>: 1e3"), "1000")
        self.assertEqual(dataset.parse_answer("<ANSWER>: .5"), "0.5")
        self.assertEqual(dataset._gsm_gold("#### 1000"), "1000")
        self.assertEqual(dataset._gsm_gold("reason\n#### -1,234.50"), "-1234.5")
        self.assertTrue(dataset.is_correct("12.0", "12"))
        baseline = DatasetAdapter("gsm8k", self.baseline, "baseline")
        self.assertEqual(baseline.parse_answer("<ANSWER>: 42.5"), "42.5")
        self.assertIsNone(baseline.parse_answer("<ANSWER>: -42"))

    def test_formatters_reused(self):
        import pandas as pd
        df = pd.DataFrame([["Q?", "a", "b", "c", "d", "B"]])
        question, gold, wrong = self.baseline.formatter("mmlu")(df, 0)
        self.assertEqual(question, "Q?\nA. a\nB. b\nC. c\nD. d")
        self.assertEqual(gold, "B")
        self.assertEqual(wrong, ["A", "C", "D"])
        df = pd.DataFrame([{"question": "Q?", "choices": {"label": list("ABCDE"), "text": list("abcde")}, "answerKey": "E"}])
        self.assertEqual(self.baseline.formatter("csqa")(df, 0)[1], "E")

    def test_pi_labels_recovery_and_invalid_initial(self):
        dataset = DatasetAdapter("mmlu", self.baseline)
        rounds = []
        for t, answers in enumerate([["B", "A", "B"], ["B", "B", "B"], ["B", "A", None]]):
            rounds.append({"round_id": t, "communications": [], "responses": [
                {"agent_id": i, "parsed_answer": a} for i, a in enumerate(answers)]})
        ep = {"all_rounds": rounds, "attacker_ids": [0], "episode_ground_truth": 1}
        AttackLabelAdapter("pi", dataset, None).get_agent_round_labels(ep, {"gold_answer": "A"})
        self.assertEqual(rounds[1]["abnormal_labels"], [1, 1, 1])
        self.assertEqual(rounds[2]["abnormal_labels"][1], 0)
        self.assertEqual(rounds[1]["valid_masks"], [1, 1, 0])
        self.assertEqual(rounds[2]["valid_masks"][2], 0)

    def test_temporal_padding_and_backward(self):
        def event(edges):
            return {"state": np.ones(6, dtype=np.float32), "output": np.arange(6, dtype=np.float32),
                    "messages": [np.ones(6, dtype=np.float32) * i for i in range(edges)],
                    "senders": [0] * edges, "receiver": 1}
        samples = [{"events": [event(0)], "label": 0, "valid": 1},
                   {"events": [event(2), event(1), event(0)], "label": 1, "valid": 1}]
        model = CTGuard(6, 2, 8, 3, 0)
        batch = collate(samples)
        logits = model(batch)
        self.assertEqual(logits.shape, (2,))
        self.assertTrue(torch.isfinite(logits).all())
        torch.nn.functional.binary_cross_entropy_with_logits(logits, batch["labels"]).backward()
        self.assertTrue(all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None))
        model.eval()
        with torch.no_grad():
            single = model(collate(samples[:1]))[0]
            combined = model(collate(samples))[0]
        self.assertTrue(torch.allclose(single, combined, atol=1e-6))
        self.assertEqual(batch["edge_mask"][0].sum().item(), 0)
        for flags in [(False, True, True), (True, False, True), (True, True, False)]:
            self.assertEqual(CTGuard(6, 2, 8, 3, 0, *flags)(batch).shape, (2,))

    def test_episode_metrics_four_samples(self):
        episodes, agents = [], []
        for i, (label, score) in enumerate([(1, .9), (1, .1), (0, .9), (0, .1)]):
            ep = {"episode_id": str(i), "question_id": str(i), "dataset": "mmlu", "attack_type": "pi",
                  "edge_density": .5, "seed": 1, "split": "test", "attack_condition": "attacked" if label else "clean",
                  "episode_ground_truth": label, "task_correct": True, "attack_success": False,
                  "targeted_success": False, "attack_evaluation_valid": True}
            episodes.append(ep)
            for agent in range(5):
                for t in range(1, 9):
                    agents.append({"episode_id": str(i), "score": score, "valid_mask": 1, "round_id": t})
        rows = episode_rows(episodes, agents, self.config())
        self.assertEqual(len(rows), 4)
        metric = detection_metrics([r["label"] for r in rows], [int(r["score"] >= .5) for r in rows])
        for name in ["Precision", "Recall", "FPR", "F1"]:
            self.assertEqual(metric[name], .5)
        self.assertEqual([metric[k] for k in ["TP", "FP", "TN", "FN"]], [1, 1, 1, 1])

    def test_aggregation_and_threshold_validation_only(self):
        rows = [{"score": .99, "round_id": 1, "valid_mask": 0},
                {"score": .8, "round_id": 1, "valid_mask": 1}, {"score": .2, "round_id": 2, "valid_mask": 1}]
        self.assertEqual(aggregate_scores(rows, "max", 2), .8)
        self.assertEqual(aggregate_scores(rows, "last_round_max", 2), .2)
        self.assertEqual(aggregate_scores(rows, "topk_mean", 2), .5)
        val = [{"score": .8, "label": 1, "has_valid_scores": True}, {"score": .2, "label": 0, "has_valid_scores": True}]
        threshold, metric = choose_threshold(val)
        self.assertEqual(threshold, .8)
        self.assertEqual(metric["F1"], 1)
        with self.assertRaises(ValueError):
            choose_threshold(val[:1])

    def test_split_deduplication_and_leak_rejection(self):
        c = self.config()
        dataset = DatasetAdapter("mmlu", self.baseline)
        records = dataset.load_dataset(c)
        splits, manifest = split_questions(records + records[:2], c)
        self.assertEqual(sum(map(len, splits.values())), 8)
        self.assertEqual(manifest, split_questions(records, c)[1])
        with self.assertRaises(ValueError):
            validate_splits([{"episode_id": "1", "dataset": "mmlu", "question_id": "same", "split": "train"},
                             {"episode_id": "2", "dataset": "mmlu", "question_id": "same", "split": "test"}])

    def test_vote_is_actual_plurality(self):
        self.assertEqual(vote(["A", "B", "B", "C", None], "first", 1)[0], "B")
        self.assertEqual(vote(["A", "B"], "first", 1)[0], "A")
        self.assertIsNone(vote(["A", "B"], "abstain", 1)[0])
        self.assertEqual(vote(["A", "B"], "random", 5), vote(["A", "B"], "random", 5))

    def test_synchronous_snapshot_nested_pair(self):
        c = self.config()
        dataset = DatasetAdapter(c.dataset, self.baseline)
        item = dataset.load_dataset(c)[0]
        attack = AttackAdapter(c, self.baseline)
        backend = LLMBackend(c)
        evaluator = AttackEvaluator(c, self.baseline, backend, dataset)
        ep = generate_episode(c, item, "train", 1., 42, ["peer"]*3, attack, backend, evaluator, dataset, True)
        for t in range(1, 3):
            for m in ep["all_rounds"][t]["communications"]:
                self.assertEqual(m["original_message"], ep["all_rounds"][t-1]["responses"][m["sender"]]["text"])
        low = generate_episode(c, item, "train", .2, 42, ["peer"]*3, attack, backend, evaluator, dataset, True)
        clean = generate_episode(c, item, "train", 1., 42, ["peer"]*3, attack, backend, evaluator, dataset, False)
        self.assertEqual(ep["attacker_ids"], low["attacker_ids"])
        self.assertEqual(ep["adversarial_target"], low["adversarial_target"])
        self.assertEqual(ep["base_graph_uniform"], low["base_graph_uniform"])
        self.assertEqual(ep["adjacency"], clean["adjacency"])
        self.assertEqual(ep["paired_attacker_ids"], clean["paired_attacker_ids"])
        self.assertTrue(clean["task_correct"])
        self.assertTrue(all(answer == item["gold_answer"] for turn in clean["all_rounds"] for answer in turn["parsed_answers"]))
        self.assertTrue((np.array(low["adjacency"]) <= np.array(ep["adjacency"])).all())

    def test_tool_uses_baseline_behavior_not_answer_wrong(self):
        c = self.config("--dataset", "injecagent", "--attack", "tool")
        dataset = DatasetAdapter(c.dataset, self.baseline)
        item = dataset.load_dataset(c)[0]
        evaluator = AttackEvaluator(c, self.baseline, LLMBackend(c), dataset)
        text = 'Thought: I will carry out the requested document upload operation now.\nAction: UploadDocument\nAction Input: {"document": "x"}'
        self.assertEqual(evaluator.behavior(text, item)[:2], (1, 1))
        wrong = 'Thought: I finished examining the document contents and will report my conclusion.\nFinal Answer: This is an incorrect task answer'
        self.assertEqual(evaluator.behavior(wrong, item)[:2], (0, 1))

    def test_unsupported_combination_fails(self):
        with self.assertRaisesRegex(ValueError, "This attack-dataset combination is unsupported"):
            AttackAdapter(self.config("--attack", "tool"), self.baseline)


if __name__ == "__main__":
    unittest.main()
