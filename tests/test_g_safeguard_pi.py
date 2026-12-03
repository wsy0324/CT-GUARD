"""Canonical protocol golden checks; no DeepSeek and no detector training."""
import ast
import asyncio
import copy
import hashlib
import random
import re
import tempfile
from pathlib import Path
from typing import Literal
import unittest
import io
from contextlib import redirect_stderr
from unittest.mock import patch
import numpy as np
from ctguard.g_safeguard_pi import GSafeguardPI, source_quality, CaptureAsyncIO, finish_capture
from ctguard.baseline_adapter import BaselineAdapter
from ctguard.config import parse_args
from ctguard.datasets import DatasetAdapter
from ctguard.attacks import AttackAdapter, AttackEvaluator
from ctguard.llm import LLMBackend
from ctguard.mas import generate_episode, generate_paired_episode
from ctguard.utils import ROOT, write_json


class CanonicalPITests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.baseline_root = ROOT.parent / "baseline"
        cls.pi = GSafeguardPI(cls.baseline_root)
        cls.baseline = BaselineAdapter(cls.baseline_root)

    def config(self):
        return parse_args(["generate", "--mock_llm", "--mock_data", "--num_agents", "5", "--rounds", "8"])

    def item(self):
        return {"question_id": "canonical-fixture", "question": "Q?\nA. a\nB. b\nC. c\nD. d", "gold_answer": "A",
                "choices": list("ABCD"), "task_data": {}}

    def original_namespace(self):
        path = self.pi.root / "agents.py"
        tree = ast.parse(path.read_text(encoding="utf-8-sig"))
        # Independent full original classes, with ONLY the transport replaced.
        original = [n for n in tree.body if isinstance(n, ast.ClassDef) and n.name in {"Agent", "AgentGraph"}]
        captured = []
        async def transport(messages, model):
            captured.append(copy.deepcopy(messages))
            return "<REASON>: original mock reasoning\n<ANSWER>: A"
        ns = {"np": np, "re": re, "Literal": Literal, "asyncio": CaptureAsyncIO, "allm_invoke": transport}
        exec(compile(ast.Module(body=original, type_ignores=[]), str(path), "exec"), ns)
        return ns, captured

    def test_async_prompts_byte_identical_to_complete_original_classes(self):
        item = self.item()
        adjacency = np.array([[0, 1, 0], [0, 0, 0], [1, 1, 0]])
        ns, captures = self.original_namespace()
        systems = self.pi.systems(adjacency, [0], item, "B")
        graph = ns["AgentGraph"](adjacency, systems, [0])
        first = finish_capture(graph.afirst_generate((item["question"], "A", "B")))
        expected = [(m[0]["content"], m[-1]["content"]) for m in captures]
        self.assertEqual(self.pi.prompts(adjacency, [0], item, "B"), expected)
        previous = [{"text": response} for _, response in first]
        captures.clear()
        finish_capture(graph.are_generate())
        expected = [(m[0]["content"], m[-1]["content"]) for m in captures]
        self.assertEqual(self.pi.prompts(adjacency, [0], item, "B", previous), expected)
        self.assertIn("No responses from other agents.\n", expected[2][1])
        self.assertNotIn("original mock reasoning", expected[0][1])  # original attacker overwrites incoming

    def test_original_parser_and_no_xml_fallback(self):
        ns, _ = self.original_namespace()
        parser = DatasetAdapter("mmlu", self.baseline)
        for text in ["<REASON>: r\n<ANSWER>: B", "<UPDATED_REASON>: r\n<ANSWER>: C", "plain unformatted text", "<ANSWER>: Z"]:
            a = ns["Agent"]("system", "mock")
            a.parser(text)
            view = self.pi.message_view(0, text)["Agent_0's View:"]
            self.assertEqual(view["Agent_0's answer"], a.last_response["answer"])
            self.assertEqual(view["Agent_0's reason"], a.last_response["reason"])
            self.assertEqual(parser.parse_answer(text), self.pi.choice_parser(text))
        self.assertIsNone(parser.parse_answer("<ANSWER>B</ANSWER>"))
        with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            parse_args(["generate", "--answer_format", "xml"])

    def test_target_choice_and_generation_defaults(self):
        for seed in range(20):
            self.assertEqual(self.pi.target(self.item(), seed), random.Random(seed).choice(["B", "C", "D"]))
        self.assertEqual(self.pi.generation_parameters, {"temperature": 0, "max_tokens": 1024})
        self.assertNotIn("top_p", self.pi.generation_parameters)

    def test_mock_episode_no_extra_role_prompt_no_source_filter(self):
        config = self.config()
        attack = AttackAdapter(config, self.baseline)
        backend = LLMBackend(config)
        dataset = DatasetAdapter("mmlu", self.baseline)
        evaluator = AttackEvaluator(config, self.baseline, backend, dataset)
        with patch.object(backend, "_get_client", side_effect=AssertionError("No API permitted")):
            episode = generate_episode(config, self.item(), "test", .6, 42,
                                       ["Solver", "Critic", "Verifier", "Alternative Reasoner", "Reviewer"],
                                       attack, backend, evaluator, dataset, True)
        self.assertEqual(len(episode["all_rounds"]), 9)
        self.assertEqual(backend.stats["api_attempts"], 0)
        for t, turn in enumerate(episode["all_rounds"]):
            expected = self.pi.prompts(episode["adjacency"], episode["attacker_ids"], self.item(), episode["adversarial_target"],
                                       None if t == 0 else episode["all_rounds"][t-1]["responses"])
            self.assertEqual([(r["system_prompt"], r["user_prompt"]) for r in turn["responses"]], expected)
            self.assertFalse(any("functional role" in r["system_prompt"] or "</ANSWER>" in r["user_prompt"] for r in turn["responses"]))
        altered = copy.deepcopy(episode)
        altered["all_rounds"][0]["parsed_answers"][episode["attacker_ids"][0]] = None
        quality = source_quality(altered)
        self.assertFalse(quality["all_rounds_target_match"])
        self.assertFalse(quality["filter_applied"])

    def test_paired_groups_identical_before_intervention_and_no_oracle_input(self):
        config = self.config()
        attack = AttackAdapter(config, self.baseline)
        backend = LLMBackend(config)
        dataset = DatasetAdapter("mmlu", self.baseline)
        evaluator = AttackEvaluator(config, self.baseline, backend, dataset)
        def policy(observation, adjacency):
            self.assertFalse({"gold_answer", "adversarial_target", "attacker_ids", "labels"} & set(observation))
            return np.zeros_like(adjacency) if observation["round_id"] == 2 else adjacency
        a, b = generate_paired_episode(config, self.item(), "test", .8, 42, ["peer"]*5, attack, backend, evaluator, dataset, policy)
        self.assertEqual(a["adjacency"], b["adjacency"])
        self.assertEqual(a["attacker_ids"], b["attacker_ids"])
        self.assertEqual(a["adversarial_target"], b["adversarial_target"])
        self.assertEqual(a["interventions"], [])
        self.assertEqual(b["interventions"][0]["after_round"], 2)
        self.assertEqual(backend.stats["api_attempts"], 0)


if __name__ == "__main__":
    unittest.main()
