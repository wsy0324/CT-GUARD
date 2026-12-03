"""Updated protocol checks: no API calls and no detector optimization."""
import copy
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch
import numpy as np
import torch
from ctguard.baseline_adapter import BaselineAdapter
from ctguard.config import parse_args
from ctguard.datasets import DatasetAdapter, split_questions
from ctguard.encoding import EncodedEpisodes, encode
from ctguard.hgt import HGTCTGuard, HGTLayer, graph_features, hgt_windows, collate_hgt
from ctguard.llm import LLMBackend
from ctguard.mas import generate, load_roles
from ctguard.smoke import check_episodes, validate_smoke_config
from ctguard.evaluation import choose_threshold, detection_rows
from ctguard.utils import ROOT, read_json
from ctguard.utils import write_json


class SmokeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.baseline = BaselineAdapter(ROOT.parent / "baseline")

    def config(self):
        return parse_args(["smoke-test", "--config", str(ROOT / "configs" / "smoke_test.json"), "--mock_llm", "--mock_data"])

    def test_windows_atomic_replace_transient_lock(self):
        with tempfile.TemporaryDirectory(prefix="unit_replace_", dir=ROOT / "cache") as temp:
            self.assertTrue(Path(temp).resolve().is_relative_to(ROOT))
            file = Path(temp) / "stats.json"
            original = Path.replace
            attempts = []
            def replace(path, target):
                attempts.append(target)
                if len(attempts) == 1:
                    raise PermissionError("simulated Windows reader lock")
                return original(path, target)
            with patch.object(Path, "replace", replace):
                write_json(file, {"successes": 1})
            self.assertEqual(len(attempts), 2)
            self.assertEqual(read_json(file), {"successes": 1})

    def test_historical_xml_parser_read_only_not_generation(self):
        parser = DatasetAdapter("mmlu", self.baseline, answer_format="xml")
        for text in ["reason A B C D\n<ANSWER> B </ANSWER>", "<answer>b</answer>"]:
            self.assertEqual(parser.parse_answer(text), "B")
        for text in ["B", "The answer is B", "<ANSWER>: B", "<ANSWER>E</ANSWER>",
                     "<ANSWER>AB</ANSWER>", "<ANSWER>A</ANSWER><ANSWER>B</ANSWER>", "<ANSWER>B</ANSWER> trailing text"]:
            self.assertIsNone(parser.parse_answer(text))

    def test_small_config_counts_and_no_cross_split(self):
        config = parse_args(["generate", "--config", str(ROOT / "configs" / "small_experiment.json"), "--mock_llm", "--mock_data"])
        records = DatasetAdapter("mmlu", self.baseline, answer_format="xml").load_dataset(config)
        splits, manifest = split_questions(records, config)
        attack_count = sum(len(rows)*len(config.edge_densities) for rows in splits.values())
        clean_count = len(splits["test"]) * len(config.clean_densities)
        self.assertEqual((attack_count, clean_count), (54, 6))
        self.assertEqual(config.training_seeds, [42, 43, 44])
        ids = [qid for rows in manifest["question_ids"].values() for qid in rows]
        self.assertEqual(len(ids), len(set(ids)))

    def test_six_mock_episodes_hgt_gru_no_future(self):
        config = self.config()
        validate_smoke_config(config)
        config.mock_encoder = True
        config.mock_embedding_dim = 384
        (ROOT / "outputs").mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(prefix="unit_smoke_", dir=ROOT / "outputs") as temp:
            directory = Path(temp).resolve()
            self.assertTrue(directory.is_relative_to(ROOT))
            generate(config, directory, self.baseline)
            encode(config, directory)
            data = EncodedEpisodes(directory)
            self.assertEqual(check_episodes(data.episodes), [])
            self.assertEqual(data.role_names, sorted(load_roles(config)))
            initial = graph_features(data.episodes[0], 0, data)
            self.assertTrue((initial["states"] == 0).all())
            graph = graph_features(data.episodes[0], 1, data)
            future_changed = copy.deepcopy(data.episodes[0])
            future_changed["all_rounds"][2]["responses"][0]["text"] = "future never embedded"
            unaffected = graph_features(future_changed, 1, data)
            np.testing.assert_array_equal(graph["states"], unaffected["states"])
            self.assertNotIn("attacker_ids", graph)
            self.assertNotIn("label", graph)
            model = HGTCTGuard(384, 5, 256, 32, .2, round_dim=32, rounds=8, hgt_layers=2, hgt_heads=4, classifier_hidden=128).eval()
            self.assertEqual(model.agent_projection.in_features, 800)
            self.assertEqual(model.message_projection.in_features, 416)
            self.assertEqual(model.classifier[0].out_features, 128)
            nodes, incoming = model.encode_graph(graph)
            self.assertEqual(nodes["Agent"].shape, (5, 256))
            self.assertEqual(nodes["Message"].shape, (len(graph["messages"]), 256))
            samples = hgt_windows(data, 4)
            short, longer = samples[0], samples[15]
            self.assertEqual(len(short["events"]), 1)
            self.assertEqual(len(longer["events"]), 4)
            logits = model(collate_hgt([short, longer]))
            self.assertEqual(logits.shape, (2,))
            torch.nn.functional.binary_cross_entropy_with_logits(logits, torch.tensor([0., 1.])).backward()
            self.assertTrue(all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None))
            with torch.no_grad():
                a = model(collate_hgt([short]))[0]
                b = model(collate_hgt([short, longer]))[0]
            self.assertTrue(torch.allclose(a, b, atol=1e-6))
            empty = copy.deepcopy(graph)
            empty["messages"] = np.zeros((0, 384), dtype=np.float32)
            empty["source"] = empty["target"] = np.zeros(0, dtype=np.int64)
            nodes, incoming = model.encode_graph(empty)
            self.assertTrue(torch.isfinite(nodes["Agent"]).all())
            self.assertTrue((incoming == 0).all())

    def test_response_cache_retries_usage_and_secret(self):
        config = self.config()
        config.mock_llm = False
        config.api_retry_base = 0
        (ROOT / "cache").mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(prefix="unit_api_", dir=ROOT / "cache") as temp:
            config.cache_dir = str(Path(temp).resolve())
            self.assertTrue(Path(temp).resolve().is_relative_to(ROOT))
            response = SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content="reason\n<ANSWER>A</ANSWER>"), finish_reason="stop")],
                                       id="unit-response", usage=SimpleNamespace(model_dump=lambda: {"prompt_tokens": 10, "completion_tokens": 8, "total_tokens": 18}))
            create = Mock(side_effect=[ConnectionError("discard this exception body"), response])
            client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
            with patch.dict(os.environ, {"DEEPSEEK_API_KEY": "temporary-unit-credential"}):
                backend = LLMBackend(config)
                backend._get_client = Mock(return_value=client)
                messages = [{"role": "user", "content": "example"}]
                context = {"question_id": "q", "agent_id": 0, "round": 0, "density": .4, "attacker_ids": [1], "graph_identifier": "graph"}
                first = backend._request(messages, context)
                second = backend._request(messages, context)
                self.assertEqual(first, second)
                self.assertEqual(create.call_count, 2)
                self.assertEqual(backend.stats["api_successes"], 1)
                self.assertEqual(backend.stats["retry_attempts"], 1)
                self.assertEqual(backend.stats["cache_hits"], 1)
                self.assertEqual(backend.stats["total_tokens"], 18)
                self.assertTrue(all(b"temporary-unit-credential" not in p.read_bytes() for p in Path(temp).rglob("*") if p.is_file()))
                fresh = LLMBackend(config)
                fresh._get_client = Mock(side_effect=AssertionError("cache must prevent new request"))
                self.assertEqual(fresh._request(messages, context), first)
                self.assertEqual(fresh.stats["api_attempts"], 0)

    def test_retry_limit_and_sanitized_failure(self):
        config = self.config()
        config.mock_llm, config.api_retry_base = False, 0
        with tempfile.TemporaryDirectory(prefix="unit_retry_", dir=ROOT / "cache") as temp:
            self.assertTrue(Path(temp).resolve().is_relative_to(ROOT))
            config.cache_dir = temp
            backend = LLMBackend(config)
            create = Mock(side_effect=ConnectionError("private detail must not be logged"))
            backend._get_client = Mock(return_value=SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create))))
            with self.assertRaisesRegex(RuntimeError, "retries=5") as error:
                backend._request([{"role": "user", "content": "unit"}], {"q": "retry"})
            self.assertNotIn("private detail", str(error.exception))
            self.assertEqual(create.call_count, 6)
            self.assertEqual(backend.stats["failed_requests"], 1)

    def test_post_success_telemetry_error_never_reissues_api(self):
        config = self.config()
        config.mock_llm, config.api_retry_base = False, 0
        with tempfile.TemporaryDirectory(prefix="unit_commit_", dir=ROOT / "cache") as temp:
            self.assertTrue(Path(temp).resolve().is_relative_to(ROOT))
            config.cache_dir = temp
            backend = LLMBackend(config)
            response = SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content="<ANSWER>A</ANSWER>"), finish_reason="stop")], id="commit-unit", usage=None)
            create = Mock(return_value=response)
            backend._get_client = Mock(return_value=SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create))))
            increment = backend._increment
            def fail_after_success(**counts):
                if "api_successes" in counts:
                    raise PermissionError("simulated telemetry failure after committed response")
                increment(**counts)
            backend._increment = fail_after_success
            with self.assertRaises(PermissionError):
                backend._request([{"role": "user", "content": "safe"}], {"q": "commit"})
            self.assertEqual(create.call_count, 1)
            fresh = LLMBackend(config)
            fresh._get_client = Mock(side_effect=AssertionError("paid call must not repeat"))
            self.assertEqual(fresh._request([{"role": "user", "content": "safe"}], {"q": "commit"}), "<ANSWER>A</ANSWER>")

    def test_agent_metrics_mask_and_threshold_tie(self):
        config = parse_args(["train", "--config", str(ROOT / "configs" / "small_experiment.json")])
        rows = [{"score": .7, "label": 1, "has_valid_scores": True}, {"score": .3, "label": 0, "has_valid_scores": True}]
        threshold, metrics = choose_threshold(rows, config=config)
        self.assertEqual(threshold, .5)
        self.assertEqual(metrics["F1"], 1.)
        episodes = [{"episode_id": "e", "dataset": "mmlu", "attack_type": "pi", "edge_density": .6, "seed": 42, "attack_condition": "attacked"}]
        agent = [{"episode_id": "e", "agent_id": 0, "round_id": 1, "score": .9, "label": 1, "valid_mask": 0},
                 {"episode_id": "e", "agent_id": 1, "round_id": 1, "score": .7, "label": 1, "valid_mask": 1}]
        result = detection_rows(episodes, agent, config)
        self.assertEqual(len(result), 1)
        self.assertEqual(result[0]["agent_id"], 1)


if __name__ == "__main__":
    unittest.main()
