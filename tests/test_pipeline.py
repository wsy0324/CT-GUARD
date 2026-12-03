"""Offline integration: all supported attack adapters, same entry point/stages."""
import hashlib
from pathlib import Path
import unittest
from run import main
from ctguard.utils import ROOT, read_episodes, read_json


class PipelineTests(unittest.TestCase):
    def test_stage_configuration_inheritance(self):
        digest = hashlib.sha256(b"".join(p.read_bytes() for p in sorted((ROOT / "ctguard").glob("*.py")))).hexdigest()[:10]
        name = f"test_{digest}_staged_csqa"
        main(["generate", "--dataset", "csqa", "--mock_llm", "--mock_data", "--train_samples", "3",
              "--val_samples", "2", "--test_samples", "2", "--num_agents", "3", "--rounds", "2",
              "--run_name", name, "--resume"])
        main(["encode", "--run_name", name, "--mock_encoder"])
        main(["train", "--run_name", name, "--epochs", "1", "--hidden_dim", "12", "--role_dim", "3", "--threshold", "0.5"])
        main(["evaluate", "--run_name", name])
        directory = ROOT / "outputs" / name
        saved = read_json(directory / "config.json")
        self.assertEqual(saved["training_config"]["dataset"], "csqa")
        self.assertTrue(saved["training_config"]["mock_encoder"])
        self.assertEqual(read_json(directory / "best_threshold.json")["threshold"], .5)
        self.assertEqual(read_json(directory / "metrics.json")["overall"]["num_samples"], 4)

    def test_supported_pipelines_and_reproducibility(self):
        # Reusable output names use --resume; generator changes correctly refuse
        # stale mixed data. Use a source digest as the namespace for test outputs.
        digest = hashlib.sha256(b"".join(p.read_bytes() for p in sorted((ROOT / "ctguard").glob("*.py")))).hexdigest()[:10]
        common = ["--mock_llm", "--mock_encoder", "--mock_data", "--train_samples", "3", "--val_samples", "2",
                  "--test_samples", "2", "--num_agents", "3", "--rounds", "2", "--edge_densities", "0", ".6", "1",
                  "--epochs", "1", "--batch_size", "32", "--hidden_dim", "12", "--role_dim", "3", "--resume"]
        baseline = ROOT.parent / "baseline"
        before = {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in baseline.rglob("*.py")}
        for dataset, attack in [("mmlu", "pi"), ("csqa", "pi"),
                                ("mmlu", "communication"), ("poisonrag", "memory"), ("injecagent", "tool")]:
            name = f"test_{digest}_{dataset}_{attack}"
            with self.subTest(dataset=dataset, attack=attack):
                main(["all", *common, "--dataset", dataset, "--attack", attack, "--run_name", name])
                directory = ROOT / "outputs" / name
                required = ["config.json", "baseline_reuse.json", "split_manifest.json", "episodes.jsonl",
                            "embedding_metadata.json", "train_history.csv", "best_model.pt", "best_threshold.json",
                            "agent_round_predictions.csv", "episode_predictions.csv", "metrics.json", "summary.csv"]
                self.assertTrue(all((directory / file).exists() for file in required))
                episodes = read_episodes(directory / "episodes.jsonl")
                self.assertEqual(len(episodes), 42)
                self.assertEqual(read_json(directory / "metrics.json")["overall"]["num_samples"], 12)
                self.assertEqual(read_json(directory / "generation_status.json")["real_api_calls"], 0)
                old = (directory / "episodes.jsonl").read_bytes()
                main(["generate", *common, "--dataset", dataset, "--attack", attack, "--run_name", name])
                self.assertEqual(old, (directory / "episodes.jsonl").read_bytes())
                # evaluate inherits all generation/training choices by run_name.
                main(["evaluate", "--run_name", name])
                if attack == "communication":
                    self.assertTrue(any(m["original_message"] != m["delivered_message"]
                                        for ep in episodes for turn in ep["all_rounds"] for m in turn["communications"]))
        name = f"test_{digest}_multi_seed"
        main(["all", *common, "--seeds", "7", "9", "--run_name", name])
        directory = ROOT / "outputs" / name
        self.assertEqual(read_json(directory / "seed_7" / "split_manifest.json"),
                         read_json(directory / "seed_9" / "split_manifest.json"))
        self.assertTrue((directory / "seed_statistics.csv").exists())
        main(["evaluate", "--run_name", name])
        after = {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in baseline.rglob("*.py")}
        self.assertEqual(before, after)

    def test_real_sentence_transformer_interface_offline(self):
        # A local SentenceTransformer BoW model exercises the REAL library and
        # dynamic dimension/cache without downloading MiniLM or calling an API.
        from sentence_transformers import SentenceTransformer, models
        local = ROOT / "outputs" / "test_sentence_transformer_model"
        local.mkdir(parents=True, exist_ok=True)
        if not (local / "modules.json").exists():
            SentenceTransformer(modules=[models.BoW(["answer", "reason", "verify", "task", "recommendation", "a", "b", "c", "d", "i", "adopt"])]).save(str(local))
        digest = hashlib.sha256(b"".join(p.read_bytes() for p in sorted((ROOT / "ctguard").glob("*.py")))).hexdigest()[:10]
        name = f"test_{digest}_real_st"
        main(["all", "--mock_llm", "--mock_data", "--text_encoder", str(local), "--train_samples", "3",
              "--val_samples", "2", "--test_samples", "2", "--num_agents", "3", "--rounds", "2",
              "--epochs", "1", "--hidden_dim", "12", "--role_dim", "3", "--run_name", name, "--resume"])
        metadata = read_json(ROOT / "outputs" / name / "embedding_metadata.json")
        self.assertFalse(metadata["test_double"])
        self.assertEqual(metadata["text_dim"], 11)


if __name__ == "__main__":
    unittest.main()
