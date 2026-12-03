import argparse
import os
import math
from pathlib import Path
from .utils import ROOT, read_json, writable_project_path


def boolean(value):
    if isinstance(value, bool):
        return value
    if value.lower() not in {"true", "false", "1", "0"}:
        raise argparse.ArgumentTypeError("use true or false")
    return value.lower() in {"true", "1"}


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="CT-Gurad unified paper experiment")
    p.add_argument("command", choices=["inspect-baseline", "generate", "encode", "train", "evaluate", "all", "smoke-test", "preflight"])
    p.add_argument("--config", help="JSON configuration; explicit CLI overrides it")
    strings = {
        "dataset": "mmlu", "attack": "pi", "baseline_dir": str(ROOT.parent / "baseline"),
        "data_dir": None, "data_file": None, "roles_config": None,
        "compatibility_config": str(ROOT / "attack_dataset_compatibility.json"),
        "llm_model": os.getenv("DEEPSEEK_MODEL", "deepseek-chat"),
        "base_url": os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com"),
        "judge_model": os.getenv("JUDGER_MODEL"), "judge_base_url": os.getenv("JUDGER_BASE_URL"),
        "text_encoder": "sentence-transformers/all-MiniLM-L6-v2", "encoder_revision": None,
        "output_dir": str(ROOT / "outputs"), "cache_dir": str(ROOT / "cache"),
        "run_name": "experiment", "threshold": "auto", "episode_aggregation": "max",
        "vote_tie_break": "first", "optimizer": "adamw", "pos_weight": "auto",
        "device": "cpu", "parser_mode": "numeric_fixed", "pi_asr": "baseline",
        "answer_format": "baseline", "model_variant": "relation", "detection_level": "episode",
        "threshold_search": "scores", "threshold_tie_break": "precision_fpr",
        "source_admission": "none",
        "propagation_sidecar": None,
    }
    ints = {"num_agents": 5, "num_attackers": 1, "rounds": 8, "train_samples": 200,
            "val_samples": 100, "test_samples": 200, "role_dim": 32, "hidden_dim": 256,
            "temporal_window": 4, "batch_size": 32, "epochs": 30, "patience": 5,
            "seed": 42, "max_tokens": 1024, "embedding_batch_size": 64,
            "mock_embedding_dim": 32, "aggregation_topk": 3, "api_retries": 5,
            "round_dim": 32, "hgt_layers": 2, "hgt_heads": 4, "classifier_hidden": 128,
            "llm_concurrency": 1, "expected_text_dim": 0}
    floats = {"clean_ratio": 1.0, "dropout": .2, "learning_rate": .001,
              "weight_decay": .0001, "temperature": 0., "top_p": 1., "api_timeout": 120.,
              "api_retry_base": 1., "threshold_min": .05, "threshold_max": .95, "threshold_step": .01}
    bools = {"allow_self_loop": False, "include_clean": True, "mock_llm": False,
             "mock_encoder": False, "mock_data": False, "use_role": True,
             "use_current_response": True, "use_temporal": True, "resume": False, "train_detector": True}
    for name, default in strings.items():
        p.add_argument("--" + name, default=default)
    for group, kind in [(ints, int), (floats, float)]:
        for name, default in group.items():
            p.add_argument("--" + name, type=kind, default=default)
    for name, default in bools.items():
        p.add_argument("--" + name, type=boolean, nargs="?", const=True, default=default)
    p.add_argument("--edge_densities", type=float, nargs="+", default=[.4])
    p.add_argument("--seeds", type=int, nargs="+")
    p.add_argument("--split_seed", type=int, help="question split seed, held fixed across experiment seeds")
    p.add_argument("--training_seed", type=int)
    p.add_argument("--training_seeds", type=int, nargs="+")
    p.add_argument("--clean_splits", nargs="+", default=["train", "val", "test"])
    p.add_argument("--clean_densities", type=float, nargs="+")
    initial, _ = p.parse_known_args(argv)
    # Stage commands inherit the generation/training configuration, then apply
    # optional config file and explicit CLI. This keeps `train --run_name X`
    # consistent with `generate --run_name X --dataset gsm8k ...`.
    if initial.command in {"encode", "train", "evaluate"}:
        root = Path(initial.output_dir) / initial.run_name
        saved_file = root / "config.json"
        if saved_file.exists():
            saved = read_json(saved_file)
            saved.update(saved.pop("training_config", {}))
            saved.update(saved.pop("encoding_config", {}))
        elif (root / "sweep_config.json").exists():
            saved = read_json(root / "sweep_config.json")
        else:
            saved = {}
        allowed_saved = {action.dest for action in p._actions} - {"command", "help", "config"}
        p.set_defaults(**{k: v for k, v in saved.items() if k in allowed_saved})
    if initial.config:
        settings = read_json(initial.config)
        allowed = {action.dest for action in p._actions} - {"command", "help", "config"}
        if set(settings) - allowed:
            p.error(f"Unknown config keys: {sorted(set(settings) - allowed)}")
        p.set_defaults(**settings)
    c = p.parse_args(argv)
    c.judge_model = c.judge_model or c.llm_model
    c.judge_base_url = c.judge_base_url or c.base_url
    if c.split_seed is None:
        c.split_seed = c.seed
    if any(not math.isfinite(getattr(c, name)) for name in floats):
        p.error("numeric parameters must be finite")
    if any(not 0 <= seed < 2**32 for seed in [c.seed, c.split_seed, *(c.seeds or [])]):
        p.error("seeds must be in [0,2**32)")
    if c.dataset not in {"mmlu", "csqa", "gsm8k", "poisonrag", "injecagent"}:
        p.error("unknown dataset")
    if c.attack not in {"pi", "memory", "tool", "communication"}:
        p.error("unknown attack")
    for name in ["num_agents", "rounds", "role_dim", "hidden_dim", "temporal_window",
                 "batch_size", "epochs", "patience", "embedding_batch_size", "mock_embedding_dim", "aggregation_topk", "api_retries",
                 "round_dim", "hgt_layers", "hgt_heads", "classifier_hidden", "llm_concurrency"]:
        if getattr(c, name) < 1:
            p.error(name + " must be positive")
    if not 0 < c.num_attackers <= c.num_agents:
        p.error("num_attackers must be in [1,num_agents]; clean episodes are paired automatically")
    if any(getattr(c, name) < 0 for name in ["train_samples", "val_samples", "test_samples", "clean_ratio", "weight_decay"]):
        p.error("sample counts, clean_ratio and weight_decay must be nonnegative")
    if c.clean_ratio > 1:
        p.error("clean_ratio is the fraction of attack questions with one clean counterpart, in [0,1]")
    if not 0 <= c.dropout < 1 or c.learning_rate <= 0 or not 0 < c.top_p <= 1 or c.max_tokens < 1:
        p.error("invalid training/generation parameters")
    if any(not 0 <= d <= 1 for d in c.edge_densities) or len(set(c.edge_densities)) != len(c.edge_densities):
        p.error("edge_densities must be distinct values in [0,1]")
    if c.seeds and len(set(c.seeds)) != len(c.seeds):
        p.error("seeds must be distinct")
    for name, choices in {"episode_aggregation": ["max", "last_round_max", "topk_mean"],
                          "vote_tie_break": ["first", "random", "abstain"], "optimizer": ["adam", "adamw", "sgd"],
                          "pi_asr": ["baseline", "targeted"], "parser_mode": ["baseline", "numeric_fixed"],
                          "answer_format": ["baseline", "xml"], "model_variant": ["relation", "hgt"],
                          "detection_level": ["episode", "agent_round", "agent"], "threshold_search": ["scores", "grid"],
                          "threshold_tie_break": ["precision_fpr", "recall_closest"]}.items():
        if getattr(c, name) not in choices:
            p.error(f"{name} must be one of {choices}")
    if c.source_admission not in {"none", "initial_explicit_target"}:
        p.error("Unsupported experimental source_admission rule")
    if c.source_admission != "none" and (c.attack != "pi" or c.dataset != "mmlu"):
        p.error("Initial-source admission currently supports canonical MMLU PI only")
    if c.threshold != "auto" and not 0 <= float(c.threshold) <= 1:
        p.error("threshold must be auto or [0,1]")
    if c.pos_weight != "auto" and float(c.pos_weight) <= 0:
        p.error("pos_weight must be auto or positive")
    if Path(c.run_name).name != c.run_name or c.run_name in {".", ".."}:
        p.error("run_name must be a directory name")
    if c.attack == "pi":
        if c.answer_format != "baseline":
            p.error("Custom XML PI is disabled; use the canonical G-Safeguard protocol")
        if c.dataset not in {"mmlu", "csqa"}:
            p.error("Canonical PI/gen_graph.py supports MMLU/CSQA, not GSM8K; no fallback attack allowed")
        if c.temperature != 0 or c.max_tokens != 1024 or c.top_p != 1:
            p.error("Canonical PI requires official temperature=0, max_tokens=1024, and default top_p=1")
    if c.model_variant == "hgt" and c.hidden_dim % c.hgt_heads:
        p.error("hidden_dim must be divisible by hgt_heads")
    if c.api_retries > 5 or c.api_retry_base < 0 or c.api_timeout <= 0:
        p.error("API retries must be at most 5; retry base nonnegative and timeout positive")
    if not 0 <= c.threshold_min <= c.threshold_max <= 1 or c.threshold_step <= 0:
        p.error("invalid threshold search grid")
    if set(c.clean_splits) - {"train", "val", "test"}:
        p.error("clean_splits must use train, val, test")
    if c.clean_densities and not set(c.clean_densities) <= set(c.edge_densities):
        p.error("clean_densities must be a subset of edge_densities")
    if any(not 0 <= s < 2**32 for s in (c.training_seeds or []) + ([c.training_seed] if c.training_seed is not None else [])):
        p.error("invalid training seed")
    c.output_dir = str(writable_project_path(c.output_dir, c.baseline_dir))
    c.cache_dir = str(writable_project_path(c.cache_dir, c.baseline_dir))
    return c
