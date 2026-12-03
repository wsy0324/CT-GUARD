"""Single entry point for every scale and stage; no paid experiments on import."""
import copy
from pathlib import Path
import sys
import os

# Baseline remains strictly read-only even if future adapters import a module.
sys.dont_write_bytecode = True
_root = Path(__file__).resolve().parent
for _name, _subdir in {"HF_HOME": "huggingface", "HF_HUB_CACHE": "huggingface/hub", "HF_XET_CACHE": "huggingface/xet",
                      "TORCH_HOME": "torch", "SENTENCE_TRANSFORMERS_HOME": "sentence_transformers"}.items():
    os.environ[_name] = str(_root / "cache" / _subdir)

from ctguard.config import parse_args
from ctguard.baseline_adapter import BaselineAdapter
from ctguard.utils import read_json, write_json


def main(argv=None):
    config = parse_args(argv)
    baseline = BaselineAdapter(config.baseline_dir)
    if config.command in {"smoke-test", "preflight"}:
        from ctguard.smoke import preflight, smoke_test
        if config.command == "preflight":
            preflight(config, baseline)
        else:
            smoke_test(config, baseline)
        return
    if config.command == "inspect-baseline":
        import json
        report = baseline.report()
        directory = Path(config.output_dir) / config.run_name
        directory.mkdir(parents=True, exist_ok=True)
        write_json(directory / "baseline_reuse.json", report)
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return
    from ctguard.attacks import AttackAdapter
    AttackAdapter(config, baseline)  # validate compatibility before any work/API call
    root = Path(config.output_dir) / config.run_name
    seeds = config.seeds or [config.seed]
    if len(seeds) > 1:
        root.mkdir(parents=True, exist_ok=True)
        write_json(root / "sweep_config.json", vars(config))
    for seed in seeds:
        c = copy.copy(config)
        c.seed = seed
        directory = root / f"seed_{seed}" if len(seeds) > 1 else root
        if c.command in {"generate", "all"}:
            from ctguard.mas import generate
            generate(c, directory, baseline)
        if c.command in {"encode", "all"}:
            from ctguard.encoding import encode
            encode(c, directory)
        if c.command in {"train", "all"}:
            from ctguard.training import train
            if c.train_detector:
                for training_seed in c.training_seeds or [c.training_seed]:
                    tc = copy.copy(c)
                    tc.training_seed = training_seed
                    artifact = directory / f"detector_seed_{training_seed}" if training_seed is not None else directory
                    train(tc, directory, artifact)
        if c.command in {"evaluate", "all"}:
            from ctguard.training import evaluate
            if c.train_detector:
                for training_seed in c.training_seeds or [c.training_seed]:
                    artifact = directory / f"detector_seed_{training_seed}" if training_seed is not None else directory
                    evaluate(c, directory, artifact)
    if len(seeds) > 1 and config.command in {"evaluate", "all"}:
        from ctguard.evaluation import multi_seed_summary
        summaries = [row for seed in seeds for row in read_json(root / f"seed_{seed}" / "metrics.json")["groups"]]
        multi_seed_summary(root, summaries)


if __name__ == "__main__":
    try:
        main()
    except (ValueError, FileNotFoundError, FileExistsError) as error:
        raise SystemExit(f"Error: {error}") from error
