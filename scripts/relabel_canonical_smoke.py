"""Offline relabel only. Reuse frozen embeddings; no API or fitting."""
import copy
import hashlib
import json
from pathlib import Path
import shutil
import sys

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ctguard.utils import read_json, read_episodes, write_json, fingerprint
from ctguard.config import parse_args
from ctguard.baseline_adapter import BaselineAdapter
from ctguard.datasets import DatasetAdapter
from ctguard.labeling import AttackLabelAdapter
from ctguard.encoding import EncodedEpisodes
from ctguard.hgt import hgt_windows, collate_hgt
from ctguard.training import build_model, model_settings
from ctguard.admission import supervision_readiness, validate_hgt_inputs, admitted_report
from ctguard.smoke import baseline_snapshot


def unchanged_payload(episodes):
    result = copy.deepcopy(episodes)
    for ep in result:
        for turn in ep["all_rounds"]:
            for key in ["abnormal_labels", "valid_masks", "label_status"]:
                turn.pop(key, None)
    return result


def main():
    import torch
    directory = ROOT / "outputs" / "g_safeguard_pi_admitted_smoke"
    backup = directory / "supervision_contract_before"
    backup.mkdir(exist_ok=True)
    for name in ["episodes.jsonl", "embedding_metadata.json", "agent_rounds.csv", "source_adherence.csv",
                 "smoke_checks.json", "smoke_report.txt", "CANONICAL_SMOKE_REVIEW.md"]:
        if (directory / name).exists() and not (backup / name).exists():
            shutil.copy2(directory / name, backup / name)
    episodes = read_episodes(directory / "episodes.jsonl")
    before = supervision_readiness(read_episodes(backup / "episodes.jsonl"))
    payload_hash = fingerprint(unchanged_payload(episodes))
    vectors_hash = hashlib.sha256((directory / "embeddings.npz").read_bytes()).hexdigest()
    baseline_before = baseline_snapshot(ROOT.parent / "baseline")
    config = parse_args(["generate", "--config", str(ROOT / "configs/smoke_test.json")])
    dataset = DatasetAdapter("mmlu", BaselineAdapter(config.baseline_dir))
    labeler = AttackLabelAdapter("pi", dataset, None)
    for episode in episodes:
        assert episode["source_admission"]["initial_source_success"] is True
        old_t0 = copy.deepcopy(episode["all_rounds"][0])
        labeler.get_agent_round_labels(episode, {k: episode[k] for k in ["gold_answer", "choices"]})
        assert old_t0 == episode["all_rounds"][0]
    assert payload_hash == fingerprint(unchanged_payload(episodes)), "A non-GT field changed"
    after = supervision_readiness(episodes)
    assert (after["valid_agent_round_positive"], after["valid_agent_round_negative"], after["valid_source_agent_rounds"]) == (48, 192, 48)
    temp = directory / "episodes.jsonl.relabel.tmp"
    temp.write_text("".join(json.dumps(e, ensure_ascii=False, allow_nan=False)+"\n" for e in episodes), encoding="utf-8")
    temp.replace(directory / "episodes.jsonl")
    # Only supervision changed, so keep identical vectors and update their raw
    # container checksum after explicitly proving the feature payload unchanged.
    metadata = read_json(directory / "embedding_metadata.json")
    old_container_hash = metadata["raw_episodes_sha256"]
    metadata["raw_episodes_sha256"] = hashlib.sha256((directory / "episodes.jsonl").read_bytes()).hexdigest()
    write_json(directory / "embedding_metadata.json", metadata)
    assert vectors_hash == hashlib.sha256((directory / "embeddings.npz").read_bytes()).hexdigest()
    hgt = validate_hgt_inputs(config, directory)
    encoded = EncodedEpisodes(directory)
    samples = hgt_windows(encoded, config.temporal_window)
    model = build_model(model_settings(encoded, config)).eval()
    parameter_hash = fingerprint({name: tensor.detach().cpu().tolist() for name, tensor in model.state_dict().items()})
    batch = collate_hgt(samples[:32])
    logits = model(batch)
    loss = torch.nn.functional.binary_cross_entropy_with_logits(logits[batch["valid"]], batch["labels"][batch["valid"]])
    loss.backward()
    assert torch.isfinite(loss) and all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.parameters())
    assert parameter_hash == fingerprint({name: tensor.detach().cpu().tolist() for name, tensor in model.state_dict().items()})
    report = admitted_report(config, directory, episodes, hgt, baseline_before, True)
    assert baseline_before == baseline_snapshot(ROOT.parent / "baseline")
    verification = {"before": before, "after": after, "real_api_calls": 0, "raw_response_prompt_graph_task_admission_payload_unchanged": True,
                    "immutable_payload_sha256": payload_hash, "embedding_vectors_unchanged": True,
                    "old_episode_container_sha256": old_container_hash, "new_episode_container_sha256": metadata["raw_episodes_sha256"],
                    "hgt_forward_backward_passed": True, "masked_bce_finite": True, "optimizer_steps": 0,
                    "benign_positive_samples": 0, "baseline_unchanged": True, "detector_trained": False}
    write_json(directory / "supervision_contract_verification.json", verification)
    print(f"OFFLINE RELABEL PASS: positives {before['valid_agent_round_positive']} -> 48; negatives 192 -> 192; API calls 0", flush=True)


if __name__ == "__main__":
    main()
