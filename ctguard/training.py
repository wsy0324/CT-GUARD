import importlib.metadata
from pathlib import Path
import torch
from torch.utils.data import DataLoader
from .encoding import EncodedEpisodes, collate
from .evaluation import choose_threshold, episode_rows, save_evaluation
from .model import CTGuard
from .hgt import HGTCTGuard, hgt_windows, collate_hgt
from .evaluation import detection_rows
from .utils import fingerprint, read_json, seed_everything, write_csv, write_json


def to_device(batch, device):
    return {key: value.to(device) if isinstance(value, torch.Tensor) else value for key, value in batch.items()}


def predict(model, samples, config):
    loader = DataLoader(samples, batch_size=config.batch_size, collate_fn=collate_hgt if isinstance(model, HGTCTGuard) else collate, shuffle=False)
    model.eval()
    result = []
    with torch.no_grad():
        for batch in loader:
            scores = model(to_device(batch, config.device)).sigmoid().cpu().tolist()
            for sample, score in zip(batch["metadata"], scores):
                result.append({"episode_id": sample["episode_id"], "agent_id": sample["agent_id"],
                               "round_id": sample["round_id"], "score": score, "label": sample["label"],
                               "valid_mask": int(sample["valid"]), "split": sample["split"]})
    return result


def model_settings(data, config):
    settings = {"text_dim": data.metadata["text_dim"], "num_roles": len(data.role_names),
            "hidden_dim": config.hidden_dim, "role_dim": config.role_dim, "dropout": config.dropout,
            "use_role": config.use_role, "use_current_response": config.use_current_response, "use_temporal": config.use_temporal,
            "model_variant": config.model_variant}
    if config.model_variant == "hgt":
        settings.update(round_dim=config.round_dim, rounds=config.rounds, hgt_layers=config.hgt_layers,
                        hgt_heads=config.hgt_heads, classifier_hidden=config.classifier_hidden)
    return settings


def build_model(settings):
    settings = settings.copy()
    variant = settings.pop("model_variant", "relation")
    return (HGTCTGuard if variant == "hgt" else CTGuard)(**settings)


def temporal_samples(data, config):
    return hgt_windows(data, config.temporal_window) if config.model_variant == "hgt" else data.windows(config.temporal_window)


def dataset_signature(data):
    return fingerprint({"raw": data.metadata["raw_episodes_sha256"], "encoder": data.metadata["name"],
                        "vectors": data.metadata["vectors_sha256"],
                        "revision": data.metadata["resolved_revision"], "roles": data.role_names,
                        "dimension": data.metadata["text_dim"], "test_double": data.metadata["test_double"],
                        "supervision": data.supervision_index.signature})


def validate_splits(episodes):
    owners = {}
    ids = set()
    for ep in episodes:
        if ep["episode_id"] in ids:
            raise ValueError("Duplicate episode ID")
        ids.add(ep["episode_id"])
        if ep["split"] not in {"train", "val", "test"}:
            raise ValueError("Unknown split")
        qid = ep["dataset"], ep["question_id"]
        if qid in owners and owners[qid] != ep["split"]:
            raise ValueError("Question-level train/val/test leakage detected")
        owners[qid] = ep["split"]


def train(config, directory, artifact_directory=None):
    data_directory = Path(directory)
    directory = Path(artifact_directory) if artifact_directory else data_directory
    directory.mkdir(parents=True, exist_ok=True)
    seed_everything(config.training_seed if config.training_seed is not None else config.seed)
    data = EncodedEpisodes(data_directory,getattr(config,'propagation_sidecar',None))
    validate_splits(data.episodes)
    samples = temporal_samples(data, config)
    training = [s for s in samples if s["split"] == "train"]
    from .supervision_loader import assert_training_supervision
    assert_training_supervision(data,training)
    validation = [s for s in samples if s["split"] == "val"]
    val_episodes = [ep for ep in data.episodes if ep["split"] == "val"]
    if not training or not validation:
        raise ValueError("Nonempty train and validation data required")
    if config.detection_level == "episode" and {ep["episode_ground_truth"] for ep in val_episodes} != {0, 1}:
        raise ValueError("Validation needs clean and attack episodes for threshold/F1 selection")
    valid_labels = [s["label"] for s in training if s["valid"]]
    if not valid_labels:
        raise ValueError("No valid training labels")
    positive, negative = sum(valid_labels), len(valid_labels)-sum(valid_labels)
    if config.pos_weight == "auto":
        if not positive or not negative:
            raise ValueError("pos_weight auto requires both valid positive and negative train labels")
        weight = negative / positive
    else:
        weight = float(config.pos_weight)
    settings = model_settings(data, config)
    model = build_model(settings).to(config.device)
    optimizers = {"adam": torch.optim.Adam, "adamw": torch.optim.AdamW, "sgd": torch.optim.SGD}
    optimizer = optimizers[config.optimizer](model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay)
    criterion = torch.nn.BCEWithLogitsLoss(pos_weight=torch.tensor(weight, device=config.device), reduction="none")
    loader = DataLoader(training, batch_size=config.batch_size, shuffle=True,
                        collate_fn=collate_hgt if config.model_variant == "hgt" else collate,
                        generator=torch.Generator().manual_seed(config.training_seed if config.training_seed is not None else config.seed))
    history, best_f1, stale = [], -1., 0
    saved_config = read_json(data_directory / "config.json")
    saved_config["training_config"] = vars(config)
    write_json(directory / "config.json", saved_config)
    packages = {}
    for package in ["torch", "numpy", "pandas", "openai", "sentence-transformers"]:
        try:
            packages[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            packages[package] = None
    write_json(directory / "environment.json", {"packages": packages, "torch_cuda": torch.version.cuda,
               "device": config.device, "note": "API provider responses may be nondeterministic despite local seeding"})
    for epoch in range(1, config.epochs + 1):
        model.train()
        total_loss, valid_count = 0., 0
        for batch in loader:
            batch = to_device(batch, config.device)
            mask = batch["valid"]
            if not mask.any():
                continue
            optimizer.zero_grad(set_to_none=True)
            logits = model(batch)
            # Invalid labels never contribute to loss; denominator is valid samples.
            losses = criterion(logits[mask], batch["labels"][mask])
            loss = losses.mean()
            loss.backward()
            optimizer.step()
            total_loss += losses.detach().sum().item()
            valid_count += int(mask.sum().item())
        val_agent = predict(model, validation, config)
        val_rows = detection_rows(val_episodes, val_agent, config)
        threshold, metrics = choose_threshold(val_rows, config.threshold, config=config)
        history.append({"epoch": epoch, "train_loss": total_loss / valid_count, "validation_unit": config.detection_level,
                        "validation_F1": metrics["F1"], "validation_Precision": metrics["Precision"],
                        "validation_Recall": metrics["Recall"], "validation_FPR": metrics["FPR"], "threshold": threshold})
        write_csv(directory / "train_history.csv", history)
        print(f"Epoch {epoch}: loss={total_loss/valid_count:.5f}, val {config.detection_level} F1={metrics['F1']:.4f}, threshold={threshold:.6f}", flush=True)
        if metrics["F1"] > best_f1:
            best_f1, stale = metrics["F1"], 0
            checkpoint = {"state_dict": model.state_dict(), "model_settings": settings, "role_names": data.role_names,
                          "dataset_signature": dataset_signature(data), "epoch": epoch, "validation_F1": best_f1,
                          "threshold": threshold, "temporal_window": config.temporal_window,
                          "episode_aggregation": config.episode_aggregation, "aggregation_topk": config.aggregation_topk,
                          "pos_weight": weight, "train_positive": positive, "train_negative": negative,
                          "detection_level": config.detection_level}
            temp = directory / "best_model.pt.tmp"
            torch.save(checkpoint, temp)
            temp.replace(directory / "best_model.pt")
            write_json(directory / "best_threshold.json", {"threshold": threshold, "selection_split": "val",
                       "selection_metric": config.detection_level + " F1", "validation_metrics": metrics, "epoch": epoch,
                       "tie_rule": config.threshold_tie_break,
                       "episode_aggregation": config.episode_aggregation, "aggregation_topk": config.aggregation_topk,
                       "dataset_signature": dataset_signature(data)})
        else:
            stale += 1
        if stale >= config.patience:
            break


def evaluate(config, directory, artifact_directory=None):
    data_directory = Path(directory)
    directory = Path(artifact_directory) if artifact_directory else data_directory
    data = EncodedEpisodes(data_directory,getattr(config,'propagation_sidecar',None))
    validate_splits(data.episodes)
    checkpoint = torch.load(directory / "best_model.pt", map_location=config.device, weights_only=True)
    if checkpoint["dataset_signature"] != dataset_signature(data):
        raise ValueError("Checkpoint and encoded episodes differ; re-train after changing data/encoder")
    # Evaluate with the checkpoint's temporal/aggregation choices, never tune on test.
    for key in ["temporal_window", "episode_aggregation", "aggregation_topk", "detection_level"]:
        if key not in checkpoint:
            continue
        if getattr(config, key) != checkpoint[key]:
            raise ValueError(f"{key} differs from best checkpoint; test-time aggregation/window changes require validation re-selection")
    threshold_record = read_json(directory / "best_threshold.json")
    if threshold_record["threshold"] != checkpoint["threshold"] or threshold_record["epoch"] != checkpoint["epoch"]:
        raise ValueError("Threshold record does not match checkpoint")
    if config.threshold != "auto" and float(config.threshold) != checkpoint["threshold"]:
        raise ValueError("Test threshold must match best validation checkpoint; choose a new threshold on validation during train")
    model = build_model(checkpoint["model_settings"]).to(config.device)
    model.load_state_dict(checkpoint["state_dict"])
    samples = [s for s in temporal_samples(data, config) if s["split"] == "test"]
    episodes = [ep for ep in data.episodes if ep["split"] == "test"]
    if not episodes:
        raise ValueError("Nonempty test split required")
    rows = save_evaluation(directory, episodes, predict(model, samples, config), config, checkpoint["threshold"])
    print(f"Evaluated {len(rows)} test episodes using fixed validation threshold {checkpoint['threshold']:.6f}", flush=True)
