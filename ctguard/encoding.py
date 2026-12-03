import hashlib
from pathlib import Path
import numpy as np
from .utils import fingerprint, read_episodes, read_json, write_json


class HashEncoder:
    """Explicit offline test double, never reported as SentenceTransformer."""
    def __init__(self, dimension):
        self.dimension = dimension

    def get_sentence_embedding_dimension(self):
        return self.dimension

    def encode(self, texts, **kwargs):
        import re
        result = []
        for text in texts:
            vector = np.zeros(self.dimension, dtype=np.float32)
            for word in re.findall(r"\w+|[^\s\w]", text.lower()):
                digest = hashlib.sha256(word.encode()).digest()
                vector[int.from_bytes(digest[:4], "little") % self.dimension] += 1 if digest[4] % 2 else -1
            vector /= max(float(np.linalg.norm(vector)), 1.)
            result.append(vector)
        return np.asarray(result, dtype=np.float32)


def episode_texts(episodes):
    texts = set()
    for episode in episodes:
        texts.add(episode["question"])
        for turn in episode["all_rounds"]:
            texts.update(r["text"] for r in turn["responses"])
            texts.update(m["delivered_message"] for m in turn["communications"])
    return sorted(texts)


def encode(config, directory):
    directory = Path(directory)
    episodes = read_episodes(directory / "episodes.jsonl")
    if not episodes:
        raise ValueError("No episodes to encode")
    raw_hash = hashlib.sha256((directory / "episodes.jsonl").read_bytes()).hexdigest()
    texts = episode_texts(episodes)
    identity = {"name": config.text_encoder, "revision": config.encoder_revision, "mock_encoder": config.mock_encoder,
                "mock_dimension": config.mock_embedding_dim if config.mock_encoder else None, "normalize_embeddings": False}
    cache_dir = Path(config.cache_dir) / "embeddings" / fingerprint(identity)[:24]
    cache_dir.mkdir(parents=True, exist_ok=True)
    if config.mock_encoder:
        encoder = HashEncoder(config.mock_embedding_dim)
        resolved = "hash-test-double"
    else:
        from sentence_transformers import SentenceTransformer
        encoder = SentenceTransformer(config.text_encoder, revision=config.encoder_revision, device=config.device,
                                      cache_folder=str(Path(config.cache_dir) / "sentence_transformers"))
        encoder.eval()
        for param in encoder.parameters():
            param.requires_grad_(False)
        assert all(not p.requires_grad for p in encoder.parameters()), "Text encoder must be frozen"
        # Record the resolved hub commit when available for reproducibility.
        first = encoder._first_module()
        resolved = getattr(getattr(getattr(first, "auto_model", None), "config", None), "_commit_hash", None)
    dimension = encoder.get_sentence_embedding_dimension()
    if config.expected_text_dim and dimension != config.expected_text_dim:
        raise ValueError(f"Encoder dimension {dimension} differs from required {config.expected_text_dim}")
    # Identity cache includes resolved revision, preventing stale embeddings when
    # an unpinned remote model changes between invocations.
    cache_dir = cache_dir / (resolved or "local-model")
    cache_dir.mkdir(parents=True, exist_ok=True)
    if resolved is None and not config.mock_encoder:
        local = Path(config.text_encoder)
        if local.is_dir():
            identity["local_files"] = {str(p.relative_to(local)): hashlib.sha256(p.read_bytes()).hexdigest()
                                       for p in sorted(local.rglob("*")) if p.is_file()}
            cache_dir = cache_dir / fingerprint(identity)[:24]
            cache_dir.mkdir(parents=True, exist_ok=True)
    keys = [hashlib.sha256(text.encode()).hexdigest() for text in texts]
    missing = [(text, key) for text, key in zip(texts, keys) if not (cache_dir / (key + ".npy")).exists()]
    for start in range(0, len(missing), config.embedding_batch_size):
        part = missing[start:start+config.embedding_batch_size]
        embeddings = encoder.encode([t for t, _ in part], batch_size=config.embedding_batch_size,
                                    convert_to_numpy=True, normalize_embeddings=False, show_progress_bar=False)
        for (_, key), vector in zip(part, embeddings):
            temp = cache_dir / (key + ".npy.tmp")
            with temp.open("wb") as stream:
                np.save(stream, np.asarray(vector, dtype=np.float32))
            temp.replace(cache_dir / (key + ".npy"))
    vectors = np.stack([np.load(cache_dir / (key + ".npy"), allow_pickle=False) for key in keys])
    if vectors.shape != (len(texts), dimension) or not np.isfinite(vectors).all():
        raise ValueError("Embedding cache has incompatible/nonfinite vectors")
    temp = directory / "embeddings.npz.tmp"
    with temp.open("wb") as stream:
        np.savez_compressed(stream, vectors=vectors)
    temp.replace(directory / "embeddings.npz")
    metadata = {**identity, "resolved_revision": resolved, "text_dim": dimension, "frozen": True,
                "raw_episodes_sha256": raw_hash, "texts": texts, "text_sha256": keys,
                "vectors_sha256": hashlib.sha256(vectors.tobytes()).hexdigest(),
                "texts_encoded_this_invocation": len(missing), "cached_texts_reused": len(texts)-len(missing),
                "cache_directory": str(cache_dir), "test_double": config.mock_encoder}
    write_json(directory / "embedding_metadata.json", metadata)
    saved = read_json(directory / "config.json")
    saved["encoding_config"] = {k: getattr(config, k) for k in ["text_encoder", "encoder_revision", "mock_encoder",
                               "mock_embedding_dim", "embedding_batch_size", "cache_dir"]}
    saved.update(saved["encoding_config"])
    write_json(directory / "config.json", saved)
    print(f"Encoded {len(texts)} unique texts; dimension={dimension}; test_double={config.mock_encoder}", flush=True)


class EncodedEpisodes:
    """Detector features contain only response/message embeddings and functional roles."""
    def __init__(self, directory, propagation_sidecar=None):
        self.directory = Path(directory)
        self.episodes = read_episodes(self.directory / "episodes.jsonl")
        self.metadata = read_json(self.directory / "embedding_metadata.json")
        digest = hashlib.sha256((self.directory / "episodes.jsonl").read_bytes()).hexdigest()
        if digest != self.metadata["raw_episodes_sha256"]:
            raise ValueError("Raw episodes changed; run encode again")
        self.vectors = np.load(self.directory / "embeddings.npz", allow_pickle=False)["vectors"]
        if (self.vectors.shape != (len(self.metadata["texts"]), self.metadata["text_dim"]) or
                hashlib.sha256(self.vectors.tobytes()).hexdigest() != self.metadata["vectors_sha256"]):
            raise ValueError("Embedding artifact is corrupted or inconsistent; encode again")
        self.index = {text: i for i, text in enumerate(self.metadata["texts"])}
        self.role_names = sorted({role for ep in self.episodes for role in ep["roles"]})
        self.role_ids = {role: i for i, role in enumerate(self.role_names)}
        from .supervision_loader import PropagationSidecarIndex
        self.supervision_index = PropagationSidecarIndex(self.episodes,self.directory,propagation_sidecar)

    def supervision(self, episode, round_id, agent):
        return self.supervision_index.target(episode,round_id,agent)

    def vector(self, text):
        return self.vectors[self.index[text]]

    def windows(self, window):
        """One sample per (episode, agent, communication round); t=0 is state only."""
        result = []
        for ep in self.episodes:
            history = [[] for _ in ep["roles"]]
            for t, turn in enumerate(ep["all_rounds"][1:], 1):
                for agent, current in enumerate(turn["responses"]):
                    incoming = [m for m in turn["communications"] if m["receiver"] == agent]
                    event = {"state": self.vector(ep["all_rounds"][t-1]["responses"][agent]["text"]),
                             "output": self.vector(current["text"]),
                             "messages": [self.vector(m["delivered_message"]) for m in incoming],
                             "senders": [self.role_ids[ep["roles"][m["sender"]]] for m in incoming],
                             "receiver": self.role_ids[ep["roles"][agent]], "has_incoming_message": bool(incoming)}
                    history[agent].append(event)
                    label, valid = self.supervision(ep,t,agent)
                    result.append({"events": list(history[agent][-window:]), "label": label,
                                   "valid": valid, "episode_id": ep["episode_id"],
                                   "split": ep["split"], "agent_id": agent, "round_id": t})
        return result


def collate(samples):
    import torch
    batch = len(samples)
    length = max(len(s["events"]) for s in samples)
    dim = len(samples[0]["events"][0]["state"])
    edges = max(1, max(len(e["messages"]) for s in samples for e in s["events"]))
    state = torch.zeros(batch, length, dim)
    output = torch.zeros_like(state)
    messages = torch.zeros(batch, length, edges, dim)
    senders = torch.zeros(batch, length, edges, dtype=torch.long)
    receivers = torch.zeros(batch, length, dtype=torch.long)
    edge_mask = torch.zeros(batch, length, edges, dtype=torch.bool)
    lengths = torch.tensor([len(s["events"]) for s in samples], dtype=torch.long)
    for b, sample in enumerate(samples):
        for t, event in enumerate(sample["events"]):
            state[b, t] = torch.from_numpy(event["state"])
            output[b, t] = torch.from_numpy(event["output"])
            receivers[b, t] = event["receiver"]
            count = len(event["messages"])
            if count:
                messages[b, t, :count] = torch.from_numpy(np.stack(event["messages"]))
                senders[b, t, :count] = torch.tensor(event["senders"])
                edge_mask[b, t, :count] = True
    return {"state": state, "output": output, "messages": messages, "senders": senders,
            "receivers": receivers, "edge_mask": edge_mask, "lengths": lengths,
            "labels": torch.tensor([s["label"] for s in samples], dtype=torch.float32),
            "valid": torch.tensor([s["valid"] for s in samples], dtype=torch.bool), "metadata": samples}
