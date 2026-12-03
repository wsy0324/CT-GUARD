"""Agent--Message HGT branch requested in the updated experiment protocol.

Typed Q/K/V, per-relation/per-head K/V transforms and priors, destination
softmax and gated typed residual follow PyG HGTConv's published equations:
https://pytorch-geometric.readthedocs.io/en/latest/_modules/torch_geometric/nn/conv/hgt_conv.html
Pure PyTorch avoids importing/installing PyG/scatter extensions on Windows.
No relative-time edge encoding: explicit message round embeddings are used.
"""
import math
import numpy as np
import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence
from .model import mlp

NODE_TYPES = ("Agent", "Message")
EDGE_TYPES = (("Agent", "generate", "Message"), ("Message", "receive", "Agent"))


class HGTLayer(nn.Module):
    def __init__(self, hidden_dim, heads, dropout):
        super().__init__()
        if hidden_dim % heads:
            raise ValueError("hidden_dim must be divisible by heads")
        self.heads, self.head_dim = heads, hidden_dim // heads
        self.kqv = nn.ModuleDict({t: nn.Linear(hidden_dim, 3*hidden_dim) for t in NODE_TYPES})
        self.output = nn.ModuleDict({t: nn.Linear(hidden_dim, hidden_dim) for t in NODE_TYPES})
        self.skip = nn.ParameterDict({t: nn.Parameter(torch.ones(1)) for t in NODE_TYPES})
        self.relation_key = nn.ParameterDict()
        self.relation_value = nn.ParameterDict()
        self.prior = nn.ParameterDict()
        for _, relation, _ in EDGE_TYPES:
            self.relation_key[relation] = nn.Parameter(torch.empty(heads, self.head_dim, self.head_dim))
            self.relation_value[relation] = nn.Parameter(torch.empty(heads, self.head_dim, self.head_dim))
            for h in range(heads):
                nn.init.xavier_uniform_(self.relation_key[relation][h])
                nn.init.xavier_uniform_(self.relation_value[relation][h])
            self.prior[relation] = nn.Parameter(torch.ones(heads))
        self.dropout = nn.Dropout(dropout)

    def forward(self, nodes, edges):
        kqv = {t: tuple(v.reshape(-1, self.heads, self.head_dim) for v in self.kqv[t](nodes[t]).chunk(3, dim=-1)) for t in NODE_TYPES}
        sums = {t: torch.zeros_like(nodes[t]) for t in NODE_TYPES}
        touched = {t: torch.zeros(len(nodes[t]), dtype=torch.bool, device=nodes[t].device) for t in NODE_TYPES}
        # Both relations consume the same input snapshot for this HGT layer.
        for source_type, relation, target_type in EDGE_TYPES:
            source, target = edges[(source_type, relation, target_type)]
            if not source.numel():
                continue
            key = torch.einsum("ehd,hdf->ehf", kqv[source_type][0][source], self.relation_key[relation])
            value = torch.einsum("ehd,hdf->ehf", kqv[source_type][2][source], self.relation_value[relation])
            scores = (kqv[target_type][1][target] * key).sum(-1) * self.prior[relation] / math.sqrt(self.head_dim)
            for receiver in torch.unique(target):
                selected = target == receiver
                weights = torch.softmax(scores[selected], dim=0)
                sums[target_type][receiver] = (weights.unsqueeze(-1) * value[selected]).sum(0).reshape(-1)
                touched[target_type][receiver] = True
        result = {}
        for t in NODE_TYPES:
            update = self.dropout(self.output[t](torch.nn.functional.gelu(sums[t])))
            gate = self.skip[t].sigmoid()
            mixed = gate * update + (1-gate) * nodes[t]
            # Isolated nodes retain their state, rather than becoming None/NaN.
            result[t] = torch.where(touched[t].unsqueeze(-1), mixed, nodes[t])
        return result


def graph_features(episode, round_id, encoded):
    roles = np.asarray([encoded.role_ids[r] for r in episode["roles"]], dtype=np.int64)
    dim = encoded.metadata["text_dim"]
    states = np.zeros((episode["num_agents"], dim), dtype=np.float32) if round_id == 0 else np.stack([
        encoded.vector(r["text"]) for r in episode["all_rounds"][round_id-1]["responses"]])
    messages = episode["all_rounds"][round_id]["communications"]
    return {"roles": roles, "task": encoded.vector(episode["question"]), "states": states,
            "messages": np.stack([encoded.vector(m["delivered_message"]) for m in messages]) if messages else np.zeros((0, dim), dtype=np.float32),
            "source": np.asarray([m["sender"] for m in messages], dtype=np.int64),
            "target": np.asarray([m["receiver"] for m in messages], dtype=np.int64), "round_id": round_id}


def hgt_windows(encoded, window):
    result = []
    for episode in encoded.episodes:
        history = [[] for _ in episode["roles"]]
        for t, turn in enumerate(episode["all_rounds"][1:], 1):
            graph = graph_features(episode, t, encoded)
            for agent, response in enumerate(turn["responses"]):
                history[agent].append({"graph": graph, "agent": agent, "output": encoded.vector(response["text"])})
                label, valid = encoded.supervision(episode,t,agent)
                result.append({"events": list(history[agent][-window:]), "label": label,
                               "valid": valid, "episode_id": episode["episode_id"],
                               "split": episode["split"], "agent_id": agent, "round_id": t})
    return result


def collate_hgt(samples):
    return {"graphs": [s["events"] for s in samples], "lengths": torch.tensor([len(s["events"]) for s in samples]),
            "labels": torch.tensor([s["label"] for s in samples], dtype=torch.float32),
            "valid": torch.tensor([s["valid"] for s in samples], dtype=torch.bool), "metadata": samples}


class HGTCTGuard(nn.Module):
    def __init__(self, text_dim, num_roles, hidden_dim, role_dim, dropout, round_dim=32,
                 rounds=8, hgt_layers=2, hgt_heads=4, classifier_hidden=128,
                 use_role=True, use_current_response=True, use_temporal=True):
        super().__init__()
        self.use_role, self.use_current_response, self.use_temporal = use_role, use_current_response, use_temporal
        self.hidden_dim = hidden_dim
        self.roles = nn.Embedding(num_roles, role_dim)
        self.rounds_embedding = nn.Embedding(rounds+1, round_dim)
        self.agent_projection = nn.Linear(role_dim + 2*text_dim, hidden_dim)
        self.message_projection = nn.Linear(text_dim + round_dim, hidden_dim)
        self.hgt = nn.ModuleList([HGTLayer(hidden_dim, hgt_heads, dropout) for _ in range(hgt_layers)])
        self.relation = mlp(hidden_dim + 2*role_dim, hidden_dim, hidden_dim, dropout)
        self.output_projection = nn.Linear(text_dim, hidden_dim)
        self.event = mlp(3*hidden_dim, hidden_dim, hidden_dim, dropout)
        self.temporal = nn.GRU(hidden_dim, hidden_dim, num_layers=1, batch_first=True)
        self.classifier = mlp(hidden_dim, 1, classifier_hidden, dropout)

    def encode_graph(self, graph):
        device = self.agent_projection.weight.device
        tensor = lambda value, dtype: torch.as_tensor(value, dtype=dtype, device=device)
        role_ids = tensor(graph["roles"], torch.long)
        role = self.roles(role_ids)
        if not self.use_role:
            role = torch.zeros_like(role)
        task = tensor(graph["task"], torch.float32).unsqueeze(0).expand(len(role), -1)
        state = tensor(graph["states"], torch.float32)
        message = tensor(graph["messages"], torch.float32)
        rounds = torch.full((len(message),), graph["round_id"], dtype=torch.long, device=device)
        nodes = {"Agent": self.agent_projection(torch.cat([role, task, state], dim=-1)),
                 "Message": self.message_projection(torch.cat([message, self.rounds_embedding(rounds)], dim=-1))}
        source, target = tensor(graph["source"], torch.long), tensor(graph["target"], torch.long)
        message_ids = torch.arange(len(message), device=device)
        edges = {EDGE_TYPES[0]: torch.stack([source, message_ids]), EDGE_TYPES[1]: torch.stack([message_ids, target])}
        for layer in self.hgt:
            nodes = layer(nodes, edges)
        q = self.relation(torch.cat([role[source], nodes["Message"], role[target]], dim=-1))
        pooled = []
        for agent in range(len(role)):
            selected = q[target == agent]
            pooled.append(selected.max(dim=0).values if len(selected) else nodes["Agent"].new_zeros(self.hidden_dim))
        return nodes, torch.stack(pooled)

    def forward(self, batch):
        graph_cache, event_cache = {}, {}
        sequences = []
        for events in batch["graphs"]:
            sequence = []
            for event in events:
                graph_key, agent = id(event["graph"]), event["agent"]
                if graph_key not in graph_cache:
                    graph_cache[graph_key] = self.encode_graph(event["graph"])
                key = graph_key, agent
                if key not in event_cache:
                    nodes, pooled = graph_cache[graph_key]
                    output = torch.as_tensor(event["output"], dtype=torch.float32, device=nodes["Agent"].device)
                    out = self.output_projection(output) if self.use_current_response else torch.zeros_like(pooled[agent])
                    event_cache[key] = self.event(torch.cat([nodes["Agent"][agent], pooled[agent], out]))
                sequence.append(event_cache[key])
            sequences.append(torch.stack(sequence))
        padded = nn.utils.rnn.pad_sequence(sequences, batch_first=True)
        if self.use_temporal:
            packed = pack_padded_sequence(padded, batch["lengths"].cpu(), batch_first=True, enforce_sorted=False)
            _, hidden = self.temporal(packed)
            evolution = hidden[0]
        else:
            indices = (batch["lengths"]-1).to(padded.device)
            evolution = padded[torch.arange(len(sequences), device=padded.device), indices]
        return self.classifier(evolution).squeeze(-1)
