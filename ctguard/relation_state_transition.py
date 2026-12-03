"""Causal relation-conditioned state-transition ablation models.

At detection round t, features use only the agent's response at t, its response
at t-1, and messages actually delivered as input at t.  No supervision metadata
or attacker identity is accepted by this module.
"""
import math
import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence
from .hgt import HGTLayer, EDGE_TYPES
from .model import mlp


class RelationStateTransitionCTGuard(nn.Module):
    def __init__(self, text_dim, num_roles, hidden_dim, role_dim, dropout,
                 round_dim=32, rounds=8, hgt_layers=2, hgt_heads=4,
                 classifier_hidden=128, use_state_delta=True):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.use_state_delta = bool(use_state_delta)
        self.roles = nn.Embedding(num_roles, role_dim)
        self.rounds_embedding = nn.Embedding(rounds + 1, round_dim)
        self.agent_projection = nn.Linear(role_dim + 2 * text_dim, hidden_dim)
        self.message_projection = nn.Linear(text_dim + round_dim, hidden_dim)
        self.hgt = nn.ModuleList([HGTLayer(hidden_dim, hgt_heads, dropout) for _ in range(hgt_layers)])
        self.relation = mlp(hidden_dim + 2 * role_dim, hidden_dim, hidden_dim, dropout)
        self.output_projection = nn.Linear(text_dim, hidden_dim)

        # Message attention is conditioned on the just-observed own response.
        self.condition_query = nn.Linear(text_dim, hidden_dim)
        self.condition_key = nn.Linear(hidden_dim, hidden_dim)
        self.condition_value = nn.Linear(hidden_dim, hidden_dim)
        self.condition_gate = mlp(3 * hidden_dim, hidden_dim, hidden_dim, dropout)
        self.relation_fusion = mlp(3 * hidden_dim, hidden_dim, hidden_dim, dropout)

        if self.use_state_delta:
            self.delta_projection = nn.Linear(text_dim, hidden_dim)
            self.delta_relation = mlp(3 * hidden_dim, hidden_dim, hidden_dim, dropout)
            self.delta_gate = mlp(3 * hidden_dim, hidden_dim, hidden_dim, dropout)
            event_inputs = 4 * hidden_dim
        else:
            event_inputs = 3 * hidden_dim
        self.event = mlp(event_inputs, hidden_dim, hidden_dim, dropout)
        self.temporal = nn.GRU(hidden_dim, hidden_dim, num_layers=1, batch_first=True)
        self.classifier = mlp(hidden_dim, 1, classifier_hidden, dropout)

    def encode_graph(self, graph):
        device = self.agent_projection.weight.device
        tensor = lambda value, dtype: torch.as_tensor(value, dtype=dtype, device=device)
        role_ids = tensor(graph["roles"], torch.long)
        role = self.roles(role_ids)
        task = tensor(graph["task"], torch.float32).unsqueeze(0).expand(len(role), -1)
        previous = tensor(graph["states"], torch.float32)
        message = tensor(graph["messages"], torch.float32)
        rounds = torch.full((len(message),), graph["round_id"], dtype=torch.long, device=device)
        nodes = {
            "Agent": self.agent_projection(torch.cat([role, task, previous], dim=-1)),
            "Message": self.message_projection(torch.cat([message, self.rounds_embedding(rounds)], dim=-1)),
        }
        sender, target = tensor(graph["source"], torch.long), tensor(graph["target"], torch.long)
        message_ids = torch.arange(len(message), device=device)
        edges = {
            EDGE_TYPES[0]: torch.stack([sender, message_ids]),
            EDGE_TYPES[1]: torch.stack([message_ids, target]),
        }
        for layer in self.hgt:
            nodes = layer(nodes, edges)
        typed_relations = self.relation(torch.cat([role[sender], nodes["Message"], role[target]], dim=-1))
        pooled = []
        for agent in range(len(role)):
            selected = typed_relations[target == agent]
            pooled.append(selected.max(dim=0).values if len(selected) else nodes["Agent"].new_zeros(self.hidden_dim))
        return nodes, torch.stack(pooled), target, previous

    def event_representation(self, graph, agent, current_output, encoded_graph):
        nodes, pooled, targets, previous = encoded_graph
        device = nodes["Agent"].device
        current = torch.as_tensor(current_output, dtype=torch.float32, device=device)
        output = self.output_projection(current)
        incoming = nodes["Message"][targets == agent]
        if len(incoming):
            query = self.condition_query(current)
            scores = (self.condition_key(incoming) * query).sum(-1) / math.sqrt(self.hidden_dim)
            attended = (torch.softmax(scores, dim=0).unsqueeze(-1) * self.condition_value(incoming)).sum(0)
        else:
            attended = output.new_zeros(self.hidden_dim)
        gate = torch.sigmoid(self.condition_gate(torch.cat([nodes["Agent"][agent], pooled[agent], output])))
        conditioned = gate * attended + (1.0 - gate) * pooled[agent]
        relation_state = self.relation_fusion(torch.cat([nodes["Agent"][agent], pooled[agent], conditioned]))
        pieces = [nodes["Agent"][agent], relation_state, output]
        if self.use_state_delta:
            delta = self.delta_projection(current - previous[agent])
            related_delta = self.delta_relation(torch.cat([delta, conditioned, delta * torch.tanh(conditioned)]))
            delta_gate = torch.sigmoid(self.delta_gate(torch.cat([nodes["Agent"][agent], conditioned, output])))
            pieces.append(delta_gate * related_delta)
        return self.event(torch.cat(pieces))

    def forward(self, batch):
        graph_cache, event_cache, sequences = {}, {}, []
        for events in batch["graphs"]:
            sequence = []
            for event in events:
                graph_key, agent = id(event["graph"]), event["agent"]
                if graph_key not in graph_cache:
                    graph_cache[graph_key] = self.encode_graph(event["graph"])
                key = graph_key, agent
                if key not in event_cache:
                    event_cache[key] = self.event_representation(event["graph"], agent, event["output"], graph_cache[graph_key])
                sequence.append(event_cache[key])
            sequences.append(torch.stack(sequence))
        padded = nn.utils.rnn.pad_sequence(sequences, batch_first=True)
        packed = pack_padded_sequence(padded, batch["lengths"].cpu(), batch_first=True, enforce_sorted=False)
        _, hidden = self.temporal(packed)
        return self.classifier(hidden[0]).squeeze(-1)

