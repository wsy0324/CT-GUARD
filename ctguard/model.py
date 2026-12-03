import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence


def mlp(input_dim, output_dim, hidden_dim, dropout):
    return nn.Sequential(nn.Linear(input_dim, hidden_dim), nn.ReLU(), nn.Dropout(dropout), nn.Linear(hidden_dim, output_dim))


class CTGuard(nn.Module):
    def __init__(self, text_dim, num_roles, hidden_dim, role_dim, dropout,
                 use_role=True, use_current_response=True, use_temporal=True):
        super().__init__()
        self.use_role, self.use_current_response, self.use_temporal = use_role, use_current_response, use_temporal
        self.hidden_dim = hidden_dim
        self.roles = nn.Embedding(num_roles, role_dim)
        self.state_projection = nn.Linear(text_dim, hidden_dim)
        self.output_projection = nn.Linear(text_dim, hidden_dim)
        self.relation = mlp(text_dim + 2 * role_dim, hidden_dim, hidden_dim, dropout)
        self.event = mlp(3 * hidden_dim, hidden_dim, hidden_dim, dropout)
        self.temporal = nn.GRU(hidden_dim, hidden_dim, num_layers=1, batch_first=True)
        self.classifier = mlp(hidden_dim, 1, hidden_dim, dropout)

    def forward(self, batch):
        message = batch["messages"]
        sender = self.roles(batch["senders"])
        receiver = self.roles(batch["receivers"]).unsqueeze(2).expand_as(sender)
        if not self.use_role:
            sender, receiver = torch.zeros_like(sender), torch.zeros_like(receiver)
        relations = self.relation(torch.cat([sender, message, receiver], dim=-1))
        mask = batch["edge_mask"]
        relations = relations.masked_fill(~mask.unsqueeze(-1), -torch.inf)
        incoming = relations.max(dim=2).values
        incoming = torch.where(mask.any(dim=2).unsqueeze(-1), incoming, torch.zeros_like(incoming))
        state = self.state_projection(batch["state"])
        output = self.output_projection(batch["output"]) if self.use_current_response else torch.zeros_like(state)
        events = self.event(torch.cat([state, incoming, output], dim=-1))
        if self.use_temporal:
            packed = pack_padded_sequence(events, batch["lengths"].cpu(), batch_first=True, enforce_sorted=False)
            _, hidden = self.temporal(packed)
            evolution = hidden[0]
        else:
            indices = (batch["lengths"] - 1).to(events.device)
            evolution = events[torch.arange(events.shape[0], device=events.device), indices]
        return self.classifier(evolution).squeeze(-1)  # raw logits for BCEWithLogitsLoss
