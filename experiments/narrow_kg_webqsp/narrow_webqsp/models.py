from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn


@dataclass
class RetrieverOutput:
    edge_logits: torch.Tensor
    global_logits: torch.Tensor
    local_logits: torch.Tensor | None
    gate: torch.Tensor


class QuestionAwareGlobal(nn.Module):
    def __init__(self, text_dim: int, hidden_dim: int, num_layers: int, dropout: float):
        super().__init__()
        self.node_input = nn.Linear(4 + text_dim, hidden_dim)
        self.relation_input = nn.Linear(text_dim, hidden_dim)
        self.question_input = nn.Linear(text_dim, hidden_dim)
        self.forward_messages = nn.ModuleList(
            [nn.Linear(hidden_dim * 3, hidden_dim) for _ in range(num_layers)]
        )
        self.backward_messages = nn.ModuleList(
            [nn.Linear(hidden_dim * 3, hidden_dim) for _ in range(num_layers)]
        )
        self.updates = nn.ModuleList([nn.GRUCell(hidden_dim, hidden_dim) for _ in range(num_layers)])
        self.norms = nn.ModuleList([nn.LayerNorm(hidden_dim) for _ in range(num_layers)])
        self.dropout = nn.Dropout(dropout)
        self.edge_head = nn.Sequential(
            nn.Linear(hidden_dim * 4 + 6, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )

    def forward(
        self,
        node_features: torch.Tensor,
        edge_index: torch.Tensor,
        relation_features: torch.Tensor,
        question_features: torch.Tensor,
        edge_struct: torch.Tensor,
    ) -> torch.Tensor:
        num_nodes = node_features.shape[0]
        question_nodes = question_features.expand(num_nodes, -1)
        node_hidden = torch.tanh(self.node_input(torch.cat([node_features, question_nodes], dim=-1)))
        relation_hidden = torch.tanh(self.relation_input(relation_features))
        question_hidden = torch.tanh(self.question_input(question_features))
        heads, tails = edge_index
        q_edges = question_hidden.expand(edge_index.shape[1], -1)

        for forward_layer, backward_layer, update, norm in zip(
            self.forward_messages, self.backward_messages, self.updates, self.norms
        ):
            forward = torch.relu(forward_layer(torch.cat([node_hidden[heads], relation_hidden, q_edges], dim=-1)))
            backward = torch.relu(backward_layer(torch.cat([node_hidden[tails], relation_hidden, q_edges], dim=-1)))
            aggregated = torch.zeros_like(node_hidden)
            aggregated.index_add_(0, tails, forward)
            aggregated.index_add_(0, heads, backward)
            degree = torch.zeros(num_nodes, device=node_hidden.device, dtype=node_hidden.dtype)
            degree.index_add_(0, tails, torch.ones_like(tails, dtype=node_hidden.dtype))
            degree.index_add_(0, heads, torch.ones_like(heads, dtype=node_hidden.dtype))
            aggregated = aggregated / degree.clamp_min(1.0).unsqueeze(-1)
            node_hidden = norm(update(self.dropout(aggregated), node_hidden))

        edge_hidden = torch.cat(
            [node_hidden[heads], node_hidden[tails], relation_hidden, q_edges, edge_struct], dim=-1
        )
        return self.edge_head(edge_hidden).squeeze(-1)


class GGRControlledRetriever(nn.Module):
    """Controlled reproduction of GGR's question-aware global edge scorer."""

    def __init__(self, relation_matrix: torch.Tensor, hidden_dim: int, num_layers: int, dropout: float):
        super().__init__()
        self.register_buffer("relation_matrix", relation_matrix)
        text_dim = relation_matrix.shape[1]
        self.global_encoder = QuestionAwareGlobal(text_dim, hidden_dim, num_layers, dropout)

    def forward(
        self,
        node_features: torch.Tensor,
        edge_index: torch.Tensor,
        edge_type: torch.Tensor,
        question_features: torch.Tensor,
        edge_struct: torch.Tensor,
        graph_stats: torch.Tensor,
    ) -> RetrieverOutput:
        relation_features = self.relation_matrix[edge_type]
        logits = self.global_encoder(node_features, edge_index, relation_features, question_features, edge_struct)
        return RetrieverOutput(logits, logits, None, torch.ones((), device=logits.device))


class NarrowRetriever(nn.Module):
    """Local/global retriever with a learned uncertainty-conditioned gate."""

    def __init__(self, relation_matrix: torch.Tensor, hidden_dim: int, num_layers: int, dropout: float):
        super().__init__()
        self.register_buffer("relation_matrix", relation_matrix)
        text_dim = relation_matrix.shape[1]
        self.global_encoder = QuestionAwareGlobal(text_dim, hidden_dim, num_layers, dropout)
        self.local_head = nn.Sequential(
            nn.Linear(text_dim * 2 + 6 + 1, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )
        self.gate = nn.Sequential(
            nn.Linear(text_dim + 4 + 3, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 1),
        )
        # Start from a safe global-retriever prior (sigmoid(1.4) ~= 0.80).
        # Training can still move the gate toward the local scorer per graph.
        nn.init.zeros_(self.gate[-1].weight)
        nn.init.constant_(self.gate[-1].bias, 1.4)

    def forward(
        self,
        node_features: torch.Tensor,
        edge_index: torch.Tensor,
        edge_type: torch.Tensor,
        question_features: torch.Tensor,
        edge_struct: torch.Tensor,
        graph_stats: torch.Tensor,
    ) -> RetrieverOutput:
        relation_features = self.relation_matrix[edge_type]
        q_edges = question_features.expand(edge_type.shape[0], -1)
        semantic = (relation_features * q_edges).sum(dim=-1, keepdim=True)
        local_logits = self.local_head(
            torch.cat([relation_features, q_edges, edge_struct, semantic], dim=-1)
        ).squeeze(-1)
        global_logits = self.global_encoder(
            node_features, edge_index, relation_features, question_features, edge_struct
        )
        local_probability = torch.sigmoid(local_logits)
        global_probability = torch.sigmoid(global_logits)
        uncertainty = torch.stack(
            [
                (local_probability * (1.0 - local_probability)).mean(),
                (global_probability * (1.0 - global_probability)).mean(),
                torch.abs(local_probability - global_probability).mean(),
            ]
        ).unsqueeze(0)
        gate_input = torch.cat([question_features, graph_stats, uncertainty], dim=-1)
        gate = torch.sigmoid(self.gate(gate_input)).squeeze()
        logits = gate * global_logits + (1.0 - gate) * local_logits
        return RetrieverOutput(logits, global_logits, local_logits, gate)


def parameter_count(model: nn.Module) -> int:
    return sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
