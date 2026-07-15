from __future__ import annotations

from collections.abc import Mapping

import torch
import torch.nn.functional as F
from torch_geometric.nn import GATConv, HeteroConv

from config import ModelConfig


class HeteroGAT(torch.nn.Module):
    def __init__(self, input_dimensions: Mapping[str, int], edge_types: list[tuple[str, str, str]],
                 config: ModelConfig):
        super().__init__()
        self.node_types = list(input_dimensions)
        self.edge_types = list(edge_types)
        self.config = config
        self.input_projections = torch.nn.ModuleDict({
            node_type: torch.nn.Linear(dimension, config.hidden_dim)
            for node_type, dimension in input_dimensions.items()
        })
        self.convolutions = torch.nn.ModuleList()
        self.normalizations = torch.nn.ModuleList()
        for _ in range(config.num_layers):
            relations = {
                edge_type: GATConv(
                    config.hidden_dim,
                    config.hidden_dim // config.attention_heads,
                    heads=config.attention_heads,
                    add_self_loops=False,
                )
                for edge_type in edge_types
            }
            self.convolutions.append(HeteroConv(relations, aggr="sum"))
            self.normalizations.append(torch.nn.ModuleDict({
                node_type: torch.nn.LayerNorm(config.hidden_dim)
                for node_type in self.node_types
            }))

    def forward(self, x_dict, edge_index_dict):
        hidden = {node_type: self.input_projections[node_type](features)
                  for node_type, features in x_dict.items()}
        for convolution, normalization in zip(self.convolutions, self.normalizations):
            residual = hidden
            updated = convolution(hidden, edge_index_dict)
            next_hidden = {}
            for node_type in self.node_types:
                if node_type not in residual:
                    continue
                value = updated[node_type] + residual[node_type] if node_type in updated else residual[node_type]
                next_hidden[node_type] = F.dropout(
                    F.relu(normalization[node_type](value)),
                    p=self.config.dropout,
                    training=self.training,
                )
            hidden = next_hidden
        return hidden


def build_model(data, config: ModelConfig) -> HeteroGAT:
    dimensions = {node_type: int(data[node_type].x.shape[1]) for node_type in data.node_types}
    return HeteroGAT(dimensions, list(data.edge_types), config)
