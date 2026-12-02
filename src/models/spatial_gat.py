import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GATConv

from src.engine.graph_builder import (
    batched_adjacency_to_edge_index,
    batched_weighted_adjacency_to_edge_index,
)


class EdgeWeightedGATConv(GATConv):
    def edge_update(
        self,
        alpha_j: torch.Tensor,
        alpha_i: torch.Tensor | None,
        edge_attr: torch.Tensor | None,
        index: torch.Tensor,
        ptr: torch.Tensor | None,
        size_i: int | None,
    ) -> torch.Tensor:
        if edge_attr is None:
            raise ValueError("weighted attention requires a scalar weight for each edge")
        attention = super().edge_update(
            alpha_j, alpha_i, None, index, ptr, size_i
        )
        return attention * edge_attr.reshape(-1, 1).to(attention.dtype)


class SpatialGAT(nn.Module):
    """Apply spatial attention independently to every graph in (B,T,N,N)."""

    def __init__(
        self,
        in_features: int,
        hidden_channels: int = 16,
        out_channels: int = 16,
        heads: int = 2,
        dropout: float = 0.1,
        use_edge_weights: bool = False,
    ) -> None:
        super().__init__()
        if min(in_features, hidden_channels, out_channels, heads) < 1:
            raise ValueError("feature dimensions and attention heads must be positive")
        self.dropout = dropout
        self.use_edge_weights = use_edge_weights
        gat_conv = EdgeWeightedGATConv if use_edge_weights else GATConv
        edge_options = {"fill_value": 1.0} if use_edge_weights else {}
        self.intermediate = gat_conv(
            in_features,
            hidden_channels,
            heads=heads,
            concat=True,
            add_self_loops=True,
            dropout=dropout,
            **edge_options,
        )
        self.final = gat_conv(
            hidden_channels * heads,
            out_channels,
            heads=heads,
            concat=False,
            add_self_loops=True,
            dropout=dropout,
            **edge_options,
        )
        self.out_channels = out_channels

    def forward(
        self,
        x: torch.Tensor,
        adjacency: torch.Tensor,
        return_attention_weights: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        assert x.ndim == 4, f"expected x (B,T,N,F), got {tuple(x.shape)}"
        batch_size, time_steps, num_nodes, _ = x.shape
        assert adjacency.shape == (batch_size, time_steps, num_nodes, num_nodes), (
            tuple(adjacency.shape),
            tuple(x.shape),
        )

        # Each flattened node row belongs to exactly one (batch, time) graph.
        flat_x = x.reshape(batch_size * time_steps * num_nodes, -1)
        edge_attr = None
        if self.use_edge_weights:
            edge_index, edge_attr = batched_weighted_adjacency_to_edge_index(adjacency)
            hidden = F.elu(
                self.intermediate(flat_x, edge_index, edge_attr=edge_attr)
            )
        else:
            edge_index = batched_adjacency_to_edge_index(adjacency)
            hidden = F.elu(self.intermediate(flat_x, edge_index))
        hidden = F.dropout(hidden, p=self.dropout, training=self.training)

        if return_attention_weights:
            if self.use_edge_weights:
                spatial, (attended_edges, alpha) = self.final(
                    hidden,
                    edge_index,
                    edge_attr=edge_attr,
                    return_attention_weights=True,
                )
            else:
                spatial, (attended_edges, alpha) = self.final(
                    hidden, edge_index, return_attention_weights=True
                )
        elif self.use_edge_weights:
            spatial = self.final(hidden, edge_index, edge_attr=edge_attr)
        else:
            spatial = self.final(hidden, edge_index)
        spatial = spatial.reshape(batch_size, time_steps, num_nodes, self.out_channels)
        assert spatial.shape == (batch_size, time_steps, num_nodes, self.out_channels)
        if return_attention_weights:
            return spatial, (attended_edges, alpha)
        return spatial