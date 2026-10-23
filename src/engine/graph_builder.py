import torch


def adjacency_to_edge_index(adjacency: torch.Tensor) -> torch.Tensor:
    """Convert A[source, target] to PyG edge_index with shape (2, E)."""
    assert adjacency.ndim == 2, f"expected (N, N), got {tuple(adjacency.shape)}"
    assert adjacency.shape[0] == adjacency.shape[1], adjacency.shape
    assert torch.all((adjacency == 0) | (adjacency == 1)), "adjacency must be binary"
    return adjacency.nonzero(as_tuple=False).t().contiguous().long()


def batched_adjacency_to_edge_index(adjacency: torch.Tensor) -> torch.Tensor:
    """Flatten adjacency for graphs in (B,T,N,N) order with disjoint node IDs.

    For G graphs, each graph g gets node IDs [g*N, (g+1)*N).
    """
    assert adjacency.ndim >= 3, f"expected (..., N, N), got {tuple(adjacency.shape)}"
    assert adjacency.shape[-1] == adjacency.shape[-2], adjacency.shape
    assert torch.all((adjacency == 0) | (adjacency == 1)), "adjacency must be binary"

    num_nodes = adjacency.shape[-1]
    flattened = adjacency.reshape(-1, num_nodes, num_nodes)
    graph_edges = flattened.nonzero(as_tuple=False)  # (E, graph/source/target)
    if graph_edges.numel() == 0:
        return torch.empty((2, 0), dtype=torch.long, device=adjacency.device)

    graph_index, source, target = graph_edges.unbind(dim=1)
    node_offset = graph_index * num_nodes
    edge_index = torch.stack((source + node_offset, target + node_offset), dim=0).long()
    assert edge_index.shape[0] == 2, edge_index.shape
    assert int(edge_index.max()) < flattened.shape[0] * num_nodes
    return edge_index.contiguous()