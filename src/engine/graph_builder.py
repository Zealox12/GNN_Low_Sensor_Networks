import numpy as np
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


def static_distance_adjacency(coordinates: np.ndarray) -> np.ndarray:
    """Build a dense Gaussian distance graph from (latitude, longitude) pairs."""
    stations = np.asarray(coordinates, dtype=np.float64)
    if stations.ndim != 2 or stations.shape[1] != 2 or stations.shape[0] < 2:
        raise ValueError(f"expected (N>=2, 2) station coordinates, got {stations.shape}")
    if not np.isfinite(stations).all():
        raise ValueError("station coordinates must be finite")

    latitudes = np.radians(stations[:, 0])
    longitudes = np.radians(stations[:, 1])
    delta_lat = latitudes[:, None] - latitudes[None, :]
    delta_lon = longitudes[:, None] - longitudes[None, :]
    haversine = (
        np.sin(delta_lat / 2.0) ** 2
        + np.cos(latitudes[:, None])
        * np.cos(latitudes[None, :])
        * np.sin(delta_lon / 2.0) ** 2
    )
    distances = 2.0 * 6371.0 * np.arcsin(np.sqrt(np.clip(haversine, 0.0, 1.0)))
    off_diagonal = distances[~np.eye(stations.shape[0], dtype=bool)]
    sigma = float(off_diagonal.std())
    if not np.isfinite(sigma) or sigma <= 0.0:
        raise ValueError("off-diagonal station distances must have positive standard deviation")

    adjacency = np.exp(-np.square(distances) / (sigma * sigma))
    np.fill_diagonal(adjacency, 1.0)
    return adjacency.astype(np.float32)


def batched_weighted_adjacency_to_edge_index(
    adjacency: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Convert nonzero weighted adjacency entries to PyG edges and scalar attributes."""
    if adjacency.ndim < 3:
        raise ValueError(f"expected (..., N, N), got {tuple(adjacency.shape)}")
    if adjacency.shape[-1] != adjacency.shape[-2]:
        raise ValueError(f"adjacency matrices must be square, got {tuple(adjacency.shape)}")
    if not torch.is_floating_point(adjacency):
        raise TypeError("weighted adjacency must use a floating-point dtype")
    if not bool(torch.isfinite(adjacency).all()):
        raise ValueError("weighted adjacency must be finite")
    if bool((adjacency < 0).any()) or bool((adjacency > 1).any()):
        raise ValueError("weighted adjacency entries must be in [0, 1]")

    num_nodes = adjacency.shape[-1]
    flattened = adjacency.reshape(-1, num_nodes, num_nodes)
    graph_edges = flattened.nonzero(as_tuple=False)
    if graph_edges.numel() == 0:
        return (
            torch.empty((2, 0), dtype=torch.long, device=adjacency.device),
            torch.empty((0, 1), dtype=adjacency.dtype, device=adjacency.device),
        )

    graph_index, source, target = graph_edges.unbind(dim=1)
    node_offset = graph_index * num_nodes
    edge_index = torch.stack((source + node_offset, target + node_offset), dim=0).long()
    edge_attr = flattened[graph_index, source, target].unsqueeze(-1)
    return edge_index.contiguous(), edge_attr.contiguous()