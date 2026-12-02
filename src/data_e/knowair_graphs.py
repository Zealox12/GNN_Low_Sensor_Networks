from __future__ import annotations

import numpy as np


EARTH_RADIUS_KM = 6371.0


def haversine_km(
    coordinates: np.ndarray,
) -> np.ndarray:
    """Return a symmetric N x N Haversine distance matrix in km."""
    coords = np.asarray(coordinates, dtype=np.float64)
    if coords.ndim != 2 or coords.shape[1] != 2 or coords.shape[0] < 2:
        raise ValueError("coordinates must have shape (N, 2)")
    latitudes = np.radians(coords[:, 0])
    longitudes = np.radians(coords[:, 1])
    delta_lat = latitudes[:, None] - latitudes[None, :]
    delta_lon = longitudes[:, None] - longitudes[None, :]
    haversine = (
        np.sin(delta_lat / 2.0) ** 2
        + np.cos(latitudes[:, None])
        * np.cos(latitudes[None, :])
        * np.sin(delta_lon / 2.0) ** 2
    )
    return EARTH_RADIUS_KM * 2.0 * np.arcsin(
        np.sqrt(np.clip(haversine, 0.0, 1.0))
    )


def bearing_degrees(
    source_coordinates: np.ndarray,
    target_coordinates: np.ndarray,
) -> np.ndarray:
    """Return bearings from each source to each target, degrees clockwise from north."""
    source = np.asarray(source_coordinates, dtype=np.float64)
    target = np.asarray(target_coordinates, dtype=np.float64)
    if source.ndim != 2 or source.shape[1] != 2:
        raise ValueError("source_coordinates must have shape (N, 2)")
    if target.shape != source.shape:
        raise ValueError("source and target coordinate arrays must match")
    lat1 = np.radians(source[:, 0])
    lon1 = np.radians(source[:, 1])
    lat2 = np.radians(target[:, 0])
    lon2 = np.radians(target[:, 1])
    delta_lon = lon2 - lon1
    y = np.sin(delta_lon) * np.cos(lat2)
    x = (
        np.cos(lat1) * np.sin(lat2)
        - np.sin(lat1) * np.cos(lat2) * np.cos(delta_lon)
    )
    return (np.degrees(np.arctan2(y, x)) + 360.0) % 360.0


def pairwise_bearings(coordinates: np.ndarray) -> np.ndarray:
    """Return bearing matrix A[source, target], degrees clockwise from north."""
    coords = np.asarray(coordinates, dtype=np.float64)
    if coords.ndim != 2 or coords.shape[1] != 2:
        raise ValueError("coordinates must have shape (N, 2)")
    latitudes = np.radians(coords[:, 0])
    longitudes = np.radians(coords[:, 1])
    lat1 = latitudes[:, None]
    lon1 = longitudes[:, None]
    lat2 = latitudes[None, :]
    lon2 = longitudes[None, :]
    delta_lon = lon2 - lon1
    y = np.sin(delta_lon) * np.cos(lat2)
    x = (
        np.cos(lat1) * np.sin(lat2)
        - np.sin(lat1) * np.cos(lat2) * np.cos(delta_lon)
    )
    return (np.degrees(np.arctan2(y, x)) + 360.0) % 360.0


def circular_angular_difference(
    first_degrees: np.ndarray,
    second_degrees: np.ndarray,
) -> np.ndarray:
    difference = (
        np.asarray(first_degrees, dtype=np.float64)
        - np.asarray(second_degrees, dtype=np.float64)
        + 180.0
    ) % 360.0 - 180.0
    return np.abs(difference)


def build_static_adjacency(
    coordinates: np.ndarray,
    cutoff_km: float = 300.0,
) -> tuple[np.ndarray, float, float]:
    """Build symmetric Gaussian static adjacency and return sigma/density."""
    distances = haversine_km(coordinates)
    node_count = distances.shape[0]
    if node_count < 2:
        raise ValueError("at least two stations are required")
    off_diagonal = distances[
        (~np.eye(node_count, dtype=bool)) & (distances <= cutoff_km)
    ]
    if off_diagonal.size == 0:
        raise ValueError("no off-diagonal station pairs lie within cutoff")
    sigma = float(np.std(off_diagonal, ddof=0))
    if not np.isfinite(sigma) or sigma <= 0.0:
        raise ValueError("off-diagonal cutoff distances need positive variance")
    adjacency = np.where(
        distances <= cutoff_km,
        np.exp(-np.square(distances) / (sigma * sigma)),
        0.0,
    ).astype(np.float32)
    np.fill_diagonal(adjacency, 1.0)
    density = float(np.count_nonzero(adjacency) / adjacency.size)
    return adjacency, sigma, density


def build_dynamic_wind_graph(
    coordinates: np.ndarray,
    u_toward: np.ndarray,
    v_toward: np.ndarray,
    cone_degrees: float,
    cutoff_km: float = 300.0,
) -> np.ndarray:
    """Build one A[source, target] graph for a single time step."""
    coords = np.asarray(coordinates, dtype=np.float64)
    u = np.asarray(u_toward, dtype=np.float64).reshape(-1)
    v = np.asarray(v_toward, dtype=np.float64).reshape(-1)
    node_count = coords.shape[0]
    if coords.ndim != 2 or coords.shape[1] != 2:
        raise ValueError("coordinates must have shape (N, 2)")
    if u.shape != (node_count,) or v.shape != (node_count,):
        raise ValueError("u/v must have shape (N,)")
    if not np.isfinite(u).all() or not np.isfinite(v).all():
        raise ValueError("u/v values must be finite")
    if cone_degrees not in (45.0, 90.0):
        raise ValueError("cone_degrees must be 45 or 90")

    distances = haversine_km(coords)
    bearings = pairwise_bearings(coords)
    wind_to = (np.degrees(np.arctan2(u, v)) + 360.0) % 360.0
    sender_wind = wind_to[:, None]
    inside_cone = circular_angular_difference(
        bearings,
        sender_wind,
    ) <= cone_degrees
    adjacency = (
        (distances <= cutoff_km)
        & (~np.eye(node_count, dtype=bool))
        & inside_cone
    ).astype(np.uint8)
    np.fill_diagonal(adjacency, 1)
    return adjacency


def build_dynamic_wind_graphs(
    coordinates: np.ndarray,
    u_toward: np.ndarray,
    v_toward: np.ndarray,
    cone_degrees: float,
    cutoff_km: float = 300.0,
) -> np.ndarray:
    """Build graphs for shape (T, N, 2) u/v arrays."""
    u = np.asarray(u_toward, dtype=np.float64)
    v = np.asarray(v_toward, dtype=np.float64)
    if u.ndim != 2 or v.shape != u.shape:
        raise ValueError("u/v must both have shape (T, N)")
    graphs = np.empty((u.shape[0], u.shape[1], u.shape[1]), dtype=np.uint8)
    for time_index in range(u.shape[0]):
        graphs[time_index] = build_dynamic_wind_graph(
            coordinates,
            u[time_index],
            v[time_index],
            cone_degrees,
            cutoff_km,
        )
    return graphs


def compute_window_starts(
    split_length: int,
    history_steps: int,
    horizon_steps: int,
) -> np.ndarray:
    """Return contiguous 1-step-stride window starts contained in a split."""
    if split_length < history_steps + horizon_steps:
        return np.empty((0,), dtype=np.int64)
    final_start = split_length - history_steps - horizon_steps
    return np.arange(0, final_start + 1, dtype=np.int64)


def validate_window_bounds(
    split_length: int,
    split_labels: np.ndarray,
    history_steps: int,
    horizon_steps: int,
    split_name: str,
) -> dict[str, object]:
    """Verify all possible window starts remain in one label-identical segment."""
    labels = np.asarray(split_labels).astype(str)
    if labels.shape != (split_length,) and labels.size != split_length:
        raise ValueError("split_labels length must equal split_length")
    starts = compute_window_starts(split_length, history_steps, horizon_steps)
    crossed = []
    touches_none = []
    for start in starts:
        window = labels[start:start + history_steps + horizon_steps]
        if np.any(window == "none"):
            touches_none.append(int(start))
        if np.any(window != split_name):
            crossed.append(int(start))
    return {
        "count": int(starts.size),
        "crossed_split_boundary": len(crossed) == 0,
        "touches_none": bool(touches_none),
        "crossed_starts": crossed,
        "none_starts": touches_none,
    }
