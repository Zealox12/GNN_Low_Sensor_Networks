import argparse
import csv
import sys
from datetime import datetime, timedelta
from pathlib import Path
import textwrap

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
DEFAULT_OUTPUT = PROJECT_ROOT / "docs/STATION_WIND_GRAPH.png"


def panel(ax: plt.Axes, x: float, y: float, width: float, height: float, color: str = "#ffffff") -> None:
    ax.add_patch(
        FancyBboxPatch(
            (x, y), width, height,
            boxstyle="round,pad=0.012,rounding_size=0.025",
            facecolor=color, edgecolor="#d8e3df", linewidth=1.2, zorder=0,
        )
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Visualize one real wind-directed station graph from the prepared dataset."
    )
    from scripts.plot_data_utils import (
        add_variant_data_arguments,
        load_sample_times,
        load_stations,
        normalize_split,
        resolve_data_dir,
    )

    add_variant_data_arguments(parser)
    parser.add_argument("--split", choices=("train", "val", "validation", "test"), default="train")
    parser.add_argument("--sample-index", type=int, default=0)
    parser.add_argument("--hour-index", type=int, default=None, help="Choose a history hour; defaults to the first hour.")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    args.data_dir = resolve_data_dir(args.variant, args.data_dir)
    args.split = normalize_split(args.split)

    stations = load_stations(args.data_dir)
    sample_times = load_sample_times(args.data_dir, args.split)
    graphs = np.load(args.data_dir / args.split / "Wind_Graphs.npy", mmap_mode="r")
    features = np.load(args.data_dir / args.split / "X_history.npy", mmap_mode="r")

    if len(stations) != 5:
        raise ValueError(f"expected 5 stations, found {len(stations)}")
    if not 0 <= args.sample_index < len(sample_times):
        raise IndexError(f"sample index {args.sample_index} is outside the {args.split} split")
    if graphs.shape != (len(sample_times), 24, 5, 5):
        raise ValueError(f"unexpected graph array shape: {graphs.shape}")
    if features.shape != (len(sample_times), 24, 5, 7):
        raise ValueError(f"unexpected feature array shape: {features.shape}")

    sample_graphs = np.asarray(graphs[args.sample_index])
    edge_counts = sample_graphs.sum(axis=(1, 2))
    hour_index = 0 if args.hour_index is None else args.hour_index
    if not 0 <= hour_index < 24:
        raise ValueError("hour index must be from 0 to 23")
    adjacency = sample_graphs[hour_index]
    if not np.isin(adjacency, (0, 1)).all():
        raise ValueError("adjacency matrix must contain only zero and one")

    history_start = datetime.strptime(
        sample_times[args.sample_index]["history_start"], "%Y-%m-%d %H:%M:%S"
    )
    graph_time = history_start + timedelta(hours=hour_index)
    time_label = graph_time.strftime("%d %b %Y  |  %H:%M UTC")
    sine = features[args.sample_index, hour_index, :, 4]
    cosine = features[args.sample_index, hour_index, :, 5]
    wind_angles = np.degrees(np.arctan2(sine, cosine)) % 360
    wind_angle = float(np.angle(np.mean(np.exp(1j * np.radians(wind_angles))), deg=True) % 360)
    angle_spread = float(np.max(np.abs((wind_angles - wind_angle + 180) % 360 - 180)))
    wind_label = f"{wind_angle:.0f}° encoded direction" if angle_spread < 8 else "station-specific direction"

    latitudes = np.array([float(row["latitude"]) for row in stations])
    longitudes = np.array([float(row["longitude"]) for row in stations])
    center_lat = float(latitudes.mean())
    center_lon = float(longitudes.mean())
    geo_x = (longitudes - center_lon) * 111.32 * np.cos(np.radians(center_lat))
    geo_y = (latitudes - center_lat) * 110.57

    bg = "#f3f6f4"
    ink = "#183638"
    muted = "#607677"
    teal = "#087f75"
    orange = "#d96c43"
    pale = "#e2f1ed"
    line = "#d8e3df"

    fig = plt.figure(figsize=(16, 10), facecolor=bg)
    ax = fig.add_axes((0.025, 0.025, 0.95, 0.95))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    ax.text(0.03, 0.965, "ONE HOUR. FIVE STATIONS. A DIRECTED WIND GRAPH.",
            fontsize=21, fontweight="bold", color=ink, va="top")
    ax.text(0.03, 0.92,
            f"REAL PREPARED-DATA SNAPSHOT     {time_label}     {int(adjacency.sum())} allowed links     {wind_label}",
            fontsize=10.5, color=muted, va="top")

    panel(ax, 0.025, 0.275, 0.605, 0.59)
    panel(ax, 0.65, 0.47, 0.325, 0.395)
    panel(ax, 0.65, 0.275, 0.325, 0.16)
    panel(ax, 0.025, 0.07, 0.95, 0.16)

    # A schematic network layout separates the topology from the stations' true geography.
    graph_ax = fig.add_axes((0.055, 0.34, 0.37, 0.43))
    graph_ax.set_xlim(-1.42, 1.42)
    graph_ax.set_ylim(-1.32, 1.32)
    graph_ax.set_aspect("equal")
    graph_ax.axis("off")
    graph_ax.text(-1.34, 1.24, "A  |  MESSAGE FLOW", fontsize=11, fontweight="bold", color=ink, va="top")
    node_positions = np.array([
        [0.00, 0.83],
        [0.88, 0.27],
        [0.55, -0.72],
        [-0.55, -0.72],
        [-0.88, 0.27],
    ])
    edge_pairs = [tuple(pair) for pair in np.argwhere(adjacency == 1)]
    for edge_number, (source, target) in enumerate(edge_pairs):
        start = node_positions[source]
        end = node_positions[target]
        # Alternate small bends to separate arrows sharing similar paths.
        bend = (0.16 + 0.035 * (edge_number % 3)) * (1 if edge_number % 2 == 0 else -1)
        graph_ax.add_patch(
            FancyArrowPatch(
                start, end, arrowstyle="-|>", mutation_scale=17,
                connectionstyle=f"arc3,rad={bend}", shrinkA=28, shrinkB=28,
                linewidth=2.2, color=teal, alpha=0.9, zorder=2,
            )
        )
    for index, (x, y) in enumerate(node_positions):
        graph_ax.add_patch(Circle((x, y), 0.155, facecolor=ink, edgecolor="white", linewidth=2.5, zorder=4))
        graph_ax.text(x, y + 0.012, f"S{index + 1}", ha="center", va="center",
                      fontsize=11, color="white", fontweight="bold", zorder=5)
    graph_ax.text(-1.27, -1.18, "Arrow tail = message source", fontsize=8.5, color=muted)
    graph_ax.text(0.12, -1.18, "Arrowhead = receiving station", fontsize=8.5, color=muted)

    key_ax = fig.add_axes((0.435, 0.34, 0.175, 0.43))
    key_ax.axis("off")
    key_ax.text(0, 1.0, "STATION KEY", fontsize=10, fontweight="bold", color=ink, va="top")
    for index, station in enumerate(stations):
        y = 0.87 - index * 0.145
        key_ax.text(0, y, f"S{index + 1}", fontsize=9, fontweight="bold", color=teal, va="top")
        label = textwrap.fill(station["station_name"], width=24)
        key_ax.text(0.16, y, label, fontsize=8.2, color=muted, va="top", linespacing=1.2)
    key_ax.plot([0, 0.9], [0.13, 0.13], color=line, linewidth=1, transform=key_ax.transAxes)
    key_ax.text(0, 0.08, "Graph layout is schematic;\nlocations are shown below.",
                fontsize=8, color=muted, va="top", transform=key_ax.transAxes)

    matrix_ax = fig.add_axes((0.69, 0.535, 0.25, 0.275))
    matrix_ax.text(-0.1, 1.18, "B  |  ADJACENCY MATRIX  A", fontsize=11, fontweight="bold",
                   color=ink, transform=matrix_ax.transAxes, va="top")
    matrix_ax.imshow(adjacency, cmap=ListedColormap(("#edf2f0", teal)), vmin=0, vmax=1, aspect="equal")
    matrix_ax.set_xticks(range(5), [f"S{i + 1}" for i in range(5)], fontsize=8)
    matrix_ax.set_yticks(range(5), [f"S{i + 1}" for i in range(5)], fontsize=8)
    matrix_ax.xaxis.tick_top()
    matrix_ax.xaxis.set_label_position("top")
    matrix_ax.set_xlabel("TARGET  |  receives", fontsize=8, color=muted, labelpad=8)
    matrix_ax.set_ylabel("SOURCE  |  sends", fontsize=8, color=muted, labelpad=8)
    matrix_ax.set_xticks(np.arange(-0.5, 5, 1), minor=True)
    matrix_ax.set_yticks(np.arange(-0.5, 5, 1), minor=True)
    matrix_ax.grid(which="minor", color="white", linewidth=2)
    matrix_ax.tick_params(which="minor", bottom=False, left=False)
    for source in range(5):
        for target in range(5):
            value = int(adjacency[source, target])
            matrix_ax.text(target, source, str(value), ha="center", va="center", fontsize=9,
                           fontweight="bold" if value else "normal",
                           color="white" if value else "#9bacaa")
    matrix_ax.text(0.5, -0.31, "A[i,j] = 1 means i can send to j.", ha="center",
                   transform=matrix_ax.transAxes, fontsize=8, color=muted)

    map_ax = fig.add_axes((0.675, 0.30, 0.11, 0.12))
    map_ax.scatter(geo_x, geo_y, s=62, color=orange, edgecolor="white", linewidth=1.2, zorder=3)
    for index, (x, y) in enumerate(zip(geo_x, geo_y)):
        map_ax.annotate(f"S{index + 1}", (x, y), xytext=(4, 4), textcoords="offset points",
                        fontsize=6.5, color=ink, fontweight="bold")
    map_ax.set_aspect("equal", adjustable="datalim")
    map_ax.axis("off")
    ax.text(0.80, 0.405, "C  |  REAL STATION LOCATIONS", fontsize=9, fontweight="bold", color=ink)
    ax.text(0.80, 0.372, "Relative positions from latitude/longitude", fontsize=7.5, color=muted)
    ax.text(0.80, 0.337, "Coordinates are geographic; network view is schematic.", fontsize=7, color=muted)

    # Footer: distinguish graph topology from the attention values learned by the neural network.
    ax.add_patch(Circle((0.07, 0.15), 0.018, facecolor=ink, edgecolor="none", transform=ax.transAxes))
    ax.text(0.095, 0.15, "station node", fontsize=8.5, color=muted, va="center", transform=ax.transAxes)
    ax.add_patch(FancyArrowPatch((0.22, 0.15), (0.29, 0.15), transform=ax.transAxes,
                                 arrowstyle="-|>", mutation_scale=12, color=teal, linewidth=2))
    ax.text(0.305, 0.15, "allowed directed edge", fontsize=8.5, color=muted, va="center", transform=ax.transAxes)
    ax.add_patch(Circle((0.49, 0.15), 0.018, facecolor="#d9eee9", edgecolor=teal,
                        linewidth=1.5, transform=ax.transAxes))
    ax.text(0.515, 0.15, "GAT self-loop (added inside PyG)", fontsize=8.5, color=muted,
            va="center", transform=ax.transAxes)
    ax.text(0.72, 0.177, "Wind graph allows or blocks messages.", fontsize=8.7,
            fontweight="bold", color=ink, transform=ax.transAxes)
    ax.text(0.72, 0.115, "GAT learns the weight for each allowed message.", fontsize=8.2,
            color=muted, transform=ax.transAxes)
    ax.text(0.03, 0.035,
            "Snapshot from prepared data. The graph can change each hour; arrows show allowed message direction, not learned attention strength.",
            fontsize=8, color=muted, transform=ax.transAxes)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=220, facecolor=bg, bbox_inches="tight")
    plt.close(fig)
    print(f"saved: {args.output}")
    print(f"split={args.split} sample={args.sample_index} hour={hour_index} time={graph_time:%Y-%m-%d %H:%M} UTC")
    print(f"directed_edges={int(adjacency.sum())} encoded_wind_angle={wind_label}")
    print("edges=" + ", ".join(f"S{source + 1}->S{target + 1}" for source, target in edge_pairs))


if __name__ == "__main__":
    main()
