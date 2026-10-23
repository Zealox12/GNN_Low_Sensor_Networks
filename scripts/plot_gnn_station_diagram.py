import argparse
import csv
import sys
from datetime import datetime, timedelta
from pathlib import Path
import textwrap

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def add_panel(fig: plt.Figure, bounds: tuple[float, float, float, float]) -> None:
    fig.add_artist(
        FancyBboxPatch(
            (bounds[0], bounds[1]),
            bounds[2],
            bounds[3],
            boxstyle="round,pad=0.012,rounding_size=0.012",
            transform=fig.transFigure,
            facecolor="#ffffff",
            edgecolor="#d9e2e1",
            linewidth=1.0,
            zorder=-1,
        )
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Draw actual station locations and an hourly wind-graph snapshot."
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
    parser.add_argument(
        "--output", type=Path, default=PROJECT_ROOT / "docs/GNN_STATION_GNN_DIAGRAM.png"
    )
    args = parser.parse_args()
    args.data_dir = resolve_data_dir(args.variant, args.data_dir)
    args.split = normalize_split(args.split)

    graph_path = args.data_dir / args.split / "Wind_Graphs.npy"
    stations = load_stations(args.data_dir)
    sample_times = load_sample_times(args.data_dir, args.split)
    graphs = np.load(graph_path, mmap_mode="r")

    if len(stations) != 5:
        raise ValueError(f"expected 5 stations, found {len(stations)}")
    if not 0 <= args.sample_index < len(sample_times):
        raise IndexError(f"sample index is outside the {args.split} split")
    if graphs.shape[0] != len(sample_times) or graphs.shape[2:] != (5, 5):
        raise ValueError(f"unexpected graph array shape: {graphs.shape}")

    hourly_graphs = np.asarray(graphs[args.sample_index])
    edge_counts = hourly_graphs.sum(axis=(1, 2))
    hour_index = int(edge_counts.argmax())
    adjacency = hourly_graphs[hour_index]
    sample_start = datetime.strptime(
        sample_times[args.sample_index]["history_start"], "%Y-%m-%d %H:%M:%S"
    )
    graph_time = sample_start + timedelta(hours=hour_index)
    time_label = graph_time.strftime("%Y-%m-%d %H:%M UTC")

    latitudes = np.array([float(row["latitude"]) for row in stations])
    longitudes = np.array([float(row["longitude"]) for row in stations])
    center_lat = float(latitudes.mean())
    center_lon = float(longitudes.mean())
    x_km = (longitudes - center_lon) * 111.32 * np.cos(np.radians(center_lat))
    y_km = (latitudes - center_lat) * 110.57
    positions = np.column_stack((x_km, y_km))

    background = "#f2f6f4"
    ink = "#183638"
    muted = "#587071"
    teal = "#087f75"
    orange = "#d66b3d"
    fig = plt.figure(figsize=(16, 10), facecolor=background)
    fig.text(
        0.055, 0.955, "HOW THE WIND-GATED GNN CONNECTS KARACHI STATIONS",
        fontsize=20, fontweight="bold", color=ink, va="top",
    )
    fig.text(
        0.055, 0.917,
        "Real station coordinates and an hourly graph snapshot, followed by the forecasting path",
        fontsize=11, color=muted, va="top",
    )

    add_panel(fig, (0.045, 0.505, 0.535, 0.355))
    add_panel(fig, (0.595, 0.505, 0.36, 0.355))
    add_panel(fig, (0.045, 0.075, 0.91, 0.39))

    map_ax = fig.add_axes((0.065, 0.555, 0.335, 0.245))
    map_ax.set_title("A  |  STATION POSITIONS + HOURLY GRAPH", loc="left", fontsize=10, color=ink, pad=10)
    for source, target in np.argwhere(adjacency == 1):
        bend = 0.20 if source < target else -0.20
        map_ax.add_patch(
            FancyArrowPatch(
                positions[source], positions[target],
                arrowstyle="-|>", mutation_scale=13,
                connectionstyle=f"arc3,rad={bend}", shrinkA=13, shrinkB=13,
                linewidth=1.7, color=teal, alpha=0.83, zorder=2,
            )
        )
    map_ax.scatter(
        x_km, y_km, s=560, color=ink, edgecolor="white", linewidth=2, zorder=3
    )
    for index, (x, y) in enumerate(positions):
        map_ax.text(
            x, y, f"S{index + 1}", ha="center", va="center",
            color="white", fontweight="bold", fontsize=9, zorder=4,
        )
    padding_x = max(0.8, float(np.ptp(x_km)) * 0.18)
    padding_y = max(0.8, float(np.ptp(y_km)) * 0.18)
    map_ax.set_xlim(float(x_km.min()) - padding_x, float(x_km.max()) + padding_x)
    map_ax.set_ylim(float(y_km.min()) - padding_y, float(y_km.max()) + padding_y)
    map_ax.set_aspect("equal", adjustable="box")
    map_ax.set_xlabel("Local east-west distance (km)", fontsize=8, color=muted)
    map_ax.set_ylabel("Local north-south distance (km)", fontsize=8, color=muted)
    map_ax.tick_params(labelsize=7, colors=muted)
    map_ax.grid(color="#e6edeb", linewidth=0.8)
    for spine in map_ax.spines.values():
        spine.set_color("#d9e2e1")
    map_ax.text(
        0.02, -0.28,
        f"{time_label}  |  {int(edge_counts[hour_index])} directed links",
        transform=map_ax.transAxes, fontsize=8, color=muted,
    )

    key_ax = fig.add_axes((0.415, 0.55, 0.15, 0.255))
    key_ax.axis("off")
    key_ax.text(0, 1.0, "STATION KEY", fontsize=9, fontweight="bold", color=ink, va="top")
    for index, station in enumerate(stations):
        name = textwrap.fill(station["station_name"], width=21)
        key_ax.text(
            0, 0.86 - index * 0.19, f"S{index + 1}  {name}",
            fontsize=7.5, color=muted, va="top",
        )

    matrix_ax = fig.add_axes((0.625, 0.55, 0.295, 0.25))
    matrix_ax.set_title("B  |  ADJACENCY MATRIX A", loc="left", fontsize=10, color=ink, pad=10)
    matrix_ax.imshow(
        adjacency, cmap=ListedColormap(("#edf2f0", teal)), vmin=0, vmax=1, aspect="equal"
    )
    matrix_ax.set_xticks(range(5), [f"S{i + 1}" for i in range(5)], fontsize=8)
    matrix_ax.set_yticks(range(5), [f"S{i + 1}" for i in range(5)], fontsize=8)
    matrix_ax.xaxis.tick_top()
    matrix_ax.xaxis.set_label_position("top")
    matrix_ax.set_xlabel("TARGET  |  receives message", fontsize=8, color=muted, labelpad=7)
    matrix_ax.set_ylabel("SOURCE  |  sends message", fontsize=8, color=muted, labelpad=7)
    matrix_ax.set_xticks(np.arange(-0.5, 5, 1), minor=True)
    matrix_ax.set_yticks(np.arange(-0.5, 5, 1), minor=True)
    matrix_ax.grid(which="minor", color="white", linewidth=2)
    matrix_ax.tick_params(which="minor", bottom=False, left=False)
    for source in range(5):
        for target in range(5):
            value = int(adjacency[source, target])
            matrix_ax.text(
                target, source, str(value), ha="center", va="center", fontsize=9,
                fontweight="bold" if value else "normal",
                color="white" if value else "#a8b5b2",
            )
    matrix_ax.text(
        0.5, -0.22,
        "Rows send to columns. GAT adds self-loops separately.",
        transform=matrix_ax.transAxes, ha="center", fontsize=7.5, color=muted,
    )

    fig.text(
        0.07, 0.425, "C  |  HOW THE NETWORK TURNS INPUTS INTO FORECASTS",
        fontsize=11, fontweight="bold", color=ink,
    )
    flow_ax = fig.add_axes((0.07, 0.16, 0.86, 0.22))
    flow_ax.set_xlim(0, 1)
    flow_ax.set_ylim(0, 1)
    flow_ax.axis("off")
    blocks = [
        (0.00, 0.17, "PAST INPUTS", "24 hours x 5 stations\n7 features per station"),
        (0.205, 0.16, "SPATIAL GAT", "2 graph-attention layers\nmessages follow wind edges"),
        (0.40, 0.19, "TIME MODEL", "Bi-LSTM reads history\nGRU + attention predicts\n24 future hours"),
        (0.625, 0.17, "WEATHER FUSION", "Future temperature\nand humidity are added"),
        (0.83, 0.16, "FORECAST", "24 hours x 5 stations\n120 PM2.5 values"),
    ]
    for index, (left, width, heading, detail) in enumerate(blocks):
        fill = "#d9efea" if index in (1, 4) else "#f5f8f7"
        flow_ax.add_patch(
            FancyBboxPatch(
                (left, 0.22), width, 0.61,
                boxstyle="round,pad=0.012,rounding_size=0.025",
                facecolor=fill, edgecolor="#bdd4cf", linewidth=1.1,
            )
        )
        flow_ax.text(
            left + width / 2, 0.68, heading, ha="center", va="center",
            fontsize=8.3, fontweight="bold", color=ink,
        )
        flow_ax.text(
            left + width / 2, 0.44, detail, ha="center", va="center",
            fontsize=7.2, color=muted, linespacing=1.35,
        )
        if index < len(blocks) - 1:
            next_left = blocks[index + 1][0]
            flow_ax.add_patch(
                FancyArrowPatch(
                    (left + width + 0.005, 0.525), (next_left - 0.005, 0.525),
                    arrowstyle="-|>", mutation_scale=12, color=orange, linewidth=1.8,
                )
            )
    flow_ax.text(
        0.5, 0.04,
        "GAT attention learns which connected stations matter; temporal attention learns which past hours matter.",
        ha="center", fontsize=8.4, color=ink,
    )

    fig.text(
        0.055, 0.035,
        "Actual graph snapshot from prepared training data. Links change hourly; arrows show allowed direction, not learned attention strength.",
        fontsize=8, color=muted,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=190, facecolor=background, bbox_inches="tight")
    plt.close(fig)
    print(f"saved: {args.output}")
    print(f"sample: {args.split}[{args.sample_index}], graph time: {time_label}")
    print(f"directed edges: {int(edge_counts[hour_index])}")


if __name__ == "__main__":
    main()