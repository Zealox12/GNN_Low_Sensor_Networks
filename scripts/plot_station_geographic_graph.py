import argparse
import csv
import sys
from datetime import datetime, timedelta
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
DEFAULT_OUTPUT = PROJECT_ROOT / "docs/STATION_GEOGRAPHIC_GRAPH.png"


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    earth_radius_km = 6371.0
    lat1_rad, lat2_rad = np.radians([lat1, lat2])
    delta_lat = np.radians(lat2 - lat1)
    delta_lon = np.radians(lon2 - lon1)
    value = (
        np.sin(delta_lat / 2) ** 2
        + np.cos(lat1_rad) * np.cos(lat2_rad) * np.sin(delta_lon / 2) ** 2
    )
    return float(2 * earth_radius_km * np.arcsin(np.sqrt(value)))


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Plot station coordinates and the actual saved directed graph for one hour."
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
    parser.add_argument("--hour-index", type=int, default=0)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    args.data_dir = resolve_data_dir(args.variant, args.data_dir)
    args.split = normalize_split(args.split)

    stations = load_stations(args.data_dir)
    sample_times = load_sample_times(args.data_dir, args.split)
    adjacency_all = np.load(args.data_dir / args.split / "Wind_Graphs.npy", mmap_mode="r")

    if len(stations) != 5:
        raise ValueError(f"expected 5 station records, found {len(stations)}")
    if not 0 <= args.sample_index < len(sample_times):
        raise IndexError(f"sample index {args.sample_index} is outside the {args.split} split")
    if not 0 <= args.hour_index < 24:
        raise ValueError("hour index must be from 0 to 23")
    if adjacency_all.shape != (len(sample_times), 24, 5, 5):
        raise ValueError(f"unexpected graph array shape: {adjacency_all.shape}")

    adjacency = np.asarray(adjacency_all[args.sample_index, args.hour_index])
    if not np.isin(adjacency, (0, 1)).all():
        raise ValueError("expected a binary adjacency matrix")

    sample_start = datetime.strptime(
        sample_times[args.sample_index]["history_start"], "%Y-%m-%d %H:%M:%S"
    )
    graph_time = sample_start + timedelta(hours=args.hour_index)
    latitudes = np.array([float(station["latitude"]) for station in stations])
    longitudes = np.array([float(station["longitude"]) for station in stations])

    edges = []
    for source, target in np.argwhere(adjacency == 1):
        distance = haversine_km(
            latitudes[source], longitudes[source], latitudes[target], longitudes[target]
        )
        edges.append((int(source), int(target), distance))

    background = "#f3f6f4"
    ink = "#19383a"
    muted = "#577071"
    grid = "#dce7e3"
    source_colors = {3: "#c45635", 4: "#236b98"}
    fig = plt.figure(figsize=(17, 11), facecolor=background)
    fig.suptitle(
        "KARACHI STATIONS ON THE MAP",
        x=0.06, y=0.965, ha="left", fontsize=23, fontweight="bold", color=ink,
    )
    fig.text(
        0.06, 0.925,
        f"WIND-GRAPH SNAPSHOT  |  {graph_time:%d %B %Y, %H:%M UTC}  |  {len(edges)} directed edges",
        fontsize=11, color=muted,
    )

    map_ax = fig.add_axes((0.065, 0.16, 0.56, 0.70), facecolor="#fbfdfc")
    map_ax.set_title("Station coordinates and permitted message directions", loc="left",
                     fontsize=13, fontweight="bold", color=ink, pad=15)
    latitude_center = float(latitudes.mean())
    longitude_span = max(float(np.ptp(longitudes)), 0.035)
    latitude_span = max(float(np.ptp(latitudes)), 0.05)
    x_margin = longitude_span * 0.28
    y_margin = latitude_span * 0.22
    map_ax.set_xlim(float(longitudes.min()) - x_margin, float(longitudes.max()) + x_margin)
    map_ax.set_ylim(float(latitudes.min()) - y_margin, float(latitudes.max()) + y_margin)
    map_ax.set_aspect(1 / np.cos(np.radians(latitude_center)), adjustable="box")
    map_ax.set_xlabel("Longitude (degrees east)", fontsize=10, color=ink, labelpad=10)
    map_ax.set_ylabel("Latitude (degrees north)", fontsize=10, color=ink, labelpad=10)
    map_ax.grid(color=grid, linewidth=0.9)
    map_ax.tick_params(colors=muted, labelsize=9)
    for spine in map_ax.spines.values():
        spine.set_color(grid)

    curve_radii = {
        (3, 0): 0.16,
        (3, 2): -0.12,
        (4, 0): 0.25,
        (4, 1): -0.10,
        (4, 2): -0.25,
        (4, 3): -0.13,
    }
    for source, target, _distance in edges:
        color = source_colors.get(source, "#087f75")
        map_ax.add_patch(
            FancyArrowPatch(
                (longitudes[source], latitudes[source]),
                (longitudes[target], latitudes[target]),
                arrowstyle="-|>", mutation_scale=19,
                connectionstyle=f"arc3,rad={curve_radii.get((source, target), 0.12)}",
                shrinkA=12, shrinkB=13, linewidth=2.3,
                color=color, alpha=0.9, zorder=2,
            )
        )

    label_offsets = [(10, 11), (12, -22), (11, 10), (10, -20), (-82, -3)]
    map_ax.scatter(
        longitudes, latitudes, s=210, color=ink, edgecolor="white", linewidth=2.5, zorder=4
    )
    for index, (longitude, latitude) in enumerate(zip(longitudes, latitudes)):
        map_ax.annotate(
            f"S{index + 1}", (longitude, latitude), xytext=label_offsets[index],
            textcoords="offset points", fontsize=9, fontweight="bold", color=ink,
            bbox={"boxstyle": "round,pad=0.3", "facecolor": "white", "edgecolor": grid, "alpha": 0.96},
            arrowprops={"arrowstyle": "-", "color": "#8ba09c", "lw": 0.8},
            zorder=5,
        )

    # The coordinate axes provide the geographic scale; the north arrow fixes orientation.
    map_ax.annotate(
        "N", xy=(0.94, 0.93), xytext=(0.94, 0.80), xycoords="axes fraction",
        ha="center", va="center", fontsize=10, fontweight="bold", color=ink,
        arrowprops={"arrowstyle": "-|>", "color": ink, "lw": 1.8},
    )

    info_ax = fig.add_axes((0.67, 0.17, 0.28, 0.69))
    info_ax.set_xlim(0, 1)
    info_ax.set_ylim(0, 1)
    info_ax.axis("off")
    info_ax.add_patch(
        FancyBboxPatch((0, 0), 1, 1, boxstyle="round,pad=0.02,rounding_size=0.025",
                       transform=info_ax.transAxes, facecolor="white", edgecolor=grid, linewidth=1.2)
    )
    info_ax.text(0.07, 0.95, "STATION KEY", fontsize=12, fontweight="bold", color=ink, va="top")
    for index, station in enumerate(stations):
        y = 0.885 - index * 0.095
        info_ax.text(0.07, y, f"S{index + 1}  |  {station['station_name']}",
                     fontsize=9, fontweight="bold", color=ink, va="top")
        info_ax.text(
            0.07, y - 0.032,
            f"Lat {float(station['latitude']):.6f}°   Lon {float(station['longitude']):.6f}°",
            fontsize=8, color=muted, va="top",
        )

    info_ax.plot([0.07, 0.93], [0.39, 0.39], color=grid, linewidth=1)
    info_ax.text(0.07, 0.36, "EDGES IN THIS SNAPSHOT", fontsize=11,
                 fontweight="bold", color=ink, va="top")
    edge_y = 0.305
    for edge_number, (source, target, distance) in enumerate(edges):
        color = source_colors.get(source, "#087f75")
        info_ax.annotate(
            "", xy=(0.24, edge_y + 0.002), xytext=(0.07, edge_y + 0.002),
            arrowprops={"arrowstyle": "-|>", "color": color, "lw": 2.0},
        )
        info_ax.text(0.28, edge_y, f"S{source + 1}  →  S{target + 1}",
                     fontsize=9, color=ink, va="center")
        info_ax.text(0.91, edge_y, f"{distance:.1f} km", fontsize=8, color=muted,
                     ha="right", va="center")
        edge_y -= 0.042

    info_ax.plot([0.07, 0.93], [0.035, 0.035], color=grid, linewidth=1)
    info_ax.text(
        0.07, 0.02,
        "Distance is geographic context, not the edge rule.",
        fontsize=7.7, color=muted, va="bottom",
    )

    fig.text(
        0.065, 0.08,
        "Orange arrows originate at S4; blue arrows originate at S5. Each arrow shows an allowed source-to-target model message, not a pollution path or attention weight.",
        fontsize=9, color=ink,
    )
    fig.text(
        0.065, 0.045,
        "Edges come from the prepared binary wind graph (metadata records a ±45° cone). GAT learns the weight of each allowed edge; its self-loops are added internally.",
        fontsize=8.5, color=muted,
    )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=220, facecolor=background, bbox_inches="tight")
    plt.close(fig)
    print(f"saved: {args.output}")
    print(f"time: {graph_time:%Y-%m-%d %H:%M} UTC")
    print("edges: " + ", ".join(f"S{s + 1}->S{t + 1}" for s, t, _ in edges))


if __name__ == "__main__":
    main()