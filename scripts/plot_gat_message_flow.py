import argparse
import csv
import json
import sys
from datetime import datetime
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.colors import ListedColormap
from matplotlib.patches import Arc, Circle, FancyArrowPatch, Rectangle


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def main() -> None:
    from src.models.wind_gated_stgnn import WindGatedSTGNN

    from scripts.plot_data_utils import (
        add_variant_data_arguments,
        load_sample_times,
        normalize_split,
        resolve_data_dir,
    )

    parser = argparse.ArgumentParser(description="Plot a saved GAT message-flow example.")
    add_variant_data_arguments(parser)
    parser.add_argument("--split", choices=("train", "val", "validation", "test"), default="train")
    args = parser.parse_args()
    data_dir = resolve_data_dir(args.variant, args.data_dir)
    split = normalize_split(args.split)
    checkpoint_path = PROJECT_ROOT / "artifacts/checkpoints/wind_gated_stgnn.pt"
    x = torch.from_numpy(np.array(np.load(data_dir / split / "X_history.npy", mmap_mode="r")[:1], copy=True))
    adjacency = torch.from_numpy(
        np.array(np.load(data_dir / split / "Wind_Graphs.npy", mmap_mode="r")[:1], copy=True)
    )
    future = torch.from_numpy(
        np.array(np.load(data_dir / split / "Future_Meteo.npy", mmap_mode="r")[:1], copy=True)
    )
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    model = WindGatedSTGNN(**checkpoint["model_config"])
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    with torch.no_grad():
        _prediction, (edge_index, alpha) = model(x, adjacency, future, return_attention=True)

    target_station = 0
    hour_index = 0
    node_offset = hour_index * 5
    local_edges = edge_index - node_offset
    in_hour = (local_edges >= 0).all(dim=0) & (local_edges < 5).all(dim=0)
    incoming_target = in_hour & (local_edges[1] == target_station)
    sources = local_edges[0, incoming_target].cpu().numpy()
    weights = alpha[incoming_target].cpu().numpy()
    order = np.argsort(sources)
    sources = sources[order]
    weights = weights[order]
    expected_sources = np.array([0, 3, 4])
    if not np.array_equal(sources, expected_sources):
        raise ValueError(f"unexpected S1 incoming sources: {sources.tolist()}")
    if weights.shape != (3, 2) or not np.allclose(weights.sum(axis=0), 1.0, atol=1e-5):
        raise ValueError(f"unexpected attention weights for S1: {weights}")

    sample_time = load_sample_times(data_dir, split)[0]
    timestamp = datetime.strptime(sample_time["history_start"], "%Y-%m-%d %H:%M:%S")
    matrix = adjacency[0, hour_index].numpy()

    bg = "#f3f6f4"
    ink = "#183638"
    muted = "#587071"
    teal = "#087f75"
    orange = "#c45635"
    blue = "#3479a3"
    red = "#ba4944"
    grid = "#dce7e3"

    fig = plt.figure(figsize=(16, 10), facecolor=bg)
    fig.text(0.05, 0.955, "HOW A GAT MESSAGE WORKS", fontsize=23,
             fontweight="bold", color=ink, va="top")
    fig.text(
        0.052, 0.915,
        f"Actual example · target S1 · first training window · {timestamp:%d %b %Y, %H:%M} UTC · final GAT layer",
        fontsize=10.5, color=muted, va="top",
    )

    matrix_ax = fig.add_axes((0.055, 0.53, 0.24, 0.30))
    matrix_ax.set_title("1  |  BINARY GRAPH INPUT", loc="left", fontsize=11,
                        fontweight="bold", color=ink, pad=10)
    matrix_ax.imshow(matrix, cmap=ListedColormap(("#edf2f0", teal)), vmin=0, vmax=1)
    matrix_ax.add_patch(Rectangle((-0.5, -0.5), 1, 5, fill=False, edgecolor=orange, linewidth=2.5, zorder=5))
    matrix_ax.add_patch(Rectangle((-0.5, -0.5), 1, 5, fill=False, edgecolor=orange, linewidth=2.2))
    matrix_ax.set_xticks(range(5), [f"S{i + 1}" for i in range(5)], fontsize=8)
    matrix_ax.set_yticks(range(5), [f"S{i + 1}" for i in range(5)], fontsize=8)
    matrix_ax.xaxis.tick_top()
    matrix_ax.xaxis.set_label_position("top")
    matrix_ax.set_xlabel("TARGET", fontsize=8, color=muted, labelpad=6)
    matrix_ax.set_ylabel("SOURCE", fontsize=8, color=muted, labelpad=6)
    matrix_ax.set_xticks(np.arange(-0.5, 5, 1), minor=True)
    matrix_ax.set_yticks(np.arange(-0.5, 5, 1), minor=True)
    matrix_ax.grid(which="minor", color="white", linewidth=2)
    matrix_ax.tick_params(which="minor", bottom=False, left=False)
    for source in range(5):
        for target in range(5):
            value = int(matrix[source, target])
            matrix_ax.text(target, source, str(value), ha="center", va="center", fontsize=9,
                           color="white" if value else "#91a3a0",
                           fontweight="bold" if value else "normal")
    matrix_ax.text(0.5, -0.25, "Orange outline = incoming edges for S1",
                   transform=matrix_ax.transAxes, ha="center", fontsize=7.5, color=muted)

    graph_ax = fig.add_axes((0.34, 0.53, 0.29, 0.30))
    graph_ax.set_xlim(0, 1)
    graph_ax.set_ylim(0, 1)
    graph_ax.axis("off")
    graph_ax.set_title("2  |  ALLOWED MESSAGES TO S1", loc="left", fontsize=11,
                       fontweight="bold", color=ink, pad=10)
    node_positions = {0: (0.78, 0.52), 1: (0.30, 0.88), 3: (0.16, 0.22), 4: (0.16, 0.72)}
    for source, color, bend in ((3, orange, -0.08), (4, blue, 0.08)):
        graph_ax.add_patch(FancyArrowPatch(
            node_positions[source], node_positions[0], arrowstyle="-|>", mutation_scale=17,
            connectionstyle=f"arc3,rad={bend}", shrinkA=24, shrinkB=25,
            color=color, linewidth=2.6, zorder=2,
        ))
    graph_ax.add_patch(Arc((0.78, 0.52), 0.24, 0.24, theta1=35, theta2=320,
                           color=teal, linewidth=2.2, zorder=2))
    graph_ax.add_patch(FancyArrowPatch(
        (0.86, 0.43), (0.88, 0.46), arrowstyle="-|>", mutation_scale=12,
        color=teal, linewidth=1.8, zorder=2,
    ))
    graph_ax.add_patch(FancyArrowPatch(
        node_positions[1], node_positions[0], arrowstyle="-|>", mutation_scale=15,
        connectionstyle="arc3,rad=-0.12", shrinkA=24, shrinkB=25,
        color=red, linewidth=1.7, linestyle="--", alpha=0.75, zorder=1,
    ))
    for node, (x_pos, y_pos) in node_positions.items():
        active = node != 1
        face = ink if node == 0 else "#ffffff" if active else "#f8e9e7"
        edge = orange if node == 3 else blue if node == 4 else red if node == 1 else ink
        graph_ax.add_patch(Circle((x_pos, y_pos), 0.075, facecolor=face,
                                  edgecolor=edge, linewidth=2, zorder=3))
        graph_ax.text(x_pos, y_pos, f"S{node + 1}", ha="center", va="center",
                      fontsize=9, color="white" if node == 0 else ink,
                      fontweight="bold", zorder=4)
    graph_ax.text(0.30, 0.95, "A[S2,S1] = 0 · blocked", fontsize=7.5, color=red, ha="center")
    graph_ax.text(0.91, 0.66, "self-loop", fontsize=7.5, color=teal, ha="center")
    graph_ax.text(0.15, 0.07, "An edge carries a feature message, not a pollution parcel.",
                  fontsize=7.5, color=muted)

    weights_ax = fig.add_axes((0.68, 0.55, 0.27, 0.27))
    weights_ax.set_title("3  |  LEARNED ATTENTION FOR S1", loc="left", fontsize=11,
                         fontweight="bold", color=ink, pad=10)
    source_names = ["S1 self", "S4", "S5"]
    y_positions = np.array([2, 1, 0], dtype=float)
    head_colors = ["#3479a3", "#c45635"]
    offsets = [-0.12, 0.12]
    for head in range(2):
        bars = weights_ax.barh(
            y_positions + offsets[head], weights[:, head], height=0.20,
            color=head_colors[head], label=f"Head {head + 1}",
        )
        for bar, value in zip(bars, weights[:, head]):
            weights_ax.text(value + 0.015, bar.get_y() + bar.get_height() / 2,
                            f"{value:.3f}", va="center", fontsize=7.5, color=ink)
    weights_ax.set_yticks(y_positions, source_names, fontsize=8)
    weights_ax.set_xlim(0, max(0.65, float(weights.max()) + 0.16))
    weights_ax.set_xlabel("Attention weight α  (per head sums to 1)", fontsize=8, color=muted)
    weights_ax.grid(axis="x", color=grid, linewidth=0.8)
    weights_ax.set_axisbelow(True)
    weights_ax.legend(loc="lower right", frameon=False, fontsize=7.5)
    weights_ax.tick_params(axis="x", labelsize=7, colors=muted)
    for spine in weights_ax.spines.values():
        spine.set_color(grid)

    fig.text(0.055, 0.435, "4  |  INSIDE THE GAT LAYER", fontsize=11,
             fontweight="bold", color=ink)
    steps = [
        (0.055, 0.25, 0.19, "TRANSFORM", "zᵢ = W xᵢ\nproject node features"),
        (0.285, 0.25, 0.19, "SCORE", "eᵢⱼ = LeakyReLU(…)\ncompare source + target"),
        (0.515, 0.25, 0.19, "NORMALIZE", "αᵢⱼ = softmax(eᵢⱼ)\nweights for target S1"),
        (0.745, 0.25, 0.20, "AGGREGATE", "h′₁ = Σ αᵢ₁ zᵢ\nnew S1 representation"),
    ]
    for x_pos, y_pos, width, title, body in steps:
        fig.patches.append(plt.matplotlib.patches.FancyBboxPatch(
            (x_pos, y_pos), width, 0.13,
            boxstyle="round,pad=0.008,rounding_size=0.015",
            transform=fig.transFigure, facecolor="white", edgecolor=grid,
            linewidth=1.1, zorder=1,
        ))
        fig.text(x_pos + 0.015, y_pos + 0.092, title, fontsize=8.5,
                 fontweight="bold", color=ink, zorder=2)
        fig.text(x_pos + 0.015, y_pos + 0.03, body, fontsize=8,
                 color=muted, linespacing=1.25, zorder=2)
    for start_x, end_x in ((0.245, 0.282), (0.475, 0.512), (0.705, 0.742)):
        fig.patches.append(FancyArrowPatch(
            (start_x, 0.315), (end_x, 0.315), transform=fig.transFigure,
            arrowstyle="-|>", mutation_scale=12, color=orange, linewidth=1.7,
        ))

    fig.text(
        0.055, 0.145,
        "MESSAGE = a transformed vector of learned station features (pollution + weather context), passed along an allowed edge and weighted before aggregation.",
        fontsize=9, fontweight="bold", color=ink,
    )
    fig.text(
        0.055, 0.105,
        "BINARY GRAPH: 1 means the source-to-target message is allowed; 0 means it is excluded. A 1 is not a strength. GAT attention α supplies the learned strength.",
        fontsize=8.5, color=muted,
    )
    fig.text(
        0.055, 0.065,
        "Bars show actual final-layer attention from the saved checkpoint for this sample/hour. The two heads have separate learned weights; self-loops are added by PyG.",
        fontsize=8, color=muted,
    )

    output_path = PROJECT_ROOT / "docs/GAT_MESSAGE_FLOW.png"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=210, facecolor=bg, bbox_inches="tight")
    plt.close(fig)
    print(f"saved: {output_path}")
    print(f"sample={split}[0] hour=0 target=S1 incoming={sources.tolist()}")
    print("head_attention=" + np.array2string(weights, precision=4))


if __name__ == "__main__":
    main()