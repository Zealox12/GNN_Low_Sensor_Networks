import argparse
import csv
import sys
from datetime import datetime
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def add_box(ax: plt.Axes, bounds: tuple[float, float, float, float], title: str,
            body: str, edge: str, body_size: float = 8.5) -> None:
    x, y, width, height = bounds
    ax.add_patch(FancyBboxPatch(
        (x, y), width, height, boxstyle="round,pad=0.012,rounding_size=0.018",
        facecolor="white", edgecolor=edge, linewidth=1.3,
    ))
    ax.text(x + 0.02, y + height - 0.025, title, fontsize=9.5,
            fontweight="bold", color="#19383a", va="top")
    ax.text(x + 0.02, y + height - 0.063, body, fontsize=body_size,
            color="#5d7373", va="top", linespacing=1.35)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Visualize a real station's GAT sequence and Bi-LSTM encoding."
    )
    from scripts.plot_data_utils import add_variant_data_arguments, load_sample_times, load_stations, resolve_data_dir

    add_variant_data_arguments(parser)
    parser.add_argument("--sample-index", type=int, default=0)
    parser.add_argument("--station-index", type=int, default=0)
    parser.add_argument("--checkpoint", type=Path, default=PROJECT_ROOT / "artifacts/checkpoints/wind_gated_stgnn.pt")
    parser.add_argument("--output", type=Path, default=PROJECT_ROOT / "docs/BILSTM_WORKING.png")
    args = parser.parse_args()
    args.data_dir = resolve_data_dir(args.variant, args.data_dir)

    from src.models.wind_gated_stgnn import WindGatedSTGNN

    train_dir = args.data_dir / "train"
    x_all = np.load(train_dir / "X_history.npy", mmap_mode="r")
    adjacency_all = np.load(train_dir / "Wind_Graphs.npy", mmap_mode="r")
    if not 0 <= args.sample_index < x_all.shape[0]:
        raise IndexError(f"sample index {args.sample_index} is outside the training split")
    if not 0 <= args.station_index < 5:
        raise ValueError("station index must be from 0 to 4")

    stations = load_stations(args.data_dir)
    sample_times = load_sample_times(args.data_dir, "train")
    checkpoint = torch.load(args.checkpoint, map_location="cpu")
    model = WindGatedSTGNN(**checkpoint["model_config"])
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    x = torch.from_numpy(np.array(x_all[args.sample_index:args.sample_index + 1], copy=True))
    adjacency = torch.from_numpy(
        np.array(adjacency_all[args.sample_index:args.sample_index + 1], copy=True)
    )
    with torch.no_grad():
        spatial = model.spatial(x, adjacency)
        station_sequences = spatial.permute(0, 2, 1, 3).reshape(5, 24, 16)
        encoded, (hidden, cell) = model.temporal.encoder(station_sequences)
        joined_final_state = torch.cat((hidden[0], hidden[1]), dim=-1)
        gru_initial_state = torch.tanh(model.temporal.initial_state(joined_final_state))

    station_index = args.station_index
    input_heatmap = station_sequences[station_index].cpu().numpy().T
    output_heatmap = encoded[station_index].cpu().numpy().T
    if input_heatmap.shape != (16, 24) or output_heatmap.shape != (64, 24):
        raise ValueError(f"unexpected Bi-LSTM heatmap shapes: {input_heatmap.shape}, {output_heatmap.shape}")
    if not np.isfinite(output_heatmap).all():
        raise ValueError("Bi-LSTM output contains non-finite values")

    start = datetime.strptime(sample_times[args.sample_index]["history_start"], "%Y-%m-%d %H:%M:%S")
    station_name = stations[station_index]["station_name"]
    colors = {"ink": "#19383a", "muted": "#5d7373", "grid": "#dce7e3", "teal": "#087f75",
              "blue": "#3479a3", "orange": "#c45635", "bg": "#f3f6f4"}

    fig = plt.figure(figsize=(16, 11), facecolor=colors["bg"])
    fig.text(0.05, 0.965, "HOW THE Bi-LSTM READS A STATION'S HISTORY",
             fontsize=21, fontweight="bold", color=colors["ink"], va="top")
    fig.text(0.052, 0.927,
             f"Actual checkpoint activations · train[{args.sample_index}] · S{station_index + 1}: {station_name} · {start:%d %b %Y}",
             fontsize=10.5, color=colors["muted"], va="top")

    input_ax = fig.add_axes((0.075, 0.64, 0.34, 0.22))
    input_ax.set_title("A  |  INPUT FROM SPATIAL GAT · 24 × 16", loc="left",
                       fontsize=10, fontweight="bold", color=colors["ink"], pad=9)
    input_limit = max(float(np.abs(input_heatmap).max()), 1e-6)
    input_image = input_ax.imshow(input_heatmap, aspect="auto", interpolation="nearest",
                                  cmap="RdBu_r", vmin=-input_limit, vmax=input_limit)
    input_ax.set_ylabel("GAT feature channel", fontsize=8, color=colors["muted"])
    input_ax.set_xlabel("History hour", fontsize=8, color=colors["muted"])
    input_ax.set_xticks([0, 5, 11, 17, 23], ["1", "6", "12", "18", "24"])
    input_ax.set_yticks([0, 3, 7, 11, 15], ["1", "4", "8", "12", "16"])
    input_ax.tick_params(labelsize=7, colors=colors["muted"])
    fig.colorbar(input_image, ax=input_ax, fraction=0.045, pad=0.025).ax.tick_params(labelsize=6)

    output_ax = fig.add_axes((0.555, 0.64, 0.34, 0.22))
    output_ax.set_title("B  |  OUTPUT · 24 × 64  (32 FORWARD + 32 BACKWARD)", loc="left",
                        fontsize=10, fontweight="bold", color=colors["ink"], pad=9)
    output_limit = max(float(np.abs(output_heatmap).max()), 1e-6)
    output_image = output_ax.imshow(output_heatmap, aspect="auto", interpolation="nearest",
                                    cmap="RdBu_r", vmin=-output_limit, vmax=output_limit)
    output_ax.axhline(31.5, color="#ffffff", linewidth=1.5)
    output_ax.set_ylabel("Encoded channel", fontsize=8, color=colors["muted"])
    output_ax.set_xlabel("History hour", fontsize=8, color=colors["muted"])
    output_ax.set_xticks([0, 5, 11, 17, 23], ["1", "6", "12", "18", "24"])
    output_ax.set_yticks([0, 15, 31, 47, 63], ["1", "16", "32", "48", "64"])
    output_ax.tick_params(labelsize=7, colors=colors["muted"])
    fig.colorbar(output_image, ax=output_ax, fraction=0.045, pad=0.07).ax.tick_params(labelsize=6)

    time_ax = fig.add_axes((0.06, 0.43, 0.88, 0.12))
    time_ax.set_xlim(0, 1)
    time_ax.set_ylim(0, 1)
    time_ax.axis("off")
    time_ax.text(0.01, 0.99, "C  |  TWO DIRECTIONS, SAME 24 KNOWN HOURS", fontsize=10,
                 fontweight="bold", color=colors["ink"], va="top")
    step_x = np.linspace(0.12, 0.89, 7)
    labels = ["Hour 1", "Hour 4", "Hour 8", "Hour 12", "Hour 16", "Hour 20", "Hour 24"]
    for x_pos, label in zip(step_x, labels):
        time_ax.add_patch(plt.matplotlib.patches.FancyBboxPatch(
            (x_pos - 0.035, 0.37), 0.07, 0.22,
            boxstyle="round,pad=0.004,rounding_size=0.01",
            facecolor="white", edgecolor=colors["grid"], linewidth=0.8,
        ))
        time_ax.text(x_pos, 0.48, label, ha="center", va="center", fontsize=7,
                     color=colors["muted"])
    time_ax.add_patch(FancyArrowPatch((0.12, 0.72), (0.89, 0.72), arrowstyle="-|>",
                                      mutation_scale=12, linewidth=2, color=colors["blue"]))
    time_ax.text(0.01, 0.72, "Forward", ha="left", va="center", fontsize=8,
                 fontweight="bold", color=colors["blue"])
    time_ax.add_patch(FancyArrowPatch((0.89, 0.18), (0.12, 0.18), arrowstyle="-|>",
                                      mutation_scale=12, linewidth=2, color=colors["orange"]))
    time_ax.text(0.91, 0.18, "Backward", ha="left", va="center", fontsize=8,
                 fontweight="bold", color=colors["orange"])

    gates_ax = fig.add_axes((0.055, 0.11, 0.50, 0.26))
    gates_ax.axis("off")
    gates_ax.add_patch(plt.matplotlib.patches.FancyBboxPatch(
        (0, 0), 1, 1, transform=gates_ax.transAxes,
        boxstyle="round,pad=0.012,rounding_size=0.02",
        facecolor="white", edgecolor=colors["grid"], linewidth=1.1,
    ))
    gates_ax.text(0.04, 0.92, "D  |  INSIDE ONE LSTM CELL", fontsize=10,
                  fontweight="bold", color=colors["ink"], va="top", transform=gates_ax.transAxes)
    gate_lines = [
        ("Forget gate", "fₜ = σ(Wf xₜ + Uf hₜ₋₁ + bf)", "How much old memory to keep"),
        ("Input gate", "iₜ = σ(Wi xₜ + Ui hₜ₋₁ + bi)", "How much new information to write"),
        ("Candidate", "gₜ = tanh(Wg xₜ + Ug hₜ₋₁ + bg)", "Possible new memory content"),
        ("Output gate", "oₜ = σ(Wo xₜ + Uo hₜ₋₁ + bo)", "How much memory to expose"),
    ]
    for index, (name, formula, meaning) in enumerate(gate_lines):
        y = 0.76 - index * 0.17
        gates_ax.text(0.04, y, name, fontsize=8, fontweight="bold", color=colors["teal"],
                      va="center", transform=gates_ax.transAxes)
        gates_ax.text(0.28, y, formula, fontsize=8, color=colors["ink"],
                      va="center", transform=gates_ax.transAxes)
        gates_ax.text(0.28, y - 0.055, meaning, fontsize=7, color=colors["muted"],
                      va="center", transform=gates_ax.transAxes)
    gates_ax.text(
        0.04, 0.035,
        "Memory update: cₜ = fₜ ⊙ cₜ₋₁ + iₜ ⊙ gₜ     Output: hₜ = oₜ ⊙ tanh(cₜ)",
        fontsize=7.4, fontweight="bold", color=colors["ink"], va="bottom",
        transform=gates_ax.transAxes,
    )

    init_ax = fig.add_axes((0.60, 0.11, 0.35, 0.26))
    init_ax.axis("off")
    init_ax.add_patch(plt.matplotlib.patches.FancyBboxPatch(
        (0, 0), 1, 1, transform=init_ax.transAxes,
        boxstyle="round,pad=0.012,rounding_size=0.02",
        facecolor="white", edgecolor=colors["grid"], linewidth=1.1,
    ))
    init_ax.text(0.05, 0.92, "E  |  ENCODER STATE STARTS THE GRU", fontsize=10,
                 fontweight="bold", color=colors["ink"], va="top", transform=init_ax.transAxes)
    state_boxes = [
        (0.04, 0.48, 0.22, 0.25, "Forward final", "32 values", colors["blue"]),
        (0.04, 0.16, 0.22, 0.25, "Backward final", "32 values", colors["orange"]),
        (0.39, 0.32, 0.23, 0.29, "Join + project", "64 → 64\nLinear + tanh", colors["teal"]),
        (0.73, 0.32, 0.22, 0.29, "GRU state 0", "64 values", colors["ink"]),
    ]
    for x_pos, y_pos, width, height, title, body, edge in state_boxes:
        init_ax.add_patch(plt.matplotlib.patches.FancyBboxPatch(
            (x_pos, y_pos), width, height, transform=init_ax.transAxes,
            boxstyle="round,pad=0.008,rounding_size=0.015",
            facecolor="#f8fbfa", edgecolor=edge, linewidth=1,
        ))
        init_ax.text(x_pos + width / 2, y_pos + height * 0.68, title, ha="center",
                     fontsize=7.2, fontweight="bold", color=edge, transform=init_ax.transAxes)
        init_ax.text(x_pos + width / 2, y_pos + height * 0.32, body, ha="center",
                     fontsize=7.2, color=colors["muted"], transform=init_ax.transAxes)
    for start, end in (((0.27, 0.60), (0.38, 0.49)), ((0.27, 0.28), (0.38, 0.43)),
                       ((0.63, 0.46), (0.72, 0.46))):
        init_ax.add_patch(FancyArrowPatch(start, end, transform=init_ax.transAxes,
                                          arrowstyle="-|>", mutation_scale=10,
                                          color=colors["muted"], linewidth=1.3))

    fig.text(0.06, 0.055,
             "Bi-LSTM reads the observed history in both directions; it does not look at future target values. Each output hour has 32 forward + 32 backward features.",
             fontsize=8.5, color=colors["muted"])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=210, facecolor=colors["bg"], bbox_inches="tight")
    plt.close(fig)
    print(f"saved: {args.output}")
    print(f"sample=train[{args.sample_index}] station=S{station_index + 1} name={station_name}")
    print(f"GAT sequence={tuple(input_heatmap.T.shape)} BiLSTM output={tuple(output_heatmap.T.shape)}")
    print(f"hidden={tuple(hidden.shape)} cell={tuple(cell.shape)} GRU init={tuple(gru_initial_state.shape)}")


if __name__ == "__main__":
    main()