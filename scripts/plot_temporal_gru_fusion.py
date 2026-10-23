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


def add_panel(fig: plt.Figure, x: float, y: float, width: float, height: float) -> None:
    fig.patches.append(FancyBboxPatch(
        (x, y), width, height,
        boxstyle="round,pad=0.012,rounding_size=0.018",
        transform=fig.transFigure, facecolor="white", edgecolor="#dce7e3",
        linewidth=1.1, zorder=-1,
    ))


def add_flow_box(ax: plt.Axes, x: float, y: float, width: float, height: float,
                 title: str, detail: str, edge: str, fontsize: float = 7.5) -> None:
    ax.add_patch(FancyBboxPatch(
        (x, y), width, height, boxstyle="round,pad=0.008,rounding_size=0.02",
        facecolor="white", edgecolor=edge, linewidth=1.2,
    ))
    ax.text(x + width / 2, y + height * 0.68, title, ha="center", va="center",
            fontsize=8, fontweight="bold", color=edge)
    ax.text(x + width / 2, y + height * 0.30, detail, ha="center", va="center",
            fontsize=fontsize, color="#587071", linespacing=1.25)


def arrow(ax: plt.Axes, start: tuple[float, float], end: tuple[float, float], color: str) -> None:
    ax.add_patch(FancyArrowPatch(
        start, end, arrowstyle="-|>", mutation_scale=11, linewidth=1.6, color=color,
    ))


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Plot actual temporal attention and explain the GRU/fusion stages."
    )
    from scripts.plot_data_utils import add_variant_data_arguments, load_sample_times, resolve_data_dir

    add_variant_data_arguments(parser)
    parser.add_argument("--sample-index", type=int, default=0)
    parser.add_argument("--station-index", type=int, default=0)
    parser.add_argument("--checkpoint", type=Path, default=PROJECT_ROOT / "artifacts/checkpoints/wind_gated_stgnn.pt")
    parser.add_argument("--output", type=Path, default=PROJECT_ROOT / "docs/TEMPORAL_GRU_FUSION.png")
    args = parser.parse_args()
    args.data_dir = resolve_data_dir(args.variant, args.data_dir)

    from src.models.wind_gated_stgnn import WindGatedSTGNN

    train_dir = args.data_dir / "train"
    x_all = np.load(train_dir / "X_history.npy", mmap_mode="r")
    adjacency_all = np.load(train_dir / "Wind_Graphs.npy", mmap_mode="r")
    future_all = np.load(train_dir / "Future_Meteo.npy", mmap_mode="r")
    if not 0 <= args.sample_index < x_all.shape[0]:
        raise IndexError(f"sample index {args.sample_index} is outside the training split")
    if not 0 <= args.station_index < 5:
        raise ValueError("station index must be from 0 to 4")

    sample_times = load_sample_times(args.data_dir, "train")
    checkpoint = torch.load(args.checkpoint, map_location="cpu")
    model = WindGatedSTGNN(**checkpoint["model_config"])
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    x = torch.from_numpy(np.array(x_all[args.sample_index:args.sample_index + 1], copy=True))
    adjacency = torch.from_numpy(
        np.array(adjacency_all[args.sample_index:args.sample_index + 1], copy=True)
    )
    future = torch.from_numpy(
        np.array(future_all[args.sample_index:args.sample_index + 1], copy=True)
    )

    temporal = model.temporal
    station_index = args.station_index
    with torch.no_grad():
        spatial = model.spatial(x, adjacency)
        batch_size, input_steps, num_nodes, feature_count = spatial.shape
        station_sequence = spatial.permute(0, 2, 1, 3).reshape(
            batch_size * num_nodes, input_steps, feature_count
        )
        encoder_out, (encoder_hidden, _) = temporal.encoder(station_sequence)
        encoder_flat = encoder_out.reshape(batch_size * num_nodes, input_steps, temporal.encoder_channels)
        initial = torch.cat((encoder_hidden[0], encoder_hidden[1]), dim=-1)
        decoder_state = torch.tanh(temporal.initial_state(initial)).unsqueeze(0)
        projected_encoder = temporal.encoder_attention(encoder_flat)
        previous_value = x[:, -1, :, 0].reshape(batch_size * num_nodes, 1)
        decoded_steps = []
        context_steps = []
        attention_steps = []

        for _step in range(temporal.horizon):
            query = temporal.decoder_attention(decoder_state[-1]).unsqueeze(1)
            logits = temporal.attention_score(torch.tanh(projected_encoder + query)).squeeze(-1)
            weights = torch.softmax(logits, dim=-1)
            context = torch.sum(weights.unsqueeze(-1) * encoder_flat, dim=1)
            decoder_input = torch.tanh(
                temporal.decoder_input(torch.cat((previous_value, context), dim=-1))
            )
            decoder_out, decoder_state = temporal.decoder(decoder_input.unsqueeze(1), decoder_state)
            state = decoder_out[:, 0, :]
            decoded_steps.append(state)
            context_steps.append(context)
            attention_steps.append(weights)
            previous_value = temporal.feedback(state)

        manual_decoder = torch.stack(decoded_steps, dim=1).reshape(
            batch_size, num_nodes, temporal.horizon, temporal.gru_hidden
        ).permute(0, 2, 1, 3)
        manual_context = torch.stack(context_steps, dim=1).reshape(
            batch_size, num_nodes, temporal.horizon, temporal.encoder_channels
        ).permute(0, 2, 1, 3)
        manual_prediction = model.fusion(manual_decoder, manual_context, future)
        full_prediction = model(x, adjacency, future)
        if not torch.allclose(manual_prediction, full_prediction, atol=1e-6, rtol=1e-5):
            raise RuntimeError("visualization's decoder replay does not match model forward pass")

    temporal_weights = torch.stack(attention_steps, dim=1).reshape(
        batch_size, num_nodes, temporal.horizon, input_steps
    )[0, station_index].cpu().numpy()
    if temporal_weights.shape != (24, 24) or not np.isfinite(temporal_weights).all():
        raise ValueError(f"unexpected attention matrix: {temporal_weights.shape}")
    if not np.allclose(temporal_weights.sum(axis=1), 1.0, atol=1e-5):
        raise ValueError("temporal attention rows must each sum to one")

    history_start = datetime.strptime(
        sample_times[args.sample_index]["history_start"], "%Y-%m-%d %H:%M:%S"
    )
    ink = "#19383a"
    muted = "#587071"
    teal = "#087f75"
    blue = "#3479a3"
    orange = "#c45635"
    pale = "#f3f6f4"
    fig = plt.figure(figsize=(17, 12), facecolor=pale)
    fig.text(0.045, 0.965, "TEMPORAL ATTENTION → GRU → WEATHER FUSION",
             fontsize=21, fontweight="bold", color=ink, va="top")
    fig.text(0.047, 0.927,
             f"Actual attention for train[{args.sample_index}], S{station_index + 1} · {history_start:%d %b %Y} · checkpoint decoder replay verified",
             fontsize=10, color=muted, va="top")

    add_panel(fig, 0.035, 0.49, 0.31, 0.38)
    add_panel(fig, 0.365, 0.49, 0.31, 0.38)
    add_panel(fig, 0.695, 0.49, 0.27, 0.38)
    add_panel(fig, 0.035, 0.08, 0.93, 0.37)

    attention_ax = fig.add_axes((0.075, 0.565, 0.22, 0.22))
    attention_ax.set_title("A  |  ACTUAL TEMPORAL ATTENTION", loc="left", fontsize=10,
                           fontweight="bold", color=ink, pad=9)
    attention_image = attention_ax.imshow(temporal_weights, aspect="equal", origin="lower",
                                          cmap="YlGnBu", interpolation="nearest")
    attention_ax.set_xlabel("History hour t", fontsize=8, color=muted)
    attention_ax.set_ylabel("Forecast step k", fontsize=8, color=muted)
    ticks = [0, 5, 11, 17, 23]
    tick_labels = ["1", "6", "12", "18", "24"]
    attention_ax.set_xticks(ticks, tick_labels)
    attention_ax.set_yticks(ticks, tick_labels)
    attention_ax.tick_params(labelsize=7, colors=muted)
    fig.colorbar(attention_image, ax=attention_ax, fraction=0.045, pad=0.035).ax.tick_params(labelsize=6)
    fig.text(0.075, 0.525, "Each row k sums to 1; color = how much that past hour contributes.",
             fontsize=7.2, color=muted)

    attn_text_ax = fig.add_axes((0.065, 0.505, 0.25, 0.05))
    attn_text_ax.axis("off")
    fig.text(0.075, 0.505,
             r"$q_k=W_qs_{k-1}$   $u_t=W_ee_t$   $\beta_{k,t}=softmax_t(v^Ttanh(u_t+q_k))$",
             fontsize=8, color=ink)
    fig.text(0.075, 0.485, r"$c_k=\sum_{t=1}^{24}\beta_{k,t}e_t$  (64-value context)",
             fontsize=8, color=ink)

    gru_ax = fig.add_axes((0.385, 0.55, 0.23, 0.25))
    gru_ax.set_xlim(0, 1)
    gru_ax.set_ylim(0, 1)
    gru_ax.axis("off")
    gru_ax.text(0, 1.03, "B  |  ONE GRU FORECAST STEP", fontsize=10,
                fontweight="bold", color=ink, va="bottom")
    flow_boxes = [
        (0.02, 0.62, 0.28, 0.25, "Previous value", "first: last observed\nPM2.5; then feedback", blue),
        (0.36, 0.62, 0.28, 0.25, "Join + project", "1 + context 64 = 65\nLinear + tanh -> 64", teal),
        (0.70, 0.62, 0.28, 0.25, "GRU", "64-value hidden\nstate s_k", orange),
    ]
    for bounds in flow_boxes:
        add_flow_box(gru_ax, *bounds)
    arrow(gru_ax, (0.30, 0.745), (0.35, 0.745), muted)
    arrow(gru_ax, (0.64, 0.745), (0.69, 0.745), muted)
    gru_ax.text(0.02, 0.52, "Reset gate", fontsize=7.5, fontweight="bold", color=blue)
    gru_ax.text(0.02, 0.43, r"$r_k=\sigma(W_{ir}u_k+W_{hr}s_{k-1}+b_r)$", fontsize=7.2, color=ink)
    gru_ax.text(0.02, 0.34, "Update gate", fontsize=7.5, fontweight="bold", color=blue)
    gru_ax.text(0.02, 0.25, r"$z_k=\sigma(W_{iz}u_k+W_{hz}s_{k-1}+b_z)$", fontsize=7.2, color=ink)
    gru_ax.text(0.02, 0.16, r"$n_k=tanh(W_{in}u_k+r_k\odot(W_{hn}s_{k-1}+b_{hn}))$", fontsize=7.0, color=ink)
    gru_ax.text(0.02, 0.06, r"$s_k=(1-z_k)\odot n_k+z_k\odot s_{k-1}$", fontsize=7.5, fontweight="bold", color=ink)
    gru_ax.add_patch(FancyArrowPatch((0.84, 0.90), (0.16, 0.90), connectionstyle="arc3,rad=-0.12",
                                     arrowstyle="-|>", mutation_scale=10, color=orange, linewidth=1.5))
    gru_ax.text(0.50, 0.96, "feedback: Linear(s_k) → previous value for next step",
                fontsize=7, color=orange, ha="center", va="bottom")

    fusion_ax = fig.add_axes((0.715, 0.55, 0.23, 0.25))
    fusion_ax.set_xlim(0, 1)
    fusion_ax.set_ylim(0, 1)
    fusion_ax.axis("off")
    fusion_ax.text(0, 1.03, "C  |  WEATHER FUSION", fontsize=10,
                   fontweight="bold", color=ink, va="bottom")
    add_flow_box(fusion_ax, 0.03, 0.70, 0.38, 0.19, "Future weather", "2 values → Linear → 8", teal, 7.0)
    add_flow_box(fusion_ax, 0.49, 0.70, 0.46, 0.19, "Decoder features", "state 64 + context 64", blue, 7.0)
    add_flow_box(fusion_ax, 0.20, 0.42, 0.62, 0.19, "Concatenate", "64 + 64 + 8 = 136", orange, 7.0)
    add_flow_box(fusion_ax, 0.20, 0.12, 0.62, 0.20, "Prediction head", "136 → 64 → GELU → dropout → 1", ink, 7.0)
    arrow(fusion_ax, (0.22, 0.69), (0.38, 0.62), muted)
    arrow(fusion_ax, (0.70, 0.69), (0.62, 0.62), muted)
    arrow(fusion_ax, (0.51, 0.41), (0.51, 0.33), muted)
    fusion_ax.text(0.51, 0.035, r"$\hat z_k$: standardized PM2.5", ha="center", fontsize=7.5, color=ink)

    fig.text(0.055, 0.42, "D  |  REPEAT AND REPORT", fontsize=10, fontweight="bold", color=ink)
    loop_ax = fig.add_axes((0.07, 0.14, 0.86, 0.23))
    loop_ax.set_xlim(0, 1)
    loop_ax.set_ylim(0, 1)
    loop_ax.axis("off")
    add_flow_box(loop_ax, 0.02, 0.42, 0.17, 0.36, "Repeat k = 1…24", "attention + GRU + fusion\nfor each forecast hour", orange)
    add_flow_box(loop_ax, 0.28, 0.42, 0.20, 0.36, "Stack outputs", "24 hours × 5 stations\n(B, 24, 5)", teal)
    add_flow_box(loop_ax, 0.57, 0.42, 0.22, 0.36, "Undo scaling", "PM2.5 = z × σ_train\n+ μ_train", blue)
    add_flow_box(loop_ax, 0.86, 0.42, 0.12, 0.36, "CSV", "120 values\nµg/m³", ink, 7.0)
    arrow(loop_ax, (0.20, 0.60), (0.27, 0.60), muted)
    arrow(loop_ax, (0.49, 0.60), (0.56, 0.60), muted)
    arrow(loop_ax, (0.80, 0.60), (0.85, 0.60), muted)

    fig.text(0.05, 0.055,
             "The GRU feedback scalar is an internal next-step input, not the final forecast. Normal training uses no teacher forcing; the fusion head makes the reported PM2.5 value.",
             fontsize=8.4, color=muted)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=210, facecolor=pale, bbox_inches="tight")
    plt.close(fig)
    print(f"saved: {args.output}")
    print(f"sample=train[{args.sample_index}] station=S{station_index + 1}")
    print(f"attention_shape={tuple(temporal_weights.shape)} row_sums={temporal_weights.sum(axis=1).min():.6f}..{temporal_weights.sum(axis=1).max():.6f}")
    print(f"manual_decoder_matches_model=True output_shape={tuple(full_prediction.shape)}")


if __name__ == "__main__":
    main()