from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch


PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUTPUT_PATH = PROJECT_ROOT / "docs/MODEL_DATA_FLOW.png"


def add_box(
    ax: plt.Axes,
    x: float,
    y: float,
    width: float,
    height: float,
    title: str,
    lines: list[str],
    face: str,
    edge: str,
    title_color: str,
    body_color: str,
    title_size: int = 12,
    body_size: int = 9,
) -> None:
    ax.add_patch(
        FancyBboxPatch(
            (x, y), width, height,
            boxstyle="round,pad=0.012,rounding_size=0.018",
            facecolor=face, edgecolor=edge, linewidth=1.5,
        )
    )
    ax.text(
        x + 0.025, y + height - 0.035, title,
        fontsize=title_size, fontweight="bold", color=title_color, va="top",
    )
    ax.text(
        x + 0.025, y + height - 0.085, "\n".join(lines),
        fontsize=body_size, color=body_color, va="top", linespacing=1.45,
    )


def arrow(
    ax: plt.Axes,
    start: tuple[float, float],
    end: tuple[float, float],
    color: str = "#bf5e3b",
    width: float = 2.0,
    style: str = "-|>",
) -> None:
    ax.add_patch(
        FancyArrowPatch(
            start, end, arrowstyle=style, mutation_scale=14,
            color=color, linewidth=width, shrinkA=2, shrinkB=2,
        )
    )


def main() -> None:
    background = "#f3f6f4"
    ink = "#183638"
    muted = "#536d6d"
    teal = "#087f75"
    blue = "#3978a8"
    gold = "#d39a32"
    orange = "#bf5e3b"
    pale_teal = "#e0f1ed"
    pale_blue = "#e5eff6"
    pale_gold = "#fbf1d8"
    pale_orange = "#f8e9e2"

    fig = plt.figure(figsize=(18, 13), facecolor=background)
    ax = fig.add_axes((0.025, 0.025, 0.95, 0.95))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    ax.text(
        0.025, 0.975, "FROM SENSOR HISTORY TO A 24-HOUR PM2.5 FORECAST",
        fontsize=22, fontweight="bold", color=ink, va="top",
    )
    ax.text(
        0.025, 0.932,
        "Detailed data flow for the implemented WindGatedSTGNN | B = batch size, N = 5 stations",
        fontsize=11, color=muted, va="top",
    )

    ax.text(0.025, 0.885, "MODEL INPUTS", fontsize=11, fontweight="bold", color=ink, va="top")
    add_box(
        ax, 0.025, 0.755, 0.285, 0.105,
        "A  |  PAST STATION FEATURES  X",
        ["(B, 24 history hours, 5 stations, 7 features)",
         "PM2.5, temperature, humidity, wind speed, wind direction sin/cos, imputed flag"],
        "#ffffff", "#c8d8d4", ink, muted, 10, 8,
    )
    add_box(
        ax, 0.355, 0.755, 0.285, 0.105,
        "B  |  WIND GRAPH  A",
        ["(B, 24 history hours, 5, 5)",
         "A[source, target] = 1 allows a directed message for that hour"],
        "#ffffff", "#c8d8d4", ink, muted, 10, 8,
    )
    add_box(
        ax, 0.685, 0.755, 0.29, 0.105,
        "C  |  FUTURE WEATHER",
        ["(B, 24 forecast hours, 5 stations, 2 features)",
         "Temperature and humidity for each future hour and station"],
        "#ffffff", "#c8d8d4", ink, muted, 10, 8,
    )

    stage_y = 0.43
    stage_h = 0.27
    stages = [
        (0.025, 0.22, pale_teal, teal, "1  SPATIAL GAT", [
            "Repeat for each of 24 hours:",
            "• Nodes = the 5 stations",
            "• Node input = 7 features",
            "• Edges = that hour's wind graph",
            "• GAT 1: 2 heads x 16 -> 32 values",
            "• GAT 2: 2 heads averaged -> 16",
            "• Self-loops let each station retain itself",
            "Output: Z = (B, 24, 5, 16)",
        ]),
        (0.275, 0.205, pale_blue, blue, "2  Bi-LSTM ENCODER", [
            "Make one 24-hour sequence per station:",
            "(B, 24, 5, 16) -> (B x 5, 24, 16)",
            "Forward LSTM reads old to recent.",
            "Backward LSTM reads recent to old.",
            "Each hour gets a 64-value encoding",
            "(32 values from each direction).",
            "Final two-direction state initializes GRU.",
            "Output: E = (B x 5, 24, 64)",
        ]),
        (0.51, 0.255, pale_gold, gold, "3  GRU DECODER + TIME ATTENTION", [
            "Repeat once for each forecast hour k:",
            "1. GRU state queries the 24 encoded hours.",
            "2. Attention weights select useful hours.",
            "3. Weighted history becomes context Ck (64).",
            "4. Start with last observed PM2.5; GRU uses",
            "   it + Ck to update its hidden state.",
            "5. Feedback from hidden state starts step k+1.",
            "Outputs per step: state Hk (64), context Ck (64).",
        ]),
        (0.795, 0.18, pale_orange, orange, "4  WEATHER FUSION + OUTPUT", [
            "For every station and forecast hour:",
            "Future weather: 2 -> learned 8 values",
            "Join Hk (64) + Ck (64) + weather (8)",
            "= 136 -> dense 64 + GELU -> dense 1",
            "Output: (B, 24, 5), scaled PM2.5",
            "Inference reverses training scaling to µg/m³.",
        ]),
    ]
    for x, width, face, edge, title, lines in stages:
        add_box(ax, x, stage_y, width, stage_h, title, lines, face, edge, ink, muted, 10, 8)

    arrow(ax, (0.17, 0.755), (0.13, 0.705), teal)
    arrow(ax, (0.49, 0.755), (0.15, 0.705), teal)
    arrow(ax, (0.245, 0.565), (0.275, 0.565), orange)
    arrow(ax, (0.48, 0.565), (0.51, 0.565), orange)
    arrow(ax, (0.765, 0.565), (0.795, 0.565), orange)
    arrow(ax, (0.83, 0.755), (0.88, 0.705), blue)

    # The decoder is recurrent: its own output is fed into the next forecast step.
    arrow(ax, (0.67, 0.43), (0.67, 0.395), gold, width=1.7)
    arrow(ax, (0.67, 0.395), (0.585, 0.395), gold, width=1.7)
    arrow(ax, (0.585, 0.395), (0.585, 0.43), gold, width=1.7)
    ax.text(0.68, 0.383, "autoregressive feedback (repeat 24 steps)", fontsize=8, color=muted, va="top")

    ax.text(0.025, 0.34, "WHAT THE TWO ATTENTIONS DO", fontsize=11, fontweight="bold", color=ink, va="top")
    add_box(
        ax, 0.025, 0.195, 0.45, 0.115,
        "GRAPH ATTENTION  |  ACROSS STATIONS",
        ["At one time, a target station combines its own state and the states",
         "of stations connected to it by the wind graph. Learned weights control",
         "how much each allowed incoming message contributes."],
        "#ffffff", "#b8dcd4", teal, muted, 10, 8,
    )
    add_box(
        ax, 0.525, 0.195, 0.45, 0.115,
        "TEMPORAL ATTENTION  |  ACROSS HISTORY HOURS",
        ["For each forecast step, the GRU state scores the 24 Bi-LSTM history",
         "representations. A softmax makes weights; their weighted sum is the",
         "context the decoder uses for that forecast hour."],
        "#ffffff", "#c7d8e4", blue, muted, 10, 8,
    )

    ax.text(0.025, 0.15, "WHAT THE OUTPUT TELLS YOU", fontsize=11, fontweight="bold", color=ink, va="top")
    output_text = (
        "One number = the model's estimated PM2.5 concentration at one station for one forecast hour. "
        "The result is not an AQI category, a probability, or an uncertainty interval. "
        "With 24 hours x 5 stations, there are 120 estimates. The prediction CSV has a UTC timestamp, "
        "station ID, and pm25_predicted_ug_m3 for each estimate."
    )
    ax.text(0.025, 0.112, output_text, fontsize=9, color=muted, va="top", wrap=True, linespacing=1.4)
    ax.text(
        0.025, 0.045,
        "Important: this implementation receives future temperature and humidity as inputs; it does not contain a separate weather-forecasting LSTM.",
        fontsize=9, fontweight="bold", color=orange, va="bottom",
    )

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUTPUT_PATH, dpi=200, facecolor=background, bbox_inches="tight")
    plt.close(fig)
    print(f"saved: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()