from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch


PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUTPUT = PROJECT_ROOT / "docs/TRAINING_METHODOLOGY.png"


def box(ax, x, y, width, height, heading, lines, face, accent, fontsize=9):
    ax.add_patch(FancyBboxPatch(
        (x, y), width, height,
        boxstyle="round,pad=0.012,rounding_size=0.018",
        facecolor=face, edgecolor=accent, linewidth=1.4,
    ))
    ax.text(x + 0.018, y + height - 0.025, heading, fontsize=10,
            fontweight="bold", color="#183638", va="top")
    ax.text(x + 0.018, y + height - 0.065, "\n".join(lines), fontsize=fontsize,
            color="#526b6b", va="top", linespacing=1.35)


def arrow(ax, start, end, color="#c45f3d", width=2.0):
    ax.add_patch(FancyArrowPatch(
        start, end, arrowstyle="-|>", mutation_scale=13, color=color, linewidth=width,
    ))


def main() -> None:
    bg = "#f2f6f4"
    def main() -> None:
        bg = "#f3f6f4"
        ink = "#183638"
        muted = "#526b6b"
        teal = "#087f75"
        blue = "#3479a3"
        gold = "#bd8b20"
        orange = "#c45f3d"
        fig = plt.figure(figsize=(16, 9), facecolor=bg)
        ax = fig.add_axes((0.035, 0.04, 0.93, 0.91))
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.axis("off")

        ax.text(0.02, 0.98, "ST-GNN TRAINING WORKFLOW", fontsize=24,
                fontweight="bold", color=ink, va="top")
        ax.text(0.02, 0.925,
                "Simple view of how data trains the model and how the final checkpoint is selected",
                fontsize=11, color=muted, va="top")

        row_y = 0.58
        row_h = 0.24
        cards = [
            (0.015, 0.18, "1  DATA", ["Chronological splits", "24 h history → 24 h target", "Train / validation / test"], "#e0f1ed", teal),
            (0.22, 0.18, "2  MODEL", ["GAT → Bi-LSTM", "→ GRU + attention", "→ weather fusion"], "#e5eff6", blue),
            (0.425, 0.18, "3  LOSS", ["Masked Huber, δ = 1", "Scores observed targets", "Missing labels ignored"], "#fbf1d8", gold),
            (0.63, 0.18, "4  UPDATE", ["Backpropagate loss", "AdamW updates weights", "Clip gradient norm to 1"], "#f8e9e2", orange),
            (0.835, 0.15, "5  VALIDATE", ["Measure validation loss", "Save best checkpoint", "Stop if no improvement"], "#e8e7f3", "#735b9a"),
        ]
        for x, width, title, lines, face, accent in cards:
            box(ax, x, row_y, width, row_h, title, lines, face, accent, 8.8)
        for left, right in ((0.197, 0.217), (0.402, 0.422), (0.607, 0.627), (0.812, 0.832)):
            arrow(ax, (left, row_y + row_h / 2), (right, row_y + row_h / 2), color=orange, width=1.7)

        # Compact epoch loop and stopping controls.
        ax.add_patch(FancyBboxPatch(
            (0.04, 0.27), 0.92, 0.19,
            boxstyle="round,pad=0.014,rounding_size=0.02",
            facecolor="white", edgecolor="#d5e0dc", linewidth=1.1,
        ))
        ax.text(0.06, 0.425, "REPEAT FOR UP TO 60 EPOCHS", fontsize=10.5,
                fontweight="bold", color=ink, va="top")
        ax.text(0.06, 0.355,
                "Each epoch: train batches → validate → update learning rate / best checkpoint → next epoch",
                fontsize=9.5, color=muted, va="center")
        ax.text(0.06, 0.30,
                "Scheduler: halve LR after 3 stale validation epochs     |     Early stop: 10 stale epochs",
                fontsize=8.8, color=blue, va="center")
        arrow(ax, (0.90, 0.50), (0.12, 0.50), color=gold, width=1.5)
        ax.text(0.51, 0.515, "next epoch", ha="center", fontsize=7.5, color=gold, va="bottom")

        box(ax, 0.12, 0.055, 0.31, 0.15, "MAIN TRAINING SETTINGS",
            ["Batch 16  |  AdamW lr 0.001", "Weight decay 0.0001  |  Seed 42"],
            "#e0f1ed", teal, 8.2)
        box(ax, 0.57, 0.055, 0.31, 0.15, "AFTER TRAINING",
            ["Restore lowest-validation-loss model", "Evaluate held-out test: MAE / RMSE / R²"],
            "#e5eff6", blue, 8.2)
        ax.text(0.02, 0.012,
                "Main train_model.py defaults; ablation runs use different epoch, batch-size, and patience settings.",
                fontsize=7.5, color=muted)

        OUTPUT.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(OUTPUT, dpi=210, facecolor=bg, bbox_inches="tight")
        plt.close(fig)
        print(f"saved: {OUTPUT}")
        print("main defaults: epochs=60 batch_size=16 lr=0.001 patience=10 huber_delta=1")
    main()


if __name__ == "__main__":
    main()