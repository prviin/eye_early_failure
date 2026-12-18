import argparse
from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import pandas as pd


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--evaluation", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    auc = pd.read_csv(args.evaluation / "auc.csv")
    auc = auc[
        (auc.horizon == 3) & (auc.cohort == "ongoing") & (auc.metric == "within_auc")
    ].set_index("arm")
    policy = pd.read_csv(args.evaluation / "policy.csv")
    policy = policy[policy.metric == "mean_remaining"].set_index("arm")
    (fig, axes) = plt.subplots(1, 2, figsize=(8, 2.8), sharey=True)
    labels = [
        "R0  Elapsed time",
        "R1  + Task metadata",
        "R2  + User history",
        "R3  + Item history",
        "R4  + User pace",
    ]
    for ax, table, title, xlabel, limits, ticks, digits in zip(
        axes,
        [auc, policy],
        ["(a) Ranking a user’s own trials", "(b) Earliness of assistance"],
        [
            "Within-user ROC-AUC at 3 s",
            "Mean time left when assistance is triggered (s), 20% budget",
        ],
        [(0.44, 0.94), (1.5, 6.45)],
        [[0.5, 0.6, 0.7, 0.8], [2, 3, 4, 5]],
        [3, 2],
    ):
        lo, hi = limits
        delta_x = hi - 0.055 * (hi - lo)
        for i in range(5):
            b = table.loc[f"R{i}", "estimate"]
            g = table.loc[f"R{i}G", "estimate"]
            y = 4 - i
            ax.plot([b, g], [y, y], color="#dfb2c1", zorder=1)
            if abs(g - b) < 0.012 * (hi - lo):
                ax.scatter(g, y, s=60, facecolor="white", edgecolor="#d6336c", zorder=2)
                ax.scatter(b, y, s=22, color="#2a78d6", zorder=3)
            else:
                ax.scatter(b, y, s=30, color="#2a78d6", zorder=2)
                ax.scatter(g, y, s=30, color="#d6336c", zorder=3)
            if ax is axes[0]:
                ax.annotate(
                    f"{b:.3f}",
                    (b, y),
                    xytext=(-6, 0),
                    textcoords="offset points",
                    ha="right",
                    va="center",
                    fontsize=7,
                    color="#2a78d6",
                )
                ax.annotate(
                    f"{g:.3f}",
                    (g, y),
                    xytext=(6, 0),
                    textcoords="offset points",
                    ha="left",
                    va="center",
                    fontsize=7,
                    color="#d6336c",
                )
            delta = g - b
            label = (
                f"{delta:+.{digits}f}" if round(delta, digits) else f"{0:.{digits}f}"
            )
            ax.text(
                delta_x, y, label.replace("-", "−"), ha="right", va="center", fontsize=8
            )
        ax.text(delta_x, 4.65, "Δ", ha="right", va="center", fontsize=8)
        ax.axhspan(0.6, 1.4, color="#eaf2fc", zorder=0)
        ax.set_ylim(-0.7, 4.7)
        ax.set_xlim(limits)
        ax.set_xticks(ticks)
        ax.set_title(title, fontsize=9, pad=10)
        ax.set_xlabel(xlabel, fontsize=7, labelpad=10)
        ax.tick_params(axis="y", length=0)
        ax.tick_params(axis="x", labelsize=8, length=0)
        ax.spines[["top", "right", "left", "bottom"]].set_visible(False)
        ax.grid(axis="x", alpha=0.2)
        ax.set_axisbelow(True)
    axes[0].set_yticks(range(4, -1, -1), labels)
    handles = [
        Line2D([], [], linestyle="", marker="o", color=color, label=label)
        for color, label in [("#2a78d6", "Baseline"), ("#d6336c", "Baseline + gaze")]
    ]
    fig.legend(handles=handles, frameon=False, fontsize=8, ncol=2, loc="upper right")
    fig.tight_layout()
    fig.subplots_adjust(top=0.76)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
