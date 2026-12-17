"""Plot coordination results from the archived data."""
from pathlib import Path
import csv
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


OUT = Path("figures")

P5 = Path("data/secondary/phase5/analysis")

P4 = Path("data/secondary/phase4/analysis")

def rows(path):
    with Path(path).open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))

def f(row, name):
    return float(row[name])

def style():
    plt.rcParams.update({
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.labelsize": 10,
        "legend.fontsize": 9,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })

def coordination():
    threshold = rows(P4 / "direct_threshold_summary.csv")
    forced = rows(P5 / "forced_summary.csv")
    fig, axes = plt.subplots(1, 3, figsize=(11.2, 3.7))
    for n, color, marker in ((5, "#4c78a8", "o"), (20, "#e45756", "s")):
        group = sorted((r for r in threshold if int(r["n"]) == n), key=lambda r: int(r["tau"]))
        axes[0].plot([int(r["tau"]) for r in group],
                     [f(r, "finalized_block_success_rate_mean") for r in group],
                     marker=marker, color=color, linewidth=2, label=f"n={n}")
        axes[1].plot([int(r["tau"]) for r in group],
                     [f(r, "tip_disagreement_prevalence_mean") for r in group],
                     marker=marker, color=color, linewidth=2, label=f"n={n}")
    axes[0].set_title("Threshold vs. success")
    axes[1].set_title("Threshold vs. disagreement")
    for ax in axes[:2]:
        ax.set_xlabel("Integer proposer threshold $\\tau$")
        ax.grid(alpha=0.25)
        ax.legend(frameon=False)
    axes[0].set_ylabel("Rate")
    groups = [(5, "ON"), (5, "OFF"), (20, "ON"), (20, "OFF")]
    vals = []
    for n, status in groups:
        row = next(r for r in forced if int(r["n"]) == n and r["condition"] == f"forced_{status.lower()}")
        vals.append((f(row, "finalized_block_success_rate_mean"),
                     f(row, "throughput_mean"), f(row, "liveness_proxy_w5_mean")))
    x = np.arange(4)
    width = 0.25
    axes[2].bar(x - width, [v[0] for v in vals], width, label="Success", color="#4c78a8")
    axes[2].bar(x, [v[2] for v in vals], width, label="$L_5$", color="#72b7b2")
    axes[2].bar(x + width, [v[1] / 3.0 for v in vals], width,
                label="Throughput / 3", color="#f58518")
    axes[2].set_xticks(x, ["n=5\nON", "n=5\nOFF", "n=20\nON", "n=20\nOFF"])
    axes[2].set_title("Forced-proposer trade-off")
    axes[2].grid(axis="y", alpha=0.25)
    axes[2].legend(frameon=False, fontsize=8)
    fig.suptitle("Coordination mechanisms create performance--consistency trade-offs",
                 y=1.02, fontsize=12, weight="bold")
    fig.tight_layout()
    fig.savefig(OUT / "07-coordination.pdf", bbox_inches="tight")
    plt.close(fig)

def main():
    OUT.mkdir(exist_ok=True)
    style()
    coordination()


if __name__ == "__main__":
    main()
