"""Plot runtime results from the archived data."""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
OUT = Path("figures")

P5 = Path("data/secondary/phase5/analysis")

P7 = Path("data/secondary/phase7/analysis")
COLORS = {"B1": "#4c78a8", "B2": "#f58518", "B3": "#e45756", "B4": "#72b7b2"}
LABELS = {
    "B1": "B1 coordinated",
    "B2": "B2 IPPO binary",
    "B3": "B3 IPPO role-aware",
    "B4": "B4 MAPPO role-aware",
}

def style():
    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.titlesize": 11,
            "axes.labelsize": 10,
            "legend.fontsize": 8.5,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )

def long_horizon_figure():
    trajectory = pd.read_csv(P7 / "long_horizon_trajectory.csv")
    fig, axes = plt.subplots(1, 3, figsize=(10.8, 3.5))
    for ax, metric, title in [
        (axes[0], "finalized_block_success_rate", "Finalized success"),
        (axes[1], "normalized_replica_divergence", "NRD"),
        (axes[2], "tip_disagreement_prevalence", "Tip disagreement"),
    ]:
        for method in ["B1", "B3", "B4"]:
            subset = trajectory[trajectory["method"] == method].sort_values("episode")
            ax.plot(subset["episode"] + 1, subset[metric], color=COLORS[method], linewidth=1.4,
                    label=LABELS[method])
        ax.set_title(title)
        ax.set_xlabel("Episode")
        ax.grid(alpha=0.25)
    axes[0].set_ylabel("Five-seed mean")
    axes[2].legend(frameon=False, fontsize=8)
    fig.suptitle("Long-horizon empirical behavior at n=20", fontsize=12, weight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(OUT / "11-long-horizon.pdf", bbox_inches="tight")
    plt.close(fig)

def runtime_figure():
    data = pd.read_csv(P7 / "runtime_scaling.csv")
    runs = pd.read_csv(P7 / "runtime_runs.csv")
    memory = runs.groupby(["method", "n"], as_index=False)["peak_rss_mb"].mean()
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.3))
    for method in ["B1", "B3", "B4"]:
        subset = data[data["method"] == method].sort_values("n")
        axes[0].plot(subset["n"], subset["wall_seconds_mean"], marker="o", linewidth=1.8,
                     color=COLORS[method], label=LABELS[method])
        mem = memory[memory["method"] == method].sort_values("n")
        axes[1].plot(mem["n"], mem["peak_rss_mb"], marker="o", linewidth=1.8,
                     color=COLORS[method], label=LABELS[method])
    axes[0].set_title("Wall time per 30x50 run")
    axes[0].set_ylabel("Seconds")
    axes[1].set_title("Peak process working set")
    axes[1].set_ylabel("MB")
    for ax in axes:
        ax.set_xlabel("Simulated agents n")
        ax.set_xticks([20, 50, 100])
        ax.grid(alpha=0.25)
    axes[0].legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "10-runtime.pdf", bbox_inches="tight")
    plt.close(fig)

def main():
    OUT.mkdir(exist_ok=True)
    style()
    long_horizon_figure()
    runtime_figure()


if __name__ == "__main__":
    main()
