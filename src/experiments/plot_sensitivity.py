"""Plot sensitivity results from the archived data."""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
OUT = Path("figures")

P5 = Path("data/secondary/phase5/analysis")

P7 = Path("data/secondary/phase7/analysis")

P10 = Path("data/secondary/phase10/analysis")
COLORS = {
    "H_local": "#8ab17d",
    "B1": "#64748b",
    "B2": "#f4a261",
    "B3": "#e76f51",
    "B4": "#2a9d8f",
}
MARKERS = {"H_local": "D", "B1": "s", "B2": "^", "B3": "o", "B4": "P"}
LABELS = {
    "H_local": "H_local-rand",
    "B1": "B1 coordinated reference",
    "B2": "B2 IPPO binary",
    "B3": "B3 IPPO role-aware",
    "B4": "B4 MAPPO role-aware",
}

def style():
    plt.rcParams.update(
        {
            "font.size": 11.0,
            "axes.titlesize": 11.4,
            "axes.labelsize": 10.8,
            "legend.fontsize": 9.4,
            "xtick.labelsize": 9.6,
            "ytick.labelsize": 9.6,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )

def panel_title(ax, letter, title):
    ax.set_title(f"({letter}) {title}", loc="left", fontweight="bold", pad=5)
    ax.grid(axis="y", alpha=0.22, linewidth=0.6)

def stationary():
    data = pd.read_csv(P10 / "local_summary.csv")
    methods = ["H_local", "B3", "B4", "B1_reference"]
    labels = ["H_local-rand", "B3 IPPO", "B4 MAPPO", "B1 reference"]
    colors = [COLORS["H_local"], COLORS["B3"], COLORS["B4"], COLORS["B1"]]
    metrics = [
        ("finalized_block_success_rate", "Finalized-block success"),
        ("throughput", "Throughput (tx/round)"),
        ("normalized_replica_divergence", "NRD (lower is better)"),
        ("tip_disagreement_prevalence", "Tip disagreement (lower is better)"),
        ("fork_onset_round_rate", "Fork-onset round rate"),
        ("stale_parent_rejection_rate", "Stale-parent rejection"),
    ]
    fig, axes = plt.subplots(2, 3, figsize=(11.2, 6.2))
    x = np.arange(len(methods))
    width = 0.36
    for letter, ax, (metric, title) in zip("abcdef", axes.flat, metrics):
        for offset, n, hatch in ((-width / 2, 5, ""), (width / 2, 20, "//")):
            subset = data[data["n"] == n].set_index("method")
            means = [subset.loc[m, f"{metric}_mean"] for m in methods]
            sds = [subset.loc[m, f"{metric}_sd"] for m in methods]
            ax.bar(
                x + offset,
                means,
                width,
                yerr=sds,
                capsize=2,
                color=colors,
                hatch=hatch,
                edgecolor="#333333",
                linewidth=0.5,
                label=f"n={n}",
            )
        ax.axvline(2.5, color=COLORS["B1"], linestyle=":", linewidth=1)
        ax.set_xticks(x, labels, rotation=12, ha="right")
        panel_title(ax, letter, title)
    axes[0, 0].legend(frameon=False, ncol=2, loc="upper left")
    fig.suptitle(
        "Stationary comparison under information-matched evaluation",
        fontsize=11.5,
        fontweight="bold",
    )
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(OUT / "08-stationary-reference.pdf", bbox_inches="tight")
    plt.close(fig)

def adaptation():
    single = pd.read_csv(P5 / "adaptivity_summary.csv")
    single = single[(single["n"] == 20) & (single["metric"] == "finalized_block_success_rate")]
    repeated = pd.read_csv(P7 / "repeated_shift_segments.csv")
    repeated = repeated[repeated["shift_type"] == "communication"]
    repeated = repeated.groupby(["method", "segment"], as_index=False)["finalized_block_success_rate"].agg(["mean", "std"]).reset_index()
    controller = pd.read_csv(P10 / "controller_transitions_summary.csv")
    controller = controller[(controller["treatment"] == "OFF") & controller["transition"].str.contains("good_.*poor")]

    fig, axes = plt.subplots(2, 4, figsize=(12.2, 6.25))
    stages = ["Pre-shift", "Immediate", "Post-steady"]
    stage_cols = ["pre_mean", "immediate_mean", "post_steady_mean"]
    for letter, ax, regime, title in zip("abc", axes[0, :3], ["S1", "S2", "S3"], ["Load shift", "Reception shift", "Combined shift"]):
        for method in ["B1", "B2", "B3", "B4"]:
            row = single[(single["regime"] == regime) & (single["method"] == method)].iloc[0]
            ax.plot(
                np.arange(3),
                [row[c] for c in stage_cols],
                marker=MARKERS[method],
                linewidth=1.5,
                color=COLORS[method],
                label=LABELS[method],
            )
        ax.set_xticks(np.arange(3), stages, rotation=18, ha="right")
        ax.set_ylim(0.15, 0.65)
        panel_title(ax, letter, title)
    axes[0, 0].set_ylabel("Finalized-block success")

    ax = axes[0, 3]
    segments = ["segment_1", "segment_2", "segment_3", "segment_4"]
    for method in ["B1", "B3", "B4"]:
        subset = repeated[repeated["method"] == method].set_index("segment")
        ax.errorbar(
            np.arange(1, 5),
            [subset.loc[s, "mean"] for s in segments],
            yerr=[subset.loc[s, "std"] for s in segments],
            marker=MARKERS[method],
            capsize=2,
            linewidth=1.5,
            color=COLORS[method],
            label=LABELS[method],
        )
    ax.set_xticks([1, 2, 3, 4], ["Good 1", "Poor 1", "Good 2", "Poor 2"], rotation=18, ha="right")
    panel_title(ax, "d", "Repeated reception: absolute success")

    x = np.arange(3)
    width = 0.2
    for letter, ax, column, title in [
        ("e", axes[1, 0], "retention_mean", "Relative retention"),
        ("f", axes[1, 1], "normalized_aurc_mean", "Normalized AURC"),
        ("g", axes[1, 2], "immediate_drop_mean", "Immediate degradation"),
    ]:
        for idx, method in enumerate(["B1", "B2", "B3", "B4"]):
            subset = single[single["method"] == method].set_index("regime")
            ax.bar(
                x + (idx - 1.5) * width,
                [subset.loc[r, column] for r in ["S1", "S2", "S3"]],
                width,
                color=COLORS[method],
                edgecolor="#333333",
                linewidth=0.4,
                label=LABELS[method],
            )
        ax.set_xticks(x, ["Load", "Reception", "Combined"])
        if column == "retention_mean":
            ax.axhline(1, linestyle="--", linewidth=0.9, color="#555555")
        panel_title(ax, letter, title)

    ax = axes[1, 3]
    transitions = ["good_1_to_poor_1", "good_2_to_poor_2"]
    x2 = np.arange(2)
    width2 = 0.25
    for idx, method in enumerate(["B1", "B3", "B4"]):
        subset = controller[controller["method"] == method].set_index("transition")
        ax.bar(
            x2 + (idx - 1) * width2,
            [subset.loc[t, "retention_mean"] for t in transitions],
            width2,
            yerr=[subset.loc[t, "retention_sd"] for t in transitions],
            capsize=2,
            color=COLORS[method],
            edgecolor="#333333",
            linewidth=0.4,
            label=LABELS[method],
        )
    ax.set_xticks(x2, ["First\ndegradation", "Second\ndegradation"])
    ax.set_ylim(0.5, 0.9)
    panel_title(ax, "h", "Controller OFF: retention")

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, frameon=False, bbox_to_anchor=(0.5, -0.01))
    fig.suptitle("Adaptation under externally imposed dynamic conditions", fontsize=11.5, fontweight="bold")
    fig.tight_layout(rect=(0, 0.06, 1, 0.96))
    fig.savefig(OUT / "09-regime-shifts.pdf", bbox_inches="tight")
    plt.close(fig)

def robustness():
    scale = pd.read_csv(P7 / "scale_summary.csv")
    network = pd.read_csv(P7 / "network_summary.csv")
    bursty = pd.read_csv(P7 / "network_bursty_segments.csv")
    fig, axes = plt.subplots(2, 3, figsize=(11.2, 6.2))

    for letter, ax, metric, title in [
        ("a", axes[0, 0], "finalized_block_success_rate", "Finalized success vs population"),
        ("b", axes[0, 1], "throughput", "Throughput vs population"),
        ("c", axes[0, 2], "normalized_replica_divergence", "NRD vs population"),
    ]:
        for method in ["B1", "B3", "B4"]:
            subset = scale[scale["method"] == method].sort_values("n")
            ax.errorbar(
                subset["n"], subset[f"{metric}_mean"], yerr=subset[f"{metric}_sd"],
                marker=MARKERS[method], capsize=2, linewidth=1.5,
                color=COLORS[method], label=LABELS[method]
            )
        ax.set_xticks([20, 50, 100])
        ax.set_xlabel("Simulated agents n")
        panel_title(ax, letter, title)

    profiles = ["N0", "N1", "N2"]
    x = np.arange(3)
    width = 0.25
    for letter, ax, metric, title in [
        ("d", axes[1, 0], "finalized_block_success_rate", "Reception-profile success"),
        ("e", axes[1, 1], "normalized_replica_divergence", "Reception-profile NRD"),
    ]:
        for idx, method in enumerate(["B1", "B3", "B4"]):
            subset = network[network["method"] == method].set_index("profile")
            ax.bar(
                x + (idx - 1) * width,
                [subset.loc[p, f"{metric}_mean"] for p in profiles],
                width,
                yerr=[subset.loc[p, f"{metric}_sd"] for p in profiles],
                capsize=2,
                color=COLORS[method],
                edgecolor="#333333",
                linewidth=0.4,
                label=LABELS[method],
            )
        ax.set_xticks(x, profiles)
        ax.set_xlabel("Reception profile")
        panel_title(ax, letter, title)

    ax = axes[1, 2]
    phases = ["normal_pre", "outage", "normal_recovery"]
    phase_labels = ["Pre-outage", "Outage", "Recovery"]
    grouped = bursty.groupby(["method", "phase"], as_index=False)["finalized_block_success_rate"].agg(["mean", "std"]).reset_index()
    for method in ["B1", "B3", "B4"]:
        subset = grouped[grouped["method"] == method].set_index("phase")
        ax.errorbar(
            np.arange(3),
            [subset.loc[p, "mean"] for p in phases],
            yerr=[subset.loc[p, "std"] for p in phases],
            marker=MARKERS[method], capsize=2, linewidth=1.5,
            color=COLORS[method], label=LABELS[method]
        )
    ax.set_xticks(np.arange(3), phase_labels, rotation=12, ha="right")
    panel_title(ax, "f", "Bursty reception and recovery")

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, -0.01))
    fig.suptitle("Scale and network-condition robustness", fontsize=11.5, fontweight="bold")
    fig.tight_layout(rect=(0, 0.06, 1, 0.96))
    fig.savefig(OUT / "05-reception-robustness.pdf", bbox_inches="tight")
    plt.close(fig)

def adversarial():
    data = pd.read_csv(P5 / "adversarial_summary.csv")
    code_to_attack = {"A1": "Proposer spam", "A2": "Passive", "A3": "Validation refusal", "A5": "Mixed"}
    baseline = data[data["condition"] == "A0_f00"].iloc[0]
    metrics = [
        ("finalized_block_success_rate", "Finalized-block success"),
        ("throughput", "Throughput (tx/round)"),
        ("normalized_replica_divergence", "NRD (lower is better)"),
        ("tip_disagreement_prevalence", "Tip disagreement"),
        ("liveness_proxy_w5", "Window-coverage proxy L5"),
        ("stale_parent_rejection_rate", "Stale-parent rejection"),
    ]
    attack_colors = ["#d1495b", "#edae49", "#00798c", "#6a4c93"]
    fig, axes = plt.subplots(2, 3, figsize=(11.2, 6.2))
    for letter, ax, (metric, title) in zip("abcdef", axes.flat, metrics):
        for (code, label), color in zip(code_to_attack.items(), attack_colors):
            subset = data[data["condition"].str.startswith(f"{code}_")].copy()
            subset["fraction"] = subset["condition"].str.extract(r"f(\d+)").astype(int)
            xs = np.concatenate([[0], subset["fraction"].to_numpy()])
            ys = np.concatenate([[baseline[f"{metric}_mean"]], subset[f"{metric}_mean"].to_numpy()])
            es = np.concatenate([[baseline[f"{metric}_sd"]], subset[f"{metric}_sd"].to_numpy()])
            ax.errorbar(xs, ys, yerr=es, marker="o", capsize=2, linewidth=1.4, color=color, label=label)
        ax.set_xticks([0, 10, 20, 30, 40, 50])
        ax.set_xlabel("Overridden agents (%)")
        panel_title(ax, letter, title)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, frameon=False, bbox_to_anchor=(0.5, -0.01))
    fig.suptitle("Attack-specific empirical degradation", fontsize=11.5, fontweight="bold")
    fig.tight_layout(rect=(0, 0.06, 1, 0.96))
    fig.savefig(OUT / "06-action-overrides.pdf", bbox_inches="tight")
    plt.close(fig)

def main():
    OUT.mkdir(parents=True, exist_ok=True)
    style()
    stationary()
    adaptation()
    robustness()
    adversarial()
    print("Generated four plots from the archived summaries.")


if __name__ == "__main__":
    main()
