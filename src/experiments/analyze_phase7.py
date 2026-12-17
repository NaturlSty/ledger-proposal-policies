"""Analyze the network, scaling, repeated-shift and long-horizon experiments."""

import csv
import itertools
import json
import math
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


ROOT = Path("results_revision/phase7")
ANALYSIS = ROOT / "analysis"
FIGURES = ROOT / "figures"
METHOD_LABELS = {
    "B1_heuristic": "B1 heuristic",
    "B3_IPPO_structured": "B3 IPPO structured",
    "B4_MAPPO_structured": "B4 MAPPO structured",
    "B1": "B1 heuristic",
    "B3": "B3 IPPO structured",
    "B4": "B4 MAPPO structured",
}
COLORS = {"B1": "#4c78a8", "B3": "#e45756", "B4": "#72b7b2"}


def f(value):
    try:
        return float(value)
    except (TypeError, ValueError):
        return float("nan")


def gini(values):
    values = np.asarray(values, dtype=float)
    if not len(values) or np.isclose(values.mean(), 0):
        return float("nan")
    return float(np.abs(values[:, None] - values[None, :]).sum()
                 / (2 * len(values) ** 2 * abs(values.mean())))


def top_share(values, fraction=0.10):
    values = np.asarray(values, dtype=float)
    if not len(values) or values.sum() <= 0:
        return float("nan")
    count = max(1, int(math.ceil(fraction * len(values))))
    return float(np.sort(values)[-count:].sum() / values.sum())


def read_csv(path):
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    fields = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def condition_method(condition):
    if condition.startswith("B1") or condition.endswith("_B1"):
        return "B1"
    if condition.startswith("B3") or condition.endswith("_B3"):
        return "B3"
    if condition.startswith("B4") or condition.endswith("_B4"):
        return "B4"
    raise ValueError(condition)


def load_family(family):
    records = []
    root = ROOT / family
    if not root.exists():
        return records
    for summary_path in root.glob("*/n*/seed*/run_summary.json"):
        condition = summary_path.parents[2].name
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        episode_path = summary_path.with_name("episode_metrics.csv")
        records.append({
            "family": family,
            "condition": condition,
            "method": condition_method(condition),
            "n": int(summary["n"]),
            "seed": int(summary["seed"]),
            "summary": summary,
            "episodes": read_csv(episode_path),
            "manifest": json.loads(summary_path.with_name("manifest.json").read_text(
                encoding="utf-8"
            )),
        })
    return sorted(records, key=lambda row: (row["condition"], row["n"], row["seed"]))


def mean_sd_rows(records, metrics, group_keys):
    groups = defaultdict(list)
    for record in records:
        groups[tuple(record[key] for key in group_keys)].append(record)
    rows = []
    for key, group in sorted(groups.items()):
        row = dict(zip(group_keys, key))
        row["num_seeds"] = len(group)
        row["canonical_continuity_violations_sum"] = sum(
            f(item["summary"].get("canonical_continuity_violations", 0)) for item in group
        )
        for metric in metrics:
            values = np.asarray([f(item["summary"].get(metric)) for item in group])
            row[f"{metric}_mean"] = float(np.nanmean(values))
            row[f"{metric}_sd"] = float(np.nanstd(values, ddof=1)) if len(values) > 1 else 0.0
        rows.append(row)
    return rows


def bootstrap_ci(diffs, seed=2718, samples=10000):
    diffs = np.asarray(diffs, dtype=float)
    rng = np.random.default_rng(seed)
    means = rng.choice(diffs, size=(samples, len(diffs)), replace=True).mean(axis=1)
    return tuple(float(x) for x in np.quantile(means, [0.025, 0.975]))


def sign_flip_p(diffs):
    diffs = np.asarray(diffs, dtype=float)
    observed = abs(diffs.mean())
    if len(diffs) <= 15:
        means = [abs(np.mean(diffs * np.asarray(signs)))
                 for signs in itertools.product((-1, 1), repeat=len(diffs))]
        return float(np.mean(np.asarray(means) >= observed - 1e-12))
    rng = np.random.default_rng(31415)
    signs = rng.choice((-1, 1), size=(100000, len(diffs)))
    return float(np.mean(np.abs((signs * diffs).mean(axis=1)) >= observed - 1e-12))


def paired_effect_rows(records, metrics, strata_keys, pairs=(("B4", "B3"), ("B1", "B4"))):
    by_strata = defaultdict(dict)
    for record in records:
        strata = tuple(record[key] for key in strata_keys)
        by_strata[strata][(record["method"], record["seed"])] = record
    rows = []
    for strata, lookup in sorted(by_strata.items()):
        seeds = sorted({seed for _method, seed in lookup})
        for left, right in pairs:
            matched = [seed for seed in seeds if (left, seed) in lookup and (right, seed) in lookup]
            for metric in metrics:
                diffs = np.asarray([
                    f(lookup[(left, seed)]["summary"].get(metric)) -
                    f(lookup[(right, seed)]["summary"].get(metric))
                    for seed in matched
                ])
                if not len(diffs):
                    continue
                low, high = bootstrap_ci(diffs)
                sd = diffs.std(ddof=1) if len(diffs) > 1 else 0.0
                row = dict(zip(strata_keys, strata))
                row.update({
                    "comparison": f"{left}-{right}", "metric": metric,
                    "n_pairs": len(diffs), "mean_difference": float(diffs.mean()),
                    "ci95_low": low, "ci95_high": high,
                    "paired_effect_dz": float(diffs.mean() / sd) if sd > 0 else float("nan"),
                    "sign_flip_p": sign_flip_p(diffs),
                })
                rows.append(row)
    return rows


PRIMARY = [
    "finalized_block_success_rate", "throughput", "normalized_replica_divergence",
    "tip_disagreement_prevalence", "fork_onset_round_rate",
    "stale_parent_rejection_rate", "proposer_gini", "reward_gini",
    "policy_entropy", "wall_seconds", "peak_rss_mb", "peak_gpu_memory_mb",
]


def analyze_scale():
    records = load_family("scale")
    rows = mean_sd_rows(records, PRIMARY, ["n", "method"])
    write_csv(ANALYSIS / "scale_summary.csv", rows)
    write_csv(ANALYSIS / "scale_paired_effects.csv", paired_effect_rows(
        records,
        ["finalized_block_success_rate", "throughput", "normalized_replica_divergence",
         "tip_disagreement_prevalence", "proposer_gini", "reward_gini"],
        ["n"],
    ))
    runtime_rows = []
    for record in records:
        s = record["summary"]
        runtime_rows.append({
            "condition": record["condition"], "method": record["method"],
            "n": record["n"], "seed": record["seed"],
            "wall_seconds": s["wall_seconds"], "cpu_seconds": s["cpu_seconds"],
            "cpu_utilization_percent": s["cpu_utilization_percent"],
            "action_selection_seconds_total": s["action_selection_seconds_total"],
            "environment_step_seconds_total": s["environment_step_seconds_total"],
            "learner_update_seconds_total": s["learner_update_seconds_total"],
            "peak_rss_mb": s["peak_rss_mb"],
            "peak_gpu_memory_mb": s["peak_gpu_memory_mb"],
        })
    write_csv(ANALYSIS / "runtime_runs.csv", runtime_rows)
    scaling = []
    for method in ("B1", "B3", "B4"):
        group = [row for row in runtime_rows if row["method"] == method]
        means = {}
        for n in (20, 50, 100):
            subset = [row for row in group if row["n"] == n]
            if subset:
                means[n] = np.mean([f(row["wall_seconds"]) for row in subset])
        exponent = float("nan")
        if len(means) >= 2:
            exponent = float(np.polyfit(np.log(list(means)), np.log(list(means.values())), 1)[0])
        for n, wall in means.items():
            scaling.append({"method": method, "n": n, "wall_seconds_mean": wall,
                            "empirical_loglog_exponent": exponent})
    write_csv(ANALYSIS / "runtime_scaling.csv", scaling)
    return records, rows, runtime_rows


def analyze_network():
    records = load_family("network")
    for record in records:
        record["profile"] = record["condition"].split("_")[0]
    rows = mean_sd_rows(records, PRIMARY, ["profile", "method"])
    write_csv(ANALYSIS / "network_summary.csv", rows)
    write_csv(ANALYSIS / "network_paired_effects.csv", paired_effect_rows(
        records,
        ["finalized_block_success_rate", "throughput", "normalized_replica_divergence",
         "tip_disagreement_prevalence", "stale_parent_rejection_rate", "proposer_gini"],
        ["profile"],
    ))
    segments = []
    for record in records:
        if record["profile"] != "N2":
            continue
        groups = defaultdict(list)
        for episode in record["episodes"]:
            groups[episode["regime_phase"]].append(episode)
        for phase, episodes in groups.items():
            row = {"method": record["method"], "seed": record["seed"], "phase": phase}
            for metric in ("finalized_block_success_rate", "throughput",
                           "normalized_replica_divergence", "tip_disagreement_prevalence",
                           "stale_parent_rejection_rate", "policy_entropy"):
                row[metric] = float(np.mean([f(ep[metric]) for ep in episodes]))
            segments.append(row)
    write_csv(ANALYSIS / "network_bursty_segments.csv", segments)
    return records, rows, segments


WINDOWS = [
    ("episodes_1_30", 0, 29), ("episodes_31_60", 30, 59),
    ("episodes_61_100", 60, 99), ("episodes_101_150", 100, 149),
    ("episodes_151_200", 150, 199),
]


def analyze_long_horizon():
    records = load_family("long_horizon")
    run_windows = []
    trajectory = []
    for record in records:
        for episode in record["episodes"]:
            trajectory.append({
                "method": record["method"], "seed": record["seed"],
                "episode": int(episode["episode"]),
                **{metric: f(episode[metric]) for metric in (
                    "finalized_block_success_rate", "throughput",
                    "normalized_replica_divergence", "tip_disagreement_prevalence",
                    "stale_parent_rejection_rate", "policy_entropy")},
            })
        for label, start, end in WINDOWS:
            episodes = [ep for ep in record["episodes"] if start <= int(ep["episode"]) <= end]
            selections = np.sum([
                np.asarray(json.loads(ep["node_selected_counts"]), dtype=float) for ep in episodes
            ], axis=0)
            rewards = np.sum([
                np.asarray(json.loads(ep["node_rewards"]), dtype=float) for ep in episodes
            ], axis=0)
            row = {"method": record["method"], "seed": record["seed"], "window": label}
            for metric in (
                "finalized_block_success_rate", "throughput",
                "normalized_replica_divergence", "tip_disagreement_prevalence",
                "stale_parent_rejection_rate", "policy_entropy"
            ):
                row[metric] = float(np.mean([f(ep[metric]) for ep in episodes]))
            row.update({
                "proposer_gini": gini(selections),
                "top_10pct_proposer_share": top_share(selections),
                "reward_gini": gini(rewards),
            })
            run_windows.append(row)
    write_csv(ANALYSIS / "long_horizon_run_windows.csv", run_windows)
    summary = []
    groups = defaultdict(list)
    for row in run_windows:
        groups[(row["window"], row["method"])].append(row)
    metrics = [key for key in run_windows[0] if key not in {"window", "method", "seed"}]
    for (window, method), group in sorted(groups.items()):
        row = {"window": window, "method": method, "num_seeds": len(group)}
        for metric in metrics:
            values = np.asarray([f(item[metric]) for item in group])
            row[f"{metric}_mean"] = float(np.nanmean(values))
            row[f"{metric}_sd"] = float(np.nanstd(values, ddof=1))
        summary.append(row)
    write_csv(ANALYSIS / "long_horizon_summary.csv", summary)
    write_csv(ANALYSIS / "long_horizon_trajectory.csv", trajectory)
    changes = []
    by_method_seed_window = {
        (row["method"], row["seed"], row["window"]): row for row in run_windows
    }
    for method in ("B1", "B3", "B4"):
        for metric in metrics:
            diffs = np.asarray([
                f(by_method_seed_window[(method, seed, "episodes_151_200")][metric]) -
                f(by_method_seed_window[(method, seed, "episodes_1_30")][metric])
                for seed in range(5)
            ])
            low, high = bootstrap_ci(diffs)
            sd = diffs.std(ddof=1)
            changes.append({
                "method": method, "metric": metric, "n_pairs": len(diffs),
                "late_minus_early": float(diffs.mean()),
                "ci95_low": low, "ci95_high": high,
                "paired_effect_dz": float(diffs.mean() / sd) if sd > 0 else float("nan"),
                "sign_flip_p": sign_flip_p(diffs),
            })
    write_csv(ANALYSIS / "long_horizon_change.csv", changes)
    return records, summary, trajectory


SEGMENTS = [("segment_1", 0, 14), ("segment_2", 15, 29),
            ("segment_3", 30, 44), ("segment_4", 45, 59)]


def recovery_offset(values, target, k=3):
    for index in range(0, len(values) - k + 1):
        if all(value >= target for value in values[index:index + k]):
            return index
    return None


def analyze_repeated():
    records = load_family("repeated_shifts")
    for record in records:
        record["shift_type"] = record["condition"].rsplit("_", 1)[0]
    segment_rows = []
    transition_rows = []
    for record in records:
        episodes = record["episodes"]
        segment_values = {}
        for label, start, end in SEGMENTS:
            subset = [ep for ep in episodes if start <= int(ep["episode"]) <= end]
            values = [f(ep["finalized_block_success_rate"]) for ep in subset]
            segment_values[label] = values
            row = {"shift_type": record["shift_type"], "method": record["method"],
                   "seed": record["seed"], "segment": label,
                   "regime_phase": subset[0]["regime_phase"]}
            for metric in ("finalized_block_success_rate", "throughput",
                           "normalized_replica_divergence", "tip_disagreement_prevalence",
                           "policy_entropy"):
                row[metric] = float(np.mean([f(ep[metric]) for ep in subset]))
            segment_rows.append(row)
        for target_index in (1, 2, 3):
            source_label = SEGMENTS[target_index - 1][0]
            target_label = SEGMENTS[target_index][0]
            source = segment_values[source_label]
            target_values = segment_values[target_label]
            source_reference = float(np.mean(source[-5:]))
            if target_index == 2:
                destination_reference = float(np.mean(segment_values["segment_1"][-5:]))
            elif target_index == 3:
                destination_reference = float(np.mean(segment_values["segment_2"][-5:]))
            else:
                destination_reference = source_reference
            threshold = 0.9 * destination_reference
            recovery = recovery_offset(target_values, threshold)
            transition_rows.append({
                "shift_type": record["shift_type"], "method": record["method"],
                "seed": record["seed"], "transition": f"{source_label}_to_{target_label}",
                "transition_kind": "restoration" if target_index == 2 else "degradation",
                "source_reference": source_reference,
                "destination_reference": destination_reference,
                "immediate_ratio": target_values[0] / source_reference if source_reference else float("nan"),
                "steady_ratio": float(np.mean(target_values[-5:])) / source_reference
                if source_reference else float("nan"),
                "recovery_episode_offset": recovery if recovery is not None else "",
                "recovered": int(recovery is not None),
                "normalized_aurc": float(np.mean([
                    max(0.0, threshold - value) / max(destination_reference, 1e-12)
                    for value in target_values
                ])),
            })
    write_csv(ANALYSIS / "repeated_shift_segments.csv", segment_rows)
    write_csv(ANALYSIS / "repeated_shift_transitions.csv", transition_rows)
    summary = []
    groups = defaultdict(list)
    for row in transition_rows:
        groups[(row["shift_type"], row["method"], row["transition"],
                row["transition_kind"])].append(row)
    for key, group in sorted(groups.items()):
        shift_type, method, transition, kind = key
        recovered_offsets = [f(row["recovery_episode_offset"]) for row in group]
        recovered_offsets = [value for value in recovered_offsets if not np.isnan(value)]
        summary.append({
            "shift_type": shift_type, "method": method, "transition": transition,
            "transition_kind": kind, "num_seeds": len(group),
            "immediate_ratio_mean": float(np.mean([f(row["immediate_ratio"]) for row in group])),
            "steady_ratio_mean": float(np.mean([f(row["steady_ratio"]) for row in group])),
            "recovery_fraction": float(np.mean([f(row["recovered"]) for row in group])),
            "recovery_episode_offset_mean": (
                float(np.mean(recovered_offsets)) if recovered_offsets else ""
            ),
            "normalized_aurc_mean": float(np.mean([f(row["normalized_aurc"]) for row in group])),
        })
    write_csv(ANALYSIS / "repeated_shift_summary.csv", summary)
    paired = []
    lookup = {
        (row["shift_type"], row["transition"], row["method"], int(row["seed"])): row
        for row in transition_rows
    }
    for shift_type in ("load", "communication", "combined"):
        for transition, _source, _target in (
            ("segment_1_to_segment_2", 1, 2),
            ("segment_2_to_segment_3", 2, 3),
            ("segment_3_to_segment_4", 3, 4),
        ):
            for left, right in (("B3", "B1"), ("B4", "B1"), ("B4", "B3")):
                for metric in ("immediate_ratio", "steady_ratio", "normalized_aurc"):
                    diffs = np.asarray([
                        f(lookup[(shift_type, transition, left, seed)][metric]) -
                        f(lookup[(shift_type, transition, right, seed)][metric])
                        for seed in range(10)
                    ])
                    low, high = bootstrap_ci(diffs)
                    sd = diffs.std(ddof=1)
                    paired.append({
                        "shift_type": shift_type, "transition": transition,
                        "comparison": f"{left}-{right}", "metric": metric,
                        "n_pairs": len(diffs), "mean_difference": float(diffs.mean()),
                        "ci95_low": low, "ci95_high": high,
                        "paired_effect_dz": (
                            float(diffs.mean() / sd) if sd > 0 else float("nan")
                        ),
                        "sign_flip_p": sign_flip_p(diffs),
                    })
    write_csv(ANALYSIS / "repeated_shift_paired_effects.csv", paired)
    return records, segment_rows, summary


def plot_scale(scale_rows, runtime_rows):
    FIGURES.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.4))
    for ax, metric, title, lower in (
        (axes[0], "finalized_block_success_rate", "Finalized-block success", False),
        (axes[1], "normalized_replica_divergence", "NRD", True),
        (axes[2], "tip_disagreement_prevalence", "Tip disagreement", True),
    ):
        for method in ("B1", "B3", "B4"):
            group = sorted([row for row in scale_rows if row["method"] == method], key=lambda x: x["n"])
            ax.errorbar([row["n"] for row in group],
                        [f(row[f"{metric}_mean"]) for row in group],
                        yerr=[f(row[f"{metric}_sd"]) for row in group], marker="o",
                        color=COLORS[method], label=METHOD_LABELS[method], capsize=3)
        ax.set_title(title + (" (lower is better)" if lower else ""))
        ax.set_xlabel("Simulated agents n")
        ax.grid(alpha=.25)
    axes[0].legend(fontsize=8)
    fig.suptitle("Scale-robustness check (5 matched seeds)", fontweight="bold")
    fig.tight_layout()
    fig.savefig(FIGURES / "phase7_scale.pdf", bbox_inches="tight")
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.4))
    for method in ("B1", "B3", "B4"):
        group = [row for row in runtime_rows if row["method"] == method]
        ns = sorted({row["n"] for row in group})
        axes[0].plot(ns, [np.mean([f(row["wall_seconds"]) for row in group if row["n"] == n])
                          for n in ns], marker="o", color=COLORS[method], label=METHOD_LABELS[method])
        axes[1].plot(ns, [np.mean([f(row["peak_rss_mb"]) for row in group if row["n"] == n])
                          for n in ns], marker="o", color=COLORS[method], label=METHOD_LABELS[method])
    axes[0].set(title="Wall time per 30×50 run", xlabel="n", ylabel="seconds")
    axes[1].set(title="Peak process working set", xlabel="n", ylabel="MB")
    for ax in axes:
        ax.grid(alpha=.25)
    axes[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIGURES / "phase7_runtime.pdf", bbox_inches="tight")
    plt.close(fig)


def plot_network(network_rows):
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.4))
    profiles = ("N0", "N1", "N2")
    for ax, metric, title in (
        (axes[0], "finalized_block_success_rate", "Finalized-block success"),
        (axes[1], "normalized_replica_divergence", "NRD (lower is better)"),
        (axes[2], "tip_disagreement_prevalence", "Tip disagreement (lower is better)"),
    ):
        x = np.arange(len(profiles))
        width = .24
        for offset, method in enumerate(("B1", "B3", "B4")):
            group = {(row["profile"], row["method"]): row for row in network_rows}
            means = [f(group[(profile, method)][f"{metric}_mean"]) for profile in profiles]
            sds = [f(group[(profile, method)][f"{metric}_sd"]) for profile in profiles]
            ax.bar(x + (offset - 1) * width, means, width, yerr=sds, capsize=2,
                   color=COLORS[method], label=METHOD_LABELS[method])
        ax.set_xticks(x, profiles)
        ax.set_title(title)
        ax.grid(axis="y", alpha=.25)
    axes[0].legend(fontsize=8)
    fig.suptitle("Network-profile validation at n=20 (10 matched seeds)", fontweight="bold")
    fig.tight_layout()
    fig.savefig(FIGURES / "phase7_network.pdf", bbox_inches="tight")
    plt.close(fig)


def plot_long(trajectory):
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.5))
    for ax, metric, title in (
        (axes[0], "finalized_block_success_rate", "Finalized-block success"),
        (axes[1], "proposer_gini", "Windowed proposer Gini"),
    ):
        if metric == "proposer_gini":
            rows = read_csv(ANALYSIS / "long_horizon_run_windows.csv")
            for method in ("B1", "B3", "B4"):
                group = [row for row in rows if row["method"] == method]
                xs = np.arange(5)
                means = [np.mean([f(row[metric]) for row in group if row["window"] == label])
                         for label, _start, _end in WINDOWS]
                ax.plot(xs, means, marker="o", color=COLORS[method], label=METHOD_LABELS[method])
            ax.set_xticks(np.arange(5), ["1–30", "31–60", "61–100", "101–150", "151–200"],
                          rotation=20)
        else:
            for method in ("B1", "B3", "B4"):
                group = [row for row in trajectory if row["method"] == method]
                episodes = sorted({row["episode"] for row in group})
                means = [np.mean([f(row[metric]) for row in group if row["episode"] == episode])
                         for episode in episodes]
                ax.plot(np.asarray(episodes) + 1, means, color=COLORS[method],
                        label=METHOD_LABELS[method], alpha=.9)
            ax.set_xlabel("Episode")
        ax.set_title(title)
        ax.grid(alpha=.25)
    axes[0].legend(fontsize=8)
    fig.suptitle("Long-horizon empirical stability at n=20", fontweight="bold")
    fig.tight_layout()
    fig.savefig(FIGURES / "phase7_long_horizon.pdf", bbox_inches="tight")
    plt.close(fig)


def plot_repeated(segment_rows):
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.4), sharey=True)
    for ax, shift_type in zip(axes, ("load", "communication", "combined")):
        for method in ("B1", "B3", "B4"):
            group = [row for row in segment_rows
                     if row["shift_type"] == shift_type and row["method"] == method]
            means = [np.mean([f(row["finalized_block_success_rate"]) for row in group
                              if row["segment"] == segment])
                     for segment, _start, _end in SEGMENTS]
            ax.plot(range(1, 5), means, marker="o", color=COLORS[method],
                    label=METHOD_LABELS[method])
        ax.set_title(shift_type.capitalize())
        ax.set_xlabel("15-episode segment")
        ax.set_xticks(range(1, 5))
        ax.grid(alpha=.25)
    axes[0].set_ylabel("Mean finalized-block success")
    axes[0].legend(fontsize=8)
    fig.suptitle("Repeated regime shifts at n=20 (10 matched seeds)", fontweight="bold")
    fig.tight_layout()
    fig.savefig(FIGURES / "phase7_repeated_shifts.pdf", bbox_inches="tight")
    plt.close(fig)


def main():
    ANALYSIS.mkdir(parents=True, exist_ok=True)
    FIGURES.mkdir(parents=True, exist_ok=True)
    scale_records, scale_rows, runtime_rows = analyze_scale()
    network_records, network_rows, _network_segments = analyze_network()
    long_records, long_summary, trajectory = analyze_long_horizon()
    repeated_records, segment_rows, repeated_summary = analyze_repeated()
    plot_scale(scale_rows, runtime_rows)
    plot_network(network_rows)
    plot_long(trajectory)
    plot_repeated(segment_rows)
    inventory = {
        "scale_runs": len(scale_records), "network_runs": len(network_records),
        "long_horizon_runs": len(long_records), "repeated_shift_runs": len(repeated_records),
        "canonical_continuity_violations": sum(
            f(record["summary"].get("canonical_continuity_violations", 0))
            for record in scale_records + network_records + long_records + repeated_records
        ),
        "metric_versions": sorted({
            str(record["manifest"]["metric_version"])
            for record in scale_records + network_records + long_records + repeated_records
        }),
        "code_versions": sorted({
            record["manifest"]["code_version"]
            for record in scale_records + network_records + long_records + repeated_records
        }),
    }
    (ANALYSIS / "inventory.json").write_text(
        json.dumps(inventory, indent=2), encoding="utf-8"
    )
    print(json.dumps(inventory, indent=2))


if __name__ == "__main__":
    main()
