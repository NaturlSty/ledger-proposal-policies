"""Aggregate Phase 4 repaired-core, direct-threshold, and shift experiments."""

import csv
import json
from itertools import product
from pathlib import Path

import numpy as np


ROOT = Path("results_revision/phase4")
OUT = ROOT / "analysis"
RNG = np.random.default_rng(4001)
CORE_METRICS = (
    "finalized_block_success_rate", "throughput",
    "canonical_continuity_violations", "normalized_replica_divergence",
    "tip_disagreement_prevalence", "post_broadcast_content_conflict_prevalence",
    "content_conflict_prevalence", "lag_only_prevalence",
    "fork_onset_round_rate", "sustained_attained", "proposer_gini", "reward_gini",
    "mechanism_finalization_gap_rate", "stale_parent_rejection_rate",
    "forced_empty_pool_frequency",
)


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def summaries(root):
    return sorted(
        (read_json(path) for path in Path(root).glob("n*/seed*/run_summary.json")),
        key=lambda row: (row["n"], row["seed"]),
    )


def mean_sd(values):
    values = np.asarray(values, dtype=float)
    finite = values[np.isfinite(values)]
    if not len(finite):
        return float("nan"), float("nan")
    return float(finite.mean()), float(finite.std(ddof=1))


def bootstrap(values, samples=10000):
    values = np.asarray(values, dtype=float)
    finite = values[np.isfinite(values)]
    if not len(finite):
        return [None, None]
    draws = RNG.choice(finite, (samples, len(finite)), replace=True).mean(axis=1)
    return [float(x) for x in np.quantile(draws, [0.025, 0.975])]


def signflip(values):
    values = np.asarray(values, dtype=float)
    observed = abs(float(values.mean()))
    null = [abs(float(np.mean(values * np.asarray(signs))))
            for signs in product((-1, 1), repeat=len(values))]
    return float(np.mean(np.asarray(null) >= observed - 1e-12))


def paired_row(label, n, metric, left, right):
    left = {r["seed"]: r for r in left if r["n"] == n}
    right = {r["seed"]: r for r in right if r["n"] == n}
    diffs = np.asarray([left[s][metric] - right[s][metric] for s in sorted(left)], dtype=float)
    finite = diffs[np.isfinite(diffs)]
    sd = finite.std(ddof=1)
    return {
        "comparison": label, "n": n, "metric": metric,
        "mean_difference": float(finite.mean()), "ci95": bootstrap(finite),
        "paired_dz": float(finite.mean() / sd) if len(finite) > 1 and sd else None,
        "exact_signflip_p": signflip(finite),
    }


def core_analysis():
    data = {
        path.name: summaries(path)
        for path in sorted((ROOT / "core_repaired").iterdir()) if path.is_dir()
    }
    descriptive = []
    for condition, records in data.items():
        for n in (5, 20):
            group = [r for r in records if r["n"] == n]
            row = {"condition": condition, "n": n}
            for metric in CORE_METRICS:
                row[f"{metric}_mean"], row[f"{metric}_sd"] = mean_sd(
                    [r[metric] for r in group]
                )
            descriptive.append(row)
    paired = []
    primary = (
        "finalized_block_success_rate", "throughput",
        "post_broadcast_content_conflict_prevalence",
        "normalized_replica_divergence", "tip_disagreement_prevalence",
        "mechanism_finalization_gap_rate", "sustained_attained",
    )
    for mechanism in ("M0", "M1"):
        for n in (5, 20):
            for metric in primary:
                paired.append(paired_row(
                    f"B3_{mechanism}-B1_{mechanism}", n, metric,
                    data[f"B3_{mechanism}"], data[f"B1_{mechanism}"]
                ))
                paired.append(paired_row(
                    f"B3_{mechanism}-B2_{mechanism}", n, metric,
                    data[f"B3_{mechanism}"], data[f"B2_{mechanism}"]
                ))
    for method in ("B1", "B2", "B3"):
        for n in (5, 20):
            for metric in ("mechanism_finalization_gap_rate",
                           "finalized_block_success_rate", "throughput"):
                paired.append(paired_row(
                    f"{method}_M1-{method}_M0", n, metric,
                    data[f"{method}_M1"], data[f"{method}_M0"]
                ))
    return descriptive, paired


def threshold_analysis():
    rows = []
    for path in sorted((ROOT / "direct_threshold").iterdir()):
        if not path.is_dir():
            continue
        records = summaries(path)
        row = {
            "condition": path.name, "n": records[0]["n"],
            "tau": records[0]["proposal_threshold"],
        }
        for metric in CORE_METRICS:
            row[f"{metric}_mean"], row[f"{metric}_sd"] = mean_sd(
                [r[metric] for r in records]
            )
        rows.append(row)
    return rows


def episode_rows(path):
    with Path(path).open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def recovery_summary(values, shift=15, fraction=0.9, k=3):
    values = np.asarray(values, dtype=float)
    pre = float(values[10:15].mean())
    immediate = float(values[shift])
    post = float(values[25:30].mean())
    target = fraction * pre
    recovery = None
    for offset in range(0, len(values) - shift - k + 1):
        if np.all(values[shift + offset:shift + offset + k] >= target):
            recovery = offset
            break
    aurc = float(np.maximum(0.0, pre - values[shift:]).sum())
    return {
        "pre": pre, "immediate": immediate, "immediate_degradation": pre - immediate,
        "relative_immediate_degradation": ((pre - immediate) / pre if pre else None),
        "post_steady": post, "recovery_time": recovery,
        "recovered": int(recovery is not None), "aurc_shortfall": aurc,
        "post_retention": (post / pre if pre else None),
        "normalized_aurc_shortfall": (aurc / (len(values[shift:]) * pre) if pre else None),
    }


def adaptivity_analysis():
    run_rows = []
    for condition_path in sorted((ROOT / "adaptivity").iterdir()):
        if not condition_path.is_dir():
            continue
        regime, method = condition_path.name.split("_")
        for metrics_path in condition_path.glob("n*/seed*/episode_metrics.csv"):
            records = episode_rows(metrics_path)
            n = int(metrics_path.parents[1].name[1:])
            seed = int(metrics_path.parent.name[4:])
            for metric in ("finalized_block_success_rate", "throughput"):
                result = recovery_summary([float(r[metric]) for r in records])
                run_rows.append({
                    "regime": regime, "method": method, "n": n, "seed": seed,
                    "metric": metric, **result,
                })
    descriptive = []
    keys = ("pre", "immediate", "immediate_degradation",
            "relative_immediate_degradation", "post_steady", "post_retention",
            "recovered", "aurc_shortfall", "normalized_aurc_shortfall")
    for regime in ("S1", "S2", "S3"):
        for method in ("B1", "B2", "B3"):
            for n in (5, 20):
                for metric in ("finalized_block_success_rate", "throughput"):
                    group = [r for r in run_rows if r["regime"] == regime
                             and r["method"] == method and r["n"] == n
                             and r["metric"] == metric]
                    row = {"regime": regime, "method": method, "n": n, "metric": metric}
                    for key in keys:
                        row[f"{key}_mean"], row[f"{key}_sd"] = mean_sd([r[key] for r in group])
                    recovered = [r["recovery_time"] for r in group if r["recovery_time"] is not None]
                    row["recovery_time_mean_recovered"] = (
                        float(np.mean(recovered)) if recovered else None
                    )
                    descriptive.append(row)
    paired = []
    for regime in ("S1", "S2", "S3"):
        for n in (5, 20):
            for metric in ("finalized_block_success_rate", "throughput"):
                group = {(r["method"], r["seed"]): r for r in run_rows
                         if r["regime"] == regime and r["n"] == n and r["metric"] == metric}
                for left, right in (("B3", "B1"), ("B2", "B1"), ("B3", "B2")):
                    for outcome in ("post_steady", "post_retention",
                                    "aurc_shortfall", "normalized_aurc_shortfall"):
                        diffs = np.asarray([
                            group[(left, seed)][outcome] - group[(right, seed)][outcome]
                            for seed in range(10)
                        ])
                        sd = diffs.std(ddof=1)
                        paired.append({
                            "regime": regime, "comparison": f"{left}-{right}",
                            "n": n, "metric": metric, "outcome": outcome,
                            "mean_difference": float(diffs.mean()), "ci95": bootstrap(diffs),
                            "paired_dz": float(diffs.mean() / sd) if sd else None,
                            "exact_signflip_p": signflip(diffs),
                        })
    return run_rows, descriptive, paired


def write_csv(path, rows):
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    core, core_paired = core_analysis()
    thresholds = threshold_analysis()
    shift_runs, shift_summary, shift_paired = adaptivity_analysis()
    write_csv(OUT / "core_summary.csv", core)
    write_csv(OUT / "core_paired.csv", core_paired)
    write_csv(OUT / "direct_threshold_summary.csv", thresholds)
    write_csv(OUT / "adaptivity_run_metrics.csv", shift_runs)
    write_csv(OUT / "adaptivity_summary.csv", shift_summary)
    write_csv(OUT / "adaptivity_paired.csv", shift_paired)
    print(f"core={len(core)} paired={len(core_paired)} thresholds={len(thresholds)}")
    print(f"shift_runs={len(shift_runs)} shift_summary={len(shift_summary)} paired={len(shift_paired)}")


if __name__ == "__main__":
    main()
