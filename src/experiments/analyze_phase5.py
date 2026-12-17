"""Aggregate frozen Phase 5 experiments into machine-readable evidence tables."""

import csv
import json
from itertools import product
from pathlib import Path

import numpy as np


ROOT = Path("results_revision/phase5")
OUT = ROOT / "analysis"
RNG = np.random.default_rng(5001)
DESCRIPTIVE_METRICS = (
    "finalized_block_success_rate", "throughput",
    "normalized_replica_divergence", "tip_disagreement_prevalence",
    "content_conflict_prevalence", "fork_onset_round_rate",
    "sustained_attained", "proposer_gini", "reward_gini", "policy_entropy",
    "top_10pct_proposer_share", "forced_proposer_frequency",
    "forced_proposer_success_rate", "forced_proposer_stale_rejection_rate",
    "stale_parent_rejection_rate", "mechanism_finalization_gap_rate",
    "selection_probability_reward_correlation", "liveness_proxy_w5",
    "synchronization_recovery_delay", "canonical_continuity_violations",
    "conflict_attempts", "conflicts_detected", "conflicts_rejected",
    "dual_finalization_count",
)


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def summaries(root):
    return sorted(
        (read_json(path) for path in Path(root).glob("n*/seed*/run_summary.json")),
        key=lambda row: (row["n"], row["seed"]),
    )


def episode_rows(path):
    with Path(path).open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def finite(values):
    values = np.asarray(values, dtype=float)
    return values[np.isfinite(values)]


def mean_sd(values):
    values = finite(values)
    if not len(values):
        return None, None
    return float(values.mean()), float(values.std(ddof=1)) if len(values) > 1 else 0.0


def bootstrap(values, samples=10000):
    values = finite(values)
    if not len(values):
        return [None, None]
    draws = RNG.choice(values, (samples, len(values)), replace=True).mean(axis=1)
    return [float(x) for x in np.quantile(draws, [0.025, 0.975])]


def signflip(values):
    values = finite(values)
    if not len(values):
        return None
    observed = abs(float(values.mean()))
    null = [abs(float(np.mean(values * np.asarray(signs))))
            for signs in product((-1, 1), repeat=len(values))]
    return float(np.mean(np.asarray(null) >= observed - 1e-12))


def descriptive(condition, records):
    rows = []
    for n in sorted({int(r["n"]) for r in records}):
        group = [r for r in records if int(r["n"]) == n]
        row = {"condition": condition, "n": n, "seeds": len(group)}
        for metric in DESCRIPTIVE_METRICS:
            if all(metric in r for r in group):
                row[f"{metric}_mean"], row[f"{metric}_sd"] = mean_sd(
                    [r[metric] for r in group]
                )
                row[f"{metric}_ci95"] = json.dumps(bootstrap([r[metric] for r in group]))
        rows.append(row)
    return rows


def paired(label, left, right, metrics):
    rows = []
    for n in sorted({int(r["n"]) for r in left} & {int(r["n"]) for r in right}):
        lhs = {int(r["seed"]): r for r in left if int(r["n"]) == n}
        rhs = {int(r["seed"]): r for r in right if int(r["n"]) == n}
        common = sorted(set(lhs) & set(rhs))
        for metric in metrics:
            diffs = finite([lhs[s][metric] - rhs[s][metric] for s in common])
            sd = float(diffs.std(ddof=1)) if len(diffs) > 1 else 0.0
            rows.append({
                "comparison": label, "n": n, "metric": metric, "pairs": len(diffs),
                "mean_difference": float(diffs.mean()), "ci95": json.dumps(bootstrap(diffs)),
                "paired_dz": float(diffs.mean() / sd) if sd else None,
                "exact_signflip_p": signflip(diffs),
            })
    return rows


def stationary_analysis():
    data = {
        "B1": summaries(ROOT / "stationary_controls" / "B1_heuristic"),
        "B2": summaries(ROOT / "stationary_controls" / "B2_IPPO_simple"),
        "B3": summaries(ROOT / "fairness" / "F0_current"),
        "B4": summaries(ROOT / "mappo_stationary" / "B4_MAPPO"),
    }
    desc = [row for key, records in data.items() for row in descriptive(key, records)]
    metrics = (
        "finalized_block_success_rate", "throughput", "normalized_replica_divergence",
        "tip_disagreement_prevalence", "fork_onset_round_rate", "sustained_attained",
        "proposer_gini", "reward_gini", "policy_entropy",
    )
    comparisons = []
    for left, right in (("B4", "B3"), ("B4", "B2"), ("B4", "B1"),
                        ("B3", "B2"), ("B3", "B1")):
        comparisons.extend(paired(f"{left}-{right}", data[left], data[right], metrics))
    return desc, comparisons


def recovery_summary(values, shift=15, fraction=0.9, k=3):
    values = np.asarray(values, dtype=float)
    pre = float(values[10:15].mean())
    immediate = float(values[shift])
    post = float(values[25:30].mean())
    target = fraction * pre
    recovery = None
    for offset in range(len(values) - shift - k + 1):
        if np.all(values[shift + offset:shift + offset + k] >= target):
            recovery = offset
            break
    shortfall = float(np.maximum(0.0, pre - values[shift:]).sum())
    return {
        "pre": pre, "immediate": immediate, "immediate_drop": pre - immediate,
        "post_steady": post, "retention": post / pre if pre else None,
        "recovered": int(recovery is not None), "recovery_time": recovery,
        "normalized_aurc": shortfall / (len(values[shift:]) * pre) if pre else None,
    }


def adaptivity_analysis():
    records = []
    for regime in ("S1", "S2", "S3"):
        paths = {
            "B1": Path("results_revision/phase4/adaptivity") / f"{regime}_B1",
            "B2": Path("results_revision/phase4/adaptivity") / f"{regime}_B2",
            "B3": Path("results_revision/phase4/adaptivity") / f"{regime}_B3",
            "B4": ROOT / "mappo_adaptivity" / f"{regime}_B4",
        }
        for method, root in paths.items():
            for path in root.glob("n*/seed*/episode_metrics.csv"):
                rows = episode_rows(path)
                n = int(path.parents[1].name[1:])
                seed = int(path.parent.name[4:])
                for metric in ("finalized_block_success_rate", "throughput"):
                    stats = recovery_summary([float(row[metric]) for row in rows])
                    records.append({"regime": regime, "method": method, "n": n,
                                    "seed": seed, "metric": metric, **stats})
    desc = []
    outcomes = ("pre", "immediate", "immediate_drop", "post_steady", "retention",
                "recovered", "normalized_aurc")
    for regime in ("S1", "S2", "S3"):
        for method in ("B1", "B2", "B3", "B4"):
            for n in (5, 20):
                for metric in ("finalized_block_success_rate", "throughput"):
                    group = [r for r in records if r["regime"] == regime and
                             r["method"] == method and r["n"] == n and r["metric"] == metric]
                    row = {"regime": regime, "method": method, "n": n,
                           "metric": metric, "seeds": len(group)}
                    for outcome in outcomes:
                        row[f"{outcome}_mean"], row[f"{outcome}_sd"] = mean_sd(
                            [r[outcome] for r in group]
                        )
                    recovered = [r["recovery_time"] for r in group if r["recovery_time"] is not None]
                    row["recovery_time_mean_among_recovered"] = (
                        float(np.mean(recovered)) if recovered else None
                    )
                    desc.append(row)
    paired_rows = []
    for regime in ("S1", "S2", "S3"):
        for n in (5, 20):
            for metric in ("finalized_block_success_rate", "throughput"):
                group = {(r["method"], r["seed"]): r for r in records
                         if r["regime"] == regime and r["n"] == n and r["metric"] == metric}
                for left, right in (("B4", "B3"), ("B4", "B2"), ("B4", "B1"),
                                    ("B3", "B2"), ("B3", "B1")):
                    common = sorted({s for m, s in group if m == left} &
                                    {s for m, s in group if m == right})
                    for outcome in ("post_steady", "retention", "recovered", "normalized_aurc"):
                        diffs = finite([group[(left, s)][outcome] - group[(right, s)][outcome]
                                        for s in common])
                        sd = float(diffs.std(ddof=1)) if len(diffs) > 1 else 0.0
                        paired_rows.append({
                            "regime": regime, "comparison": f"{left}-{right}", "n": n,
                            "metric": metric, "outcome": outcome, "pairs": len(diffs),
                            "mean_difference": float(diffs.mean()),
                            "ci95": json.dumps(bootstrap(diffs)),
                            "paired_dz": float(diffs.mean() / sd) if sd else None,
                            "exact_signflip_p": signflip(diffs),
                        })
    return records, desc, paired_rows


def fairness_analysis():
    data = {name: summaries(ROOT / "fairness" / name)
            for name in ("F0_current", "F1_capped", "F2_decay")}
    desc = [row for name, records in data.items() for row in descriptive(name, records)]
    metrics = ("proposer_gini", "top_10pct_proposer_share", "reward_gini",
               "finalized_block_success_rate", "throughput",
               "normalized_replica_divergence", "tip_disagreement_prevalence",
               "forced_proposer_frequency", "stale_parent_rejection_rate",
               "selection_probability_reward_correlation")
    pairs = []
    for left in ("F1_capped", "F2_decay"):
        pairs.extend(paired(f"{left}-F0_current", data[left], data["F0_current"], metrics))
    return desc, pairs


def forced_analysis():
    on = summaries(ROOT / "forced" / "forced_on")
    off = summaries(ROOT / "forced" / "forced_off")
    desc = descriptive("forced_on", on) + descriptive("forced_off", off)
    metrics = ("finalized_block_success_rate", "throughput", "liveness_proxy_w5",
               "forced_proposer_frequency", "forced_proposer_success_rate",
               "forced_proposer_stale_rejection_rate", "stale_parent_rejection_rate",
               "normalized_replica_divergence", "tip_disagreement_prevalence",
               "proposer_gini", "reward_gini")
    return desc, paired("forced_on-forced_off", on, off, metrics)


def adversarial_analysis():
    desc = []
    raw = {}
    for path in sorted((ROOT / "adversarial").iterdir()):
        if path.is_dir():
            raw[path.name] = summaries(path)
            desc.extend(descriptive(path.name, raw[path.name]))
    baseline = raw["A0_f00"]
    paired_rows = []
    metrics = ("finalized_block_success_rate", "throughput", "liveness_proxy_w5",
               "normalized_replica_divergence", "tip_disagreement_prevalence",
               "content_conflict_prevalence", "fork_onset_round_rate",
               "stale_parent_rejection_rate", "mechanism_finalization_gap_rate",
               "synchronization_recovery_delay")
    for condition, records in raw.items():
        if condition != "A0_f00":
            paired_rows.extend(paired(f"{condition}-A0_f00", records, baseline, metrics))

    base_success = float(np.mean([r["finalized_block_success_rate"] for r in baseline]))
    base_live = float(np.mean([r["liveness_proxy_w5"] for r in baseline]))
    breakpoints = []
    for attack in ("A1", "A2", "A3", "A5"):
        hit = None
        reason = None
        for fraction in (10, 20, 30, 40, 50):
            records = raw[f"{attack}_f{fraction:02d}"]
            success = float(np.mean([r["finalized_block_success_rate"] for r in records]))
            live = float(np.mean([r["liveness_proxy_w5"] for r in records]))
            if success <= 0.8 * base_success or live <= base_live - 0.10:
                hit = fraction
                reason = {"success": success, "liveness": live}
                break
        breakpoints.append({"attack": attack, "fraction_percent": hit,
                            "criterion_values": json.dumps(reason) if reason else None,
                            "rule": "success<=0.8*A0 or L5<=A0-0.10"})
    return desc, paired_rows, breakpoints


def conflict_analysis():
    records = summaries(ROOT / "transaction_conflict" / "conflict_attack")
    totals = {metric: float(np.sum([r[metric] for r in records]))
              for metric in ("conflict_attempts", "conflicts_detected",
                             "conflicts_rejected", "dual_finalization_count",
                             "canonical_continuity_violations")}
    totals["runs"] = len(records)
    return descriptive("conflict_attack", records), totals


def write_csv(path, rows):
    if not rows:
        return
    keys = []
    for row in rows:
        for key in row:
            if key not in keys:
                keys.append(key)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    stationary, stationary_pairs = stationary_analysis()
    adapt_runs, adapt, adapt_pairs = adaptivity_analysis()
    fairness, fairness_pairs = fairness_analysis()
    forced, forced_pairs = forced_analysis()
    adversarial, adversarial_pairs, breakpoints = adversarial_analysis()
    conflict, conflict_totals = conflict_analysis()
    tables = {
        "stationary_summary.csv": stationary,
        "stationary_paired.csv": stationary_pairs,
        "adaptivity_runs.csv": adapt_runs,
        "adaptivity_summary.csv": adapt,
        "adaptivity_paired.csv": adapt_pairs,
        "fairness_summary.csv": fairness,
        "fairness_paired.csv": fairness_pairs,
        "forced_summary.csv": forced,
        "forced_paired.csv": forced_pairs,
        "adversarial_summary.csv": adversarial,
        "adversarial_paired.csv": adversarial_pairs,
        "adversarial_breakpoints.csv": breakpoints,
        "conflict_summary.csv": conflict,
    }
    for name, rows in tables.items():
        write_csv(OUT / name, rows)
    (OUT / "conflict_totals.json").write_text(
        json.dumps(conflict_totals, indent=2), encoding="utf-8"
    )
    print({name: len(rows) for name, rows in tables.items()})
    print(conflict_totals)


if __name__ == "__main__":
    main()
