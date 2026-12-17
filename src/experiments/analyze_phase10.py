"""Aggregate the local baseline and controller comparisons."""


from __future__ import annotations

import csv
import itertools
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
PHASE10 = ROOT / "results_revision" / "phase10"
ANALYSIS = PHASE10 / "analysis"
LOCAL = PHASE10 / "local_baseline"
CONTROLLER = PHASE10 / "controller_sanity"
OLD_B1 = ROOT / "results_revision" / "phase5" / "stationary_controls" / "B1_heuristic"

LOCAL_METHODS = {
    "H_local_rand": "H_local",
    "B3_IPPO_structured_learning_reward": "B3",
    "B4_MAPPO_structured_learning_reward": "B4",
}
PRIMARY = (
    "finalized_block_success_rate",
    "throughput",
    "normalized_replica_divergence",
    "tip_disagreement_prevalence",
    "fork_onset_round_rate",
    "stale_parent_rejection_rate",
    "learner_reward_gini",
    "mechanism_history_reward_gini",
)
SEGMENT_METRICS = (
    "finalized_block_success_rate",
    "throughput",
    "normalized_replica_divergence",
    "tip_disagreement_prevalence",
    "stale_parent_rejection_rate",
)
SEGMENTS = (("good_1", 0, 14), ("poor_1", 15, 29),
            ("good_2", 30, 44), ("poor_2", 45, 59))


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def read_csv(path: Path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def write_csv(path: Path, rows):
    rows = list(rows)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def f(value):
    if value in (None, ""):
        return float("nan")
    return float(value)


def bootstrap_ci(values, seed=10010, samples=10_000):
    values = np.asarray(values, dtype=float)
    rng = np.random.default_rng(seed)
    means = rng.choice(values, (samples, len(values)), replace=True).mean(axis=1)
    return tuple(float(x) for x in np.quantile(means, (0.025, 0.975)))


def sign_flip_p(values):
    values = np.asarray(values, dtype=float)
    observed = abs(values.mean())
    permutations = (
        abs(np.mean(values * np.asarray(signs)))
        for signs in itertools.product((-1, 1), repeat=len(values))
    )
    return float(np.mean([value >= observed - 1e-12 for value in permutations]))


def paired_stats(values):
    values = np.asarray(values, dtype=float)
    low, high = bootstrap_ci(values)
    sd = float(values.std(ddof=1)) if len(values) > 1 else 0.0
    return {
        "n_pairs": len(values),
        "mean_difference": float(values.mean()),
        "ci95_low": low,
        "ci95_high": high,
        "paired_effect_dz": float(values.mean() / sd) if sd else float("nan"),
        "exact_sign_flip_p": sign_flip_p(values),
    }


def mean_sd(values):
    values = np.asarray(values, dtype=float)
    return float(values.mean()), float(values.std(ddof=1)) if len(values) > 1 else 0.0


def load_local():
    records = []
    for condition, method in LOCAL_METHODS.items():
        for path in sorted((LOCAL / condition).glob("n*/seed*/run_summary.json")):
            summary = read_json(path)
            records.append({"method": method, "n": int(summary["n"]),
                            "seed": int(summary["seed"]), "summary": summary,
                            "manifest": read_json(path.parent / "manifest.json")})
    # Historical coordinated B1 is reference-only and is not part of the
    # information-matched causal contrast.
    for path in sorted(OLD_B1.glob("n*/seed*/run_summary.json")):
        summary = read_json(path)
        records.append({"method": "B1_reference", "n": int(summary["n"]),
                        "seed": int(summary["seed"]), "summary": summary,
                        "manifest": read_json(path.parent / "manifest.json")})
    return records


def analyze_local():
    records = load_local()
    grouped = defaultdict(list)
    for record in records:
        grouped[(record["n"], record["method"])].append(record)
    summary_rows = []
    for (n, method), group in sorted(grouped.items()):
        row = {"n": n, "method": method, "num_seeds": len(group),
               "reference_only": int(method == "B1_reference")}
        for metric in PRIMARY:
            values = [f(item["summary"].get(metric, item["summary"].get("reward_gini")))
                      for item in group]
            row[f"{metric}_mean"], row[f"{metric}_sd"] = mean_sd(values)
        row["canonical_continuity_violations_sum"] = sum(
            f(item["summary"].get("canonical_continuity_violations", 0)) for item in group
        )
        summary_rows.append(row)
    write_csv(ANALYSIS / "local_summary.csv", summary_rows)

    lookup = {(r["n"], r["method"], r["seed"]): r for r in records}
    paired_rows = []
    comparisons = (("B3", "H_local"), ("B4", "H_local"), ("B4", "B3"),
                   ("B1_reference", "H_local"))
    for n in (5, 20):
        for left, right in comparisons:
            seeds = [seed for seed in range(10)
                     if (n, left, seed) in lookup and (n, right, seed) in lookup]
            for metric in PRIMARY[:6]:
                diffs = [f(lookup[(n, left, seed)]["summary"][metric]) -
                         f(lookup[(n, right, seed)]["summary"][metric]) for seed in seeds]
                paired_rows.append({"n": n, "comparison": f"{left}-{right}",
                                    "metric": metric,
                                    "reference_only": int("B1_reference" in (left, right)),
                                    **paired_stats(diffs)})
    write_csv(ANALYSIS / "local_paired_effects.csv", paired_rows)
    return records, summary_rows, paired_rows


def load_controller():
    records = []
    for condition_dir in sorted(CONTROLLER.iterdir()):
        if not condition_dir.is_dir():
            continue
        method, treatment = condition_dir.name.split("_", 1)
        for path in sorted(condition_dir.glob("n20/seed*/run_summary.json")):
            summary = read_json(path)
            run_dir = path.parent
            records.append({
                "condition": condition_dir.name, "method": method,
                "treatment": treatment, "seed": int(summary["seed"]),
                "summary": summary, "episodes": read_csv(run_dir / "episode_metrics.csv"),
                "trajectory": read_csv(run_dir / "controller_trajectory.csv"),
                "manifest": read_json(run_dir / "manifest.json"),
            })
    return records


def recovery_offset(values, threshold, k=3):
    for index in range(len(values) - k + 1):
        if all(value >= threshold for value in values[index:index + k]):
            return index
    return None


def analyze_controller():
    records = load_controller()
    segment_rows, transition_rows, integrity_rows = [], [], []
    for record in records:
        episodes = record["episodes"]
        segment_success = {}
        for label, start, end in SEGMENTS:
            subset = [ep for ep in episodes if start <= int(ep["episode"]) <= end]
            segment_success[label] = [f(ep["finalized_block_success_rate"]) for ep in subset]
            row = {"method": record["method"], "treatment": record["treatment"],
                   "seed": record["seed"], "segment": label,
                   "reception": 0.95 if label.startswith("good") else 0.50}
            for metric in SEGMENT_METRICS:
                row[metric] = float(np.mean([f(ep[metric]) for ep in subset]))
            segment_rows.append(row)
        for target_index in (1, 2, 3):
            source_label = SEGMENTS[target_index - 1][0]
            target_label = SEGMENTS[target_index][0]
            source = segment_success[source_label]
            target = segment_success[target_label]
            source_reference = float(np.mean(source[-5:]))
            if target_index == 2:
                destination_reference = float(np.mean(segment_success["good_1"][-5:]))
            elif target_index == 3:
                destination_reference = float(np.mean(segment_success["poor_1"][-5:]))
            else:
                destination_reference = source_reference
            threshold = 0.9 * destination_reference
            recovery = recovery_offset(target, threshold)
            immediate_drop = source_reference - target[0]
            transition_rows.append({
                "method": record["method"], "treatment": record["treatment"],
                "seed": record["seed"], "transition": f"{source_label}_to_{target_label}",
                "transition_kind": "restoration" if target_index == 2 else "degradation",
                "source_reference": source_reference,
                "destination_reference": destination_reference,
                "immediate_drop": immediate_drop,
                "immediate_ratio": target[0] / source_reference if source_reference else float("nan"),
                "retention": float(np.mean(target[-5:])) / source_reference
                if source_reference else float("nan"),
                "recovered": int(recovery is not None),
                "recovery_episode_offset": recovery if recovery is not None else "",
                "normalized_aurc": float(np.mean([
                    max(0.0, threshold - value) / max(destination_reference, 1e-12)
                    for value in target
                ])),
            })

        trajectory = record["trajectory"]
        first = trajectory[0]
        last = trajectory[-1]
        update_count = int(record["summary"]["controller_update_count"])
        integrity_rows.append({
            "method": record["method"], "treatment": record["treatment"],
            "seed": record["seed"], "trajectory_rows": len(trajectory),
            "controller_update_count": update_count,
            "initial_lifetime_step": int(first["lifetime_step"]),
            "initial_base_reward": f(first["base_reward"]),
            "initial_base_penalty": f(first["base_penalty"]),
            "initial_inactivity_threshold": f(first["inactivity_threshold"]),
            "initial_decay_factor": f(first["decay_factor"]),
            "final_lifetime_step": int(last["lifetime_step"]),
            "final_base_reward": f(last["base_reward"]),
            "final_base_penalty": f(last["base_penalty"]),
            "final_inactivity_threshold": f(last["inactivity_threshold"]),
            "final_decay_factor": f(last["decay_factor"]),
            "off_constant_verified": int(
                record["treatment"] != "OFF" or (
                    update_count == 0 and len(trajectory) == 1 and
                    (f(last["base_reward"]), f(last["base_penalty"]),
                     f(last["inactivity_threshold"]), f(last["decay_factor"])) ==
                    (25.0, 1.5, 12.0, 0.85)
                )
            ),
        })

    write_csv(ANALYSIS / "controller_segments_runs.csv", segment_rows)
    write_csv(ANALYSIS / "controller_transitions_runs.csv", transition_rows)
    write_csv(ANALYSIS / "controller_integrity.csv", integrity_rows)

    segment_summary = []
    groups = defaultdict(list)
    for row in segment_rows:
        groups[(row["method"], row["treatment"], row["segment"])].append(row)
    for (method, treatment, segment), group in sorted(groups.items()):
        row = {"method": method, "treatment": treatment, "segment": segment,
               "num_seeds": len(group)}
        for metric in SEGMENT_METRICS:
            row[f"{metric}_mean"], row[f"{metric}_sd"] = mean_sd(
                [item[metric] for item in group]
            )
        segment_summary.append(row)
    write_csv(ANALYSIS / "controller_segments_summary.csv", segment_summary)

    transition_summary = []
    groups = defaultdict(list)
    for row in transition_rows:
        groups[(row["method"], row["treatment"], row["transition"])].append(row)
    for (method, treatment, transition), group in sorted(groups.items()):
        offsets = [f(item["recovery_episode_offset"]) for item in group]
        offsets = [value for value in offsets if math.isfinite(value)]
        row = {"method": method, "treatment": treatment, "transition": transition,
               "num_seeds": len(group),
               "recovery_fraction": float(np.mean([item["recovered"] for item in group])),
               "recovery_episode_offset_mean": float(np.mean(offsets)) if offsets else ""}
        for metric in ("immediate_drop", "immediate_ratio", "retention", "normalized_aurc"):
            row[f"{metric}_mean"], row[f"{metric}_sd"] = mean_sd(
                [item[metric] for item in group]
            )
        transition_summary.append(row)
    write_csv(ANALYSIS / "controller_transitions_summary.csv", transition_summary)

    paired_rows = []
    segment_lookup = {(r["method"], r["treatment"], r["seed"], r["segment"]): r
                      for r in segment_rows}
    for method in ("B1", "B3", "B4"):
        for segment, _start, _end in SEGMENTS:
            for metric in SEGMENT_METRICS:
                diffs = [segment_lookup[(method, "ON", seed, segment)][metric] -
                         segment_lookup[(method, "OFF", seed, segment)][metric]
                         for seed in range(10)]
                paired_rows.append({"scope": "segment", "stratum": segment,
                                    "comparison": f"{method}_ON-{method}_OFF",
                                    "metric": metric, **paired_stats(diffs)})
    for segment, _start, _end in SEGMENTS:
        for left, right in (("B3", "B1"), ("B4", "B1"), ("B4", "B3")):
            for metric in SEGMENT_METRICS:
                diffs = [segment_lookup[(left, "OFF", seed, segment)][metric] -
                         segment_lookup[(right, "OFF", seed, segment)][metric]
                         for seed in range(10)]
                paired_rows.append({"scope": "segment", "stratum": segment,
                                    "comparison": f"{left}_OFF-{right}_OFF",
                                    "metric": metric, **paired_stats(diffs)})

    transition_lookup = {
        (r["method"], r["treatment"], r["seed"], r["transition"]): r
        for r in transition_rows
    }
    transitions = [f"{SEGMENTS[i - 1][0]}_to_{SEGMENTS[i][0]}" for i in (1, 2, 3)]
    for transition in transitions:
        for left, right in (("B1_ON", "B1_OFF"), ("B3_ON", "B3_OFF"),
                            ("B4_ON", "B4_OFF"), ("B3_OFF", "B1_OFF"),
                            ("B4_OFF", "B1_OFF"), ("B4_OFF", "B3_OFF"),
                            ("B3_ON", "B1_ON"), ("B4_ON", "B1_ON"),
                            ("B4_ON", "B3_ON")):
            left_method, left_treatment = left.split("_")
            right_method, right_treatment = right.split("_")
            for metric in ("immediate_drop", "immediate_ratio", "retention", "normalized_aurc"):
                diffs = [
                    transition_lookup[(left_method, left_treatment, seed, transition)][metric] -
                    transition_lookup[(right_method, right_treatment, seed, transition)][metric]
                    for seed in range(10)
                ]
                paired_rows.append({"scope": "transition", "stratum": transition,
                                    "comparison": f"{left}-{right}", "metric": metric,
                                    **paired_stats(diffs)})
        # Does the relative B4-versus-B3 ordering itself change when the
        # controller is enabled?  This paired difference-in-differences is the
        # cleanest answer to CQ3.
        for metric in ("immediate_drop", "immediate_ratio", "retention", "normalized_aurc"):
            diffs = [
                (transition_lookup[("B4", "ON", seed, transition)][metric] -
                 transition_lookup[("B3", "ON", seed, transition)][metric]) -
                (transition_lookup[("B4", "OFF", seed, transition)][metric] -
                 transition_lookup[("B3", "OFF", seed, transition)][metric])
                for seed in range(10)
            ]
            paired_rows.append({"scope": "transition", "stratum": transition,
                                "comparison": "(B4-B3)_ON-(B4-B3)_OFF",
                                "metric": metric, **paired_stats(diffs)})
    write_csv(ANALYSIS / "controller_paired_effects.csv", paired_rows)
    return records, segment_summary, transition_summary, paired_rows, integrity_rows


def main():
    local_records, local_summary, local_paired = analyze_local()
    controller_records, segment_summary, transition_summary, controller_paired, integrity = (
        analyze_controller()
    )
    checks = {
        "local_run_count": len([r for r in local_records if r["method"] != "B1_reference"]),
        "historical_b1_reference_count": len([r for r in local_records if r["method"] == "B1_reference"]),
        "controller_run_count": len(controller_records),
        "all_local_canonical_continuity_zero": all(
            f(r["summary"].get("canonical_continuity_violations", 0)) == 0
            for r in local_records if r["method"] != "B1_reference"
        ),
        "all_controller_canonical_continuity_zero": all(
            f(r["summary"].get("canonical_continuity_violations", 0)) == 0
            for r in controller_records
        ),
        "all_controller_clean_start": all(
            (r["initial_lifetime_step"], r["initial_base_reward"], r["initial_base_penalty"],
             r["initial_inactivity_threshold"], r["initial_decay_factor"]) ==
            (0, 25.0, 1.5, 12.0, 0.85) for r in integrity
        ),
        "all_off_constant": all(r["off_constant_verified"] for r in integrity),
        "all_on_update_schedule_valid": all(
            record["treatment"] != "ON" or
            [int(row["lifetime_step"]) for row in record["trajectory"]] == list(range(0, 3001, 5))
            for record in controller_records
        ),
        "all_phase10_manifests_versioned": all(
            record["manifest"].get("metric_version") == "2.3" and
            record["manifest"].get("code_version") == "phase10" and
            "results_revision/phase10" in record["manifest"].get("output_path", "").replace("\\", "/")
            for record in [
                *[r for r in local_records if r["method"] != "B1_reference"],
                *controller_records,
            ]
        ),
        "all_h_local_rng_seeds_recorded_and_separate": all(
            record["manifest"]["config"].get("heuristic_rng_seed") is not None and
            record["manifest"]["config"]["heuristic_rng_seed"] != record["seed"]
            for record in local_records if record["method"] == "H_local"
        ),
        "local_summary_rows": len(local_summary),
        "local_paired_rows": len(local_paired),
        "controller_segment_summary_rows": len(segment_summary),
        "controller_transition_summary_rows": len(transition_summary),
        "controller_paired_rows": len(controller_paired),
    }
    (ANALYSIS / "validation.json").write_text(
        json.dumps(checks, indent=2), encoding="utf-8"
    )
    print(json.dumps(checks, indent=2))
    if checks["local_run_count"] != 60 or checks["controller_run_count"] != 60:
        raise SystemExit("Phase-10 run matrix is incomplete")
    if not all((checks["all_local_canonical_continuity_zero"],
                checks["all_controller_canonical_continuity_zero"],
                checks["all_controller_clean_start"], checks["all_off_constant"],
                checks["all_on_update_schedule_valid"],
                checks["all_phase10_manifests_versioned"],
                checks["all_h_local_rng_seeds_recorded_and_separate"])):
        raise SystemExit("Phase-10 integrity check failed")


if __name__ == "__main__":
    main()
