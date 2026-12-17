"""Config-driven Phase 2.5 smoke and corrected-baseline runner."""

import argparse
import csv
import copy
import json
import os
import time
from pathlib import Path

import numpy as np

from src.env.blockchain_env import BlockchainEnvironment
from src.eval.convergence import first_hit_episode, sustained_success_episode
from src.eval.run_rq1 import set_seed
from src.experiments.manifest import write_manifest
from src.train.trainer import train_marl_consensus


EPISODE_FIELDS = [
    "throughput", "finalized_block_success_rate", "mechanism_success_rate",
    "legacy_success_metric", "normalized_replica_divergence",
    "tip_disagreement_prevalence", "divergent_branch_onsets_per_round",
    "fork_onset_round_rate",
    "threshold_violation_probability", "voluntary_proposer_count",
    "forced_proposer_frequency", "mechanism_finalization_gap_rate",
    "canonical_continuity_violations", "content_conflict_prevalence",
    "lag_only_prevalence", "forced_empty_pool_frequency",
    "stale_parent_rejection_rate",
    "post_broadcast_content_conflict_prevalence",
    "post_broadcast_lag_only_prevalence",
    "liveness_proxy_w5", "forced_proposer_success_rate",
    "forced_proposer_stale_rejection_rate", "synchronization_recovery_delay",
    "conflict_attempts", "conflicts_detected", "conflicts_rejected",
    "dual_finalization_count",
    "final_chain_length", "blockchain_length", "policy_entropy",
    "avg_inactivity", "network_health", "total_transactions",
    "action_selection_seconds", "environment_step_seconds",
    "learner_update_seconds", "episode_wall_seconds", "current_rss_mb",
    "peak_rss_mb", "peak_gpu_memory_mb",
    "active_receive_probability_mean", "active_receive_probability_min",
    "active_receive_probability_max",
]


def _write_csv(path, rows, fields):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def _final_window(performance, window):
    tail = performance[-window:] if window < len(performance) else performance
    return {
        field: float(np.mean([float(row.get(field, 0.0)) for row in tail]))
        for field in EPISODE_FIELDS
    }


def _gini(values):
    values = np.asarray(values, dtype=float)
    mean = values.mean()
    if not len(values) or np.isclose(mean, 0):
        return float("nan")
    return float(np.abs(values[:, None] - values[None, :]).sum()
                 / (2 * len(values) ** 2 * abs(mean)))


def _top_share(values, fraction=0.10):
    values = np.asarray(values, dtype=float)
    if not len(values) or values.sum() <= 0:
        return float("nan")
    count = max(1, int(np.ceil(fraction * len(values))))
    return float(np.sort(values)[-count:].sum() / values.sum())


def _selection_reward_correlation(records):
    if len(records) < 2:
        return float("nan")
    rewards = np.asarray([r['reward_history'] for r in records], dtype=float)
    probabilities = np.asarray([r['selection_probability'] for r in records], dtype=float)
    if np.isclose(rewards.std(), 0) or np.isclose(probabilities.std(), 0):
        return 0.0
    return float(np.corrcoef(rewards, probabilities)[0, 1])


def materialize_run_config(config, n, seed):
    """Freeze seed-dependent network inputs into the per-run manifest."""
    effective = copy.deepcopy(config)
    profile = effective.get("network_profile", "N0_homogeneous_good")
    if profile == "N1_heterogeneous_static":
        levels = np.asarray(
            effective.get("heterogeneous_receive_levels", [0.95, 0.90, 0.80, 0.70, 0.60]),
            dtype=float,
        )
        rng = np.random.default_rng(int(seed))
        effective["node_receive_probabilities"] = rng.choice(levels, size=n).tolist()
    elif profile not in {
        "N0_homogeneous_good", "N2_bursty_regime", "unspecified"
    }:
        raise ValueError(f"unknown network_profile: {profile}")
    if effective.get("policy_mode") == "h_local_rand":
        # Separate from the environment RNG while remaining deterministic and
        # fully recorded.  This is a run-level stream, not actor information.
        effective["heuristic_rng_seed"] = int(10_000_019 + 1009 * seed + 9176 * n)
    return effective


def run_one(config, n, seed):
    config = materialize_run_config(config, n, seed)
    output_root = Path(config["output_dir"])
    run_dir = output_root / f"n{n}" / f"seed{seed}"
    manifest_path = run_dir / "manifest.json"
    if manifest_path.exists():
        raise FileExistsError(f"refusing to overwrite completed run: {run_dir}")
    run_dir.mkdir(parents=True, exist_ok=True)

    set_seed(seed)
    env = BlockchainEnvironment(
        num_nodes=n,
        transaction_rate=config["transaction_rate"],
        use_enhanced_state=config.get("use_enhanced_state", False),
        adaptive_enabled=config.get("adaptive_enabled", True),
        base_reward=config.get("base_reward", 20),
        base_penalty=config.get("base_penalty", 2),
        inactivity_threshold=config.get("inactivity_threshold", 10),
        decay_factor=config.get("decay_factor", 0.8),
        controller_version=config["controller_version"],
        controller_success_signal=config["controller_success_signal"],
        controller_logging=False,
        proposal_threshold_alpha=config.get("proposal_threshold_alpha", 1 / 3),
        proposal_threshold=config.get("proposal_threshold"),
        proposer_semantics=config.get("proposer_semantics", "M0"),
        uniform_receive_probability=config.get("uniform_receive_probability", 0.95),
        proposer_weighting=config.get("proposer_weighting", "F0"),
        proposer_weight_cap=config.get("proposer_weight_cap", 2.0),
        reward_history_decay=config.get("reward_history_decay", 0.95),
        forced_proposals_enabled=config.get("forced_proposals_enabled", True),
        attack_spec=config.get("attack_spec"),
        conflict_attack_enabled=config.get("conflict_attack_enabled", False),
        conflict_attack_interval=config.get("conflict_attack_interval", 10),
        node_receive_probabilities=config.get("node_receive_probabilities"),
    )
    diagnostic_path = run_dir / "diagnostics.jsonl"
    write_manifest(
        manifest_path,
        config=config,
        seed=seed,
        n=n,
        episodes=config["num_episodes"],
        steps=config["num_steps_per_episode"],
        output_path=str(run_dir),
        controller_version=env.controller_version,
        controller_success_signal=env.controller_success_signal,
        cwd=Path.cwd(),
        code_version=config.get("code_version"),
    )

    started = time.perf_counter()
    cpu_started = time.process_time()
    _nodes, _rewards, performance, _adapt = train_marl_consensus(
        num_episodes=config["num_episodes"],
        num_steps_per_episode=config["num_steps_per_episode"],
        num_nodes=n,
        transaction_rate=config["transaction_rate"],
        use_enhanced_state=config.get("use_enhanced_state", False),
        environment=env,
        diagnostics_enabled=config.get("diagnostics_enabled", False),
        diagnostics_path=diagnostic_path if config.get("diagnostics_enabled", False) else None,
        save_workbooks=False,
        output_dir=str(run_dir),
        verbose=False,
        policy_mode=config.get("policy_mode", "ippo"),
        learning_reward_mode=config.get("learning_reward_mode", "proposed"),
        episode_schedule=config.get("episode_schedule"),
        heuristic_rng_seed=config.get("heuristic_rng_seed"),
    )
    wall_seconds = time.perf_counter() - started
    cpu_seconds = time.process_time() - cpu_started

    episode_rows = []
    for episode, metrics in enumerate(performance):
        row = {"episode": episode}
        row.update({field: metrics.get(field, 0.0) for field in EPISODE_FIELDS})
        row["node_rewards"] = json.dumps(metrics.get("node_rewards", []))
        row["node_selected_counts"] = json.dumps(metrics.get("node_selected_counts", []))
        row["node_selected_counts_cumulative"] = json.dumps(
            metrics.get("node_selected_counts_cumulative", [])
        )
        row["regime_phase"] = metrics.get("regime_phase", "stationary")
        episode_rows.append(row)
    _write_csv(
        run_dir / "episode_metrics.csv", episode_rows,
        ["episode", *EPISODE_FIELDS, "node_rewards", "node_selected_counts",
         "node_selected_counts_cumulative", "regime_phase"]
    )

    trajectory = [{
        "update_index": 0,
        "episode": 0,
        "scheduled_step": 0,
        "lifetime_step": 0,
        "base_reward": config.get("base_reward", 20),
        "base_penalty": config.get("base_penalty", 2),
        "inactivity_threshold": config.get("inactivity_threshold", 10),
        "decay_factor": config.get("decay_factor", 0.8),
    }]
    interval = env.adaptive_mechanism.adaptation_interval
    for index, params in enumerate(env.adaptive_mechanism.parameter_trajectory, start=1):
        lifetime_step = index * interval
        trajectory.append({
            "update_index": index,
            "episode": (lifetime_step - 1) // config["num_steps_per_episode"],
            "scheduled_step": lifetime_step,
            "lifetime_step": lifetime_step,
            **params,
        })
    _write_csv(
        run_dir / "controller_trajectory.csv", trajectory,
        ["update_index", "episode", "scheduled_step", "lifetime_step",
         "base_reward", "base_penalty",
         "inactivity_threshold", "decay_factor"]
    )

    if config.get("assert_controller_off_constant", False):
        expected = {
            "base_reward": float(config.get("base_reward", 20)),
            "base_penalty": float(config.get("base_penalty", 2)),
            "inactivity_threshold": float(config.get("inactivity_threshold", 10)),
            "decay_factor": float(config.get("decay_factor", 0.8)),
        }
        actual = {
            "base_reward": float(env.game_theory.current_base_reward),
            "base_penalty": float(env.game_theory.base_penalty),
            "inactivity_threshold": float(env.game_theory.inactivity_threshold),
            "decay_factor": float(env.game_theory.current_decay_factor),
        }
        if env.adaptive_mechanism.adaptation_call_count != 0 or actual != expected:
            raise AssertionError(
                f"Controller-OFF changed parameters: expected={expected}, actual={actual}, "
                f"updates={env.adaptive_mechanism.adaptation_call_count}"
            )

    values = [float(row["finalized_block_success_rate"]) for row in performance]
    first_hit = first_hit_episode(values, config.get("sustained_threshold", 0.8))
    sustained = sustained_success_episode(
        values, config.get("sustained_threshold", 0.8), config.get("sustained_k", 5)
    )
    summary = {
        "n": n,
        "seed": seed,
        **_final_window(performance, config.get("final_window_episodes", 5)),
        "first_hit_episode": first_hit,
        "sustained_success_episode": sustained,
        "sustained_attained": int(sustained is not None),
        "controller_update_count": env.adaptive_mechanism.adaptation_call_count,
        "proposal_threshold": env.game_theory.get_proposal_threshold(),
        "proposal_threshold_alpha": env.game_theory.proposal_threshold_alpha,
        "proposer_semantics": env.proposer_semantics,
        "proposer_weighting": env.game_theory.proposer_weighting,
        "learner_reward_gini": _gini(np.sum(
            np.asarray([row.get("node_rewards", [0] * n) for row in performance], dtype=float),
            axis=0,
        )),
        "mechanism_history_reward_gini": _gini([
            env.game_theory.node_history[i]['total_reward'] for i in range(n)
        ]),
        "proposer_gini": _gini([
            env.game_theory.node_history[i]['selected_count'] for i in range(n)
        ]),
        "top_10pct_proposer_share": _top_share([
            env.game_theory.node_history[i]['selected_count'] for i in range(n)
        ]),
        "selection_probability_reward_correlation": _selection_reward_correlation(
            env.game_theory.selection_probability_records
        ),
        "wall_seconds": wall_seconds,
        "cpu_seconds": cpu_seconds,
        "cpu_utilization_percent": (
            100.0 * cpu_seconds / max(wall_seconds * max(1, os.cpu_count() or 1), 1e-12)
        ),
        "environment_step_seconds_total": float(sum(
            row.get("environment_step_seconds", 0.0) * config["num_steps_per_episode"]
            for row in performance
        )),
        "action_selection_seconds_total": float(sum(
            row.get("action_selection_seconds", 0.0) * config["num_steps_per_episode"]
            for row in performance
        )),
        "learner_update_seconds_total": float(sum(
            row.get("learner_update_seconds", 0.0) * config["num_steps_per_episode"]
            for row in performance
        )),
        "episode_wall_seconds_mean": float(np.mean([
            row.get("episode_wall_seconds", 0.0) for row in performance
        ])),
        "peak_rss_mb": float(max(
            (row.get("peak_rss_mb", 0.0) for row in performance), default=0.0
        )),
        "peak_gpu_memory_mb": float(max(
            (row.get("peak_gpu_memory_mb", 0.0) for row in performance), default=0.0
        )),
        "network_profile": config.get("network_profile", "unspecified"),
    }
    # Explicit stream name is authoritative; retain the historical alias for
    # analysis scripts that predate Phase 10.
    summary["reward_gini"] = summary["learner_reward_gini"]
    (run_dir / "run_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return summary


def aggregate(config, rows):
    output_root = Path(config["output_dir"])
    raw_fields = list(rows[0].keys()) if rows else []
    if rows:
        _write_csv(output_root / "runs.csv", rows, raw_fields)

    summary_rows = []
    for row in rows:
        row.setdefault("reward_gini", row.get("learner_reward_gini", float("nan")))
    numeric = [*EPISODE_FIELDS, "controller_update_count", "reward_gini",
               "learner_reward_gini",
               "mechanism_history_reward_gini",
               "proposer_gini", "top_10pct_proposer_share",
               "selection_probability_reward_correlation", "wall_seconds",
               "cpu_seconds", "cpu_utilization_percent",
               "environment_step_seconds_total", "action_selection_seconds_total",
               "learner_update_seconds_total", "episode_wall_seconds_mean"]
    for n in config["node_counts"]:
        group = [row for row in rows if row["n"] == n]
        if not group:
            continue
        result = {
            "n": n,
            "num_seeds": len(group),
            "reach_fraction": float(np.mean([r["sustained_attained"] for r in group])),
        }
        attained = [r["sustained_success_episode"] for r in group
                    if r["sustained_success_episode"] is not None]
        result["sustained_success_episode_mean"] = (
            float(np.mean(attained)) if attained else float("nan")
        )
        for field in numeric:
            values = np.asarray([float(row[field]) for row in group], dtype=float)
            result[f"{field}_mean"] = float(values.mean())
            result[f"{field}_std"] = float(values.std(ddof=0))
        summary_rows.append(result)
    if summary_rows:
        _write_csv(
            output_root / "baseline_summary.csv", summary_rows,
            list(summary_rows[0].keys())
        )
    return summary_rows


def load_existing(config):
    rows = []
    root = Path(config["output_dir"])
    for path in root.glob("n*/seed*/run_summary.json"):
        rows.append(json.loads(path.read_text(encoding="utf-8")))
    return sorted(rows, key=lambda row: (row["n"], row["seed"]))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--n", type=int)
    parser.add_argument("--seed", type=int)
    args = parser.parse_args()
    config = json.loads(Path(args.config).read_text(encoding="utf-8"))
    node_counts = [args.n] if args.n is not None else config["node_counts"]
    configured_seeds = config.get("seeds", [config.get("seed", 0)])
    seeds = [args.seed] if args.seed is not None else configured_seeds
    for n in node_counts:
        for seed in seeds:
            if (Path(config["output_dir"]) / f"n{n}" / f"seed{seed}" /
                    "run_summary.json").exists():
                print(f"[skip] n={n} seed={seed} already complete", flush=True)
                continue
            print(f"[run] n={n} seed={seed}", flush=True)
            row = run_one(config, n, seed)
            print(f"[done] n={n} seed={seed} wall={row['wall_seconds']:.2f}s", flush=True)
    aggregate(config, load_existing(config))


if __name__ == "__main__":
    main()
