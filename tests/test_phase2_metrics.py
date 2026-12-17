import json

import pytest

from src.env.blockchain_env import BlockchainEnvironment
from src.eval.convergence import first_hit_episode, reach_fraction, sustained_success_episode
from src.metrics import (
    ForkEventTracker,
    consistency_checkpoint,
    normalized_replica_divergence,
    tip_disagreement_prevalence,
)
from src.train.trainer import train_marl_consensus


def _env_with_no_new_transactions(n=5):
    env = BlockchainEnvironment(
        num_nodes=n, transaction_rate=0, use_enhanced_state=False, adaptive_enabled=False
    )
    env.reset()
    env.generate_transactions = lambda: []
    return env


def _tx(identifier="test"):
    return {"tx_id": identifier, "sender": 1, "receiver": 2, "amount": 1.0}


@pytest.mark.parametrize(
    "setup,actions,mechanism,finalized,reason",
    [
        (lambda env: None, [0, 0, 2, 2, 2], False, False, "too_many_voluntary_proposers"),
        (lambda env: None, [2, 2, 2, 2, 2], False, False, "no_proposers"),
        (lambda env: env.game_theory.node_history[0].update(inactivity_count=100),
         [2, 2, 2, 2, 2], True, False, "normal_consensus"),
        (lambda env: None, [0, 2, 2, 2, 2], True, False, "normal_consensus"),
        (lambda env: env.nodes[0].transaction_pool.append(_tx()),
         [0, 2, 2, 2, 2], True, True, "normal_consensus"),
    ],
)
def test_success_event_semantics(setup, actions, mechanism, finalized, reason):
    """Congestion, no proposer, forced-empty, voluntary-empty, and normal block."""
    env = _env_with_no_new_transactions()
    setup(env)
    env.step(actions)
    assert env.last_step_metrics["mechanism_success"] is mechanism
    assert env.last_step_metrics["block_finalization_success"] is finalized
    assert env.last_step_metrics["reason"] == reason
    assert env.get_global_state()["finalized_block_success_rate"] == float(finalized)


def test_forced_proposer_can_finalize_when_pool_nonempty():
    env = _env_with_no_new_transactions()
    env.game_theory.node_history[0]["inactivity_count"] = 100
    env.nodes[0].transaction_pool.append(_tx("forced"))
    env.step([2] * 5)
    assert env.last_step_metrics["forced_proposer_count"] >= 1
    assert env.last_step_metrics["mechanism_success"] is True
    assert env.last_step_metrics["block_finalization_success"] is True


def test_replica_metrics_audit_toy_case():
    a, b, c = ({"hash": value} for value in ("A", "B", "C"))
    global_chain = [a, b]
    replicas = [[a, b], [a], [a, c]]
    assert normalized_replica_divergence(global_chain, replicas) == pytest.approx(1 / 3)
    assert tip_disagreement_prevalence(global_chain, replicas) == pytest.approx(2 / 3)

    tracker = ForkEventTracker()
    assert tracker.update(global_chain, replicas) == 1
    assert tracker.update(global_chain, replicas) == 0
    d = {"hash": "D"}
    assert tracker.update(global_chain, [[a, b], [a], [a, d]]) == 1
    assert tracker.incidence == pytest.approx(2 / 3)


def test_fork_branch_extension_is_not_a_new_event():
    a, b, c_prime, d_prime = (
        {"hash": value} for value in ("A", "B", "C-prime", "D-prime")
    )
    global_chain = [a, b, {"hash": "C"}, {"hash": "D"}]
    tracker = ForkEventTracker()
    assert tracker.update(global_chain, [[a, b, c_prime]]) == 1
    assert tracker.update(global_chain, [[a, b, c_prime, d_prime]]) == 0
    assert tracker.event_count == 1


def test_consistency_checkpoint_decomposes_disagreement_types():
    a, b, c, d = ({"hash": value} for value in ("A", "B", "C", "D"))
    checkpoint = consistency_checkpoint(
        [a, b], [[a, b], [a], [a, c], [a, b, d]]
    )
    assert checkpoint["fraction_fully_synchronized"] == pytest.approx(0.25)
    assert checkpoint["divergent_node_count"] == 3
    assert checkpoint["lag_only_disagreement_count"] == 1
    assert checkpoint["content_conflict_disagreement_count"] == 1
    assert checkpoint["speculative_extension_count"] == 1


@pytest.mark.parametrize(
    "n,alpha,expected",
    [(5, 0.25, 2), (5, 1 / 3, 2), (5, 0.4, 2), (5, 0.5, 2),
     (20, 0.25, 5), (20, 1 / 3, 6), (20, 0.4, 8), (20, 0.5, 10)],
)
def test_proposal_threshold_parameterization(n, alpha, expected):
    env = BlockchainEnvironment(
        num_nodes=n, use_enhanced_state=False, proposal_threshold_alpha=alpha
    )
    assert env.game_theory.get_proposal_threshold() == expected


def test_finalization_gap_reason_distinguishes_system_and_selected_pool_empty():
    env = _env_with_no_new_transactions()
    env.step([0, 2, 2, 2, 2])
    assert env.last_step_metrics["finalization_gap_reason"] == "transaction_availability"

    env = _env_with_no_new_transactions()
    env.nodes[1].transaction_pool.append(_tx("elsewhere"))
    env.step([0, 2, 2, 2, 2])
    assert env.last_step_metrics["finalization_gap_reason"] == "empty_proposer_pool"
    assert 0.0 <= float(env.last_step_metrics["fork_onset_round"]) <= 1.0


def test_convergence_definitions_and_reach_fraction():
    transient = [0.2, 0.8, 0.1, 0.8, 0.8, 0.8]
    assert first_hit_episode(transient, 0.8) == 1
    assert sustained_success_episode(transient, 0.8, k=3) == 3
    assert sustained_success_episode(transient, 0.8, k=4) is None
    assert reach_fraction([transient, [0.1] * 6], 0.8, k=3) == pytest.approx(0.5)


def test_diagnostic_logger_is_opt_in(tmp_path):
    path = tmp_path / "steps.jsonl"
    env = _env_with_no_new_transactions()
    train_marl_consensus(
        num_episodes=1, num_steps_per_episode=2, num_nodes=5, transaction_rate=0,
        use_enhanced_state=False, environment=env,
        diagnostics_enabled=True, diagnostics_path=path,
    )
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    assert len(rows) == 2
    required = {
        "node_actions", "voluntary_proposer_count", "forced_proposer_count",
        "threshold_violation", "selected_proposer", "finalized_block",
        "mechanism_success", "policy_entropy_per_node", "policy_loss_per_node",
        "value_loss_per_node", "ppo_ratio_mean_per_node", "ppo_clip_fraction_per_node",
        "reward_parameters", "inactivity_counters", "node_cumulative_rewards",
    }
    assert required <= rows[0].keys()
