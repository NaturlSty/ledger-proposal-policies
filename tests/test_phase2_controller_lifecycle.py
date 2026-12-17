import pytest

from src.consensus.controller_versions import (
    CONTROLLER_V1_FIXED,
    CONTROLLER_V1_LEGACY,
    CONTROLLER_V2,
)
from src.env.blockchain_env import BlockchainEnvironment


def test_adaptive_controller_updates_once_per_interval_with_fixed_trajectory():
    env = BlockchainEnvironment(num_nodes=5, use_enhanced_state=False, adaptive_enabled=True)
    state = {"throughput": 0.0, "network_health": 0.0}
    result = {
        "normalized_replica_divergence": 1.0,
        "block_finalization_success": False,
    }
    for step in range(1, 11):
        env.current_step = step
        env.update_adaptive_mechanism(state, result)

    controller = env.adaptive_mechanism
    assert controller.total_steps == 10
    assert len(controller.throughput_history) == 10
    assert controller.adaptation_call_count == 2
    assert len(controller.parameter_trajectory) == 2
    assert controller.parameter_trajectory[0] == pytest.approx({
        "base_reward": 27.1,
        "base_penalty": 1.5189,
        "inactivity_threshold": 11.244,
        "decay_factor": 0.82144,
    })
    assert controller.parameter_trajectory[1] == pytest.approx({
        "base_reward": 29.3764,
        "base_penalty": 1.53803814,
        "inactivity_threshold": 10.535628,
        "decay_factor": 0.793839616,
    })


def test_episode_reset_uses_monotonic_clock_for_persistent_history():
    env = BlockchainEnvironment(num_nodes=5, use_enhanced_state=False, adaptive_enabled=False)
    history = env.game_theory.node_history[0]
    env.lifetime_step = 50
    history["last_proposal_step"] = 40
    history["inactivity_count"] = 10
    env.adaptive_mechanism.throughput_history.append(1.0)

    env.reset()
    assert env.current_step == 0
    assert env.lifetime_step == 50
    assert list(env.adaptive_mechanism.throughput_history) == [1.0]

    # Old episode-local formula would be 1 - 40 == -39.
    env.lifetime_step += 1
    env.game_theory.update_node_history(0, env.lifetime_step, action=2, reward=0)
    assert history["inactivity_count"] == 11
    assert history["inactivity_count"] >= 0


def test_controller_interval_is_global_across_episode_reset():
    env = BlockchainEnvironment(num_nodes=5, use_enhanced_state=False, adaptive_enabled=True)
    state = {"throughput": 0.0, "network_health": 1.0}
    result = {"normalized_replica_divergence": 0.0, "block_finalization_success": True}
    for step in range(1, 4):
        env.current_step = step
        env.update_adaptive_mechanism(state, result)
    env.reset()
    for step in range(1, 3):
        env.current_step = step
        env.update_adaptive_mechanism(state, result)
    assert env.adaptive_mechanism.total_steps == 5
    assert env.adaptive_mechanism.adaptation_call_count == 1


@pytest.mark.parametrize(
    "version,signal",
    [
        (CONTROLLER_V1_LEGACY, "mechanism"),
        (CONTROLLER_V1_FIXED, "mechanism"),
        (CONTROLLER_V2, "finalization"),
    ],
)
def test_controller_versions_freeze_success_signal(version, signal):
    env = BlockchainEnvironment(
        num_nodes=5, use_enhanced_state=False,
        controller_version=version, controller_success_signal=signal,
    )
    assert env.controller_version == version
    assert env.controller_success_signal == signal


def test_controller_version_rejects_semantic_mismatch():
    with pytest.raises(ValueError, match="frozen"):
        BlockchainEnvironment(
            num_nodes=5, use_enhanced_state=False,
            controller_version=CONTROLLER_V1_FIXED,
            controller_success_signal="finalization",
        )


def test_v1_legacy_reproduces_double_metric_update():
    env = BlockchainEnvironment(
        num_nodes=5, use_enhanced_state=False,
        controller_version=CONTROLLER_V1_LEGACY,
        controller_success_signal="mechanism",
    )
    state = {"throughput": 0.0, "network_health": 0.0}
    result = {"controller_success": False, "normalized_replica_divergence": 1.0}
    for step in range(1, 6):
        env.current_step = step
        env.update_adaptive_mechanism(state, result)
    assert env.adaptive_mechanism.total_steps == 6
    assert len(env.adaptive_mechanism.success_rate_history) == 6
    assert env.adaptive_mechanism.adaptation_call_count == 1


@pytest.mark.parametrize(
    "version,signal,expected",
    [
        (CONTROLLER_V1_FIXED, "mechanism", 1.0),
        (CONTROLLER_V2, "finalization", 0.0),
    ],
)
def test_controller_feedback_differs_when_proposer_selected_but_pool_empty(
        version, signal, expected):
    env = BlockchainEnvironment(
        num_nodes=5, transaction_rate=0, use_enhanced_state=False,
        controller_version=version, controller_success_signal=signal,
        controller_logging=False,
    )
    env.reset()
    env.generate_transactions = lambda: []
    env.step([0, 2, 2, 2, 2])
    assert env.last_step_metrics["mechanism_success"] is True
    assert env.last_step_metrics["block_finalization_success"] is False
    assert env.adaptive_mechanism.success_rate_history[-1] == expected
