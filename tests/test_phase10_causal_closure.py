import inspect

from src.env.blockchain_env import BlockchainEnvironment
from src.experiments.run_baseline_v2 import materialize_run_config
from src.metrics import METRIC_VERSION
from src.train.trainer import h_local_rand_action, train_marl_consensus


class SequenceRng:
    def __init__(self, values):
        self.values = iter(values)
        self.calls = 0

    def random(self):
        self.calls += 1
        return next(self.values)


def clean_environment(adaptive_enabled):
    return BlockchainEnvironment(
        num_nodes=5,
        transaction_rate=3,
        use_enhanced_state=False,
        adaptive_enabled=adaptive_enabled,
        base_reward=25,
        base_penalty=1.5,
        inactivity_threshold=12,
        decay_factor=0.85,
        controller_version="Controller-V1-fixed",
        controller_success_signal="mechanism",
        proposer_semantics="M1",
        controller_logging=False,
    )


def test_h_local_rand_is_purely_local_and_does_not_access_inactivity():
    signature = inspect.signature(h_local_rand_action)
    assert list(signature.parameters) == ["local_observation", "num_nodes", "rng"]
    source = inspect.getsource(h_local_rand_action)
    for forbidden in ("inactivity", "global", "eligible", "node_id", "env.nodes"):
        assert forbidden not in source


def test_h_local_rand_draws_independent_actions_for_eligible_nodes():
    rng = SequenceRng([0.10, 0.90, 0.19])
    observations = ([2.0, 100.0, 0.5], [3.0, 100.0, 0.5], [1.0, 100.0, 0.5])
    actions = [h_local_rand_action(obs, 5, rng) for obs in observations]
    assert actions == [0, 1, 0]
    assert rng.calls == 3
    assert h_local_rand_action([0.0, 100.0, 0.5], 5, rng) == 1
    assert rng.calls == 3


def test_h_local_rng_seed_is_reproducible_and_separate_from_environment_seed():
    config = {"policy_mode": "h_local_rand", "network_profile": "N0_homogeneous_good"}
    first = materialize_run_config(config, n=20, seed=7)
    second = materialize_run_config(config, n=20, seed=7)
    other = materialize_run_config(config, n=20, seed=8)
    assert first["heuristic_rng_seed"] == second["heuristic_rng_seed"]
    assert first["heuristic_rng_seed"] != other["heuristic_rng_seed"]
    assert first["heuristic_rng_seed"] != 7


def test_controller_on_off_start_identically_and_off_remains_constant():
    on = clean_environment(True)
    off = clean_environment(False)
    expected = (25.0, 1.5, 12.0, 0.85)
    for env in (on, off):
        assert (
            env.game_theory.current_base_reward,
            env.game_theory.base_penalty,
            env.game_theory.inactivity_threshold,
            env.game_theory.current_decay_factor,
        ) == expected
        assert (
            env.adaptive_mechanism.base_reward,
            env.adaptive_mechanism.base_penalty,
            env.adaptive_mechanism.inactivity_threshold,
            env.adaptive_mechanism.decay_factor,
        ) == expected

    train_marl_consensus(
        num_episodes=2,
        num_steps_per_episode=10,
        num_nodes=5,
        environment=off,
        use_enhanced_state=False,
        verbose=False,
        policy_mode="h_local_rand",
        heuristic_rng_seed=12345,
    )
    assert off.adaptive_mechanism.adaptation_call_count == 0
    assert (
        off.game_theory.current_base_reward,
        off.game_theory.base_penalty,
        off.game_theory.inactivity_threshold,
        off.game_theory.current_decay_factor,
    ) == expected


def test_h_local_preserves_canonical_continuity_and_metric_v23_fields():
    env = clean_environment(False)
    _nodes, _rewards, performance, _adaptation = train_marl_consensus(
        num_episodes=1,
        num_steps_per_episode=10,
        num_nodes=5,
        environment=env,
        use_enhanced_state=False,
        verbose=False,
        policy_mode="h_local_rand",
        heuristic_rng_seed=54321,
    )
    assert METRIC_VERSION == "2.3"
    assert env.validate_canonical_chain_continuity()
    assert performance[0]["canonical_continuity_violations"] == 0
    for field in (
        "finalized_block_success_rate",
        "mechanism_success_rate",
        "normalized_replica_divergence",
        "tip_disagreement_prevalence",
        "fork_onset_round_rate",
        "stale_parent_rejection_rate",
    ):
        assert field in performance[0]
