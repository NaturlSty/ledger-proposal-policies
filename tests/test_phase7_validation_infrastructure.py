import json
from pathlib import Path

from src.env.blockchain_env import BlockchainEnvironment
from src.experiments.run_baseline_v2 import materialize_run_config
from src.train.trainer import resolve_episode_regime, train_marl_consensus


def test_seeded_heterogeneous_profile_is_matched_and_reproducible():
    config = {
        "network_profile": "N1_heterogeneous_static",
        "heterogeneous_receive_levels": [0.95, 0.90, 0.80, 0.70, 0.60],
    }
    first = materialize_run_config(config, n=20, seed=7)
    second = materialize_run_config(config, n=20, seed=7)
    third = materialize_run_config(config, n=20, seed=8)
    assert first["node_receive_probabilities"] == second["node_receive_probabilities"]
    assert first["node_receive_probabilities"] != third["node_receive_probabilities"]
    assert set(first["node_receive_probabilities"]) <= set(
        config["heterogeneous_receive_levels"]
    )


def test_environment_applies_explicit_per_node_reception_probabilities():
    probabilities = [0.95, 0.80, 0.60]
    env = BlockchainEnvironment(
        num_nodes=3,
        use_enhanced_state=False,
        node_receive_probabilities=probabilities,
    )
    assert [node.receive_probability for node in env.nodes] == probabilities


def test_segmented_schedule_has_complete_deterministic_boundaries():
    schedule = {
        "segments": [
            {"id": "a", "start_episode": 0, "end_episode": 14},
            {"id": "b", "start_episode": 15, "end_episode": 29},
            {"id": "c", "start_episode": 30, "end_episode": 44},
            {"id": "d", "start_episode": 45, "end_episode": 59},
        ]
    }
    assert resolve_episode_regime(schedule, 14)["id"] == "a"
    assert resolve_episode_regime(schedule, 15)["id"] == "b"
    assert resolve_episode_regime(schedule, 45)["id"] == "d"
    assert resolve_episode_regime(schedule, 59)["id"] == "d"


def test_phase7_configs_are_valid_json_and_use_repaired_semantics():
    for path in Path("configs").glob("phase7_*.json"):
        spec = json.loads(path.read_text(encoding="utf-8"))
        assert spec["base"]["proposer_semantics"] == "M1"
        assert spec["base"]["controller_version"] == "Controller-V1-fixed"
        assert spec["base"]["metric_version"] == "2.3"
        assert spec["base"]["use_enhanced_state"] is False


def test_runtime_and_selection_instrumentation_is_present():
    env = BlockchainEnvironment(
        num_nodes=3,
        transaction_rate=3,
        use_enhanced_state=False,
        proposer_semantics="M1",
        controller_version="Controller-V1-fixed",
        controller_success_signal="mechanism",
        controller_logging=False,
    )
    _nodes, _rewards, performance, _adapt = train_marl_consensus(
        num_episodes=1,
        num_steps_per_episode=2,
        num_nodes=3,
        environment=env,
        verbose=False,
        policy_mode="heuristic",
    )
    row = performance[0]
    assert row["environment_step_seconds"] >= 0
    assert row["action_selection_seconds"] >= 0
    assert row["learner_update_seconds"] >= 0
    assert row["episode_wall_seconds"] >= 0
    assert len(row["node_selected_counts"]) == 3
    assert row["canonical_continuity_violations"] == 0
