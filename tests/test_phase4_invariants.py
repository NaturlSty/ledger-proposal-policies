import pytest

from src.env.blockchain_env import BlockchainEnvironment
from src.train.trainer import train_marl_consensus


def _block(block_hash, parent, validator=0):
    return {
        "index": 0,
        "previous_hash": parent,
        "timestamp": 0,
        "validator": validator,
        "transactions": [{"tx_id": block_hash}],
        "hash": block_hash,
    }


def _quiet_env(**kwargs):
    env = BlockchainEnvironment(
        num_nodes=5, transaction_rate=0, use_enhanced_state=False,
        adaptive_enabled=False, **kwargs
    )
    env.reset()
    env.generate_transactions = lambda: []
    return env


def test_valid_canonical_extension_is_accepted():
    env = _quiet_env()
    assert env.append_finalized_block(_block("A", "0"))
    assert env.append_finalized_block(_block("B", "A"))
    assert [b["hash"] for b in env.finalized_blocks] == ["A", "B"]
    assert env.validate_canonical_chain_continuity()


def test_stale_parent_candidate_is_rejected_not_finalized():
    env = _quiet_env()
    assert env.append_finalized_block(_block("A", "0"))
    assert not env.append_finalized_block(_block("STALE", "old-tip"))
    assert [b["hash"] for b in env.finalized_blocks] == ["A"]


def test_local_conflicting_branch_cannot_corrupt_canonical_chain():
    env = _quiet_env()
    assert env.append_finalized_block(_block("A", "0"))
    assert env.append_finalized_block(_block("B", "A"))
    proposer = env.nodes[0]
    proposer.blockchain = [_block("A", "0"), _block("C-prime", "A")]
    proposer.new_block = _block("D-prime", "C-prime")
    assert env.process_successful_consensus(0, [0, 1, 1, 1, 1]) is None
    assert env.last_finalization_failure_reason == "stale_parent"
    assert [b["hash"] for b in env.finalized_blocks] == ["A", "B"]
    assert env.validate_canonical_chain_continuity()


@pytest.mark.parametrize("policy_mode", ["random", "heuristic", "ippo"])
def test_every_completed_episode_has_continuous_canonical_chain(policy_mode):
    env = BlockchainEnvironment(
        num_nodes=5, transaction_rate=3, use_enhanced_state=False,
        adaptive_enabled=False, proposer_semantics="M1"
    )
    train_marl_consensus(
        num_episodes=2, num_steps_per_episode=12, num_nodes=5,
        transaction_rate=3, use_enhanced_state=False, environment=env,
        verbose=False, policy_mode=policy_mode,
    )
    assert env.validate_canonical_chain_continuity()
    assert env.canonical_continuity_violations == 0


def test_broadcast_chain_passes_node_continuity_validator():
    env = _quiet_env()
    for block in (_block("A", "0"), _block("B", "A"), _block("C", "B")):
        assert env.append_finalized_block(block)
    assert all(node.validate_chain_continuity(env.finalized_blocks) for node in env.nodes)


def test_m1_excludes_empty_pool_proposer_and_records_forced_empty_pool():
    env = _quiet_env(proposer_semantics="M1")
    env.nodes[1].transaction_pool.append({"tx_id": "elsewhere"})
    env.step([0, 2, 2, 2, 2])
    assert env.last_step_metrics["mechanism_success"] is False
    assert env.last_step_metrics["reason"] == "no_eligible_proposers"
    assert env.last_step_metrics["ineligible_voluntary_proposer_count"] == 1
    assert env.last_step_metrics["block_finalization_success"] is False

    env = _quiet_env(proposer_semantics="M1")
    env.game_theory.node_history[0]["inactivity_count"] = 100
    env.step([2, 2, 2, 2, 2])
    assert env.last_step_metrics["forced_empty_pool_count"] >= 1
    assert env.last_step_metrics["mechanism_success"] is False


def test_m1_selects_only_nonempty_proposer():
    env = _quiet_env(proposer_semantics="M1")
    env.nodes[1].transaction_pool.append({"tx_id": "eligible"})
    env.step([0, 0, 2, 2, 2])
    assert env.last_step_metrics["selected_proposer"] == 1
    assert env.last_step_metrics["block_finalization_success"] is True


def test_transaction_conflict_uniqueness_rejects_second_payload():
    env = _quiet_env()
    first = _block("A", "0")
    first["transactions"] = [{
        "tx_id": "tx-a", "source_id": "alice", "nonce": 7,
        "receiver": "bob", "amount": 1.0,
    }]
    second = _block("B", "A")
    second["transactions"] = [{
        "tx_id": "tx-b", "source_id": "alice", "nonce": 7,
        "receiver": "mallory", "amount": 1.0,
    }]
    assert env.append_finalized_block(first)
    assert not env.append_finalized_block(second)
    assert [block["hash"] for block in env.finalized_blocks] == ["A"]
    assert env.conflicts_detected == 1
    assert env.conflicts_rejected == 1
    assert env.dual_finalization_count == 0


def test_mappo_uses_local_actor_observations_and_centralized_critic():
    env = BlockchainEnvironment(
        num_nodes=5, transaction_rate=3, use_enhanced_state=False,
        adaptive_enabled=False, proposer_semantics="M1"
    )
    nodes, _, performance, _ = train_marl_consensus(
        num_episodes=1, num_steps_per_episode=40, num_nodes=5,
        transaction_rate=3, use_enhanced_state=False, environment=env,
        verbose=False, policy_mode="mappo", learning_reward_mode="proposed",
    )
    assert all(node.policy_net.network[0].in_features == 3 for node in nodes)
    assert len(performance) == 1
    assert env.validate_canonical_chain_continuity()
