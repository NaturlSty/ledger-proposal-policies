"""Versioned consensus metrics used by revision experiments."""

from dataclasses import dataclass, field

import numpy as np


METRIC_VERSION = "2.3"


def _block_hash(block):
    return block.get("hash", "unknown")


def normalized_replica_divergence(global_chain, node_chains):
    """Legacy ``fork_rate`` calculation under its accurate v2 name.

    The implementation intentionally matches the historical calculation so old
    data remain reproducible.
    """
    if len(node_chains) < 2:
        return 0.0
    main_length = len(global_chain)
    differences = []
    for chain in node_chains:
        length_diff = abs(main_length - len(chain))
        content_diff = sum(
            _block_hash(chain[i]) != _block_hash(global_chain[i])
            for i in range(min(len(chain), main_length))
        )
        differences.append(length_diff + content_diff)
    if not differences or main_length == 0:
        return 0.0
    return min(float(np.mean(differences)) / main_length, 1.0)


def tip_disagreement_prevalence(global_chain, node_chains):
    """Fraction of replicas whose current tip differs from the global tip."""
    global_tip = _block_hash(global_chain[-1]) if global_chain else None
    disagreements = 0
    for chain in node_chains:
        node_tip = _block_hash(chain[-1]) if chain else None
        disagreements += int(node_tip != global_tip)
    return disagreements / len(node_chains) if node_chains else 0.0


def classify_replica_consistency(global_chain, node_chain):
    """Classify one replica relative to the canonical chain.

    Categories are mutually exclusive: fully synchronized, lag-only prefix,
    content conflict at a shared height, or speculative extension beyond a
    canonical prefix.
    """
    common_length = min(len(global_chain), len(node_chain))
    conflict = any(
        _block_hash(global_chain[i]) != _block_hash(node_chain[i])
        for i in range(common_length)
    )
    if conflict:
        return "content_conflict"
    if len(node_chain) < len(global_chain):
        return "lag_only"
    if len(node_chain) > len(global_chain):
        return "speculative_extension"
    return "fully_synchronized"


def consistency_checkpoint(global_chain, node_chains):
    classifications = [
        classify_replica_consistency(global_chain, chain) for chain in node_chains
    ]
    counts = {name: classifications.count(name) for name in (
        "fully_synchronized", "lag_only", "content_conflict", "speculative_extension"
    )}
    total = len(node_chains)
    return {
        "normalized_replica_divergence": normalized_replica_divergence(
            global_chain, node_chains
        ),
        "tip_disagreement_prevalence": tip_disagreement_prevalence(
            global_chain, node_chains
        ),
        "fraction_fully_synchronized": (
            counts["fully_synchronized"] / total if total else 1.0
        ),
        "divergent_node_count": total - counts["fully_synchronized"],
        "lag_only_disagreement_count": counts["lag_only"],
        "content_conflict_disagreement_count": counts["content_conflict"],
        "speculative_extension_count": counts["speculative_extension"],
        "classifications": classifications,
    }


def divergent_branch_signatures(global_chain, node_chains):
    """Return stable identities for non-prefix divergent branches.

    A branch is identified by its fork point and first divergent block. Later
    extension therefore remains the same event.
    """
    signatures = set()
    for chain in node_chains:
        common = 0
        for node_block, global_block in zip(chain, global_chain):
            if _block_hash(node_block) != _block_hash(global_block):
                break
            common += 1
        # A shorter exact prefix is replica lag, not a divergent branch.
        suffix = tuple(_block_hash(block) for block in chain[common:])
        if suffix and (common < len(global_chain) or len(chain) > len(global_chain)):
            signatures.add((common, suffix[0]))
    return signatures


@dataclass
class ForkEventTracker:
    """Count each distinct divergent branch once within an episode."""

    seen_branches: set = field(default_factory=set)
    event_count: int = 0
    rounds: int = 0

    def update(self, global_chain, node_chains):
        current = divergent_branch_signatures(global_chain, node_chains)
        new = current - self.seen_branches
        self.seen_branches.update(new)
        self.event_count += len(new)
        self.rounds += 1
        return len(new)

    @property
    def incidence(self):
        return self.event_count / self.rounds if self.rounds else 0.0


@dataclass
class ConsistencyLifecycleTracker:
    """Track per-node T3 divergence durations and recovery delays."""

    active_durations: dict = field(default_factory=dict)
    completed_durations: list = field(default_factory=list)

    def update(self, classifications):
        recoveries = []
        for node_id, classification in enumerate(classifications):
            if classification == "fully_synchronized":
                duration = self.active_durations.pop(node_id, 0)
                if duration:
                    self.completed_durations.append(duration)
                    recoveries.append({"node_id": node_id, "delay_rounds": duration})
            else:
                self.active_durations[node_id] = self.active_durations.get(node_id, 0) + 1
        return {
            "divergence_persistence_duration": dict(self.active_durations),
            "synchronization_recoveries": recoveries,
            "synchronization_recovery_delay": (
                float(np.mean([event["delay_rounds"] for event in recoveries]))
                if recoveries else None
            ),
        }
