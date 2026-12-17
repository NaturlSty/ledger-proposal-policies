import numpy as np
import pytest

from src.experiments import postreview_controls as study
from src.experiments.analyze_postreview_controls import holm, recovery_time, summarize


def test_local_specialization_and_empty_pool():
    for spec in study.CFG["heuristics"]:
        rule = study.local_rule(spec, 20, 53)
        assert all(rule(i, 0) == 0 for i in range(20))
        if "priority" in spec:
            probabilities = [rule(i, 1) for i in range(20)]
            assert probabilities.count(1) == spec["priority"]
            assert min(probabilities) == spec["fallback_c"] / 20
        elif "max_c" in spec:
            assert rule(0, 2) == .1 and rule(0, 8) == .2


@pytest.mark.parametrize("method", ["ippo", "mappo"])
def test_same_checkpoint_and_stochastic_frozen_replay(tmp_path, monkeypatch, method):
    monkeypatch.setitem(study.CFG, "episodes", 2)
    monkeypatch.setitem(study.CFG, "warmup_episodes", 1)
    path = tmp_path / "run.json"
    result = study.dynamic_trial(study.create_environment(3, 9, True), method, path)
    frozen = result["branches"]["shift_freeze"]
    assert frozen["start_weights"] == frozen["end_weights"]
    assert frozen["first_actions"] == result["branches"]["shift_continue"]["first_actions"]
    # Read the serialized warm start again and replay the identical treatment.
    import torch
    env, central, *_ = torch.load(path.parent / "checkpoint.pt", weights_only=False)
    replay = study.train(env, method, 1, central, False, .5)
    assert all(node.exploration_rate == .1 for node in env.nodes)
    assert replay["rows"] == frozen["rows"]
    assert replay["input_digest"] == frozen["input_digest"]
    assert replay["first_actions"] == frozen["first_actions"]
    fresh = study.create_environment(3, 9, True)
    fresh_central = study.MAPPOTrainer(fresh.nodes) if method == "mappo" else None
    uninterrupted = study.train(fresh, method, 2, fresh_central, True, .95)
    continued = result["branches"]["unchanged_continue"]
    assert uninterrupted["rows"] == result["prefix"]["rows"] + continued["rows"]
    assert study.weights(fresh, fresh_central) == continued["end_weights"]


def test_aggregation_and_recovery():
    rows = [{k: 1 for k in study.FIELDS}, {k: 0 for k in study.FIELDS}]
    rows[0]["node_selected_counts"] = [3, 0]
    rows[1]["node_selected_counts"] = [1, 0]
    assert summarize(rows)["proposer_gini"] == .5
    assert summarize(rows)["finalized_block_success_rate"] == .5
    assert recovery_time([.9, .8, 1., .9, .95], 1.) == 5
    assert recovery_time([1., 1.], 1.) is None
    assert recovery_time([1.] * 3, 0.) is None
    rows = [dict(p=.04), dict(p=.001), dict(p=.03)]
    holm(rows)
    np.testing.assert_allclose([r["p_holm"] for r in rows], [.06, .003, .06])
