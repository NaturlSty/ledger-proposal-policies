"""Matched local-policy and checkpoint experiments. Run as a module from the repo root."""

import argparse
import hashlib
import inspect
import itertools
import json
import math
import random
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import torch

from src.env.blockchain_env import BlockchainEnvironment
from src.eval.run_rq1 import set_seed
from src.experiments.manifest import build_manifest
from src.train.mappo import MAPPOTrainer
from src.train.trainer import train_marl_consensus


CONFIG_FILE = Path("configs/postreview_controls_v1.json")
CFG = json.loads(CONFIG_FILE.read_text())
ROOT = Path(CFG["output"])
FIELDS = ("finalized_block_success_rate", "canonical_tx_per_round",
          "normalized_replica_divergence", "tip_disagreement_prevalence",
          "threshold_violation_probability", "forced_proposer_frequency",
          "voluntary_proposer_count", "node_selected_counts")
PROTOCOL = Path("POSTREVIEW_CONTROL_PROTOCOL.md")


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def put(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".partial")
    temp.write_text(json.dumps(data, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    temp.replace(path)


def inputs_signature():
    paths = [PROTOCOL, CONFIG_FILE, Path(CFG["stationary_source"]), Path(CFG["dynamic_source"])]
    for pkg in ("agents", "consensus", "env", "train"):
        paths.extend(sorted(Path("src", pkg).glob("*.py")))
    paths.extend([Path(__file__).relative_to(Path.cwd()), Path("src/metrics.py"), Path("src/config.py")])
    return {p.as_posix(): sha(p) for p in paths}


class MatchedEnvironment(BlockchainEnvironment):
    """Independent round-indexed draws. The base environment still applies all decisions."""

    def init_tapes(self, seed):
        self.run_seed = seed
        self.input_digest = bytes(32)
        self.first_actions = None

    def prepare_actions(self):
        # Unique per round and seed in this design, repeatable after a checkpoint.
        base = self.run_seed * 10000000 + self.num_nodes * 100000 + self.lifetime_step * 10
        random.seed(base)
        torch.random.default_generator.manual_seed(base + 1)
        self.round_seed = base
        self.local_uniform = np.random.default_rng(base + 2).random(self.num_nodes)

    def step(self, actions):
        if self.first_actions is None:
            self.first_actions = list(actions)
        np.random.seed(self.round_seed + 3)
        self.broadcast_uniform = np.random.default_rng(self.round_seed + 4).random(self.num_nodes)
        random.seed(self.round_seed + 5)  # selection, independent of policy sampling
        for i, node in enumerate(self.nodes):
            node.block_clock = itertools.count((self.lifetime_step * self.num_nodes + i) * 10).__next__
        result = super().step(actions)
        for node in self.nodes:
            del node.block_clock
        random.seed(self.round_seed + 6)  # minibatch draws
        return result

    def distribute_transactions_to_nodes(self, transactions):
        lengths = [len(node.transaction_pool) for node in self.nodes]
        super().distribute_transactions_to_nodes(transactions)
        deliveries = [[t["tx_id"] for t in node.transaction_pool[start:]]
                      for node, start in zip(self.nodes, lengths)]
        data = json.dumps([[tx["tx_hash"] for tx in transactions], deliveries]).encode()
        self.input_digest = hashlib.sha256(self.input_digest + data + self.broadcast_uniform.tobytes()).digest()

    def update_all_nodes_context(self, global_context):
        for node, draw in zip(self.nodes, self.broadcast_uniform):
            node.update_global_context(global_context, reception_draw=draw)


def create_environment(n, seed, dynamic):
    torch.set_num_threads(1)
    set_seed(seed)
    source = CFG["dynamic_source" if dynamic else "stationary_source"]
    base = json.loads(Path(source).read_text())["base"]
    params = {k: v for k, v in base.items() if k in inspect.signature(BlockchainEnvironment).parameters}
    params.update(num_nodes=n, adaptive_enabled=not dynamic, controller_logging=False)
    env = MatchedEnvironment(**params)
    env.init_tapes(seed)
    return env


def local_rule(spec, n, seed):
    preferential = np.random.default_rng([seed, n, 718]).permutation(n)[:spec.get("priority", 0)]
    def probability(node, q):
        if q <= 0:
            return 0.0
        if "priority" in spec:
            return 1.0 if node in preferential else spec["fallback_c"] / n
        c = min(q, spec["max_c"]) if "max_c" in spec else spec["c"]
        return min(1.0, c / n)
    return probability


def train(env, method, episodes, central=None, update=True, reception=None):
    if reception is not None:
        for node in env.nodes:
            node.receive_probability = reception
    env.first_actions = None
    start = env.lifetime_step
    policy = None
    mode = method
    if method not in CFG["learners"]:
        spec = next(h for h in CFG["heuristics"] if h["id"] == method)
        rule = local_rule(spec, env.num_nodes, env.run_seed)
        policy = lambda i, state: 0 if env.local_uniform[i] < rule(i, float(state[0])) else 1
        mode = "h_local_rand"
    _, _, performance, history = train_marl_consensus(
        num_episodes=episodes, num_steps_per_episode=CFG["steps"], num_nodes=env.num_nodes,
        environment=env, use_enhanced_state=False, verbose=False, policy_mode=mode,
        local_policy=policy, central_trainer=central, prepare_actions=env.prepare_actions,
        update_weights=update)
    assert env.lifetime_step - start == episodes * CFG["steps"]
    rows = []
    for row in performance:
        assert row["canonical_continuity_violations"] == 0
        assert math.isclose(row["finalized_block_success_rate"], row["final_chain_length"] / CFG["steps"])
        assert math.isclose(row["active_receive_probability_mean"], reception or CFG["good"])
        rows.append({k: row[k] for k in FIELDS})
    if not env.adaptive_enabled:
        assert env.adaptive_mechanism.adaptation_call_count == 0
        assert all((r["base_reward"], r["base_penalty"], r["inactivity_threshold"], r["decay_factor"])
                   == (25, 1.5, 12, .85) for r in history)
    return dict(rows=rows, input_digest=env.input_digest.hex(), first_actions=env.first_actions,
                lifetime_step=env.lifetime_step, controller_updates=env.adaptive_mechanism.adaptation_call_count,
                canonical_continuity_violations=0, receive_probability=env.nodes[0].receive_probability)


def weights(env, central):
    nets = [net for node in env.nodes for net in (node.policy_net, node.value_net)]
    opts = [opt for node in env.nodes for opt in (node.policy_optimizer, node.value_optimizer)]
    if central:
        nets.append(central.critic)
        opts.append(central.critic_optimizer)
    digest = hashlib.sha256()
    for net in nets:
        for value in net.state_dict().values():
            digest.update(value.detach().numpy().tobytes())
    steps = [int(next(iter(opt.state.values()))["step"]) if opt.state else 0 for opt in opts]
    return {"sha256": digest.hexdigest(), "optimizer_steps": steps}


def dynamic_trial(env, method, path):
    central = MAPPOTrainer(env.nodes) if method == "mappo" else None
    checkpoint = path.parent / "checkpoint.pt"
    prefix_path = path.parent / "prefix.json"
    if not checkpoint.exists():
        pre = train(env, method, CFG["warmup_episodes"], central)
        tmp = checkpoint.with_suffix(".tmp")
        checkpoint.parent.mkdir(parents=True, exist_ok=True)
        torch.save((env, central, random.getstate(), np.random.get_state(), torch.get_rng_state(), pre), tmp)
        tmp.replace(checkpoint)
    checkpoint_sha = sha(checkpoint)
    branches = {}
    for condition, reception in (("unchanged", CFG["good"]), ("shift", CFG["poor"])):
        for treatment, update in (("continue", True), ("freeze", False)):
            # Only load checkpoints generated locally by this runner.
            env, central, py_state, np_state, torch_state, pre = torch.load(
                checkpoint, weights_only=False, map_location="cpu")
            if central is not None:
                assert central.nodes is env.nodes
            assert env.lifetime_step == CFG["warmup_episodes"] * CFG["steps"]
            random.setstate(py_state)
            np.random.set_state(np_state)
            torch.set_rng_state(torch_state)
            before = weights(env, central)
            arm = train(env, method, CFG["episodes"] - CFG["warmup_episodes"], central, update, reception)
            after = weights(env, central)
            if update:
                assert after["sha256"] != before["sha256"]
                assert all(y > x for x, y in zip(before["optimizer_steps"], after["optimizer_steps"]) if x > 0)
            else:
                assert after == before
            arm.update(start_weights=before, end_weights=after, checkpoint_sha256=checkpoint_sha)
            branches[f"{condition}_{treatment}"] = arm
    assert len({v["input_digest"] for v in branches.values()}) == 1
    assert len({tuple(v["first_actions"]) for v in branches.values()}) == 1
    assert len({v["start_weights"]["sha256"] for v in branches.values()}) == 1
    put(prefix_path, pre)
    return dict(prefix=pre, branches=branches, checkpoint_sha256=checkpoint_sha)


def run_job(job):
    phase, n, seed, method = job
    path = ROOT / phase / f"n{n}" / f"seed{seed}" / method / "run.json"
    if path.exists():
        return
    dynamic = phase == "checkpoint"
    env = create_environment(n, seed, dynamic)
    if dynamic:
        result = dynamic_trial(env, method, path)
    else:
        result = train(env, method, CFG["episodes"])
    manifest = build_manifest(
        {**CFG, "phase": phase, "method": method, "effective_source": json.loads(
            Path(CFG["dynamic_source" if dynamic else "stationary_source"]).read_text())["base"],
         "adaptive_enabled": not dynamic, "freeze_sha256": sha(ROOT / "freeze.json")},
        seed, n, CFG["episodes"], CFG["steps"], str(path.parent), env.controller_version,
        env.controller_success_signal, code_version=CFG["version"])
    put(path, dict(manifest=manifest, **result))


def run_jobs(jobs, workers):
    with ProcessPoolExecutor(max_workers=workers) as pool:
        pending = {pool.submit(run_job, job): job for job in jobs}
        for done in as_completed(pending):
            done.result()
            print("finished", *pending[done], flush=True)


def read_run(phase, n, seed, method):
    path = ROOT / phase / f"n{n}" / f"seed{seed}" / method / "run.json"
    return json.loads(path.read_text(encoding="utf-8"))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--workers", type=int, default=4)
    args = p.parse_args()
    signature = inputs_signature()
    lock = ROOT / "freeze.json"
    if lock.exists() and json.loads(lock.read_text()) != signature:
        raise RuntimeError("Frozen inputs changed; inspect before resuming.")
    if not lock.exists():
        put(lock, signature)
    rules = [h["id"] for h in CFG["heuristics"]]
    run_jobs(itertools.product(["development"], CFG["stationary_n"], CFG["development_seeds"], rules), args.workers)
    selection = {}
    for n in CFG["stationary_n"]:
        scores = {}
        for method in rules:
            blocks = 0
            for seed in CFG["development_seeds"]:
                run = read_run("development", n, seed, method)
                assert run["input_digest"] == read_run("development", n, seed, rules[0])["input_digest"]
                blocks += sum(round(r["finalized_block_success_rate"] * CFG["steps"])
                              for r in run["rows"][-CFG["window"]:])
            scores[method] = blocks
        selection[str(n)] = dict(winner=max(rules, key=scores.get), finalized_blocks=scores)
    put(ROOT / "selection.json", selection)
    jobs = []
    for n in CFG["stationary_n"]:
        methods = list(dict.fromkeys([selection[str(n)]["winner"], "p1", *CFG["learners"]]))
        jobs.extend(itertools.product(["stationary"], [n], CFG["evaluation_seeds"], methods))
    jobs.extend(itertools.product(["checkpoint"], [CFG["shift_n"]], CFG["evaluation_seeds"], CFG["learners"]))
    run_jobs(jobs, args.workers)


if __name__ == "__main__":
    from src.experiments.postreview_controls import main as run
    run()
