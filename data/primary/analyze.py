"""Numerical reproduction of the matched-policy and checkpoint comparisons.

Run with Python 3.11+ and NumPy. This program reads only the CSVs next to it.
"""
import csv
import hashlib
import itertools
import json
import math
from collections import defaultdict
from functools import lru_cache
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
SEEDS = tuple(range(100, 110))
LEARNERS = ("IPPO", "MAPPO")
RULES = ("p1", "p2", "p3", "queue", "role_low", "role_high")
STAT = ("p1", "role_low", *LEARNERS)
ARMS = ("pre", "unchanged_continue", "unchanged_freeze", "shift_continue", "shift_freeze")
METRICS = ("admission", "entries_per_round", "nrd", "tip_disagreement",
           "voluntary_per_round", "forced_round_rate", "violation_rate", "proposer_gini")
COUNTS = ("generated", "blocks", "entries", "min_repeats")
SIGNS = np.array(list(itertools.product((-1, 1), repeat=10)))
BOOT = np.random.default_rng(417).integers(0, 10, size=(20000, 10))


def read_csv(name):
    with (HERE / name).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


@lru_cache(None)
def replay(n, seed):
    """Rebuild exogenous transaction, delivery and broadcast inputs in draw order."""
    digest = bytes(32)
    generated = [0] * 30
    nonces = defaultdict(int)
    counter = 0
    checkpoints = {}
    for step in range(1500):
        key = seed * 10000000 + n * 100000 + step * 10
        rng = np.random.RandomState(key + 3)
        broadcast = np.random.default_rng(key + 4).random(n)
        count = max(1, int(rng.poisson(3 * 0.1)))
        generated[step // 50] += count
        ids, hashes = [], []
        for _ in range(count):
            tx = dict(tx_id=f"tx_{counter}", timestamp=step % 50 + 1,
                      sender=int(rng.randint(0, 1000)), receiver=int(rng.randint(0, 1000)),
                      amount=rng.uniform(0.1, 10.0), fee=rng.uniform(0.001, 0.01))
            source = tx["sender"]
            tx.update(source_id=source, nonce=nonces[source])
            nonces[source] += 1
            ids.append(tx["tx_id"])
            hashes.append(hashlib.sha256(json.dumps(tx, sort_keys=True).encode()).hexdigest())
            counter += 1
        deliveries = [[] for _ in range(n)]
        for tx_id in ids:
            for i in np.flatnonzero(rng.random(n) < 0.8):
                deliveries[i].append(tx_id)
        payload = json.dumps([hashes, deliveries]).encode()
        digest = hashlib.sha256(digest + payload + broadcast.astype("<f8").tobytes()).digest()
        if step + 1 in (750, 1500):
            checkpoints[(step + 1) // 50] = digest.hex()
    return generated, checkpoints


def summarize(rows):
    """Summarize one seed. Each row contains one 50-round episode."""
    tail = rows[-5:]
    totals = {k: sum(int(row[k]) for row in tail) for k in COUNTS}
    z = np.array([json.loads(row["selected_counts"]) for row in tail]).sum(axis=0)
    assert len(z) == int(tail[0]["nodes"]) and z.sum() > 0
    gini = abs(z[:, None] - z).sum() / (2 * len(z) * z.sum())
    b, e = totals["blocks"], totals["entries"]
    return dict(first_episode=int(tail[0]["episode"]), last_episode=int(tail[-1]["episode"]),
                **totals, min_repeat_share=totals["min_repeats"] / e if e else "",
                admission=b / 250, entries_per_round=e / 250, entries_per_block=e / b if b else "",
                nrd=np.mean([float(r["nrd"]) for r in tail]),
                tip_disagreement=np.mean([float(r["tip_disagreement"]) for r in tail]),
                voluntary_per_round=sum(int(r["voluntary_total"]) for r in tail) / 250,
                forced_round_rate=sum(int(r["forced_rounds"]) for r in tail) / 250,
                violation_rate=sum(int(r["violation_rounds"]) for r in tail) / 250,
                proposer_gini=gini)


def validate():
    histories = defaultdict(list)
    for row in read_csv("entry_audit.csv"):
        panel, n, seed = row["panel"], int(row["nodes"]), int(row["seed"])
        episode = int(row["episode"])
        generated = replay(n, seed)[0][episode - 1]
        entries, blocks = int(row["entries"]), int(row["blocks"])
        assert generated == int(row["generated"])
        assert int(row["min_repeats"]) == max(0, entries - generated)
        assert 0 <= blocks <= 50 and entries >= blocks and (entries == 0) == (blocks == 0)
        assert 0 <= int(row["forced_rounds"]) <= 50
        assert blocks <= sum(json.loads(row["selected_counts"])) <= 50 - int(row["violation_rounds"])
        histories[panel, n, seed, row["method"], row["arm"]].append(row)

    windows, starts = {}, defaultdict(set)
    for panel in ("development", "stationary", "checkpoint"):
        for row in read_csv(panel + ".csv"):
            n, seed = int(row["nodes"]), int(row["seed"])
            method, arm = row["method"], row["arm"]
            key = panel, n, seed, method, arm
            assert key not in windows
            ep = histories[key]
            first, last = (1, 30) if panel != "checkpoint" else ((1, 15) if arm == "pre" else (16, 30))
            assert [int(r["episode"]) for r in ep] == list(range(first, last + 1))
            assert replay(n, seed)[1][last] == row["input_sha256"]
            assert float(row["reception"]) == (0.5 if arm.startswith("shift") else 0.95)
            if panel == "checkpoint":
                assert int(row["controller_updates"]) == 0
                if arm != "pre":
                    starts[method, seed].add((row["checkpoint_sha256"], row["start_sha256"]))
                    assert (row["start_sha256"] == row["end_sha256"]) == arm.endswith("freeze")
            w = windows[key] = summarize(ep)
            for field, value in w.items():
                if value == "":
                    assert not row[field]
                else:
                    assert math.isclose(float(row[field]), value, abs_tol=1e-12), (key, field)
    assert len(starts) == 20 and all(len(x) == 1 for x in starts.values())
    assert len(windows) == len(histories) == 240
    assert sum(map(len, histories.values())) == 5700
    print("Verified 5,700 episode records, 240 windows, 30 input streams and 20 checkpoint groups.")
    return windows, histories


def estimate(z):
    """One value per matched seed. Return differences and intervals in percentage points."""
    z = np.asarray(z)
    lo, hi = np.quantile(z[BOOT].mean(axis=1), [0.025, 0.975])
    p = np.mean(np.abs(SIGNS @ z) >= abs(z.sum()) - 1e-12)
    return [100 * z.mean(), 100 * lo, 100 * hi, z.mean() / z.std(ddof=1), p]


def report(rows, family):
    adjusted = {}
    for rank, label in enumerate(sorted(family, key=lambda k: rows[k][-1])):
        adjusted[label] = min(1., max(max(adjusted.values(), default=0.),
                                      (len(family) - rank) * rows[label][-1]))
    print("Contrast | mean pp | 95% CI pp | dz | two-sided p | Holm p")
    for name, (value, lo, hi, dz, p) in rows.items():
        adj = f"{adjusted[name]:.6f}" if name in adjusted else "-"
        print(f"{name} | {value:+.2f} | [{lo:.2f}, {hi:.2f}] | {dz:.4f} | {p:.6f} | {adj}")


def main():
    windows, histories = validate()

    def sample(panel, n, m, arm="stationary"):
        return [windows[panel, n, s, m, arm] for s in SEEDS]

    print("\nDevelopment admissions out of 1,250 rounds")
    for n in (5, 20):
        totals = {m: sum(windows["development", n, s, m, "stationary"]["blocks"]
                         for s in range(50, 55)) for m in RULES}
        assert max(totals, key=totals.get) == "role_low"
        print(n, totals)

    print("\nStationary, episodes 26-30. Means across seeds except for pooled counts and ratios.")
    print("n method", *METRICS, "admission_sd", *COUNTS, "entries_per_block min_repeat_share")
    effects, pairs = {}, {}
    for n in (5, 20):
        for m in STAT:
            w = sample("stationary", n, m)
            a = pairs[n, m] = np.array([[row[k] for k in METRICS] for row in w])
            totals = [sum(row[k] for row in w) for k in COUNTS]
            _, b, e, d = totals
            print(n, m, *(f"{x:.6f}" for x in [*a.mean(0), a[:, 0].std(ddof=1)]),
                  *totals, f"{e / b:.6f}", f"{d / e:.6f}")

    print("\nPaired seed counts versus role_low out of ten")
    print("n method higher_admission lower_occupancy lower_entry_rate higher_tip higher_nrd joint_admission_entry_rate_tip")
    for n in (5, 20):
        for m in LEARNERS:
            diff = pairs[n, m] - pairs[n, "role_low"]
            occ = sum(x["entries_per_block"] < y["entries_per_block"]
                      for x, y in zip(sample("stationary", n, m), sample("stationary", n, "role_low")))
            higher, lower, tip = diff[:, 0] > 0, diff[:, 1] < 0, diff[:, 3] > 0
            print(n, m, higher.sum(), occ, lower.sum(), tip.sum(), (diff[:, 2] > 0).sum(),
                  (higher & lower & tip).sum())
            effects[f"{n} {m} - role_low"] = estimate(diff[:, 0])
    report(effects, list(effects))

    print("\nEntries per round, paired differences from role_low and mean entries per block needed to tie")
    for n in (5, 20):
        for m in LEARNERS:
            diff = pairs[n, m][:, 1] - pairs[n, "role_low"][:, 1]
            lo, hi = np.quantile(diff[BOOT].mean(axis=1), [0.025, 0.975])
            tie = pairs[n, "role_low"][:, 1].mean() / pairs[n, m][:, 0].mean()
            print(n, m, f"{diff.mean():+.6f} [{lo:.6f}, {hi:.6f}] {tie:.6f}")

    print("\nCheckpoint windows. Recovery requires three consecutive episodes at 90% of pre.")
    print("method arm", *METRICS, "recovered")
    effects = {}
    for m in LEARNERS:
        arms = {}
        for arm in ARMS:
            w = sample("checkpoint", 20, m, arm)
            arms[arm] = np.array([r["admission"] for r in w])
            recovered = "-"
            if arm != "pre":
                recovered = 0
                for seed, pre in zip(SEEDS, arms["pre"]):
                    ep = histories["checkpoint", 20, seed, m, arm]
                    assert pre > 0
                    hits = [int(r["blocks"]) / 50 >= 0.9 * pre for r in ep]
                    recovered += any(all(hits[i:i+3]) for i in range(13))
            print(m, arm, *(f"{np.mean([r[k] for r in w]):.6f}" for k in METRICS), recovered)
        shift = arms["shift_continue"] - arms["shift_freeze"]
        unchanged = arms["unchanged_continue"] - arms["unchanged_freeze"]
        effects[m + " shift"] = estimate(shift)
        effects[m + " unchanged"] = estimate(unchanged)
        effects[m + " interaction"] = estimate(shift - unchanged)
    report(effects, [k for k in effects if k.endswith("interaction")])


if __name__ == "__main__":
    main()
