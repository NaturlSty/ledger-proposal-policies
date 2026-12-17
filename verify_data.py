"""Cross-check the release with Python 3.11+ and the standard library."""
import csv
import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
RECORDS = DATA / "records"


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def rows(path):
    with path.open(encoding="utf-8", newline="") as stream:
        yield from csv.DictReader(stream)


def check_primary():
    lock = RECORDS / "freeze.json"
    signature = json.loads(lock.read_bytes())
    assert len(signature) == 24
    for name, expected in signature.items():
        assert digest(ROOT / name) == expected, name
    archived = json.loads((RECORDS / "analysis.json").read_bytes())
    assert archived["input_lock_sha256"] == digest(lock)
    assert archived["selection"] == json.loads((RECORDS / "selection.json").read_bytes())
    records = {}
    checkpoints = 0
    for path in RECORDS.rglob("run.json"):
        trial = json.loads(path.read_bytes())
        manifest = trial["manifest"]
        cfg = manifest["config"]
        assert cfg["freeze_sha256"] == archived["input_lock_sha256"]
        key = (cfg["phase"], manifest["n"], manifest["seed"], cfg["method"])
        assert key not in records
        records[key] = trial
        if key[0] == "checkpoint":
            checkpoints += 1
            sha = trial["checkpoint_sha256"]
            assert sha == archived["checkpoint_hashes"][f"{key[3]}/{key[2]}"]
            branches = trial["branches"]
            assert len(branches) == 4
            assert len({b["start_weights"]["sha256"] for b in branches.values()}) == 1
            assert len({b["input_digest"] for b in branches.values()}) == 1
            assert len({tuple(b["first_actions"]) for b in branches.values()}) == 1
            for name, branch in branches.items():
                assert branch["checkpoint_sha256"] == sha
                assert branch["controller_updates"] == 0
                if name.endswith("_freeze"):
                    assert branch["start_weights"] == branch["end_weights"]
    assert len(records) == 160 and checkpoints == 20
    seen = set()
    for row in rows(DATA / "primary/entry_audit.csv"):
        key = (row["panel"], int(row["nodes"]), int(row["seed"]), row["method"].lower())
        arm, ep = row["arm"], int(row["episode"])
        assert (key, arm, ep) not in seen
        seen.add((key, arm, ep))
        trial = records[key]
        if arm == "stationary":
            sample, first = trial, 1
        elif arm == "pre":
            sample, first = trial["prefix"], 1
        else:
            sample, first = trial["branches"][arm], 16
        assert sample["canonical_continuity_violations"] == 0
        assert first <= ep < first + len(sample["rows"])
        item = sample["rows"][ep - first]
        for label, field, factor in (
            ("blocks", "finalized_block_success_rate", 50),
            ("entries", "canonical_tx_per_round", 50),
            ("nrd", "normalized_replica_divergence", 1),
            ("tip_disagreement", "tip_disagreement_prevalence", 1),
            ("voluntary_total", "voluntary_proposer_count", 50),
            ("forced_rounds", "forced_proposer_frequency", 50),
            ("violation_rounds", "threshold_violation_probability", 50),
        ):
            assert math.isclose(float(row[label]), item[field] * factor, abs_tol=1e-10), (key, ep, label)
        assert json.loads(row["selected_counts"]) == item["node_selected_counts"]
    assert len(seen) == 5700
    print("Verified 24 frozen inputs, 160 run records and 5,700 episode rows.")
    print("Checked 20 recorded checkpoint digests and branch histories. No binary checkpoints read.")


def check_secondary():
    def key(r):
        return r["study"], r["condition"], r["n"], r["seed"]
    runs = episodes = 0
    for phase in sorted((DATA / "secondary").glob("phase*")):
        grouped = defaultdict(dict)
        for row in rows(phase / "episodes.csv"):
            group = grouped[key(row)]
            i = int(row["episode"])
            assert i not in group
            group[i] = row
            episodes += 1
        for run in rows(phase / "runs.csv"):
            n = int(run["episodes"])
            group = grouped.pop(key(run))
            assert set(group) == set(range(n)) and int(run["rounds_per_episode"]) == 50
            assert float(run["canonical_continuity_violations"]) == 0
            for metric in ("finalized_block_success_rate", "throughput",
                           "normalized_replica_divergence", "tip_disagreement_prevalence"):
                late = sum(float(group[i][metric]) for i in range(n-5, n)) / 5
                assert math.isclose(late, float(run[metric]), abs_tol=1e-10), (key(run), metric)
            runs += 1
        assert not grouped
    assert (runs, episodes) == (985, 36600)
    print("Verified 985 secondary runs and 36,600 episode rows.")


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run without -O to enable verification.")
    check_primary()
    check_secondary()
