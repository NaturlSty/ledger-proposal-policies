"""Run a frozen matrix of Phase 4 conditions without overwriting prior outputs."""

import argparse
import json
from pathlib import Path

from src.experiments.run_baseline_v2 import aggregate, load_existing, run_one


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--condition")
    parser.add_argument("--n", type=int)
    parser.add_argument("--seed", type=int)
    args = parser.parse_args()
    spec = json.loads(Path(args.config).read_text(encoding="utf-8"))
    root = Path(spec["output_dir"])
    for condition in spec["conditions"]:
        if args.condition is not None and condition["id"] != args.condition:
            continue
        config = {**spec["base"], **condition}
        condition_id = config.pop("id")
        config["name"] = condition_id
        config["output_dir"] = str(root / condition_id)
        print(f"[condition] {condition_id}", flush=True)
        node_counts = [args.n] if args.n is not None else config["node_counts"]
        seeds = [args.seed] if args.seed is not None else config["seeds"]
        for n in node_counts:
            for seed in seeds:
                summary_path = (Path(config["output_dir"]) / f"n{n}" /
                                f"seed{seed}" / "run_summary.json")
                if summary_path.exists():
                    print(f"[skip] {condition_id} n={n} seed={seed}", flush=True)
                    continue
                row = run_one(config, n, seed)
                print(
                    f"[done] {condition_id} n={n} seed={seed} "
                    f"wall={row['wall_seconds']:.2f}s", flush=True
                )
        aggregate(config, load_existing(config))


if __name__ == "__main__":
    main()
