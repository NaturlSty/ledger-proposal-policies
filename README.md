# Local proposal policies in a simulated ledger

Research code and data for [How Local Proposal Policies Affect Block Admission, Throughput, and Replica Agreement in a Simulated Ledger](https://arxiv.org/abs/2612.22078) by Chen Song, Jing Li and Tao Xie.

The simulator admits at most one canonical block per round. How much work do more frequent admissions carry, and how often do replicas agree with the canonical tip? We compare independent PPO (IPPO), multi-agent PPO (MAPPO) and local rules under matched external inputs. A second experiment branches from the same learned state to measure the effect of continuing policy updates after a drop in message reception.

## Reproduce the main comparisons

Run the commands from the repository root in a clean Python 3.11 environment. Keep assertions enabled. The first check uses the standard library. The statistical analysis requires only NumPy.

```bash
python verify_data.py
python -m pip install numpy==2.3.5
python data/primary/analyze.py
```

The analysis reconstructs 30 external input streams, checks the selected rule at each population size and recomputes 240 windows from 5,700 episode records. It prints admission rates, occupancy, throughput, disagreement, paired differences, bootstrap intervals and sign-flip tests. The paired unit is a seed. See the [primary data dictionary](data/primary/README.txt) for definitions and denominators.

For the primary comparisons, use the same rounds for all three quantities.

```text
admitted entries / rounds = (admitted blocks / rounds) × (admitted entries / admitted blocks)
```

Use pooled counts or compute the identity within a run. Occupancy is undefined when no block is admitted. An entry may occur multiple times. The experiments count admitted entries, so this rate cannot establish unique transaction throughput. The [secondary data dictionary](data/secondary/README.md) explains the earlier running-average throughput measure and the episode indexing used in those tables.

## Locate the evidence

| Question | Files |
| --- | --- |
| Which of six local rules won on development seeds 50–54? | [Development](data/primary/development.csv), [rule selection](data/records/selection.json) |
| How do the policies compare at 5 and 20 nodes on seeds 100–109? | [Stationary windows](data/primary/stationary.csv), [episode counts](data/primary/entry_audit.csv) |
| What changes if updating stops after episode 15 at 20 nodes? | [Checkpoint windows](data/primary/checkpoint.csv), [branch records](data/records/checkpoint) |
| What happens under network changes, different scales, coordination rules and action overrides? | [Secondary studies](data/secondary/README.md), covering 985 runs and 36,600 episodes |
| How are actions, admission, replica updates and rewards implemented? | [Environment](src/env/blockchain_env.py), [nodes](src/env/node_agent.py), [training](src/train), [metrics](src/metrics.py) |

At 20 nodes, each learner admits blocks more often than the priority rule, but the priority rule carries more entries per block and per round. In the checkpoint experiment, each learner has its own prefix and four continuations. The reception probability stays at 0.95 or drops to 0.50. In each network condition, the policy either continues learning or samples from frozen weights. The paired intervals for the effect of updating after the drop and for the interaction with reception include zero for both learners.

## Run the tests and regenerate figures

```bash
python -m pip install -r requirements.txt
python -m pytest -q tests
python make_figures.py
```

The figure script reads the archived data and writes ten PDFs under `figures/`. These cover the round schematic (Figure 1), both matched comparisons (Figures 3–4) and the secondary studies (Figures 5–11). Figure 2 is a separately drawn conceptual illustration. Fonts and PDF layout can vary across platforms.

## Run simulations from scratch

The following commands launch the full primary experiments. These take substantially longer than the numerical checks. Use a fresh checkout for a new run. The runner reuses completed runs under `results_revision/`. The archived data in `data/` remain separate.

```bash
python -m src.experiments.postreview_controls --workers 2
python -m src.experiments.analyze_postreview_controls
```

[The configuration](configs/postreview_controls_v1.json) lists the seeds, windows, candidate rules and sampling parameters. The [original protocol](POSTREVIEW_CONTROL_PROTOCOL.md) is in Chinese. The [input digests](data/records/freeze.json) cover 24 files, including the protocol and the core simulation code. Preserve their line endings to reproduce these hashes. The primary runner uses a single CPU thread per learner. Platform and library differences can change training trajectories.

For a single secondary run, use a matching condition, node count and seed from the matrix. For example, the following command runs one 5-node direct-threshold condition.

```bash
python -m src.experiments.run_phase4_matrix --config configs/phase4_direct_threshold_matrix.json --condition n5_tau2 --n 5 --seed 0
```

Omit the three filters to run a full matrix. The numbered configuration files correspond to experiment batches. To rebuild a complete batch, run each of its `configs/phaseN_*.json` matrices, then use `python -m src.experiments.analyze_phaseN` with N replaced by 4, 5, 7 or 10. Batch 5 uses the single shifts in batch 4. Batch 10 uses the coordinated reference from batch 5. The batch 4 aggregate also expects the earlier core matrix. Its exploratory runs are outside the paper's archived subset. Runtime measurements depend on hardware.

## What is included

- `data/records/` contains 160 primary run records, the selection scores, the original analysis and the input hashes. Run manifests omit local paths, development repository identifiers and timestamps. All transactions are simulated.
- The source distribution preserves the frozen core. It packages the seed helper separately, removes a local path in an unused encoder and adapts figure inputs and output paths. The experiments use numerical observations. The optional language-model and token-agent integrations are outside this study.
- Binary checkpoints are omitted. The archive retains parameter fingerprints, checkpoint digests, input hashes and the recorded outcomes for all branches. `verify_data.py` checks the recorded values against one another. A full rerun creates its own checkpoints, and the full analysis verifies the new files. Only load checkpoints from a trusted run.
- The code is distributed under the [MIT license](LICENSE). Please cite [arXiv:2612.22078](https://arxiv.org/abs/2612.22078) when using these results.
