# Secondary simulation results

These exports cover 985 simulation runs and 36,600 episode summaries across the secondary studies. The paired local-policy and checkpoint-freezing comparisons use separate data. Phase numbers identify the source experiment batches.

| Directory | Runs | Studies |
| --- | ---: | --- |
| `phase4` | 250 | Direct integer thresholds and single shifts for B1, B2 and B3 |
| `phase5` | 375 | Stationary controls, MAPPO, history weighting, forced proposals, action overrides and transaction conflicts |
| `phase7` | 240 | Population scaling, runtime, reception profiles, 200-episode runs and repeated shifts |
| `phase10` | 120 | Symmetric randomized local rule and controller ON/OFF |

## Reading the tables

- `runs.csv` selects scalar fields from each archived run summary. Join to `episodes.csv` by study, condition, n and seed within a phase. Each episode has 50 simulated rounds. Episode indices start at zero. Named long-horizon windows use one-based labels.
- `analysis/` preserves 37 original CSVs of estimates, comparisons and trajectories. Within a comparison, pair runs by seed and population. The same seeds recur across studies, and some reference runs are reused. Treat each seed as one replicate. Blank or NaN entries represent undefined or unavailable values.
- `phase7/n1_reception.csv` gives the ordered reception vector from each heterogeneous-network configuration. Node indices start at zero. B1, B3 and B4 share a vector within each seed.

## Study keys

B1 is the globally coordinated scheduler. B2 and B3 use independent PPO with binary and structured rewards, respectively. B4 uses MAPPO with structured rewards. H_local denotes the symmetric randomized local heuristic. Phase 5 stationary estimates use B1 and B2 from `stationary_controls`, B3 from `fairness/F0_current` (study/condition), and B4 from `mappo_stationary`. Phase 10 reuses the Phase 5 B1 reference. Controller OFF disables mechanism parameter updates. Policy learning continues for B3 and B4.

- Single shifts start at episode index 15. S1 raises the arrival parameter from 3 to 12, S2 lowers reception from 0.95 to 0.50, and S3 combines both. Phase 5 `adaptivity_*.csv` pools the Phase 4 methods with Phase 5 B4 for comparison.
- F0, F1 and F2 use cumulative, capped and decayed reward histories. A0 is the zero-override control. A1, A2, A3 and A5 specify proposal spam, passive behavior, validation refusal and mixed overrides. The suffix gives the percentage of affected agents.
- N0 uses reception 0.95. N1 varies reception by node. N2 uses successive 10-episode segments at 0.95, 0.50 and 0.95. The repeated-shift and controller studies use four 15-episode segments.

## Units and aggregation

- `finalized_block_success_rate` is the fraction of rounds in which the simulator admits a canonical block. `mechanism_success_rate` measures successful proposer selection. Stale-parent rejection uses all rounds as its denominator.
- Historical `throughput` is the mean over rounds t of cumulative admitted transaction entries through t divided by t, with t starting at 1 in each episode. This weights early entries more heavily than the full-episode entries-per-round measure in the primary comparisons. Use the primary data for the admission-times-occupancy decomposition. Entries can repeat.
- Normalized replica divergence and tip disagreement measure end-of-round replica differences. Prevalence and rates are fractions. `fork_onset_round_rate` counts rounds with at least one newly observed divergent branch. Runtime is in seconds and recovery offsets are in episodes.
- Run-level performance fields average the last five episodes. Gini coefficients and proposer shares use cumulative histories over a run. Shift tables use their own segment windows. Retention and steady ratios divide the last five target episodes' mean by the last five source episodes' mean. Recovery requires three successive episodes at or above 90% of the reference. For repeated shifts, each transition table records the destination reference explicitly.
