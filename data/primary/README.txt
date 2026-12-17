Matched proposal policies and checkpoint comparisons
====================================================

This supplement reproduces the numerical summaries of two matched experiments
and the development-set rule selection. It includes episode measurements and
seed-level windows. It does not include training code, network weights or raw
block contents. The results describe a simulator with at most one admitted
block per round.

Run
---

Use Python 3.11 or newer with NumPy (tested with NumPy 2.3.5). Keep the four
CSV files beside analyze.py. Use a standard Python session with assertions
enabled. From this directory run

    python analyze.py

The script reads the four CSVs, reconstructs the shared external inputs and
checks the recorded input hashes. It recalculates all 240 seed-level windows
from 5,700 episode rows and prints the main comparisons. It requires no network
connection, simulator, GPU or training. The random streams rely on NumPy's
RandomState and default_rng. The script serializes broadcast draws as
little-endian float64 values to match the recorded input hashes.

Files and design
----------------

* development.csv contains 60 windows. Six local rules were evaluated at
  each population size (5 and 20 nodes) using seeds 50 through 54. The rule
  with the most admissions in episodes 26-30 won separately at each size.
* stationary.csv contains 80 windows. Each size and seed (100 through 109)
  has p1, role_low, IPPO and MAPPO. The primary comparator is role_low, the
  development winner at both sizes. The symmetric rule p1 is descriptive.
* checkpoint.csv contains 100 windows at 20 nodes. For each learner and seed,
  one shared prefix precedes four branches. The branches start from the same
  checkpoint after episode 15. Broadcast reception stays at 0.95 or falls to
  0.50. Training continues or the networks stay frozen. Frozen policies still
  sample actions. The mechanism controller is disabled throughout this panel.
* entry_audit.csv contains every episode in those three panels. Each episode
  spans 50 rounds. The shared prefix appears once per learner and seed.
  Episode numbering starts at 1. Window rows summarize episodes 11-15 for
  pre and episodes 26-30 for every other arm. All windows span 250 rounds.

Local rules use the observed queue size q before the incoming batch. With an
empty queue they validate. With a nonempty queue the proposal probabilities
for p1, p2, p3 and queue are 1/n, 2/n, 3/n and min(q,4)/n. For role_low one
fixed priority node proposes with probability one and the others with 0.5/n.
For role_high two priority nodes propose with probability one and the others
with 1/n. Priority nodes are drawn once per seed and population using the
leading entries of default_rng([seed, n, 718]).permutation(n). Nodes validate
when they do not propose under these rules. The common mechanism can force
proposals, and it checks queue eligibility after transaction delivery.

Measurement dictionary
----------------------

nodes, seed, method and arm identify a run or branch within a panel.
reception is the per-node probability of receiving the canonical broadcast.
It is separate from the new-transaction delivery probability of 0.8.
first_episode and last_episode give the inclusive endpoints of the window.

generated counts original generated transactions G, including any delivered
to no node. Each round generates max(1, Poisson(0.3)) transactions. blocks
counts canonical admissions B. entries counts all canonical transaction
occurrences E, including repeated copies of the same transaction. admission
is B per round. entries_per_round is E per round. entries_per_block is E/B.
The script pools E and B before dividing across windows, giving each admitted
block equal weight. Ratios with no denominator are left blank.

The ledger, pools and pending candidates reset together every episode.
The number of distinct admitted transactions U cannot exceed either E or G
within that episode. Thus E-U >= max(0,E-G). min_repeats sums this lower
bound across episodes. min_repeat_share divides the sum by total entries.
These are counting bounds. The summaries lack admitted transaction IDs, so
they cannot establish exact repeat counts or throughput of distinct
transactions. Differences in bounds do not establish differences in the
actual repeat fractions.

nrd is the round mean of normalized replica divergence. Per round, average
the absolute length difference plus shared-height hash mismatches across
nodes, divide by the canonical length and cap at one. Set the result to zero
for an empty canonical chain. tip_disagreement is the fraction of node-round
pairs with a different tip from the canonical tip. Both use end-of-round
replica states. An empty tip matches another empty tip.

voluntary_total counts eligible voluntary candidates summed over rounds.
voluntary_per_round divides this sum by rounds. forced_rounds counts rounds
with at least one eligible forced candidate. violation_rounds counts rounds
where eligible voluntary candidates reach or exceed max(2, floor(n/3)).
forced_round_rate and violation_rate divide the respective counts by rounds.
These events can overlap. selected_counts is a JSON array of proposer
selection counts in node order. Selection can precede a rejected block.
proposer_gini uses z_i equal to each node's selection count summed over the
five episodes. It is sum_ij |z_i-z_j| divided by (2 n sum_i z_i).

controller_updates counts cumulative mechanism-controller updates through
the recorded endpoint. input_sha256 covers generated transaction hashes,
per-node delivery lists and broadcast uniform draws through that endpoint.
For the shared prefix it covers episodes 1-15. For all completed branches it
covers episodes 1-30. Identical draws may give different broadcast outcomes
when compared with different reception probabilities. checkpoint_sha256
identifies the saved checkpoint. start_sha256 and end_sha256 are recorded
network-parameter digests for each branch. The script checks equality of the
recorded digests across starts and within frozen branches. The checkpoint
files themselves are outside the scope of this supplement.

Inference
---------

Pair by population, learner contrast and seed. Each replicate is one seed.
The stationary contrast subtracts role_low from each learner. The checkpoint
contrast subtracts freeze from continue separately for each reception level.
The interaction subtracts the unchanged contrast from the shifted contrast.
The endpoint is the late-window admission rate. Recovery requires any three
consecutive episodes among episodes 16-30 to reach at least 90% of the
corresponding seed's mean admission rate in episodes 11-15.

The displayed 95% intervals are pointwise percentile intervals for mean
paired differences from 20,000 bootstrap samples of ten seeds, using seed
417. Admission effects and intervals are expressed in percentage points. Entry
rate differences are in entries per round. The corresponding break-even
occupancy divides priority-rule throughput by learner admission. dz divides the
mean paired difference by its sample standard deviation. Two-sided p-values
enumerate all 1,024 sign patterns of the paired differences. Holm adjustment
is applied separately to the four stationary comparisons and to the two
interactions. The within-condition contrasts are descriptive. Direction
counts, repeat bounds and secondary measures are also descriptive.
