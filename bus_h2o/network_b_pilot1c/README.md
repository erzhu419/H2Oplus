# Network B Pilot 1C

Run from the worktree root in the pinned LSTM-RL environment. Verify seed 42 first. The second invocation builds the full replicated report with the same fixed learning and validation rules. The ledger audit independently replays the logged online commands. Some legacy control-screen tests instantiate closed traffic days or read their archived results. Only run those fixtures when permitted by the study boundary.

```bash
python -m bus_h2o.network_b_pilot1c.run_pilot1c --seeds 42
python -m bus_h2o.network_b_pilot1c.run_pilot1c --seeds 42 43 44
python -m bus_h2o.network_b_pilot1c.verify_ledgers
python -m pytest -q bus_h2o/network_b/test_network_b.py \
    bus_h2o/route_a_control_screen/test_control_screen.py \
    bus_h2o/route_a_control_screen/test_network_b_screen.py \
    bus_h2o/network_b_pilot1c
```

The trainer fixes the synthetic behavior archive at seed 42 across replicates. Each replicate has its own weight initialization, exploration and optimization stream. `--evaluate-only` reads the matching training manifest from the local artifacts directory and verifies the selected checkpoint hashes. Running again replaces the generated results. The Torch and OpenMP thread counts are one per worker. The default worker count is 16 and can be changed with `--workers`.

## Learning and evaluation

The actor reads the original 16 local features, the masked vehicle set and the menu features. It minimizes reference-centered scores directly, breaking ties in favor of `own_skip6`. The separate critic reads local features, the published nominal local demand prior, normalized time and remaining core fraction. Its mean head estimates complete returns. Its lower cost expectile supplies the offline continuation. The checkpoint stores the four return means, return scales and advantage scales so that physical Q is the mean value plus the scaled action difference.

Offline RL uses only the restricted-mixture archive. Each 500-update block freezes 600-second physical-time trace targets. The action regression and discrete conservative penalty use the same per-cost advantage scale. Each online batch adds four days to cumulative replay. The new days supply mean-bootstrapped traces and Monte Carlo targets. Older days receive fresh one-step targets. The warm-start learners retain only weights and scaling information from offline fitting. Validation over days 11201–11208 selects the conservative weight and compares batch zero with every updated checkpoint.

The paired students use the same architecture and training days. `BC_MPC_student` is the live L1 student of `L_MPC_matched`. `BC_MPC_student_L0` is the restricted student of `L0_MPC_matched`. Neither student trains the value heads. Native reconciliation covers the original 48 episodes and eight additional L0 student episodes for each training seed.

## Evidence

- [Pilot report](diagnostics/pilot1c_report.md) and [machine-readable scores](diagnostics/pilot1c_report.json) contain the primary and companion results. Paired intervals use whole traffic days within each seed. The final scorecard reports means and sample standard deviations across training seeds and identifies which gates passed for every seed.
- [Merge audit](diagnostics/merge_audit.json) preserves the first physics discrepancy and its frozen-checkpoint replay. Pilot manifests enable SUMO right of way at the coupled merge. The default legacy simulator keeps insertion order. The fast-only fixed-lane and split-lane comparisons test irrelevant rival observations.
- [Online audit](diagnostics/online_audit.json) records the pre-decision costs shared by all policies on each training tape and the number of verified actions. The replay reconstructs all eligible queues, clocks, commands and costs without invoking a model. Initial intervals are outside the action-value targets.
- `diagnostics/artifacts/` holds generated NumPy archives, Torch weights, the training manifest and raw evaluation records. It is excluded from version control.

## Data contract

The behavior and two teacher archives use trajectory offsets. The leading observation dimensions are decision and mask, with the restricted channel first. Each action index addresses a unique hold in seconds. Padding uses −1 for commands and zero probability. Online records are grouped by day and direction. `live` records the realized mask. `dt` spans the time from each decision to the next one in that direction, including the final tail. Add the direction's initial costs to the sum of its decision intervals for an episode total. Use `n_core` to weight the two directions for a daily teacher cost.

The four cost columns are core 2W + V, background 2W + V, change in the unfinished core fraction, and active bus-hours. The first two divide by their separate fixed direction counts. The actor only receives numeric features from the causal encoder. Simulation identifiers support joins and event histories outside the network. The forecast, physical merge priority and policy information mask are separate choices.
