# Network B Pilot 1C

Run these commands from the worktree root in the pinned LSTM-RL environment. The main command builds fresh archives, trains the candidate policies, selects on validation days, and runs the fast, native, counterfactual and CPU checks. The second command independently replays the logged online commands. The final command checks the supplied results and the underlying engines.

```bash
python -m bus_h2o.network_b_pilot1c.run_pilot1c --seeds 42
python -m bus_h2o.network_b_pilot1c.verify_ledgers
python -m pytest -q bus_h2o/network_b/test_network_b.py \
    bus_h2o/route_a_control_screen/test_control_screen.py \
    bus_h2o/route_a_control_screen/test_network_b_screen.py \
    bus_h2o/network_b_pilot1c
```

Use `--seeds 42 43 44` for the replicated design. The trainer fixes the synthetic behavior archive at seed 42 across replicates. Each replicate has its own weight initialization, exploration and optimization stream. `--evaluate-only` reads the matching training manifest from the local artifacts directory and verifies the selected checkpoint hashes. Running again replaces the generated results. The Torch and OpenMP thread counts are one per worker. The default worker count is 16 and can be changed with `--workers`.

## Evidence

- [Pilot report](diagnostics/pilot1c_report.md) and [machine-readable scores](diagnostics/pilot1c_report.json) contain the primary and companion results. Gate decisions are per training seed. The unit of uncertainty is a whole traffic day.
- [Merge audit](diagnostics/merge_audit.json) preserves the first physics discrepancy and its frozen-checkpoint replay. Pilot manifests enable SUMO right of way at the coupled merge. The default legacy simulator keeps insertion order. The fast-only fixed-lane and split-lane comparisons test irrelevant rival observations.
- [Online audit](diagnostics/online_audit.json) records the pre-decision costs shared by all policies on each training tape and the number of verified actions. The replay reconstructs all eligible queues, clocks, commands and costs without invoking a model. Initial intervals are outside the action-value targets.
- `diagnostics/artifacts/` holds generated NumPy archives, Torch weights, the training manifest and the raw evaluation record. It is excluded from version control. Regenerate these data with the first command.

## Data contract

The two offline archives use trajectory offsets. The leading observation dimensions are decision and mask, with the restricted channel first. Each action index addresses a unique hold in seconds. Padding uses −1 for commands and zero probability. Online records are grouped by day and direction. `live` records the realized mask. `dt` spans the time from each decision to the next one in that direction, including the final tail. Add the direction's initial costs to the sum of its decision intervals for an episode total.

The four cost columns are core 2W + V, background 2W + V, change in the unfinished core fraction, and active bus-hours. The first two divide by their separate fixed direction counts. The actor only receives numeric features from the causal encoder. Simulation identifiers support joins and event histories outside the network. The forecast, physical merge priority and policy information mask are separate choices.
