# Track 3B verification

This worktree started at `bc1490c7`. The three residual defects have focused passing regressions. The wider Milestone #2 certification remains open because some Route A inputs were outside the permitted workspace. Pilot 1C remains **NO-GO** under both Changsha budgets.

## Evidence

- The [Changsha report](changsha_control_screen_report.md) and [paired data](changsha_control_screen_report.json) cover 360 schedule, budget, day, demand and shock combinations. Each has 15 named arms. The 1,728 additional MPC replays cover every continued crossing at each doubled setting. The tests reconstruct the policy means and rankings from the raw rows.
- The [block 9101 file](changsha_b9101_fast_counterpart.json) contains 16 fast episodes and all 24 within-cell pairwise comparisons. The scenarios use the two SHA-256-checked passenger tapes at selection seed 9201 and 120 s departure jitter. This file supports a separate comparison with the Changsha SUMO sentinel.
- The [Network B report](network_b_control_screen_report.md) and [paired data](network_b_control_screen_report.json) cover 336 manifests, 2,016 fast trials and 32 live SUMO 1.25.0 transfers. The live runs recomputed decisions from each engine's own events. The report records the movement clock correction following the initial transfer check. The final 32 episodes are an exact reproducibility check on the specified seeds.

## Regression coverage

| Finding | Dedicated new tests | Result |
|---|---:|---|
| P1-02 | 3 | Both engines reject 13310 and 13311 s and accept 13312 s at zero hold. |
| P1-03 | 3 | Single and mixed non-pending commands raise before the clock, bus state or mask changes. A valid subsequent command spends once. |
| P1-08 | 7 | Implicit and explicit service variants share a naming rule. Variant writes preserve legacy CSV files and the diagnostics-only CLI uses the effective service stem. |

The pinned interpreter was `/home/erzhu419/anaconda3/envs/LSTM-RL/bin/python`. The optional Cython solver used system GCC with floating-point contraction disabled. On a separate 4,000-case seeded check, the reference and fused solvers returned identical actions, stage counts and costs.

| Pytest file | Passed | Unrun |
|---|---:|---:|
| network_b/test_network_b.py | 51 | 0 |
| route_a_control_screen/test_control_screen.py | 26 | 0 |
| route_a_control_screen/test_network_b_screen.py | 9 | 0 |
| route_a/test_baseline_contract.py | 5 | 0 |
| route_a/test_service_v2_and_continuation.py | 34 | 21 |
| route_a/test_stage0_fixtures.py | 9 | 6 |
| route_a/test_causal_offline_data.py | 1 | 7 |
| Total | 135 | 34 |

The test inventory contains 169 cases. The pass count combines separate invocations without double counting. The full Network B, control screen and baseline suites ran directly. Five fast Route A cases received the pre-generated block 9101 XML fixture after manifest validation. The mocked missed-alighting case used a standalone copy of the seven simulation object modules matching the collection manifest. These fixture redirects were local to the test processes.

The remaining 27 service and Stage 0 cases require the Changsha network, original timetable and object XML, or the original scenario generator. The other seven offline cases require the formal HDF5 at its configured path and the pinned line XML. The fast-only timetable fallback checks the complete 389-trip launch map against the original digest. It does not supply the missing network or object XML.

## Reproduction

Run in the pinned environment from the worktree root. The block replay requires the existing Pilot 1A scenario directory containing both demand folders.

```sh
python -m bus_h2o.route_a_control_screen.run_network_b_screen --workers 6
python -m bus_h2o.route_a_control_screen.run_changsha_screen --workers 10
python -m bus_h2o.route_a_control_screen.run_b9101_fast_counterpart --scenario-root "$PILOT_1A_SCENARIOS" --workers 4
python -m pytest -q bus_h2o/network_b/test_network_b.py bus_h2o/route_a/test_baseline_contract.py bus_h2o/route_a_control_screen/test*.py
```
