## Stage 0 implementation complete

**All five acceptance gates passed** using frozen libsumo 1.25.0. Changes are confined to the whitelist on `work/stage0-pilot1a`.

### Deliverables

| File under `bus_h2o/route_a/` | Implementation |
|---|---|
| `__init__.py` | Package initialization |
| `baseline_contract.py` | Uncompressed baseline, neighbor classification, actuation records and passenger accounting |
| `causal_prior.py` | Deterministic training-only prior builder and loader |
| `fixed_table.py` | Starter and empirical holding tables, fitting CLI |
| `depot_shift.py` | Isolated synchronized timetable generator |
| `pilot_1a_runner.py` | Six core arms, three optional arms, parallel execution and matched comparisons |
| `test_stage0_fixtures.py` | Eight acceptance tests |
| `artifacts/causal_arrival_rate_prior_v1.json` | Frozen prior with SHA-256 provenance |
| `artifacts/fixed_table_F_v1.json` | Frozen empirical table with SHA-256 provenance |

Both existing files retain `route_a_strict=False` by default.

The empirical table uses deterministic schedule replay across ten nominal training blocks, as permitted. It contains 2,222 nonzero floors. Both frozen artifacts reproduced byte-for-byte.

### Verification

| Check | Result |
|---|---|
| Future-prefix independence | PASS |
| Uncompressed baseline identity | PASS |
| Fail-closed commands and sensors | PASS |
| Depot synchronization | PASS — 389 trips preserved, including six shifted beyond 18,000 s |
| Real libsumo smoke | PASS — all six core arms through 4,500 s |
| Exact realized 0/1/5/60 s holds | PASS |
| Stage 0 pytest | **8 passed**, 3 warnings, 210.62 s |
| Targeted legacy tests | **24 passed** |
| Full legacy regression comparison | **442 passed, 43 pre-existing failures, zero new failures** |

The legacy suite has a Python 3.8 annotation collection incompatibility and missing historical data dependencies. I handled the annotation issue in memory and verified identical failure sets against the unchanged branch tip.

The strict actuator compensates for SUMO’s one-tick duration decrement, verified against recorded physical departure timestamps.

### Full-horizon smoke

A separate nominal A5 run completed through 27,000 seconds with 14,076 decisions.

| Passenger accounting | 24,000 s | 27,000 s |
|---|---:|---:|
| Registered | 15,079 | 15,079 |
| Completed | 14,747 | 14,747 |
| Waiting at stop | 321 | 321 |
| Other active | 11 | 11 |
| Reconciled | **100%** | **100%** |
| Capacity denials | 2,603 | 2,603 |
| Distinct denied passengers | 1,284 | 1,284 |

### Launch the 12-episode Pilot 1A batch

Run from the project root on `jtl110gpu` or `jtl110gpu2`.

```bash
PYTHONDONTWRITEBYTECODE=1 \
LD_PRELOAD=/usr/lib/x86_64-linux-gnu/libcurl.so.4 \
/home/erzhu419/anaconda3/envs/LSTM-RL/bin/python \
  -m bus_h2o.route_a.pilot_1a_runner \
  --blocks 9101 \
  --demands 1.00,1.25 \
  --arms A0_zero A1_h_H A2_causal_h_H_60 \
         A3_fixed_table_F_h_H A4_depot_p150_h_H \
         A5_depot_p150_causal_h_H_60 \
  --table empirical \
  --workers 10 \
  --horizon 27000 \
  --snapshots 24000,27000 \
  --output-dir pilot_1a_results
```

The runner generates fresh seed-9201 scenarios and writes per-episode JSON, `summary.csv`, and `matched_pairs.csv`. The full remote batch has not been launched.

### Git verification

`git status -s`

```text
 M bus_h2o/mdp_contract_v7.py
 M bus_h2o/sumo_env/rl_bridge.py
?? bus_h2o/route_a/
```

`git diff --stat`

```text
 bus_h2o/mdp_contract_v7.py    |  24 ++++-
 bus_h2o/sumo_env/rl_bridge.py | 204 +++++++++++++++++++++++++++++++++---------
 2 files changed, 181 insertions(+), 47 deletions(-)
```

The nine new package files remain untracked and are excluded from the diff statistics. `git diff --check` passed. No protected files were modified.