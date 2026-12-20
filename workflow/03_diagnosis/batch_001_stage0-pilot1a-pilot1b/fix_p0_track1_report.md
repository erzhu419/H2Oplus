Implemented **P0-01, P1-01 through P1-03, P2-01**, and missed-alighting instrumentation on `feat/route-a-overhaul`.

- Welfare, completion, and matched comparisons now use actual departed passengers, with exact raw passenger-second reconciliation.
- Strict observations use the fixed 24,000-second operating clock.
- Every closed smoke-test visit is checked for under-holding.
- Host schedule hashes and all 389 trip launches and completions are verified.
- Missed alightings are recorded per decision, per snapshot, and in `summary.csv`.

### Verification

| Check | Result |
|---|---:|
| Stage 0 fixtures | 15 passed, 3 deprecation warnings |
| Simulator alignment | 44 passed |
| Additional legacy and v7 tests | 20 passed |
| Closed visits checked | 8,890, zero under-holds |
| Matched comparisons reconciled | 30/30 |
| `git diff --check` | Passed |

A separate **bus-only SUMO check** at 1.25× demand reconciled all 18,741 passengers and 389 trips at both scoring horizons. It detected 1,259 missed alightings across 1,250 distinct passengers.

**Git verification:** Only the five whitelisted files changed, with 326 insertions and 54 deletions. Existing untracked files remain untouched. Legacy defaults are preserved.

The full 12-episode production batch was not launched. P1-04 remains outside the requested scope.