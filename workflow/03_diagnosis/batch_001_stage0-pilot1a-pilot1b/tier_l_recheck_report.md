# PASS_FOR_PILOT_1A (P0=0)

**Branch** `feat/route-a-overhaul` · **HEAD** `90f4bb62`

Inspected the complete commit diff across all five modified files. No new P0 defects identified.

| Finding | Verdict | Evidence |
|---|---|---|
| P0-01 | **PASS** | Exact departed IDs govern Y, W, V, completion and unfinished membership. Full-horizon cohort equality is enforced. [baseline_contract.py:203–260](bus_h2o/route_a/baseline_contract.py#L203-L260), [pilot_1a_runner.py:161–173](bus_h2o/route_a/pilot_1a_runner.py#L161-L173) |
| P2-01 | **PASS** | Matched comparisons reject mismatched cohorts and reconcile exact raw passenger-seconds before normalization. [pilot_1a_runner.py:244–289](bus_h2o/route_a/pilot_1a_runner.py#L244-L289) |
| P1-01 | **PASS** | Strict encoding uses the fixed 24,000-second clock. Legacy normalization remains unchanged. [mdp_contract_v7.py:471–488](bus_h2o/mdp_contract_v7.py#L471-L488) |
| P1-02 | **PASS** | Every closed smoke-test visit must satisfy realized hold ≥ commanded hold. Longer overruns require boarding evidence. [test_stage0_fixtures.py:302–308](bus_h2o/route_a/test_stage0_fixtures.py#L302-L308), [347–359](bus_h2o/route_a/test_stage0_fixtures.py#L347-L359) |
| P1-03 | **PASS** | Both local XML hashes match frozen provenance. Actual launch timestamps are recorded and exact 389-trip departure/completion sets enforced. [pilot_1a_runner.py:152–173](bus_h2o/route_a/pilot_1a_runner.py#L152-L173), [215–220](bus_h2o/route_a/pilot_1a_runner.py#L215-L220), [rl_bridge.py:1125–1149](bus_h2o/sumo_env/rl_bridge.py#L1125-L1149) |
| Missed alighting | **PASS** | Actual departure onboard IDs and current ride destinations correctly distinguish direct and transfer legs. Strict-only instrumentation preserves SUMO physics and legacy behavior. [rl_bridge.py:678–695](bus_h2o/sumo_env/rl_bridge.py#L678-L695), [727–745](bus_h2o/sumo_env/rl_bridge.py#L727-L745), [baseline_contract.py:126–153](bus_h2o/route_a/baseline_contract.py#L126-L153) |

### Independent read-only verification

Reconciled existing six-arm smoke outputs directly.

- **8,890** closed visits, **zero under-holds**.
- Five extended overruns, all accompanied by boarding.
- **12/12** accounting snapshots reconciled.
- **30/30** matched comparisons reconciled exactly.
- Both host schedule SHA-256 hashes matched.

The full-horizon guards and positive missed-alighting cases were verified through source and regression-fixture inspection. No pytest rerun, live simulation or file modification was necessary.

P1-04 remains outside the requested scope.

**Final verdict — `PASS_FOR_PILOT_1A (P0=0)`.**