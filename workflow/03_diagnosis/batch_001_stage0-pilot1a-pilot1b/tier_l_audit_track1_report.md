# Tier-L forensic audit — Track 1

**Verdict: `BLOCK_P0`**

Audited branch `feat/route-a-overhaul`, commit `47f824b9d141632d532d1a9fd949ca1726f0503d`.

**One P0 blocking defect, four P1 findings, one P2 finding.** Hold the live 12-episode batch until the passenger denominator contract is corrected.

## 1. Hard-gate assessment

| Gate | Result | Evidence |
|---|---|---|
| 1. Zero look-ahead leakage | **PASS for Pilot 1A** | Both frozen artifacts reproduced byte-for-byte using exclusively nominal training seeds 1201–1210 and published schedules. |
| 2. Data contract and actuation | **PASS with P1** | Raw baseline precedes canonical clipping. Strict command and sensor failures propagate. Release verification needs strengthening. |
| 3. Depot synchronization | **PASS with P1** | All 389 scheduled trips preserved, 335 shifted exactly +150 seconds, six retained beyond 18,000 seconds. |
| 4. Passenger accounting | **FAIL — P0** | Registered passenger count replaces actual departed passenger count in welfare, completion and matched comparisons. |
| 5. Cluster execution | **PASS with P1** | Correct 12-job construction, 10 spawned workers and serial scenario generation. Independent concurrent invocations can collide. |

## 2. P0 — Blocking defect

### P0-01 — Incorrect welfare and completion denominator

**Affected code**

- [baseline_contract.py:197–237](bus_h2o/route_a/baseline_contract.py#L197-L237)
- [pilot_1a_runner.py:190–194](bus_h2o/route_a/pilot_1a_runner.py#L190-L194)
- [pilot_1a_runner.py:218–252](bus_h2o/route_a/pilot_1a_runner.py#L218-L252)

The implementation currently calculates:

```python
n = len(registered)
```

The established evaluation contract requires:

\[
Y_T=\frac{2W_T+V_T}{N_{\mathrm{dep}}},\qquad
R_{\mathrm{cmp}}=\frac{N_{\mathrm{complete}}}{N_{\mathrm{dep}}}.
\]

The canonical implementation confirms this in [evaluate_transit_v7.py:811–866](SimpleSAC/evaluate_transit_v7.py#L811-L866).

`matched_pair()` repeats the same denominator error through `len(left)`. Consequently, its decomposition identity can pass while reporting incorrect welfare.

**Independently reproduced using production accounting functions in memory at both 24,000 and 27,000 seconds.**

Two registered passengers, one departed and completed, one unstarted, ten accrued waiting seconds.

| Metric | Current implementation | Required |
|---|---:|---:|
| Denominator | 2 | 1 |
| Welfare | 10 s/pax | 20 s/pax |
| Completion | 50% | 100% |
| ΔY after halving waiting | −5 s/pax | −10 s/pax |
| Matched identity check | Passes | Should reject inconsistent cohort |

The actual 9201 manifests contain 15,079 and 18,741 passengers, with latest scheduled departure at 17,999.08 seconds. Full-horizon counts may therefore coincide. **The implementation does not enforce that equality.**

**Required fix before launch**

1. Record actual departed IDs and `departed_count`.
2. Require `registered_ids == departed_ids` at both scoring snapshots for this pilot, failing closed on disagreement.
3. Compute welfare, completion and unfinished membership using departed passengers.
4. Require identical departed cohorts across matched arms.
5. Add a regression fixture containing an unstarted registered passenger.

## 3. P1 — Important findings

### P1-01 — Packed actor observations remain horizon-dependent

[mdp_contract_v7.py:471–485](bus_h2o/mdp_contract_v7.py#L471-L485) still computes:

```python
decision_time_seconds / config.horizon_seconds
```

Identical physical observations at 3,600 seconds produced:

| Configured horizon | Encoded progress |
|---|---:|
| 24,000 | 0.150000 |
| 27,000 | 0.133333 |

The six Pilot 1A arms bypass this encoder. Their `choose_hold()` inputs are clean. Future learned actors require a fixed operating-clock normalization and strict propagation of `b_x`.

### P1-02 — Exact-release acceptance test is insufficient

[rl_bridge.py:1014–1058](bus_h2o/sumo_env/rl_bridge.py#L1014-L1058) correctly implements positive-only compensation.

Independent mocked actuation confirmed:

| Requested hold | Strict SUMO duration | Legacy duration |
|---:|---:|---:|
| 0 | 0 | 0 |
| 1 | 2 | 1 |
| 5 | 6 | 5 |
| 60 | 61 | 60 |

However, [test_stage0_fixtures.py:251–253](bus_h2o/route_a/test_stage0_fixtures.py#L251-L253) requires only one exact realization per command value.

Existing local smoke records contained zero-second commands with three seconds of realized dwell and 60-second commands with 62 seconds of realized dwell. These cases coincided with additional boarding.

This is consistent with open-door passenger service. It does not establish a compensation bug. Separate commanded holding from passenger-service overruns and validate every closed visit.

### P1-03 — Scheduled depot preservation lacks runtime launch verification

[depot_shift.py:26–65](bus_h2o/route_a/depot_shift.py#L26-L65) correctly preserves the operating schedule. However, [pilot_1a_runner.py:190–213](bus_h2o/route_a/pilot_1a_runner.py#L190-L213) never verifies that all 389 vehicles actually departed.

The bridge already tracks `departed_trip_ids`. Record actual launch timestamps and reconcile scheduled, departed and completed trip IDs. Also verify the execution host's bus and line XML hashes against frozen schedule provenance.

### P1-04 — Independent cluster invocations can race

The requested single invocation is correctly structured. Scenario generation finishes before the worker pool starts.

Concurrent invocations sharing filesystem roots can collide on deterministic `.partial` filenames and overwrite results.

Relevant locations:

- [build_passenger_scenarios.py:99–104](reproducibility/build_passenger_scenarios.py#L99-L104)
- [build_passenger_scenarios.py:284–286](reproducibility/build_passenger_scenarios.py#L284-L286)
- [pilot_1a_runner.py:256–276](bus_h2o/route_a/pilot_1a_runner.py#L256-L276)

Use distinct `--scenario-root` and `--output-dir` directories for independent launches on the two hosts.

## 4. P2 — Minor finding

**P2-01 — Matched decomposition uses floating-point tolerance.**

[pilot_1a_runner.py:246–252](bus_h2o/route_a/pilot_1a_runner.py#L246-L252) uses `math.isclose()` after normalization. Existing smoke comparisons reconciled within approximately \(4.2\times10^{-15}\) s/pax.

For an exact accounting identity, compare summed generalized passenger-seconds before dividing by the common denominator.

## 5. Independently verified evidence

### Frozen artifact provenance

| Property | Verified result |
|---|---|
| Training seeds | 1201–1210 exclusively |
| Training passenger XML files | 20 |
| Published schedule XML files | 2 |
| Training ride legs | 159,470 |
| Prior hourly bins | 2,295 |
| Structural zero bins | 387 |
| Fixed-table rows | 2,409 |
| Nonzero holding floors | 2,222 |
| Both artifacts reproducible byte-for-byte | **Yes** |

The empirical table uses deterministic training schedule replay. No dev, test or v20 seed contamination was found.

Strict mode bypasses realized arrival-rate initialization at [rl_bridge.py:508–513](bus_h2o/sumo_env/rl_bridge.py#L508-L513) and returns frozen prior rates at [rl_bridge.py:1293–1296](bus_h2o/sumo_env/rl_bridge.py#L1293-L1296).

### Baseline and depot integrity

- Identical clipped canonical observations correctly returned distinct raw baselines of **60 and 0 seconds**.
- Injected strict actuator, passenger-count and capacity failures raised `RuntimeError`.
- All 377 adjacent published trip gaps were preserved across 12 lines.
- Shifted launches included two at 18,030 seconds and four at 18,090 seconds.
- All 1,330 decisions in an existing A5 smoke record matched independently recomputed published targets, priors, baselines and commands.
- The causal A2/A5 activation window remains exactly `[3600, 18000)` in physical seconds.

### Cluster readiness

A read-only mocked CLI execution confirmed the following configuration.

| Item | Result |
|---|---|
| SUMO seed | 9101 |
| Passenger seed | 9201 |
| Demands | 1.00, 1.25 |
| Core arms | 6 |
| Generated scenarios | 2, before pool creation |
| Jobs | 12 |
| Workers | 10 |
| Multiprocessing | `spawn` |
| Local runtime binding | libsumo 1.25.0 |
| Snapshot times | 24,000 and 27,000 s |
| Expected episode JSON files | 12 |
| Expected summary data rows | 24 |
| Expected matched-pair data rows | 60 |
| Estimated total JSON volume | 135–155 MB |

The CLI additionally requires `--output-dir`. Episode JSON publication uses atomic replacement. Full decision histories remain outside the multiprocessing result queue.

## 6. Final disposition

| Severity | Count |
|---|---:|
| P0 | **1** |
| P1 | 4 |
| P2 | 1 |

The causal prior, fixed table, strict actuation path and depot generator are sufficiently supported for the six-arm pilot. The scoring denominator remains a blocking scientific-contract defect.

This audit used read-only source inspection, in-memory reconstruction, four directly executed non-writing fixtures, mocked fault injection and existing local smoke outputs. Neither remote host was inspected directly. No live simulation was launched, and no files were modified.

**Final verdict: `BLOCK_P0` — correct P0-01 and repeat the accounting acceptance check before launching Pilot 1A.**