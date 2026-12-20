# Independent Tier-L Recheck — Round 2

**All four original P0s are resolved. No new P0 was identified. Three P1s remain partially open.**

Verified branch `feat/route-a-overhaul`, exact HEAD `f557979d966b3e94f32edba35f8e729b415577f2`, and the complete 14-file diff (+882/−220). `git diff --check` passed.

All verification was read-only. I reused compiled inputs, disabled simulation file output, and captured diagnostic writes in memory.

## P0 verification

| ID | Status | Independent evidence |
|---|---|---|
| P0-01 | **PASS** | Replayed all 16 center cases with SUMO 1.25.0. Independently tracked onboard-ID changes across 22,400 visits, including 2,240 terminal visits and 4,244 visits with exchanges at or after decision time. Zero premature departures. Exact fast/SUMO agreement. |
| P0-02 | **PASS** | Injected one teleport and one missed alighting separately. Both raised `RuntimeError` before returning metrics and produced correct rejection metadata. |
| P0-03 | **PASS** | Paired pre-entry observations matched in both engines with cross-line information enabled and disabled. Nominal arrival rate was 0.093333 passengers/s at 276 seconds across demand regimes. |
| P0-04 | **PASS** | All 36 timetable combinations retained identical 144 tail launches and 533 total trips. Minimum boundary gap was 120 seconds. All 6,031 archived A0 continuation commands matched `h_H`. A fresh +300-second fast continuation also matched on all 6,234 continuation decisions. |

The original P0-01 counterexample now departs at **186 seconds**, following its final boarding at 183 seconds.

The regenerated Network B coordination results also reconciled, including paired optimal actions of 0 versus 15 seconds and matched MPC gains of 0.452951 coupled versus exactly zero uncoupled.

## Remaining P1 findings

### P1-02 — Partial — Network B drain boundary mismatch

`network_b/fast_sim.py:218–224` processes events at the horizon itself. `network_b/sumo_runner.py:145–149` observes physical events through the preceding tick.

I reproduced the discrepancy using otherwise default Network B configuration and zero holding.

| Horizon | Fast | SUMO |
|---:|---|---|
| 13,310 | Reject | Reject |
| 13,311 | **Accept** | **Reject** |
| 13,312 | Accept | Accept |

At 13,311 seconds, SUMO still reports `B_EB_034` active. Fast simulation returns admissible metrics.

Changsha drain validation passed, including rejection of missing trip IDs and timestamps. The archived episode reconciled to 533 completed trips, 444 matches and a fleet lower bound of 89.

### P1-03 — Partial — Inherited `step()` still bypasses the mask

`envs/all_lines_sim_env.py:303–311,364–368` correctly rejects non-pending commands through `step_to_event()`.

However, the inherited public `step()` reaches `sim_core/sim.py:1721–1725,1811–1818` without that validation.

At time 1204, with only `('7X', 2)` pending and `CausalResourceMask(0)`, I executed:

```python
env.step({"122S": {0: 60}})
```

The isolated bus remained held until 1264. Mask spending stayed zero and the log remained unchanged at 48 entries.

The original bypass therefore remains reachable through another public entry point.

### P1-08 — Partial — Residual output collisions

`route_a/pilot_1a_runner.py:387–415,488–493`

Core and background CSV separation works correctly. Explicit continuation, shock, service-v2 and hold-cap variants receive distinct episode JSON names.

Two collisions remain:

- Diagnostics alone implicitly enables service v2 but retains the legacy JSON filename.
- Successive shock or continuation variants sharing an output directory overwrite the fixed-name comparison CSVs.

## Other P1 verification

| ID | Status | Evidence |
|---|---|---|
| P1-01 | **PASS** | Independently reconciled 19,830 completed / 22,526 departed = **88.0316%**, from 24,145 registered passengers. |
| P1-04 | **PASS** | Snapshot and restored indices remained independent under mutation. |
| P1-05 | **PASS** | Fresh seed-1202 closed-floor training rejected a seed-1201 overlay. Matching provenance and table digest passed. |
| P1-06 | **PASS** | Identical observations under hidden demand labels 0.75, 1.0 and 1.25 with fixed physical inputs. |
| P1-07 | **PASS** | Repeated resets preserved identical background manifests, including 9,046 riders at nominal demand. Changing the background seed changed the manifest as expected. |

## Final assessment

| Severity | Original | Remaining |
|---|---:|---:|
| P0 | 4 | **0** |
| P1 | 8 | **3 partial** |

The three residual P1 findings warrant follow-up regression tests. None invalidated the verified default benchmark or common-continuation results.

I did not rerun the complete 152-test suite or a fresh full-day Changsha SUMO episode. Changsha verification combined archived live evidence with fresh fast simulations and targeted fault injection. No files were modified.

**PASS_FOR_SERVICE_V2_SUMO (P0=0)**