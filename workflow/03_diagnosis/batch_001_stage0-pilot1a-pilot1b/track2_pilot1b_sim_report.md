Implemented Pilot 1B in the isolated worktree. All changes are within the whitelist, and `route_a_aligned=False` remains the default.

**The high-demand Random Beta sign reversal is fixed. Fidelity equivalence remains unproven.**

### Benchmark results

Completed 315 episodes across seven simulator variants and five seeds, with ten archived SUMO reference blocks.

| Demand | Policy | Legacy ΔY | Aligned ΔY | SUMO ΔY | Aligned gap |
|---|---|---:|---:|---:|---:|
| 1.25× | Random Beta | +42.81 | **−52.81** | −28.98 | −23.82 |
| 1.25× | Random Uniform | +111.11 | **+9.60** | +13.45 | −3.85 |
| 1.25× | Headway 0.5 | −9.99 | −22.20 | −12.70 | −9.50 |
| 1.25× | `h_H` | −5.91 | −28.00 | — | — |
| 1.25× | Causal `h_H+60` | −178.53 | −200.14 | — | — |
| 1.00× | Headway 0.5 | −16.26 | −14.16 | −16.32 | +2.16 |
| 1.00× | Random Beta | +60.09 | +10.60 | +26.44 | −15.84 |

All values are seconds per passenger relative to zero holding. The archive lacks SUMO references for the two gain-one policies.

### Root cause

The dominant mechanism was **competition between boarding and alighting for the same 2.5-second service clock**.

Live SUMO probes confirmed that insufficient service time can carry riders past their intended stop, consuming downstream capacity. Random holding alleviates this effect.

| High-demand Beta ablation | ΔY |
|---|---:|
| Legacy | +42.81 |
| Keyed runtime | +60.12 |
| Keyed + shared boarding | +50.43 |
| Keyed + shared + boarding clock | +63.65 |
| Add serial alighting | **−60.65** |
| Add decision-time neighbors | **−52.81** |

Serial alighting changed the Beta response by **−124.30 s/pax**, including −99.79 seconds of weighted waiting time.

### Verification

- **44/44 new tests passed**, including three live libsumo fixtures.
- **35/35 overlapping legacy episodes reproduced archived metrics exactly**, with maximum absolute error 0.0.
- All 315 episodes passed journey partition, ledger and service checks.
- All 54 existing simulator-related tests passed with restored read-only calibration assets.
- The broader legacy suite retained identical pre-existing failures before and after changes. Python 3.8 annotation compatibility, missing worktree assets and the frozen manuscript audit prevent an entirely clean run.
- `git diff --check` passed. No protected files were edited.

### Deliverables

- [Complete 63-row fidelity table and ablations](bus_h2o/route_a_sim/diagnostics/pilot_1b_fidelity_report.md)
- [Machine-readable diagnostic report](bus_h2o/route_a_sim/diagnostics/pilot_1b_fidelity_report.json)
- [Benchmark runner](bus_h2o/route_a_sim/pilot_1b_fidelity.py)
- [Acceptance fixtures](bus_h2o/route_a_sim/test_sim_alignment.py)

The complete table, Git status and diff statistics were printed during verification.

**Pilot 1B recommendation — retain the aligned simulator for further validation.** All five comparable response signs now agree with SUMO, but none satisfies both prospective equivalence intervals. The remaining Beta discrepancy is predominantly waiting time. Signal-phase interactions, berth conflicts and missed-transfer recovery remain approximate. The archived SUMO reference uses 1.27.1, while the requested local environment uses 1.25.0.