**All three residual P1 defects are closed. Changsha Pilot 1C remains NO-GO under both budgets. Network B passed the live SUMO 1.25.0 transfer verification.**

The implementation and regenerated evidence are in the requested worktree.

### Evidence package

- [Track 3B verification and test inventory](bus_h2o/route_a_control_screen/diagnostics/track3b_verification.md)
- [Changsha control screen](bus_h2o/route_a_control_screen/diagnostics/changsha_control_screen_report.md) · [JSON](bus_h2o/route_a_control_screen/diagnostics/changsha_control_screen_report.json)
- [Block 9101 fast counterpart — all 16 episodes](bus_h2o/route_a_control_screen/diagnostics/changsha_b9101_fast_counterpart.json)
- [Network B control and SUMO transfer report](bus_h2o/route_a_control_screen/diagnostics/network_b_control_screen_report.md) · [JSON](bus_h2o/route_a_control_screen/diagnostics/network_b_control_screen_report.json)

### Changsha findings

- **Horizon instability resolved.** All 1,728 doubled-setting replays passed. Doubling H alone produced zero mean cost change. The maximum change across all settings was 0.523287 s/pax, with zero rank reversals.
- **Background harm substantially reduced.** At 1.25× demand on `s_star`, uncapped harm fell from +79.47 to **+2.83 s/pax**, and capped harm fell from +34.75 to **+1.79 s/pax**.
- **The improvement carries a trade-off.** Both training-only fits selected a 12-headway reserve. Neither candidate grid fully satisfied the training safeguard. Uncapped MPC still harmed high-demand interior passengers. Capped MPC passed the held-out welfare safeguards but missed the gain and information-value requirements.
- `F_closed_v2.json` remained byte-identical. The selected timetable and executable overlay tables remained unchanged. Updated scores, provenance and controller fits required regenerating `s_star_v2.json` and `P_s_v2.json`.

### Network B findings

`L0_MPC` matched or beat own-line control in **56/56 six-day cell means**. `L_MPC` beat every baseline and its restricted twin in **16/16 coupled recurring cell means**, with 70/96 individual day-cell wins.

The final 32 native SUMO episodes matched all **35,840 stop visits and 143,360 passenger records** exactly. Premature departures, missed alightings, teleports and SUMO warnings were all zero.

I used the specified −90 s lower delay limit and SUMO-compatible integer approach times. The uncoupled control uses separate carrier lanes. An initial transfer check exposed a rear-berth timing discrepancy, which was corrected with two-bus regressions before rerunning all 32 episodes without retuning the controllers.

### Verification limits

**135 tests passed, zero failed, and 34 remained unrun.** The excluded Changsha sibling repository contains required inputs for 27 tests. Seven offline tests additionally require the configured HDF5 and pinned line XML. I respected the repository boundary and used verified independent fixtures where available.

`git diff --check` passed. No new temporary files remain in the worktree. The pre-existing nested dataset symlink was preserved. Full Milestone #2 certification remains open pending the unavailable test coverage.

### Final scorecard

| Closure | Status | Dedicated tests |
|---|---|---:|
| P1-02 — strict drain boundary | PASS — reject 13310/13311, accept 13312 | 3 |
| P1-03 — public `step()` bypass | PASS | 3 |
| P1-08 — effective service naming and CSV isolation | PASS | 7 |
| Network B suite | PASS | 51 |
| Control screen suites | PASS | 35 |
| Route A suites | Partial coverage | 49 |
| **Total** | **135 passed, 34 unrun** | **169 collected** |

**Changsha.** Gains are pooled s/pax. Deltas compare `L_MPC` against `P_s` at 1.25× demand, the worst background demand for every row. Completion deltas use percentage points.

| Regime | Plan | G_plan | G_overlay | G_live | G_net | ΔInterior | ΔBackground | ΔR24 | ΔRfinal | Stability | Gate |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| continued | s_star | 26.02 | 68.66 | 9.40 | −2.06 | +12.63 | +2.83 | −0.0309 | −0.0270 | PASS | NO-GO |
| continued | s_0 | 26.02 | 81.70 | 4.49 | −7.29 | +28.18 | +2.43 | −0.0449 | −0.0479 | PASS | NO-GO |
| continued_180 | s_star | 26.55 | 25.14 | 4.74 | +8.14 | −19.02 | +1.79 | +0.0097 | +0.0119 | PASS | NO-GO |
| continued_180 | s_0 | 26.55 | 26.62 | 3.71 | +7.97 | −15.38 | +1.12 | +0.0035 | +0.0062 | PASS | NO-GO |

**Network B.** Coupled costs use ρ = 0.5 and pressure = 1.0. Full fast estimates cover days 9941–9946. Matched fast and SUMO estimates cover 9941–9942. DD equals coupled gain minus uncoupled gain. Telemetry lists missed alightings, teleports and maximum absolute fast–SUMO cost difference.

| H / σ | Engine | Zero | Own-line | L0_MPC | L_MPC | G_live | Own − L | Uncoupled G | DD | Telemetry |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 360 / 75 | Fast, six days | 666.375 | 633.915 | 631.435 | 618.969 | 12.466042 | 14.945781 | 0.000000 | 12.466042 | — |
| 360 / 75 | Fast, matched | 665.104 | 628.039 | 627.649 | 616.050 | 11.599219 | 11.989062 | 0.000000 | 11.599219 | — |
| 360 / 75 | SUMO 1.25.0 | 665.104 | 628.039 | 627.649 | 616.050 | 11.599219 | 11.989062 | 0.000000 | 11.599219 | 0 / 0 / 0.000000 |
| 600 / 120 | Fast, six days | 854.761 | 828.636 | 825.886 | 814.898 | 10.987240 | 13.737413 | 0.000000 | 10.987240 | — |
| 600 / 120 | Fast, matched | 843.466 | 823.871 | 818.853 | 810.055 | 8.797135 | 13.815104 | 0.000000 | 8.797135 | — |
| 600 / 120 | SUMO 1.25.0 | 843.466 | 823.871 | 818.853 | 810.055 | 8.797135 | 13.815104 | 0.000000 | 8.797135 | 0 / 0 / 0.000000 |