# Independent Tier-L Forensic Audit — Round 2

**Decision: BLOCK**

| Severity | Count |
|---|---:|
| P0 | **4** |
| P1 | 8 |
| P2 | 2 |

Verified branch `feat/route-a-overhaul` and exact HEAD `ed5ffc645174b3825712a5d27a3355da4d4f1fb9`. Audited `f1ddc4bc..ed5ffc64`.

The Changsha mandatory-service repair passed the physical tests I performed. Four blocking defects remain in continuation comparability and Network B integrity.

All file references below are relative to `bus_h2o/`. No files were modified.

## P0 — Blocking findings

### P0-01 — Network B releases vehicles before passenger exchange completes

**Location:** `network_b/sumo_runner.py:62-116`, `network_b/fast_sim.py:122-169,235-245`, `network_b/test_network_b.py:329-335`.

Network B's SUMO actuator never tracks the final exchange deadline. It permits departure once the mandatory passenger IDs have cleared and the minimum dwell has elapsed.

The fast simulator reproduces this defect. `_exchange()` extends an existing release deadline, but `apply_hold()` subsequently initializes the deadline without incorporating unfinished exchange work.

I replayed all 16 center cases with **SUMO 1.25.0**, independently recording physical onboard-ID changes.

| Measurement | Result |
|---|---:|
| Physical stop visits | 22,400 |
| Departures before final exchange tick + 3 seconds | **16,690** |
| Affected nonterminal visits | 14,450 |
| Affected terminal visits | 2,240 |
| Recorded missed alightings | 0 |
| Recorded teleports | 0 |

Concrete example under zero holding:

| Bus | Stop | Arrival | Last boarding | Departure | Earliest valid departure |
|---|---|---:|---:|---:|---:|
| `A_EB_000` | `A_EB_in0` | 169 | 183 | 184 | **186** |

The applicable physical exchange rule is documented in `route_a/service_v2.py:3-4,73-78,149`.

Both engines agree because they implement the same premature release. Existing agreement tests therefore miss this defect.

**Required repair:** Track exchange completion independently in both engines and enforce the complete departure inequality, including terminal and late-boarder cases. Regenerate the Network B benchmark afterward.

### P0-02 — Network B accepts teleport-contaminated results

**Location:** `network_b/sumo_runner.py:134,154-163,221-228`, `network_b/manifest.py:225-234`, `network_b/coordination_probes.py:104-112`.

The runner accumulates teleport counts without rejecting positive values. Output reconciliation checks passenger identities, exchanges and fleet durations, which cannot independently exclude every inter-stop vehicle teleport.

I injected one diagnostic teleport count into an otherwise unchanged live replay. The runner completed reconciliation and returned:

- `teleports = 1`
- `missed_alightings = 0`
- `Y_core = 790.3571875`

This was deliberate diagnostic fault injection. All 16 unmodified replays recorded zero teleports.

**Required repair:** Reject any transit teleport or missed alighting before returning admissible benchmark metrics. Retain diagnostic evidence for failed episodes.

### P0-03 — Network B exposes the evaluation demand multiplier through observations

**Location:** `network_b/manifest.py:93-104,265-289,310-337`, `network_b/fast_sim.py:41,153`, `network_b/sumo_runner.py:24,99`.

`ServiceTracker` derives arrival rates, captive rates, predicted dwell and downstream ETAs directly from the scenario's demand-generating parameters.

This affects even the restricted controller with `can_use_cross_line=False`.

I reproduced the following paired worlds with seed 2, headway 600, `rho=0`, and `transfer_share=1`.

| Pressure | Decision time | First passenger entry | Exposed arrival rate |
|---|---:|---:|---:|
| 0.6 | 276 | 300 | 0.056000 |
| 1.4 | 276 | 300 | 0.130667 |

The controller distinguishes the demand regimes before a single passenger enters.

A separate default-composition experiment produced backward headways of 614 versus 627 seconds at time 10, also before passenger entry.

**Required repair:** Separate the frozen forecasting prior from the evaluation manifest's demand parameters. Apply it consistently to rates and ETA construction. Explicitly isolate any oracle-rate analytic experiment.

### P0-04 — Published timetable optimization changes supposedly common continuation supply

**Location:** `route_a/continuation.py:30-48,177-215`, `sim_core/sim.py:1007-1016`, `route_a/planned_comparators.py:236-250,269-279`.

Both engines reconstruct tail departures using each candidate's redesigned final core launches.

I evaluated the actual published timetable and supported offsets.

| Published offset | Core trips | Tail trips | First `705S` tail departure |
|---:|---:|---:|---:|
| −150 | 389 | 143 | 18,570 |
| 0 | 389 | **144** | 18,720 |
| +75 | 389 | **139** | 18,795 |
| +150 | 389 | **139** | 18,030 |
| +300 | 389 | **139** | 18,180 |

Consequently, `fit_timetable_s_star()` can compare candidates with different downstream vehicle supply and recovery opportunities.

Continuation control also remains arm-dependent after 18,000 seconds at `route_a/pilot_1a_runner.py:120-145,241-244`. In archived A0 states, 951 tail-trip decisions had positive `h_H` recommendations while A0 continued commanding zero.

**Required repair:** Freeze the original tail slots once, validate or taper redesigned core departures against that fixed boundary, and enforce a common continuation controller across comparison arms.

---

## P1 — Confirmed follow-up defects

| ID | Finding and evidence | Location |
|---|---|---|
| **P1-01** | **Incorrect departed denominator at 24,000 seconds.** `R_phys_24000` uses the full registered cohort, including future background departures. The archived A0 case gives combined completion **82.44%** where the departed denominator gives **88.36%**. | `route_a/continuation.py:317-339,347-359` |
| **P1-02** | **Incomplete fleet service can receive a valid score.** Continuation skips full-trip validation even at drain. The service audit examines completed trips only, and unavailable fleet matching is silently omitted. Network B fast simulation similarly accepts a stressed run with 38 active buses and 2,782 onboard riders at the horizon, while its SUMO runner rejects incomplete service. | `route_a/pilot_1a_runner.py:247-258,279-305`, `sumo_env/rl_bridge.py:939-944,989-992`, `route_a/planned_comparators.py:189-199`, `network_b/fast_sim.py:202-204,256-268` |
| **P1-03** | **Fast resource-mask bypass.** At time 1204, only `('7X',2)` was offered for control. Sending `{('122S',0):60}` held an isolated bus until 1264 despite `CausalResourceMask(0)`, with zero spending and zero corresponding log entries. Reject commands for buses without pending observations. | `envs/all_lines_sim_env.py:313-353`, `sim_core/bus.py:398-404,751-755,788` |
| **P1-04** | **Network B fork aliasing.** `_copy()` explicitly preserves the mutable `trips` and `people` dictionaries through the deepcopy memo. Both snapshot dictionaries are identical by object identity to live dictionaries. Clearing a snapshot index also clears the live index. | `network_b/fast_sim.py:37-38,67-79` |
| **P1-05** | **Training-fold provenance mismatch.** An overlay trained with `(1201,)` accepted a closed-floor vote trained with `(1202,)`. The selected vote contained 1,190 cells while overlay training provenance listed only 1201. Non-nominal seeds remain rejected. | `route_a/planned_comparators.py:286-298,308-311` |
| **P1-06** | **Indirect demand-label dependence in fast observations.** Holding the passenger tape, physical runtime scale and distance fixed, changing the observation-profile selector from 1.0 to 1.25 changed the same backward headway from 189.3768 to 263.0444 seconds. This inherited calibration path requires separation from label-blind actor inputs. | `envs/all_lines_sim_env.py:71-75,126,197-200`, `sim_core/sim.py:1282-1300`, `sim_core/bus.py:922-930` |
| **P1-07** | **Unfrozen continuation without `scenario_dir`.** Repeated resets with explicit seed 1201 produced 9,046 then 9,082 background riders and different episode-prefixed IDs. The scenario-backed path correctly freezes its manifest before reset. | `sim_core/sim.py:990-994,1347-1353,1370-1373,1389-1392,1641` |
| **P1-08** | **Continuation reporting loses cohort separation.** The CLI worker returns only general snapshots to the comparison writer. `summary.csv` and `matched_pairs.csv` consequently report combined departed-population effects without the protected core contrast. Shock and continuation variants also reuse identical output filenames within a shared output directory. | `route_a/pilot_1a_runner.py:359-370,382-414,468-474` |

### P1-01 — Independent denominator reconciliation

The discrepancy is measurable in the existing full-day A0 continuation evidence.

| Cohort | Completed at 24k | Departed at 24k | Registered | Reported | Departed-based |
|---|---:|---:|---:|---:|---:|
| Core | 14,863 | 15,079 | 15,079 | 98.57% | 98.57% |
| Background | 5,041 | 7,447 | 9,066 | 55.60% | **67.69%** |
| Combined | 19,904 | 22,526 | 24,145 | 82.44% | **88.36%** |

The final welfare ledger retained all 24,145 passengers, including 953 unfinished journeys and 104 unfinished core journeys. I found no silent removal of those riders.

## P2 — Advisory findings

- **P2-01 — Mutable process-wide empirical table.** `route_a/fixed_table.py:98-111` caches a mutable dictionary, while `route_a/pilot_1a_runner.py:270-272` records the disk artifact digest. An in-memory modification changes subsequent decisions without changing recorded provenance. The new `FixedFloorTable` implementation avoids this problem.
- **P2-02 — Process-wide RNG restoration.** `envs/all_lines_sim_env.py:285-299` rewinds global Python and NumPy RNGs. Sequential fork replay succeeds, but interleaved independent environments or stochastic policies can interfere through these generators.

---

## Verified checklist results

### 1. Changsha physical service — PASS on tested paths

I found no reproducible missed-alighting, wrong-stop-exit, premature-release or transit-teleport masking defect in Changsha v2.

Relevant protections:

- Frozen arrival queue and first-tick boarding reconstruction — `route_a/service_v2.py:105-125`.
- Close cancellation following late acceptance — `route_a/service_v2.py:134-155`.
- Mandatory readiness, actual departure and terminal validation — `route_a/service_v2.py:158-200`.
- Bus teleport rejection and physical completion verification — `sumo_env/rl_bridge.py:1164-1173,1307-1311`.
- Isolated and terminal zero-hold protection — `sumo_env/rl_bridge.py:1530-1535`.
- Fast serial exchange and terminal retirement — `sim_core/bus.py:314-323,340-361,599-615,807-816`.

The arrival-time obligation remains frozen. Late passengers can extend actual exchange work, with finite vehicle capacity bounding further boarding.

Fresh SUMO 1.25.0 close-tick fixture results:

| Hold \(a\) | \(t_m\) | Actual departure | Completed |
|---:|---:|---:|---:|
| 0 | 804 | 811 | 11/11 |
| 1 | 804 | 812 | 11/11 |
| 2 | 804 | 813 | 11/11 |
| 5 | 804 | 816 | 11/11 |
| 15 | 804 | 826 | 11/11 |
| 30 | 804 | 841 | 11/11 |
| 60 | 804 | 871 | 11/11 |

Every tested departure satisfied

\[
t_{\mathrm{move}}\geq\max(t_m+a,t_{\mathrm{last\ exchange}}).
\]

The separate full-capacity fixture produced 50 alightings, 50 boardings, five legitimate denials and eventual completion of all 110 riders.

Existing full-day A0 XML evidence independently reconciled 19,396 stop departures, 533 terminal visits and 24,434 physical ride exits. Eight background road vehicles teleported. None were transit vehicles.

### 2. Shock integrity and causal prior — PASS on tested paths

`route_a/shocks.py:42-71,82-102`, `route_a/continuation.py:128-169,253-274`, `route_a/causal_prior.py:48-88`.

The inspected pulse transformation preserved passenger IDs, counts, OD and ride eligibility. Exactly 516 passengers moved by the prescribed 600 seconds in each pulse direction.

Fresh paired A2 replays produced identical serialized pre-shock observations and actions within each engine.

| Shock | Common prefix cutoff | SUMO decisions | Fast decisions |
|---|---:|---:|---:|
| Early pulse | 6,300 | 3,139 | 3,108 |
| Late pulse | 6,900 | 3,727 | 3,722 |
| Primary speed drop | 8,400 | 5,195 | 5,180 |
| Validation speed drop | 10,800 | 7,232 | 7,223 |

SUMO included normal background road traffic. The nominal fast continuation contained 24,145 unique journeys with unchanged OD across all four interventions.

The extended arrival-rate prior correctly copies nominal training hour five into hours six and seven.

### 3. Fleet matching — PASS

`route_a/fleet_blocks.py:16-24,45-83,108-145`.

The implementation constructs forward-only compatibility edges between strictly positive-duration trips, computes genuine maximum bipartite matching, and uses actual launch and completion timestamps.

The archived SUMO timestamps reconciled exactly against `tripinfo.xml`.

\[
n_{\mathrm{trips}}-|\mathcal M_{\max}|=533-444=\boxed{89}.
\]

Peak active vehicles were 75. The same-line-only lower bound was 95.

The mask's projection arithmetic applies the same feasible limit to the baseline and proposal. P1-03 concerns its actuator integration.

### 4. Forking and Network B mathematics — PARTIAL PASS

- **Changsha fork:** Exact pending-decision replay, passenger accounting and mask-log identity passed. No mutable simulation-graph alias was found. `envs/all_lines_sim_env.py:273-299`.
- **Network independence:** No Changsha file dependency was found in the Network B implementation.
- **Analytic formula:** `network_b/baselines.py:41-50` correctly implements

\[
a^*=\Pi_{[0,\min(60,g_+)]}
\left[\frac{g_+-g_-}{2}-\frac{w_i n}{2w_q\lambda}\right].
\]

- **Paired-world probe:** Realized optimal grid actions changed from 0 to 30 seconds.
- **Matched MPC negative control:** Recomputed coupled information gain was 0.4796875 seconds/passenger, with exactly zero uncoupled gain. `network_b/coordination_probes.py:67-101`.

These numerical probe results require regeneration following P0-01 and P0-03.

### 5. Legacy defaults and frozen assets — PASS

The opt-in flags retain their false defaults at `sumo_env/rl_bridge.py:85-102`, `envs/all_lines_sim_env.py:48-49`, `sim_core/sim.py:808-831`, and `sim_core/bus.py:39-41`.

All inspected legacy alignment and Stage 0 regression checks passed.

| Protected asset | Verification |
|---|---|
| `causal_arrival_rate_prior_v1.json` | Unchanged Git blob `93f60040…` |
| `fixed_table_F_v1.json` | Unchanged Git blob `447497ac…` |
| `SUMO_ruiguang` | Clean parent-repository status, 34 tracked files |

### Evidence limitations

Fresh execution used the pinned libsumo 1.25.0 runtime, existing compiled inputs and in-memory XML streams with file-writing diagnostics disabled. Full-day Changsha reconciliation used existing archived outputs. I did not regenerate the complete Changsha sentinel suite or execute file-writing pytest fixtures.

The four P0 findings are sufficient to withhold Track 3 clearance.

**BLOCK_SERVICE_V2_SUMO (P0=4) — P0-01, P0-02, P0-03, P0-04**