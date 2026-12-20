# Forensic audit — T-ITS-26-10-6104, Route A

**Read-only audit completed.** No files were modified and no new SUMO simulations were run. I inspected the evaluation implementations, frozen protocols, development results, checkpoints, passenger XMLs, replay CSVs and simulator-validation artifacts. All 1,350 original formal evaluation JSONs passed their recorded SHA-256 checks.

All paths below are relative to `/home/erzhu419/mine_code/sumo-rl/H2Oplus/`, unless indicated otherwise.

## Executive findings

| Question | Finding |
|---|---|
| Was Eq. (14) evaluated independently? | **Yes, in v16**, with 45 development episodes. v15 tested uniform scaling only. |
| Is the 60-s rule principally a last-bus intervention? | **No.** At nominal demand, 98.18% of activations occur on non-final trips. |
| What mechanism is supported? | Substantial downstream service-time shifts, combined with demonstrable capacity constraints. Individual boarding causes remain unobserved. |
| Is \(N_{\mathrm{dep}}\) invariant? | **Yes**, within every matched scenario across all 1,410 evaluations. |
| Can calibration modification be measured? | **Yes, offline.** I recomputed 49.3373% using the five frozen actors. Exact full on-policy rates require additional traces. |
| Are all nine controllers' episode endpoints available? | **Yes.** All 1,350 original JSONs are local. The manuscript CSV contains only 300. |
| Are intervention-fidelity outcomes available? | **Yes.** All 480 simulator and SUMO observations are retained. However, 10 of 21 intervention–demand comparisons have opposite response signs. |
| Most serious newly identified issue | The arrival-rate feature uses realized future passenger demand. The manuscript also combines v6 zero-hold fidelity statistics with v7 intervention evidence. |

---

## 1. Exact development lineage

### 1.1 Chronological results

The development screens used five actor seeds, 6201–6205, three environment blocks and demand multipliers 0.85, 1.00 and 1.15. Each tested variant therefore has **45 endpoint episodes**.

The following are arithmetic episode means at the nominal 25,000-event checkpoint. I recomputed the v14–v17 completion and unfinished counts directly from the episode JSONs, independently of their learning-curve summaries.

\(Y\) is generalized seconds per departed passenger, \(R\) is completion percentage and \(U\) is unfinished passengers per episode. ★ marks the predesignated candidate.

| Version | Execution or training variant | \(Y\) | \(R\) (%) | \(U\) |
|---|---|---:|---:|---:|
| v14 | Raw actor, terminal LR zero | 2519.8361 | 96.60086 | 544.000 |
| v14 | **Raw actor, terminal LR quarter ★** | **2551.6141** | **96.88210** | **499.756** |
| v14 | Raw actor, terminal LR half | 2543.0088 | 96.64134 | 538.111 |
| v15 | Uniform \(h_\phi/8\) | 2411.0406 | 96.56152 | 550.022 |
| v15 | Uniform \(h_\phi/4\) ★ | 2429.9647 | 96.60570 | 543.111 |
| v15 | Uniform \(3h_\phi/8\) | 2443.4020 | 96.65441 | 535.467 |
| v16 | Headway reserve, cutoff 0.50 | 2406.1824 | 96.57190 | 548.400 |
| v16 | **Eq. (14) alone, cutoff 0.75 ★** | **2408.7945** | **96.58769** | **546.156** |
| v16 | Headway reserve, cutoff 1.00 | 2411.7520 | 96.58224 | 546.822 |
| v17 | 20-s floor | 2407.0291 | 96.62960 | 539.933 |
| v17 | 30-s floor ★ | 2412.2339 | 96.65726 | 535.778 |
| v17 | 40-s floor | 2420.2311 | 96.67281 | 533.622 |
| v18 | Inherited v17 20-s reference | 2413.2614 | 96.60233 | 543.933 |
| v18 | Extra 40-s floor, empty ★ | 2404.9937 | 96.61966 | 541.156 |
| v18 | Extra 40-s floor, ≤1 passenger | 2398.0697 | 96.64189 | 537.333 |
| v19 | Inherited v17 20-s reference | 2397.2128 | 96.69268 | 527.622 |
| v19 | Quarter-load 50-s floor | 2318.2135 | 97.04643 | 471.556 |
| v19 | **Quarter-load 60-s floor ★** | **2310.3856** | **97.11354** | **461.444** |
| v20 dev | Raw v14 quarter actor | 2549.7049 | 96.90168 | 496.089 |
| v20 dev | Matched 20-s reference | 2400.4491 | 96.67012 | 532.867 |
| v20 dev | Final 60-s controller ★ | 2313.5019 | 97.10026 | 465.111 |
| v20 formal | Raw v14 quarter actor | 2623.1887 | 96.45270 | 610.027 |
| v20 formal | Matched 20-s reference | 2484.8581 | 96.18485 | 655.420 |
| v20 formal | Final 60-s controller | 2392.7342 | 96.65037 | 578.200 |

**Exact analysis files** under `reproducibility/`

| Version | File and lines |
|---|---|
| v14 | `h2oplus_v14_terminal_taper_results/terminal_taper_analysis_v1.json:331–343` |
| v15 | `h2oplus_v15_hold_calibration_results/hold_calibration_analysis_v1.json:337–349` |
| v16 | `h2oplus_v16_headway_reserve_results/headway_reserve_analysis_v1.json:28–42,337–349` |
| v17 | `h2oplus_v17_tail_service_reserve_results/tail_service_reserve_analysis_v2.json:337–349` |
| v18 | `h2oplus_v18_empty_tail_reserve_results/empty_tail_reserve_analysis_v3.json:70–88,141–167` |
| v19 | `h2oplus_v19_completion_safety_results/completion_safety_analysis_v2.json:79–114,142–176` |
| v20 dev | `h2oplus_v20_full_control_results/full_control_analysis_v1.json:71–120,515–519,562–566` |
| v20 formal | `h2oplus_v20_formal_confirmation_results/formal_confirmation_analysis_v1.json:104–171,889–905,985–1028` |

A representative calibration-only raw record is:

`reproducibility/h2oplus_v16_headway_reserve_results/evaluation_partition_v1/single_jtl110gpu/v12-staged-release-development-01/h2oplus-v16-headway-reserve-three-quarter-seed6201-events000025000/demand_1_jitter120s_seed5201/sumo_seed5101.json:1072,1110,1177,1807,1840,1868`

### 1.2 Which comparisons are genuinely paired?

| Versions | SUMO seeds | Passenger seeds | Environment cells |
|---|---|---|---:|
| v14–v17 | 5101–5103 | 5201–5203 | 9 reused |
| v18 | 7101–7103 | 7201–7203 | 9 fresh |
| v19 | 7301–7303 | 7401–7403 | 9 fresh |
| v20 dev | 7501–7503 | 7601–7603 | 9 fresh |
| v20 formal | 8101–8110 | 8201–8210 | 30 fresh |

Sources under `reproducibility/`:

- `h2oplus_v12_staged_release_environment_v2.json:7–37`
- `h2oplus_v17_data_environment_convergence_audit_v1.json:21–37,226–242`
- `h2oplus_v18_empty_tail_reserve_protocol_v1.json:68–101`
- `h2oplus_v19_completion_safety_protocol_v1.json:63–98`
- `h2oplus_v20_full_control_protocol_v1.json:58–94`
- `h2oplus_v20_formal_confirmation_protocol_v1.json:77–138`

Consequently, the v14–v17 development comparisons support a matched execution ablation. Differences across v17, v18 and v19 means also reflect changes in environment seeds.

### 1.3 How the execution equations originated

| Stage | Verified design decision |
|---|---|
| v14 | Quarter refers to the terminal actor learning-rate multiplier. Evaluation returns the deterministic actor output directly. |
| v15 | A quadratic surrogate fitted to v14 development results motivated uniform quarter scaling. Eighth and three-eighths were diagnostics. |
| v16 | Eighth scaling improved \(Y\) against quarter scaling in 39/45 cells. The headway term was added to recover service opportunities. Cutoff 0.75 was predesignated, with 0.50 and 1.00 diagnostics. |
| v17 | After v16 missed completion noninferiority, a quarter-load guard over \([0.50,0.75)\) was introduced. Offline exposure calculations motivated a 30-s candidate and 20/40-s diagnostics. |
| v18 | The lower-cost v17 20-s behavior became the parent. Additional 40-s holding was tested over \([0.25,0.75)\) with zero or one onboard passenger. |
| v19 | The weak v18 completion improvement motivated restoring quarter-load eligibility, expanding the window to \([0.15,0.75)\), and applying the physical 60-s cap. A 50-s diagnostic was evaluated in parallel. |
| v20 | Both development and formal evaluators reuse the frozen v19 implementation. |

**Design evidence** under `reproducibility/`:

- `h2oplus_v14_terminal_taper_rationale_v1.json:128–145`
- `h2oplus_v15_hold_calibration_rationale_v1.json:3–29`
- `h2oplus_v16_headway_reserve_rationale_v1.json:3–22`
- `h2oplus_v17_tail_service_reserve_rationale_v1.json:3–29`
- `h2oplus_v17_tail_service_reserve_offline_design_evidence_v1.json:2–53,65–93`
- `h2oplus_v18_empty_tail_reserve_rationale_v1.json:25–56,95–103`
- `h2oplus_v19_completion_safety_rationale_v1.json:25–52,76–85`
- `h2oplus_v19_completion_safety_registration_v1.json:44–53`

**Implementation evidence** under `SimpleSAC/`:

- `evaluate_transit_v14_terminal_taper.py:35–39,175–182`
- `evaluate_transit_v15_hold_calibration.py:37–59,124–131`
- `evaluate_transit_v16_headway_reserve.py:42–86`
- `transit_v4/policies.py:32–55`
- `evaluate_transit_v17_tail_service_reserve.py:41–109`
- `evaluate_transit_v18_empty_tail_reserve.py:41–111`
- `evaluate_transit_v19_completion_safety_reserve.py:44–132`
- `evaluate_transit_v20_full_control.py:14–37`
- `evaluate_transit_v20_formal_confirmation.py:14–37`

The actual behavioral lineage is:

```text
v14 terminal-quarter actor
  → v15 eighth scaling
  → v16 three-quarter headway reserve [Eq. 14]
  → v17 twenty-second reference
      ├── v18 empty/one-seat experiments
      └── v19 quarter-load 50/60-second experiments
            → v20 frozen 60-second controller
```

**Important distinction.** v18 informed the subsequent design but is absent from the final execution chain.

### 1.4 Existing ablations directly useful for Reviewer 1

| Matched development contrast | ΔY (s) | ΔR (pp) | ΔU |
|---|---:|---:|---:|
| Eq. (14) alone − raw v14 | −142.8196 | −0.29442 | +46.40 |
| v17 20 s − Eq. (14) alone | −1.7654 | +0.04191 | −6.22 |
| v19 50 s − reference | −78.9994 | +0.35375 | −56.07 |
| v19 60 s − reference | −86.8272 | +0.42086 | −66.18 |
| **v19 60 s − 50 s** | **−7.8278** | **+0.06711** | **−10.11** |

The 50-versus-60 comparison isolates the floor duration with the same wider activation window. I found no independent sweep of the 0.15 start threshold or quarter-load threshold holding all other factors constant.

The original v14–v17 screens failed their respective registered gates. In particular, v16 failed the **completion area-under-learning-curve criterion**, whose difference against H2O+ was −0.00408724 against a −0.003 margin. Its 25k endpoint completion was 0.96587685.

See `reproducibility/analyze_h2oplus_v16_headway_reserve.py:576–589,633–634` and `reproducibility/h2oplus_v16_headway_reserve_protocol_v1.json:2–38`.

---

## 2. Physical mechanism of the 60-s rule

### 2.1 Corrected replay counts

I independently joined the three proposed-controller event files to the actual scheduled trips.

Replay directory:

`paper/TITS_Bus_Holding_Complete/data/replay/h2oplus-v19-completion-safety-quarter-load-sixty-seed6201-events000025000/`

| Demand | Decisions | 60-s activations | Non-final, stops 0–4 | Non-final, stops ≥5 | Final trips |
|---|---:|---:|---:|---:|---:|
| 0.75 | 13,687 | 1,248 | 1,176 | 50 | 22 |
| 1.00 | 13,688 | 1,152 | 1,106 | 25 | 21 |
| 1.25 | 13,690 | 1,046 | 1,012 | 17 | 17 |
| **Total** | **41,065** | **3,446** | **3,294** | **92** | **60** |

Every observed 60-s hold satisfied the recorded presence and time conditions. Reconstructing \(h_H\) also established that ordinary calibration could not have produced these 60-s holds.

The preliminary nominal-demand finding needs one correction:

- **1,131/1,152 = 98.18%** occurred on non-final trips.
- **1,106/1,152 = 96.01%** occurred on non-final trips at stops 0–4.
- Another 25 occurred at stops 5–7.
- Only 21 occurred on final trips.

Relevant nominal-demand file, with line numbers after gzip decompression:

`demand_1_jitter120s_seed8201/events.csv.gz:1,822,1264,3933,6568,11921,12548`

For example, line 1264 records `705X_2` at stop 7, time 4,261 s, with a 60-s hold. Its scheduled follower launches at 4,320 s.

These are single-actor, single-block replay findings. The export audit confirms exact endpoint reproduction for all 12 replay episodes in `paper/TITS_Bus_Holding_Complete/data/figure_source/event_export_audit.json:1–11,61–84`.

### 2.2 What \(I_b=0\) actually means

The SUMO evaluator performs the following operations.

1. Sort all same-line trips by scheduled `start_time_n`.
2. Identify the immediately preceding and following scheduled trips.
3. Set \(I_f=1\) when the predecessor has a recorded base-service completion at the current stop.
4. Set \(I_b=1\) only when the scheduled follower belongs to `active_bus_ids`.

Therefore, an ordinary bus serving its first stops before the next departure frequently has \(I_b=0\).

**Source locations**

- `bus_h2o/sumo_env/rl_bridge.py:1021–1040` — actual vehicle activation and retirement.
- `bus_h2o/sumo_env/rl_bridge.py:1151–1165` — scheduled adjacency.
- `bus_h2o/sumo_env/rl_bridge.py:1273–1319` — presence flags.
- `bus_h2o/sim_core/bus.py:491–508,684–717` — corresponding event-based simulator logic.
- `bus_h2o/sim_core/sim.py:402–435,471–474,572–577` — launch scheduling.

Actual launch can lag scheduled departure. Two nominal replay activations occurred after the follower's scheduled launch, at 7,146 versus 7,140 s and 10,022 versus 10,020 s.

See replay lines 3933 and 6568, and `bus_h2o/sumo_env/initialize_obj/save_obj_bus.add.xml:160,225`.

### 2.3 Timetable, demand, capacity and holding physics

| Parameter | Verified value | Source |
|---|---|---|
| Scheduled trips | 389 across 12 directional services | `bus_h2o/sumo_env/initialize_obj/save_obj_bus.add.xml:3–391` |
| Scheduled launches | 0–17,940 s | Same XML, lines 3–4,388–391 |
| Scheduled passenger departures | 0–17,999.08 s across formal XMLs | `bus_h2o/formal_confirmation_scenarios_v20/v1/demand_1_jitter120s_seed8205/passengers_direct.rou.xml:3,56727` |
| Vehicle capacity | 50 passengers | `../SUMO_ruiguang/d_bus_rou/2_bus_timetable.rou.xml:20` |
| Quarter-load eligibility | Integer onboard count ≤12 | `SimpleSAC/evaluate_transit_v19_completion_safety_reserve.py:100–124` |
| Physical holding cap | 60 s | `bus_h2o/mdp_contract_v7.py:114–115` |
| Active window | 3,600–17,999 s | `SimpleSAC/evaluate_transit_v19_completion_safety_reserve.py:61–63,118–128` |
| Evaluation horizon | 24,000 s | `SimpleSAC/evaluate_transit_v7.py:748–764` |

Mandatory service uses the approximate duration

\[
d_{\mathrm{base}}=4+\max(1.5n_{\mathrm{alight}},2.5n_{\mathrm{board}}).
\]

The SUMO bridge overrides the XML boarding duration to 2.5 s and applies additional holding after mandatory service.

- `../SUMO_ruiguang/online_control/sim_obj/bus.py:160–187`
- `bus_h2o/sumo_env/rl_bridge.py:366–387,955–992,1240–1265`
- `bus_h2o/sim_core/bus.py:194–263,410–416,583–612`

The event-based model explicitly continues boarding during open-door holding, leaving excess passengers in the station queue once onboard capacity reaches 50.

`bus_h2o/sim_core/passenger.py:1–25` stores individual appearance, boarding and arrival times. Multi-leg journey tracking is implemented in `bus_h2o/sim_core/journey.py:11–36` and `bus_h2o/sim_core/sim.py:1289–1326,1357–1394`.

### 2.4 Direct evidence of timetable phase shifting

I matched the proposed and reference replay decisions by `bus_id` and `stop_index`.

The following values are mean proposed-minus-reference decision times in seconds, restricted to non-final trips.

| Demand | Stop 0 | Stop 1 | Stop 2 | Stop 3 | Stop 4 | Stops ≥5 |
|---|---:|---:|---:|---:|---:|---:|
| 0.75 | −0.37 | +43.52 | +83.13 | +114.06 | +140.87 | **+156.77** |
| 1.00 | −0.28 | +43.45 | +81.74 | +110.73 | +133.66 | **+150.78** |
| 1.25 | −0.45 | +44.08 | +80.67 | +107.99 | +127.82 | **+144.17** |

The intervention systematically moves downstream service later by approximately 2.5 minutes.

**Concrete example, high-demand trip `705S_13`**

| Stop index | Reference decision | Proposed decision | Difference |
|---|---:|---:|---:|
| 0 | 6,694 | 6,694 | 0 |
| 1 | 6,744 | 6,804 | +60 |
| 2 | 6,789 | 6,959 | +170 |
| 3 | 6,842 | 7,115 | +273 |
| 20 | 8,002 | 8,368 | +366 |
| 21 | 8,068 | 8,440 | +372 |

Under `paper/TITS_Bus_Holding_Complete/data/replay/`:

- `h2oplus-v19-completion-safety-baseline-seed6201-events000025000/demand_1p25_jitter120s_seed8201/events.csv.gz:3671,3721,3773,3826,4950,5016`
- `h2oplus-v19-completion-safety-quarter-load-sixty-seed6201-events000025000/demand_1p25_jitter120s_seed8201/events.csv.gz:3466,3578,3735,3903,5125,5191`

Traffic interactions amplify or diminish the cumulative holds. Scheduled launch times remain fixed.

### 2.5 Capacity pressure is demonstrable

I additionally reconstructed a conservative capacity constraint using the passenger route XMLs.

Consider direct passengers whose **only permitted line is 705S**, whose journey starts after 8,100 s, and whose ride must cross the segment from stop index 20 to 21.

| Demand | Such passengers | Reference maximum remaining capacity | Proposed maximum remaining capacity |
|---|---:|---:|---:|
| 0.75 | 504 | 600 | 650 |
| 1.00 | 667 | 600 | 650 |
| 1.25 | 842 | 600 | 650 |

At 8,100 s, reference trip `705S_13` has already crossed this segment in all three replays. The proposed trip has not. The remaining potential supply changes from at most 12 to 13 buses, each carrying 50 passengers.

At high demand, even assigning every remaining seat to this restricted subgroup leaves a theoretical shortfall of at least 242 passengers under the reference and 192 under the proposed timetable.

This is a capacity bound. It does not establish that all 50 additional potential places were used.

Sources:

- `../SUMO_ruiguang/d_bus_rou/2_bus_timetable.rou.xml:20,5753–5776,14527`
- `bus_h2o/formal_confirmation_scenarios_v20/v1/demand_1p25_jitter120s_seed8201/passengers_direct.rou.xml:15111–15114,71095–71098`
- The two high-demand replay files above, lines 4950–5016 and 5125–5191.

### 2.6 Why unfinished-passenger reductions grow with demand

The formal endpoint JSONs permit the following decomposition across 50 matched pairs per demand.

| Demand | Reference U | Proposed U | ΔU | Δwaiting at T | Δother active at T |
|---|---:|---:|---:|---:|---:|
| 0.75 | 123.22 | 102.22 | −21.00 | −18.78 | −2.22 |
| 1.00 | 439.66 | 368.74 | −70.92 | −69.84 | −1.08 |
| 1.25 | 1403.38 | 1263.64 | −139.74 | −136.30 | −3.44 |

**All 1,350 formal episodes** had 389 completed bus trips, zero active bus trips and zero onboard passengers at \(T\).

The mean unfinished-passenger departure time under the reference shifts from 17,139.61 s at low demand to 15,762.20 s at high demand. High-demand stranding begins considerably earlier.

The strongest evidence supports this interpretation:

- Early-stop holding shifts available downstream capacity later.
- Higher demand creates persistent queues and capacity shortages, increasing the marginal value of later service.
- Final-trip service can contribute, but its activation count is small.
- The activation count actually **decreases** from 1,248 to 1,046 as demand increases.

The relative causal contributions of extra boarding during holds, downstream capacity redistribution, traffic interactions and transfer connections cannot be separated using the current logs.

### 2.7 Available passenger diagnostics

| Artifact | Available information | Limitation |
|---|---|---|
| Formal episode JSONs | Unfinished departure and elapsed-time distributions, waiting, onboard, other active | No individual unfinished IDs or route attribution |
| `bus_h2o/compare_results/sumo_stop_metrics.csv:1` | `board`, `alight`, `strand`, `load_on_departure`, `full_load` | Legacy experiment |
| `bus_h2o/compare_results/sim_stop_metrics.csv:1` | Corresponding simulator fields | Legacy experiment |
| `bus_h2o/full_service_trace_v7.py:17–36` | Stop and segment timing | No boarding-denial arrays |
| Manuscript replay CSVs | Headways, presence, time, base dwell, hold | No capacity, load, passenger IDs or queues |

The SUMO bus objects already maintain boarding and stranded counts in memory through `../SUMO_ruiguang/online_control/sim_obj/bus.py:237–247`. The formal evaluator exports per-line holding and headway summaries only, at `SimpleSAC/evaluate_transit_v7.py:408–442`.

I found **no retained v20 passenger-level boarding-denial logs or per-route unfinished counts**.

---

## 3. Reviewer 1 technical-data inventory

### R1-1 — \(N_{\mathrm{dep}}\) invariance

**Confirmed across all 11 controllers.**

For every block–demand combination, I found exactly one distinct departed-passenger count across 47 records, comprising nine learned/developmental controllers × five seeds and two deterministic controls.

| Demand | Minimum \(N_{\mathrm{dep}}\) | Maximum \(N_{\mathrm{dep}}\) |
|---|---:|---:|
| 0.75 | 11,244 | 11,396 |
| 1.00 | 15,079 | 15,079 |
| 1.25 | 18,781 | 18,929 |

All 1,350 original episodes also matched their scenario's `scaled_total_persons`.

The measurement implementation is:

- `bus_h2o/sumo_env/rl_bridge.py:1042–1053` records distinct registered SUMO `getDepartedPersonIDList()` IDs and timestamps.
- `bus_h2o/sumo_env/rl_bridge.py:1055–1075` records completed journeys.
- `SimpleSAC/transit_v5/evaluation.py:14–38,45–61` computes departed, completed and unfinished counts.
- `bus_h2o/passenger_time.py:67–79,107–122` integrates waiting and onboard passenger counts.
- `SimpleSAC/evaluate_transit_v7.py:811–816,858–866` computes generalized time per departed passenger.

Thus \(N_{\mathrm{dep}}\) counts initiated journeys, including unfinished passengers. It is independent of boarding success.

**Qualification for the paper:** the return–\(Y\) equivalence holds conditional on a fixed scenario. Across scenarios with different passenger counts, average total cost and equally weighted mean \(Y\) give different weights to episodes.

Classical results are in `paper/TITS_Bus_Holding_Complete/data/classical/summary.json:14–1095`. Only the summary was downloaded, as documented in `paper/revision_v2_20261031/CONTINUATION.md:5–11`.

### R1-4 — Calibration modification rate

#### Existing on-policy evidence

For v15, uniform scaling changes every positive proposal, subject to numerical precision. The evaluator records positive holds using a \(10^{-6}\)-second threshold.

| Variant | Positive executed decisions | Implied modification fraction |
|---|---:|---:|
| v15 eighth | 322,787 / 615,962 | 52.4037% |
| v15 quarter | 332,996 / 615,956 | 54.0617% |
| v15 three-eighths | 339,226 / 615,968 | 55.0720% |
| v16 Eq. (14) | 323,987 / 615,968 | 52.5980% positive, modification fraction unknown |

For Eq. (14), a positive proposal can survive unchanged when the headway reserve is sufficiently large.

#### Newly verified offline diagnostic

I reproduced the v19 design audit's fixed sample using 30,000 logged states, RNG seed 20260825, and all five verified v14 terminal-quarter checkpoints.

| Quantity | Recomputed value |
|---|---:|
| Actor–state evaluations | 150,000 |
| Positive raw proposals | 77,794 |
| Eq. (14) modifications exceeding \(10^{-6}\) s | **74,006** |
| Modification fraction, all states | **49.3373%** |
| Modification fraction, positive proposals | **95.1307%** |
| Raw mean hold | 12.785934 s |
| Calibrated mean hold | 2.410434 s |
| Mean reduction | 10.375500 s |

The calculation reproduced the stored reference and final mean holds of 3.025954 and 9.292176 s.

Exact artifacts:

- `bus_h2o/datasets_v7/formal_v2_full/transit_smdp_v7_formal_v2.h5`
- `reproducibility/h2oplus_v14_terminal_taper_results/branches_v1/h2oplus_v14_terminal_quarter_seed{6201…6205}/v14_policies/online_events_000025000.pt`
- `reproducibility/h2oplus_v17_tail_service_reserve_offline_design_evidence_v1.json:54–59`
- `reproducibility/audit_h2oplus_v19_completion_safety_design.py:39–48,186–194,240–312`
- `reproducibility/h2oplus_v19_completion_safety_design_audit_v2.json:218–226,274–275`

The previously recorded 12.2733% increased-decision fraction measures the completion rule's effect against its reference. It is a separate diagnostic.

#### What can be recovered from the manuscript replays?

Using the 41,065 proposed-controller replay events and reconstructing Eq. (13), I classified the 37,619 decisions outside the 60-s rule.

- 30,422 were identifiable calibration reductions.
- 5,687 were zero holds.
- 576 preserved positive proposals.
- 934 were ambiguous headway-bound equalities within \(10^{-4}\) s.

This gives an inferred **80.87%–83.35% modification range outside the guard** for this particular replay actor, subject to numerical precision.

All original formal JSONs have `event_log: null`. The replay exporter retains final actions and headways while omitting full observations and raw proposals.

See `paper/gemini_v1_real_data/replay_fixed_policies.py:20–34,61–65,78–102`.

**Recommendation:** use the verified offline diagnostic as supporting evidence and obtain raw, calibrated and final holds from matched replay runs for the definitive on-policy result.

### R1-6 — Within-block variance

File:

`paper/TITS_Bus_Holding_Complete/data/formal/paired_episode_endpoints.csv:1–301`

Exact 17-column header:

```text
path,method,training_seed,block,demand_scale,primary,completion,
unfinished,departed,waiting,in_vehicle,actor,ledger_error,
wait_total,in_vehicle_total,generalized_total,endpoint
```

All 300 rows match their original episode JSONs.

For each block, I computed sample SD over its 15 proposed-minus-reference paired differences.

| Block | SD ΔY (s) | SD ΔR (pp) | SD ΔU |
|---|---:|---:|---:|
| 8101 | 35.34 | 0.1993 | 43.96 |
| 8102 | 54.20 | 0.2600 | 52.78 |
| 8103 | 45.73 | 0.2423 | 53.62 |
| 8104 | 49.94 | 0.2807 | 55.03 |
| 8105 | 44.21 | 0.2565 | 52.09 |
| 8106 | 47.36 | 0.2330 | 51.95 |
| 8107 | 53.42 | 0.2484 | 51.92 |
| 8108 | 50.68 | 0.2375 | 50.51 |
| 8109 | 50.40 | 0.2334 | 51.17 |
| 8110 | 44.91 | 0.2213 | 48.56 |

Within a fixed block and demand level, the five-actor SD of \(\Delta Y\) ranges from 5.60 to 20.59 s. All 150 primary pairs favor the proposed controller on \(Y\), completion and unfinished count.

These diagnostics are immediately available for revision without additional simulation.

### R1-3 — H2O+ versus unit-weight sign test

The full nine-controller endpoint matrix exists locally under:

`reproducibility/h2oplus_v20_formal_confirmation_results/evaluation_v4/single_jtl110gpu/v20-formal-confirmation-*/<method>-seed*-events000025000/demand_*/sumo_seed*.json`

Its complete file/hash inventory is in `reproducibility/h2oplus_v20_formal_confirmation_results/formal_confirmation_analysis_v1.json:1061–6462`.

| Comparison | ΔY (s) | ΔR (pp) | Favorable Y blocks | One-sided sign p |
|---|---:|---:|---:|---:|
| Formal raw v14 − H2O+ | −73.7903 | +0.16481 | 10/10 | 0.00097656 |
| Development v10 unit-control − H2O+ | −171.5566 | −0.07375 | 3/3 | 0.125 |

**Critical qualification:** the formal raw-v14 comparison confounds unit weighting with actor update timing, replay source, anchoring and learning-rate scheduling. Only 90/150 individual pairs improve \(Y\), and actor seed 6205 worsens by 194.25 s.

The explicit `h2oplus-v10-unit-control` exists in development. It is absent from the nine-controller formal matrix.

Sources:

- `paper/TITS_Bus_Holding_Complete/data/formal/controller_means.csv:1–10`
- `reproducibility/h2oplus_v10_delayed_results/delayed_analysis_v1.json:42–53`
- `reproducibility/h2oplus_v10_delayed_registration_v4.json:4–29,61–65`
- `SimpleSAC/transit_v10/trainer.py:55–87`
- `reproducibility/h2oplus_v14_terminal_taper_rationale_v1.json:128–145`

A clean formal weighting-only claim requires an additional controlled comparison.

### R1-7 — Intervention-difference fidelity

**All four required outcome quantities are available on disk.**

The authoritative intervention file is:

`bus_h2o/calibrated_env/intervention_fidelity_audit_v7_formal_v3.json`

| JSON location | Contents |
|---|---|
| `:2891–2973` | Intervention definitions, seeds, thresholds, 240-job manifest |
| `:3063–14824` | 240 simulator episode records |
| `:14850–19891` | 240 SUMO records, including original sidecar paths and hashes |
| `:56–71,2800–2815` | Example calculated generalized-time responses |

The raw field is `metrics.generalized_seconds_per_person` in both arrays. Each engine contains zero holding and seven interventions, crossed with three demands and ten realizations.

I recomputed

\[
e_{p,d}=
\overline{Y_{\mathrm{sim}}(p)-Y_{\mathrm{sim}}(0)}
-
\overline{Y_{\mathrm{SUMO}}(p)-Y_{\mathrm{SUMO}}(0)}.
\]

#### Recomputed signed intervention errors, seconds per passenger

| Intervention | 0.75× | 1.00× | 1.25× |
|---|---:|---:|---:|
| Headway gain 0.05 | +4.824 | +5.693 | +7.392 |
| Headway gain 0.10 | +6.292 | −3.546 | +12.747 |
| Headway gain 0.25 | +3.603 | +5.511 | +6.770 |
| Headway gain 0.50 | +7.516 | +3.415 | +8.671 |
| Myopic welfare | +3.538 | −7.001 | +8.833 |
| Random hurdle, beta | +13.966 | +33.766 | +69.544 |
| Random hurdle, uniform | +5.474 | +25.999 | **+102.786** |

Across the 21 equally weighted intervention–demand cells:

- Mean signed error **+15.514 s**
- MAE **16.518 s**
- RMSE **29.390 s**
- Opposite point-estimate response signs **10/21**, including 8/12 headway comparisons.

The largest discrepancy occurs for uniform random holding at 1.25× demand. Simulator response is +116.239 s and SUMO response is +13.453 s. The resulting 102.786-s error represents only 3.1134% of SUMO's zero-hold mean because the original audit normalizes against the baseline level.

The implementation is documented in `reproducibility/audit_simulator_intervention_fidelity_v7.py:247–329,442–479,485–560`.

Pairing is valid **within each engine**. Simulator seeds 9921–9930 and SUMO realization blocks 0–9 represent separate samples. The existing bootstrap correctly resamples them separately.

#### Major discrepancy in the manuscript's zero-hold evidence

The published zero-hold statistics match the **v6 audit**.

| Maximum discrepancy | Manuscript / v6 | Applicable v7 audit |
|---|---:|---:|
| Generalized time | 4.61% | **1.8512%** |
| Waiting time | 8.75% | **5.0656%** |
| In-vehicle time | 1.66% | **5.3643%** |
| Completion | 0.43 pp | **0.1889 pp** |
| Trip duration | 1.04% | **1.3783%** |

Evidence:

- `paper/TITS_Bus_Holding_Complete/main_gemini.tex:312–315`
- `paper/TITS_Bus_Holding_Complete/supplementary.tex:122–126`
- `bus_h2o/calibrated_env/fidelity_audit_v6_formal_v6.json:7–45,1976–1984,2416–2424,2856–2864`
- `bus_h2o/calibrated_env/fidelity_audit_v7_formal_v4.json:44–93,98–123,2275–2283,2660–2668,3045–3053`

The v7 zero-hold audit uses 30 simulator episodes and **15 reserved SUMO cells**, with another 15 SUMO cells used for calibration. The runtime calibration hash matches the actual v14 training metadata at `reproducibility/h2oplus_v14_terminal_taper_results/branches_v1/h2oplus_v14_terminal_quarter_seed6201/metadata.json:556–561`.

Other candidate directories contain narrower diagnostics:

- `bus_h2o/calibration_traces_v7/observation_speed_formal_v1/matrix_manifest.json:2–18` — 15 calibration cells.
- `reproducibility/diagnostics/fidelity_audit_v7_formal_v4_v1_absolute_source_keys.json:44–78` — earlier provenance representation.
- `bus_h2o/datasets_v7/diagnostics/base_service_guard_v2/zero_demand0p75_seed1101.npz.json:23–25,429` — 3,600-s diagnostic run.

**Route A should correct the validation lineage and report signed intervention errors.** None of these seven intervention checks directly evaluates the proposed completion rule.

---

## 4. Hidden methodological pitfalls

### P0 — Realized future-demand information enters the policy

This is the most consequential implementation finding.

`bus_h2o/sumo_env/rl_bridge.py:480–484` constructs arrival rates before evaluation using the entire scenario passenger dictionary.

The external implementation at `../SUMO_ruiguang/online_control/sim_obj/stop.py:43–59`:

1. Reads every passenger's realized journey-start timestamp.
2. Bins that passenger into one of five hourly intervals.
3. Also assigns transfer-leg demand using the original journey-start hour.
4. Divides the counts by 3,600.

The bridge then apportions these rates by scheduled line frequency at `rl_bridge.py:1193–1230`.

**Concrete evidence of look-ahead:** nominal replay line 1087 records a 60-s hold for `122X_4`, stop 4, at 4,012 s. The two eligible passenger records in that hourly bin begin at 6,466.439916 and 6,586.874450 s.

Source:

`bus_h2o/formal_confirmation_scenarios_v20/v1/demand_1_jitter120s_seed8201/passenger_objects.add.xml:1874,1955`

I reconstructed the hourly eligibility input across all three proposed replays.

| Demand | Activations | All contributing journey starts still in future |
|---|---:|---:|
| 0.75 | 1,248 | 139 |
| 1.00 | 1,152 | 112 |
| 1.25 | 1,046 | 103 |

The rate also enters the actor's canonical observation through `bus_h2o/mdp_contract_v7.py:289–297,331–335`. Changing Eq. (15) alone would leave actor-level look-ahead in place.

**Fix:** use a frozen historical O-D profile estimated independently of test realizations, or a causal online estimator. Re-evaluate the affected controllers.

### P0 — Horizon dependence and incomplete terminal state

At \(T=24,000\), the waiting-time ledger continues charging stranded passengers long after service ends. The completion criterion counts additional active journey states outside the waiting and onboard ledger.

`SimpleSAC/transit_v5/evaluation.py:19–23,45–60` explicitly constructs this residual. Its recorded balance error uses `min(other_active, 0)`, so positive unclassified residuals pass the check.

The offline audit already documented a mean gap of 14.67 passengers and a maximum of 39 between exact unfinished counts and packed terminal counts.

Source: `reproducibility/h2oplus_v19_completion_safety_design_audit_v2.json:34–50`.

An illustrative measurement-only extension of 1,800 s, assuming unchanged terminal waiting counts and no new service, would improve the proposed-minus-reference \(\Delta Y\) by another **16.22 s** on average. This is arithmetic sensitivity, not a simulated result.

**Fix:** report horizon sensitivity, terminal passenger states and an explicit residual-service or stranded-passenger valuation. Keep the operating window fixed in physical time when varying the accounting horizon.

### P1 — SUMO version and simulator semantics differ

- Offline data — SUMO 1.27.1, Python 3.10.12.
- Formal evaluation — libsumo 1.25.0, Python 3.8.20.
- All 1,410 evaluated records share the same evaluation runtime signature.

Sources:

- `bus_h2o/datasets_v7/formal_v2_full/transit_smdp_v7_formal_v2.h5.summary.json:112–124`
- `reproducibility/h2oplus_v8_stage_a_sumo_runtime_lock_py38.json:791–815`
- `reproducibility/h2oplus_v17_data_environment_convergence_audit_v1.json:244–256`

Further differences include arrival-time versus service-completion-time neighbor evaluation and randomized assignment of eligible journey legs to individual lines in the event-based simulator.

See `bus_h2o/sim_core/bus.py:540–547,737–745`, `bus_h2o/sim_core/sim.py:1274–1326` and `bus_h2o/envs/all_lines_sim_env.py:94–103`.

**Fix:** perform a paired runtime sensitivity check and validate the actual 20-s and 60-s execution configurations in both simulators.

### P1 — Sparse offline support for the final intervention

Applying the actual wider v19 guard to the complete 3,284,718-row offline HDF5 dataset gives:

| Offline diagnostic | Count |
|---|---:|
| Reference-window eligible states | 128,437 |
| Wider final-rule eligible states | **409,212** |
| Wider eligible states with ≥59-s logged holds | 509 |
| Wider eligible states with exactly 60-s holds | **73 (0.01784%)** |
| Wider eligible states with positive eligible stranded count | 20 |

The manuscript currently reports narrower-window coverage at `paper/TITS_Bus_Holding_Complete/main_gemini.tex:496`.

The prevalence of nearly empty queues at the decision instant reinforces the importance of subsequent arrivals and downstream timing.

### P1 — Commanded holding is not independently verified execution

`bus_h2o/sumo_env/rl_bridge.py:963–991` catches a failed TraCI holding command, prints a warning, and subsequently records the requested hold as the assigned action.

The formal service audit verifies protected base service and valid departure ordering. It does not verify that every commanded additional hold was physically realized for its requested duration.

**Fix:** retain actual departure timestamps, command success, realized additional dwell, passenger boarding during holding and capacity-related stranded counts.

### P1 — Adaptive development and causal attribution

The project already records adaptive reuse of development outcomes at `reproducibility/h2oplus_v19_completion_safety_rationale_v1.json:25–35,76–85`.

The formal confirmation explicitly limits its confirmatory claim to the direct behavior parent at `reproducibility/h2oplus_v20_formal_confirmation_results/formal_confirmation_analysis_v1.json:104–114,1014–1028`.

The classical controls further show that the rule alone produces substantial improvements:

| Controller | Y | Completion |
|---|---:|---:|
| Classical headway | 2519.73 | 95.9418% |
| Classical headway + 60-s rule | 2426.52 | 96.5312% |
| Learned controller + 60-s rule | 2392.73 | 96.6504% |

Source: `paper/TITS_Bus_Holding_Complete/data/figure_source/classical_controller_means.csv:1–5`.

Relative to classical feedback with the same rule, the learned controller gains 33.78 s overall and performs slightly worse on both outcomes at low demand. This should constrain claims about the necessity of learning.

---

## 5. Recommended Route A priorities

| Priority | Action | Existing data sufficient? |
|---|---|---|
| 1 | Correct the v6/v7 fidelity attribution and publish intervention-error table | **Yes** |
| 2 | Report \(N_{\mathrm{dep}}\) invariance across all controllers | **Yes** |
| 3 | Report within-block variance and seed heterogeneity | **Yes** |
| 4 | Publish v16 calibration-only and v19 50/60-s development comparisons | **Yes**, explicitly developmental |
| 5 | Report offline calibration modification and wider-mask action coverage | **Yes** |
| 6 | Replace realized O-D rates with causal or independently estimated rates | New evaluation required |
| 7 | Isolate the completion mechanism with early-only, final-trip-only and combined guards | New evaluation required |
| 8 | Evaluate calibration alone and weighting-only controls on fresh matched scenarios | New evaluation required |
| 9 | Record passenger-level boarding, denial, transfer and unfinished-journey outcomes | Instrumented replay required |
| 10 | Test horizon, capacity and SUMO-version sensitivity | New evaluation required |

**Bottom line:** the existing evidence supports a materially stronger paper on capacity-sensitive service timing and completion-aware execution. The strongest immediate corrections are the arrival-rate look-ahead, fidelity provenance, and interpretation of \(I_b=0\). The existing artifacts already resolve much of Reviewer 1's quantitative critique, while a causal explanation of individual passenger completion gains requires instrumented experiments.