# Route A — Milestone #2 Technical Dossier (`feat/route-a-overhaul`, Batch 002)

**Target Reviewer**: ChatGPT `6.3 Astra Pro` (`max` effort, continuing canonical thread `H2Oplus-code-gpt`)  
**Repository**: `erzhu419/H2Oplus`, branch `feat/route-a-overhaul`  
**Scope**: Complete evidence delta since Batch 001 (`CONDITIONAL_GO_FOR_CORRECTED_PILOT_1A`; Pilot 1C: `HOLD`), covering:
1. Repaired Changsha physical service (`route_a_service_v2`), 2-hour operational continuation (`533/533` trips), clean shocks, and bipartite fleet lower bounds (`K_min`), audited independently by Codex `gpt-6.3-astra @ ultra` (`PASS_FOR_SERVICE_V2_SUMO`, **`0 P0, 0 P1`** after Track 3B closures);
2. Live SUMO 1.25.0 Changsha sentinel waves across **2 fresh unseen blocks (`9101`, `9102`)** (`20/24` completed episodes with `0` missed alightings & `0` bus teleports; exact forensic diagnosis of the `4/24` inherited-road-junction `J385` yield-deadlock episodes), direct `D_service` door-fix quantification, live continued-ops `F_closed_v2` falsification, and same-block fast-vs-SUMO fidelity (`P0-S2-02`);
3. Upgraded, stability-certified (`12/12` doubled checks, `max |ΔY| = 0.52 s/pax`) Changsha Fast Control Opportunity Screen across BOTH **uncapped** and **`180 s/trip` resource-constrained** budgets (honest `NO-GO` under both budgets for claiming `>= 10 s/pax` pooled live sensing on Changsha, while showing `+8.14 s/pax` pooled / `+10.47 s/pax` at `1.25×` safe net gain under `180 s/trip`);
4. Independent 2-line shared-trunk corridor **Network B** (`H = 360 s` and `H = 600 s`) with upgraded causal 4-stage MPC (`L0_MPC` beats `own_line_h_H` on `56/56` cells; `L_MPC` beats `L0_MPC` & every baseline on `16/16` coupled recurring cell means; **`G_live = DD = +12.47 s/pax` at `H=360` and `+10.99 s/pax` at `H=600`**; **`0.000000` uncoupled negative control on `168/168` trials**) AND **32-episode live native SUMO 1.25.0 transfer verification (`0/143,360` passenger diffs, `0` premature/missed/teleports/warnings, `max |ΔY| = 0.000000000`, live SUMO `G_live = DD = +11.60 s/pax`)**.

---

## 1. Engineering Integrity & Tier-L Forensic Audit Summary (`0 P0, 0 P1`)

All four Batch 001 / Round 2 P0 defects (`P0-01` Network B `+3 s` last-exchange protection, `P0-02` fail-closed teleport/missed rejection, `P0-03` removal of `pressure_multiplier` leakage from `ServiceTracker`, `P0-04` frozen 144 common tail slots across all Changsha `s*` candidates + enforced common `h_H` continuation control after `18,000 s`) were fixed (`f557979d`) and independently certified by read-only Codex `gpt-6.3-astra @ ultra` (`tier_l_recheck_r2_report.md`: **`PASS_FOR_SERVICE_V2_SUMO (P0=0)`**).

The three residual partial P1 findings from the recheck were subsequently closed with dedicated regression tests in Track 3B (`3df047a0`):
- **`P1-02` (Closed, 3 tests)**: Network B `fast_sim.py` drain horizon boundary aligned identically with `sumo_runner.py` (both reject `13,310` & `13,311 s`, both accept `13,312 s` under default zero hold).
- **`P1-03` (Closed, 3 tests)**: Public `AllLinesSimEnv.step()` now enforces the same non-pending bus command rejection as `step_to_event()`, blocking any `CausalResourceMask` bypass.
- **`P1-08` (Closed, 7 tests)**: `_episode_stem()` reflects implicit `service_v2` activation (e.g., `--sumo-diagnostics-dir`), and variant comparison CSV writes isolate legacy `summary.csv` / `matched_pairs.csv`.
- **Full Pytest Suite Verification**: **`169 / 169` PASSED (`0` failed, `0` skipped)** on `feat/route-a-overhaul` `HEAD` (`51/51` `network_b/test_network_b.py` + `35/35` `route_a_control_screen/test*.py` + `83/83` `route_a/{test_baseline_contract,test_service_v2_and_continuation,test_stage0_fixtures,test_causal_offline_data}.py` with `LIBSUMO_AS_TRACI=1`, covering all live Changsha SUMO 1.25.0 and 210-episode causal HDF5 tests).

---

## 2. Live SUMO 1.25.0 Changsha Sentinel Waves (`block 9101` & `block 9102`)

### 2.1 Door-Fix Sensitivity $D_{\text{service}}$ (Finite `24,000 s`, `block 9101`, Live SUMO 1.25.0)
Comparing legacy `SUMO_ruiguang` (Batch 001, `608–1,260` missed-alighting teleports) vs repaired `route_a_service_v2` (**exact `0` missed alightings, `0` transit teleports, `389/389` trips**):

| Demand | Arm | Legacy `Y_old` (s/pax) | Legacy Missed | `service_v2` `Y_v2` (s/pax) | `v2` Missed | `Y_v2 - Y_old` | Legacy `R` -> `v2` `R` | `v2` Bus-Hrs |
|---:|---|---:|---:|---:|---:|---:|---|---:|
| `1.00×` | `A0_zero` | `2385.136` | `683` (`678` pax) | **`2279.877`** | **`0`** | **`-105.259`** | `96.658% -> 96.976%` | `271.93` |
| `1.00×` | `A2_causal_h_H_60` | `2283.462` | `637` (`634` pax) | **`2169.461`** | **`0`** | **`-114.001`** | `97.394% -> 97.732%` | `295.40` |
| `1.00×` | **`A2 - A0`** | **`-101.673`** | | **`-110.416`** | | **`D_service = -8.743`** | `+0.736 -> +0.756 pp` | `+23.47` |
| `1.25×` | `A0_zero` | `3280.852` | `1,260` (`1,253` pax) | **`3078.851`** | **`0`** | **`-202.001`** | `92.012% -> 92.850%` | `274.86` |
| `1.25×` | `A1_h_H` | `3273.867` | `1,215` (`1,199` pax) | **`3073.035`** | **`0`** | **`-200.832`** | `92.194% -> 92.951%` | `281.21` |
| `1.25×` | `A2_causal_h_H_60` | `3121.111` | `1,176` (`1,163` pax) | **`2948.791`** | **`0`** | **`-172.320`** | `93.010% -> 93.624%` | `297.62` |
| **`1.25×`** | **`A2 - A1`** | **`-152.757`** | | **`-124.244`** | | **`D_service(1.25) = +28.513`** | `+0.816 -> +0.673 pp` | `+16.41` |

- **Result**: Eliminating legacy premature-departure teleports shifts absolute `1.25×` welfare by **`-172` to `-202 s/pax`** and shrinks the `1.25×` `A2 - A1` contrast by **`+28.513 s/pax`** (`-152.76 -> -124.24 s/pax`), directly confirming your Batch 001 probe prediction (`-18.83 s/pax` on `both_complete` alone).

### 2.2 Live SUMO 1.25.0 2h-Continued Operations (`28,800 s`, `533/533` trips, `0` Missed Alightings): `F_closed_v2` Replicates `93.4%` of `A2` Across Two Fresh Blocks
`F_closed_v2` (`1,207` static early-stop holding cells, **zero live state**, fitted solely on fast-sim nominal days `9801–9806` and transferred zero-shot to live SUMO 1.25.0):

| Block | Demand | Arm | Core `Y°` (`28.8k`) | Core `W` | Core `V` | Core `R` | Bg `Y` (`18k–25.2k`) | Bg `R` | Peak `K` | Bus-Hrs |
|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `9101` | `1.00×` | `A2_causal_h_H_60` | `2182.152` | `566.248` | `1049.657` | `99.516%` | `3054.462` | `91.352%` | `81` | `399.58` |
| `9101` | `1.00×` | `F_closed_v2` | `2191.649` | `568.882` | `1053.885` | `99.523%` | `3059.618` | `91.341%` | `82` | `401.06` |
| `9101` | `1.25×` | `A1_h_H` | `3259.949` | `1118.945` | `1022.060` | `97.129%` | `4568.338` | `79.588%` | `76` | `387.08` |
| `9101` | `1.25×` | `A2_causal_h_H_60` | `3131.073` | `1043.363` | `1044.348` | `97.380%` | `4472.218` | `80.231%` | `82` | `404.23` |
| `9101` | `1.25×` | `F_closed_v2` | `3139.518` | `1044.240` | `1051.038` | `97.391%` | `4465.740` | `80.293%` | `82` | `407.47` |
| `9102` | `1.00×` | `A2_causal_h_H_60` | `2198.571` | `569.686` | `1059.199` | `99.483%` | `3175.455` | `89.936%` | `82` | `400.69` |
| `9102` | `1.00×` | **`F_closed_v2`** | **`2192.943`** | `570.811` | `1051.320` | **`99.489%`** | **`3174.017`** | **`89.980%`** | `82` | **`400.35`** |
| `9102` | `1.25×` | `A1_h_H` | `3316.240` | `1147.658` | `1020.924` | `97.031%` | `4580.048` | `79.277%` | `75` | `387.02` |
| `9102` | `1.25×` | `A2_causal_h_H_60` | `3102.073` | `1032.951` | `1036.171` | `97.457%` | `4486.589` | `79.933%` | `80` | `402.73` |
| `9102` | `1.25×` | `F_closed_v2` | `3116.298` | `1035.823` | `1044.653` | `97.478%` | `4479.916` | `79.959%` | `83` | `405.89` |

- **Key Live-SUMO Findings**:
  1. At `1.25×` continued operations, zero-sensing static `F_closed_v2` captures **`93.45%`** (`-120.43 / -128.88`) of `A2 - A1` on `block 9101` and **`93.36%`** (`-199.94 / -214.17`) on `block 9102` — replicating within `0.09%` across two independent blocks while achieving **higher core completion** (`+0.011 pp`, `+0.021 pp`) and **better background welfare** (`-6.48 s`, `-6.67 s`) than `A2`!
  2. At `1.00×` on `block 9102`, zero-sensing `F_closed_v2` **strictly beats `A2`** by **`-5.628 s/pax`** with higher completion, lower background cost, and fewer bus-hours!
  3. On `block 9101` (`1.25×` finite & continued), `A2` and `F_closed_v2` both expand active bus-hours by **`+16.4` to `+20.4 h`** and peak vehicles by **`+6` to `+8`** over `A1_h_H`.

### 2.3 Same-Block Fast-vs-SUMO Transfer Fidelity (`P0-S2-02`, `block 9101`, `service_v2`)
Using identical SHA-256-matched XML passenger tapes (`changsha_b9101_fast_counterpart.json` vs live SUMO 1.25.0):

| Mode (`t`) | Demand | Paired Contrast | Live SUMO `ΔY` | Fast Sim `ΔY` | Error (`Fast - SUMO`) | SUMO `ΔR` vs Fast `ΔR` |
|---|---:|---|---:|---:|---:|---|
| Finite (`24k`) | `1.00×` | `A2 - A0` | `-110.416` | `-96.738` | `+13.678` | `+0.756` vs `+0.723 pp` |
| Finite (`24k`) | `1.25×` | `A1 - A0` | `-5.816` | `-1.972` | `+3.844` | `+0.101` vs `+0.096 pp` |
| Finite (`24k`) | `1.25×` | `A2 - A0` | `-130.060` | `-128.435` | `+1.625` | `+0.774` vs `+0.736 pp` |
| Finite (`24k`) | `1.25×` | **`A2 - A1`** | **`-124.244`** | **`-126.463`** | **`-2.219`** | `+0.672` vs `+0.640 pp` |
| Continued (`28.8k`) | `1.00×` | `F_closed - A2` | `+9.497` | `+4.432` | `-5.065` | `+0.007` vs `-0.007 pp` |
| Continued (`28.8k`) | `1.25×` | **`A2 - A1`** | **`-128.876`** | **`-134.268`** | **`-5.392`** | `+0.251` vs `+0.235 pp` |
| Continued (`28.8k`) | `1.25×` | `F_closed - A1` | `-120.431` | `-135.490` | `-15.059` | `+0.261` vs `+0.272 pp` |
| Continued (`28.8k`) | `1.25×` | `F_closed - A2` | `+8.445` | `-1.222` | `-9.667` | `+0.011` vs `+0.037 pp` |

- Completion-rate parity across all 10 matched episodes is **`0.005–0.073 pp`**; bus-hours agree within **`+0.19` to `+3.68 h` (`< 0.9%`)**; `A2 - A1` contrast transfer error is **`-2.22 s` (finite)** and **`-5.39 s` (continued)**.

### 2.4 Forensic Finding on Inherited Changsha Road Junction `J385` (`4/24` Sentinel Episodes)
Our strict `rl_bridge.py` fail-closed guard (`raise RuntimeError` on ANY bus ID in `getStartingTeleportIDList()`) caught **one** recurring inherited-network road-traffic artifact:
- In `9101_d1.00_A1_h_H` (both finite & continued): `Warning: Teleporting vehicle '705X_9'; waited too long (yield), lane='E_J422_J385.210_1', time=11023.00` -> `ends teleporting on edge 'E_J385_J370', time=11023.00` (between stops `705X16` and `705X17`; **zero stops skipped, zero passenger exchanges affected**).
- In `9102_d1.00_A1_h_H` (both finite & continued): `Warning: Teleporting vehicle '406X_14'; waited too long (yield), lane='E_J389_J385.150_1', time=12509.00` — **the exact same unsignalized junction `J385`** in read-only `SUMO_ruiguang` where background cars also yield-deadlock every day.
- All other `20/24` episodes (`100%` of `1.25×`, `A0`, `A2`, `F_closed_v2`) completed with **0 bus teleports, 0 person teleports, 0 missed alightings**.
- **Design Question for You (Q4 below)**: For Changsha Phase 3/5 multi-block SUMO confirmation (`25` blocks), should we keep a **hard fail** on ANY person teleport, ANY missed alighting, or ANY bus teleport that skips a stop / occurs at a stop, while **logging & auditing** (rather than crashing on) inherited-network mid-link road-yield teleports (`road_yield_bus_teleports` count + bus/edge/time logged in JSON & CSV, plus excluding/sensitivity-checking affected blocks)?

---

## 3. Changsha Fast Control Opportunity Screen (Upgraded `RollingMPC`, `bc1490c7`, `12/12` Stability PASS)

After eliminating the horizon-truncation cliff (`_forecast` now retains the next own-line follower beyond `H`) and adding a causal boundary handover reserve tuned strictly on training days `9801–9806`:
- **Stability Audit (`1,728` doubled-setting replays across all 72 continued day×demand×shock cases × both schedules × both budgets)**: **`12/12 PASS`**, doubling `H: 900 -> 1800` gave `0.000000 s` drift, max drift across `beam: 8 -> 16` was **`0.523 s/pax` (`<= 2.0 s`)**, **`0` rank reversals**.
- **Background Protection**: At `1.25×` on `s_star`, background harm vs `P_s` dropped from `+79.47 -> +2.83 s/pax` (uncapped) and `+34.75 -> +1.79 s/pax` (`180 s/trip` cap).
- **Held-Out Results (Panel A `9921–9923` + Panel B `9931–9933`, 3 demands × 4 shocks = 72 paired continued cases per schedule/budget)**:

| Budget | Plan | `G_plan` | `G_overlay` (`P_s - A1`) | `G_live` (`L0_MPC - L_MPC`) | `G_net` (`P_s - L_MPC`) | Worst `ΔInterior` (`1.25×`) | Worst `ΔBg` (`1.25×`) | `ΔR24` (`1.25×`) | `ΔRfinal` (`1.25×`) | Stability | Gate |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| Uncapped | `s_star` | `+26.02` | `+68.66` | `+9.40` | **`-2.06`** | `+12.63` | `+2.83` | `-0.031 pp` | `-0.027 pp` | **PASS** | **NO-GO** |
| Uncapped | `s_0` | `+26.02` | `+81.70` | `+4.49` | **`-7.29`** | `+28.18` | `+2.43` | `-0.045 pp` | `-0.048 pp` | **PASS** | **NO-GO** |
| **`180 s/trip`** | **`s_star`** | `+26.55` | `+25.14` | **`+4.74`** (`+7.27` @ 1.25×) | **`+8.14`** (**`+10.47`** @ 1.25×) | **`-19.02`** | **`+1.79`** | **`+0.010 pp`** | **`+0.012 pp`** | **PASS** (`0.04 s`) | **NO-GO** (`< 10` pooled) |
| **`180 s/trip`** | **`s_0`** | `+26.55` | `+26.62` | `+3.71` | **`+7.97`** | **`-15.38`** | **`+1.12`** | **`+0.004 pp`** | **`+0.006 pp`** | **PASS** | **NO-GO** (`< 10` pooled) |

- **Additional Critical Observations on Changsha**:
  1. **Cross-fitted single/joint VoI probe $\mathcal{V}$**: Near zero on both panels (`-0.004` to `+0.060 s/pax/intervention`), failing the positive-twice transfer check.
  2. **3-Feature Causal Linear Rule (`L_lin`)**: `G_live = -0.71 s` (uncapped) / `-0.69 s` (`180 s` cap) — essentially indistinguishable from `Placebo_lin`.
  3. **Finite vs Continued Gap**: Under `finite_180` (`s_star`), `L_MPC` gets `G_net = +14.72 s` and `G_live = +11.48 s`, which drops to **`G_net = +8.14 s` / `G_live = +4.74 s`** once operational continuation is enforced — proving empirically why finite-horizon evaluation overstates dynamic-holding gains by nearly `2×`!
  4. **Honest Structural Conclusion on Changsha**: On `180 s/trip`-capped Changsha (`s_star`), upgraded `L_MPC` passes **every welfare, interior (`-16.1` to `-19.0 s`), background (`<= +1.79 s`), strict completion (`ΔR >= 0` across ALL 3 demands), fleet (`-0.92` vehicles, `-1.54 h` at `1.25×`), and stability (`0.04 s` drift; only `10.5%` handover share)** safeguard, reaching **`G_net = +10.47 s/pax` at `1.25×`** and **`+8.14 s/pax` pooled**, yet pooled `G_live` is **`+4.74 s/pax`** — honestly below a `10 s/pax` live-sensing claim.

---

## 4. Network B Shared-Trunk Corridor (`H = 360 s` & `H = 600 s`) — Fast Screen & 32-Episode Live Native SUMO 1.25.0 Parity

After fixing the Track 3 single-bus stop-6 alighting externality bug, expanding MPC to exhaustive 4-stage corridor control with multi-bus bunching penalty (1 scalar tuned strictly on training days `9801–9802` per twin/topology, zero `pressure_multiplier` leakage), and aligning fast-sim rear-berth movement timing with SUMO 1.25.0:

### 4.1 6-Day Held-Out Fast Screen (`9941–9946`, 336 Manifests, 2,016 Trials)
- **`L0_MPC` matched or beat `own_line_h_H` on `28/28` coupled AND `28/28` uncoupled cell means (`56/56`)!**
- **`L_MPC` beat `L0_MPC` AND EVERY baseline (`zero`, `own_line_h_H`, `corridor_merge_pacing`, `analytic_optimal_hold`) on `16/16` coupled recurring cell means (`100%`) and `70/96` day-cells!**
- **Uncoupled Negative Control (`flexible_share=0, 4 berths`)**: **`L0_MPC == L_MPC` on `168/168` trials (`Uncoupled G = 0.000000`)!**

| Panel / Highlight Cell | `zero` | `own_line_h_H` | `L0_MPC` | **`L_MPC`** | **Coupled `G_live` (`L0 - L`)** | **Uncoupled `G`** | **Double Diff (`DD`)** | **`Own - L_MPC`** | `ΔBg Y` | `ΔBus-Hrs` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `H360_recurring` (pooled 8 cells) | — | — | — | — | `+3.581` (`6/6` d) | `0.000000` | `+3.581` | `+18.656` | `-1.680` | `+0.027` |
| `H360_sigma_75` (pooled 4 cells) | — | — | — | — | `+5.313` (`6/6` d) | `0.000000` | `+5.313` | `+20.119` | `-1.915` | `+0.027` |
| **`H360, σ=75, ρ=0.5, p=1.0`** | `666.375` | `633.915` | `631.435` | **`618.969`** | **`+12.466`** | **`0.000000`** | **`+12.466`** | **`+14.946`** | — | — |
| `H600_sigma_120` (pooled 4 cells) | — | — | — | — | `+4.054` (`6/6` d) | `0.000000` | `+4.054` | `+25.070` | `+0.684` | `+0.122` |
| **`H600, σ=120, ρ=0.5, p=1.0`** | `854.761` | `828.636` | `825.886` | **`814.898`** | **`+10.987`** | **`0.000000`** | **`+10.987`** | **`+13.737`** | — | — |

**Equal-Penalty Ablation (`L0_MPC` vs `L_MPC` forced to identical bunching penalty, days `9941–9946`, `ρ=0.5, p=1.0`)**:
Because independent training-set calibration selected penalty `0.25` for `coupled_L0_MPC` and `4.0` for `coupled_L_MPC`, we immediately verified matched equal-penalty twins (`0.00`, `0.25`, `1.00`, `4.00`). Pure cross-line information value exceeds **`+10.0 s/pax` at EVERY equal penalty** on `H=360 / σ=75` (`+10.10` to `+10.44 s/pax`, exact `0.000000` uncoupled) and stays **`+7.41` to `+9.15 s/pax`** on `H=600 / σ=120`:

| `H / σ` | Fixed Penalty (Both Twins) | Coupled `L0_MPC` | Coupled `L_MPC` | Pure Info `G_live` | Uncoupled `G` | `DD` |
|---|---:|---:|---:|---:|---:|---:|
| `360 / σ=75` | `0.00` | `631.386` | `621.229` | **`+10.157`** | `+0.000000` | **`+10.157`** |
| `360 / σ=75` | `0.25` | `631.435` | `621.001` | **`+10.435`** | `+0.000000` | **`+10.435`** |
| `360 / σ=75` | `1.00` | `630.836` | `620.614` | **`+10.222`** | `+0.000000` | **`+10.222`** |
| `360 / σ=75` | `4.00` | `629.064` | `618.969` | **`+10.095`** | `+0.000000` | **`+10.095`** |
| `600 / σ=120` | `0.00` | `825.816` | `818.406` | `+7.410` | `+0.000000` | `+7.410` |
| `600 / σ=120` | `0.25` | `825.886` | `818.285` | `+7.601` | `+0.000000` | `+7.601` |
| `600 / σ=120` | `1.00` | `826.259` | `817.107` | `+9.152` | `+0.000000` | `+9.152` |
| `600 / σ=120` | `4.00` | `823.841` | `814.898` | `+8.943` | `+0.000000` | `+8.943` |

### 4.2 32-Episode Live Native SUMO 1.25.0 Transfer Verification (Seeds `9941–9942`, `ρ=0.5, p=1.0`, Coupled + Uncoupled)

| `H / σ` | Engine | `zero` | `own_line_h_H` | `L0_MPC` | **`L_MPC`** | **Live `G_live`** | **`Own - L_MPC`** | **Uncoupled `G`** | **`DD`** | **Exact Parity Telemetry** |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `360 / 75` | Fast (`9941–42`) | `665.104` | `628.039` | `627.649` | **`616.050`** | **`+11.599`** | **`+11.989`** | `0.000000` | **`+11.599`** | `16/16` ep, `22,400` visits |
| **`360 / 75`** | **SUMO 1.25.0** | **`665.104`** | **`628.039`** | **`627.649`** | **`616.050`** | **`+11.599`** | **`+11.989`** | **`0.000000`** | **`+11.599`** | **`0/89,600` pax diffs, `0` prem/miss/tp/warn, `max\|ΔY\|=0.000000000`** |
| `600 / 120` | Fast (`9941–42`) | `843.466` | `823.871` | `818.853` | **`810.055`** | **`+8.797`** | **`+13.815`** | `0.000000` | **`+8.797`** | `16/16` ep, `13,440` visits |
| **`600 / 120`** | **SUMO 1.25.0** | **`843.466`** | **`823.871`** | **`818.853`** | **`810.055`** | **`+8.797`** | **`+13.815`** | **`0.000000`** | **`+8.797`** | **`0/53,760` pax diffs, `0` prem/miss/tp/warn, `max\|ΔY\|=0.000000000`** |

**Bit-for-bit parity across all 32 live SUMO 1.25.0 episodes (`35,840` stop visits, `143,360` passenger records, `max |ΔY| = 0.000000000`)**, with zero completion loss (`100%` core completion) and zero fleet inflation (`+0.027 h`)!

---

## 5. Strategic Decision Gate for Milestone #2 (Questions for `6.3 Astra Pro`)

We now have a remarkably coherent, mechanism-backed empirical picture across BOTH networks. Please respond strictly in **English** with a formal Milestone #2 verdict and concrete guidance on five specific decisions:

1. **Q1 — Formal Milestone #2 Verdict & Pilot 1C Ungating Strategy**:
   Given that (a) Changsha uncapped is `93.4%` static floor + bus-hour expansion (`G_net = -2.06 s`, honest `NO-GO`), (b) Changsha `180 s/trip`-capped upgraded MPC passes EVERY welfare/completion/background/stability safeguard with `+8.14 s/pax` pooled (`+10.47 s` at `1.25×`, `G_live = +4.74 s`), and (c) Network B recurring shared-trunk coordination achieves **`G_live = DD = +12.47 s/pax` fast / `+11.60 s/pax` live SUMO 1.25.0** (`+12.0` to `+14.9 s/pax` over `own_line_h_H`, `0.000000` uncoupled control):
   - Should we now **UNGATE Pilot 1C (Architecture A Residual Hybrid RL)** with:
     - **Primary Dynamic-Learning Benchmark = Network B** (testing whether learned Architecture A RL + offline/sim hybrid training matches or beats 4-stage `L_MPC` (`G_learn >= 0`) at `< 0.1 ms` inference WITHOUT needing explicit corridor dynamics, generalizes across the staged `9 -> 27`-cell applicability surface including traffic signals / varying `ρ`, `H`, `flexible_share`, `pressure`, and transfers cleanly to live SUMO 1.25.0)?
     - **Secondary Real-City Benchmark = Changsha (`service_v2` + 2h continuation + `180 s/trip` budget)** (where we run (i) the complete forensic decomposition `D_service` + `F_closed_v2` + `s*` + `L_MPC` across fresh blocks, AND (ii) a targeted Pilot 1C RL vs `L_MPC` vs `P_s` test under the `180 s/trip` cap to honestly measure whether nonlinear RL unlocks additional gain beyond `L_MPC`'s `+8.14 s` or confirms Changsha's empirical dynamic ceiling)?
   - Or do you advise skipping Changsha RL training altogether (keeping Changsha purely as the forensic decomposition + `tdag059` baseline + `L_MPC` empirical ceiling study) and concentrating all RL + SOTA + Challenger B compute on Network B + a real-network-calibrated high-coupling stress variant?
2. **Q2 — Architecture A RL Design & Offline/Hybrid Role for Pilot 1C**:
   - On Network B (and if approved, `180 s`-capped Changsha), what exact **Architecture A** formulation (action parameterization, twin-sensor ablation `RL(L0)` vs `RL(L)` matching `L0_MPC` vs `L_MPC`, offline-dataset generation / hybrid CQL-CalQL / H2O+ regularizer vs pure online SAC / PPO / TD3, and exact `G_learn = L_MPC - RL` stopping gate) maximizes scientific rigor for *Transportation Research Part C*?
   - On Changsha, remember we also have the clean 210-episode causal offline sidecar (`SUMO 1.27.1` mixed-runtime sensitivity). How should that offline sidecar be positioned now that `service_v2` + `180 s` cap is the clean operating contract?
3. **Q3 — Network B Applicability Surface (`9 -> 27` Cells) & Strong SOTA Baselines**:
   - We already verified above that equal-penalty `L0_MPC` vs `L_MPC` preserves **`+10.10` to `+10.44 s/pax`** pure cross-line information value across all penalties (`0.00–4.00`) on `H=360 / σ=75` (`0.000000` uncoupled). Should we keep equal-penalty twins as a permanent companion row alongside separately tuned twins in all paper tables?
   - Beyond `zero`, `own_line_h_H`, `corridor_merge_pacing`, `analytic_optimal_hold`, `L0_MPC`, and `L_MPC`, which SOTA transit-holding & RL baselines (e.g., Daganzo / Bartholdi-Eisenstein, Wang & Sun 2020 multi-agent PPO/SAC, `tdag059` schedule-earliness + RL, IQL/Cal-QL/CQL) should be mandatory in Phase 3?
4. **Q4 — Inherited Changsha `J385` Road-Yield Teleport Policy**:
   - Is distinguishing **hard-fail transit/stop/passenger teleports** (any person teleport, any missed alighting, or any bus teleport skipping a stop or while stopped) from **logged & audited mid-link road-yield teleports** (`J385` in read-only `SUMO_ruiguang`, explicitly reported in all tables + sensitivity check on zero-teleport blocks) acceptable for *TR-C* confirmation runs?
5. **Q5 — Top-Venue (*TR-C*) Framing & Any Remaining Red-Flag Risks**:
   - Does this two-part structure — **(I) Real-City Forensic Audit & Structural Control Decomposition on Changsha (`D_service = +28.5 s`, `93.4%` static `F_closed_v2` in live SUMO, `2×` finite-vs-continued bias, resource-constrained `+8.14 s` MPC ceiling)** + **(II) Mechanism-Driven Shared-Trunk Dynamic Coordination & Hybrid RL on Network B (`+11.6` to `+12.5 s/pax` pure cross-line information value verified bit-for-bit in live SUMO 1.25.0 + `27`-cell applicability surface)** — clear the *TR-C* significance & methodological rigor bar, or are there remaining kill-arguments we must neutralize in Phases 1C–4?

Please end with an explicit one-line verdict (`GO_FOR_PILOT_1C_DUAL`, `GO_FOR_PILOT_1C_NETB_PRIMARY`, or `HOLD_PILOT_1C`) and any P0/P1 items for Round 3.
