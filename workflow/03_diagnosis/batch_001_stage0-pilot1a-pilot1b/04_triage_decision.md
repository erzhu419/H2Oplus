# Batch 001 Neon Triage Decision (`6.3 Astra Pro` Tier-W Review)

**Date**: 2026-12-20  
**Reviewed Commit**: `86e723fccd2633341f733d81ce26f04b1a773cf8` (`feat/route-a-overhaul`)  
**External Review**: `gpt_pro_batch001_review.md` + `attachments/Route_A_Batch001_TierW_Review.md` + `attachments/Route_A_Batch001_Probes.py` (`6.3 Astra Pro` max, `1,181.6 s`, zero downgrade)  
**External Verdict**: `CONDITIONAL_GO_FOR_CORRECTED_PILOT_1A`; **Pilot 1C training: HOLD**  
**Neon Verdict**: **ACCEPT all four forensic catches & Path A + Path B synthesis; HOLD Pilot 1C optimization until corrected passenger service (`route_a_service_v2`), operational continuation, and fast control screen ($\mathcal{V}$ / linear / MPC) pass; build Network B in parallel.**

---

## 1. Independent Local Verification of `6.3 Astra Pro` Forensic Findings

We immediately executed `Route_A_Batch001_Probes.py --episodes workflow/03_diagnosis/batch_001_stage0-pilot1a-pilot1b/pilot_1a_results_b9101` directly on our 18 raw SUMO 1.25.0 episode JSONs:

1. **P0 Confirmed — Engine Completion Coexists With Physical Missed Alighting & Vehicle-Removal Teleports**:
   - At `1.00×`: **`595 / 604`** (`A1`) and **`620 / 634`** (`A2`) distinct missed-alighting passengers were marked **"completed"** by SUMO!
   - At `1.25×`: **`1,173 / 1,199`** (`A1`) and **`1,146 / 1,163`** (`A2`) distinct missed-alighting passengers were marked **"completed"** by SUMO!
   - Exact 16-cell `(C1, C2, M1, M2)` decomposition at `1.25×` reveals that **`-18.83 s/pax`** of `A2 - A1`'s `both_complete` gain (`(1,1,0,1) = +22.52 s` vs `(1,1,1,0) = -41.35 s`) came from shifting who missed their stop (though clean `(1,1,0,0)` `15,449` pax still gained `-55.12 s/pax` and clean no-flag completion still rose `+0.305 pp` at `1.00×` and `+0.960 pp` at `1.25×`).
   - **Action**: ACCEPT 100% (Option ii). Repair mandatory passenger service completion (`route_a_service_v2`) in **BOTH** SUMO (`rl_bridge.py`) and fast simulator (`bus_h2o/sim_core/`) before any further policy claims, retaining frozen `route_a_strict=True`/`False` strictly for historical `tdag059` reconciliation.
2. **P0 Confirmed — Pilot 1B Transfer Gap on Decision-Relevant Contrasts**:
   - Re-verified `Route_A_Batch001_Probes.py`: `A5 - A4 - (A2 - A1)` interaction at `1.00×` is `+24.05 s` (fast) vs `-50.66 s` (SUMO, 74.70 s discrepancy), and at `1.25×` `A3_open - A2_early` flips sign (`-20.85 s` fast vs `+32.76 s` SUMO). Also `0/5` joint 90% equivalence CIs pass.
   - **Action**: ACCEPT 100%. Withdraw any claim of formal Pilot 1B equivalence; requalify the fast simulator on **same-block paired contrasts under `route_a_service_v2`**.
3. **P0/P1 Confirmed — Mechanical 27k Sensitivity, Unversioned `F_closed`/Shocks, and Fleet-Block Feasibility**:
   - Verified `Y_27000 - Y_24000 = 6000 * n_waiting(24000) / N` across all 18 episodes (plus all 9 newly completed `block 9101 @ 0.75×` SUMO episodes: `A0=1896.18`, `A1=1897.34`, `A4=1871.12`, `A2=1850.33`, `A5=1835.43`).
   - **Action**: ACCEPT 100%. Implement Operational Continuation (2h common tail service + drain, core cohort $\mathcal{P}$ vs background cohort), versioned `F_closed` / train-fit `s*` / optimized overlay `P_s`, clean interior `±600 s` pulse & 15-min `30%` speed-cap shocks, and exact bipartite-matching vehicle-block lower bound ($n_{\text{trips}} - |\mathcal{M}_{\max}|$) + common causal safety mask $\mathcal{A}_{\text{safe}}(x)$.
4. **Strategic Routing — Gate Pilot 1C Training & Build Network B in Parallel**:
   - **Action**: ACCEPT 100%. Hold Pilot 1C RL policy optimization until (a) 6-episode SUMO `route_a_service_v2` door-fix sentinel check passes (`0` missed alightings, `0` teleports, $D_{\text{service}}(d)$ measured), and (b) Fast Control Opportunity Screen ($\mathcal{V}$ + 3-feature linear rule + Rolling-Horizon MPC + restricted twins $L_0$) establishes genuine dynamic headroom (`>= 10 s/pax`) on Changsha OR Network B.

---

## 2. Immediate Round 2 Parallel Execution Plan (`batch_002_service-v2-continuation-control-screen`)

1. **Parallel Codex Track 1 (`wt-service-v2-changsha`)**: Build opt-in `route_a_service_v2=True` mandatory service completion (SUMO + fast sim, zero missed alightings / zero teleports verified with SUMO `--stop-output` & `--tripinfo-output` + warnings), fast-sim exact snapshot/fork (`clone_state`/`restore_state`), 2h Operational Continuation, interior `±600 s` pulse + 15-min speed-cap shock generator, bipartite-matching vehicle-block fleet audit, and reproducible `F_closed` / `s*` / `P_s` fitters.
2. **Parallel Codex Track 2 (`wt-network-b-corridor`)**: Build isolated `bus_h2o/network_b/` (single manifest compiled to BOTH SUMO 1.25.0 and fast simulator: 2 branching bidirectional lines, 2 pre-merge holding points, 4 shared trunk stops with capacity-limited berth, captive/flexible/through riders, periodic warm-up + scored cycles + real tail service, closed-form analytic optimal-hold baseline $a^*$, merge pacing, paired-world cross-line information test, and uncoupled negative control).
3. **Immediate Next Wave After Track 1 Merges & Passes Tier-L Audit**:
   - Run **6-episode SUMO 1.25.0 Door-Fix Sentinel Check** on `jtl110gpu2` (`block 9101`, `1.00× & 1.25×`, `A0, A1, A2` under `route_a_service_v2`, ~7 min).
   - Launch **Codex Track 3 (Fast Control Opportunity Screen)**: exact $\mathcal{V}$ probe, 3-feature linear causal rule ($L_{\text{lin}}$ + twin $L_{0,\text{lin}}$), and multi-step **Rolling-Horizon Passenger-Time MPC** ($L_{\text{MPC}}$ + twin $L_{0,\text{MPC}}$, with doubled-horizon/beam audit & latency) across Changsha `route_a_service_v2` (finite + continued, $s_0$ + $s^*$, no-shock + `±600 s` pulse + speed shock) AND Network B!
