# Batch 002 — Milestone #2 Triage & Strategic Fork Decision (`47acb773`)

**Date**: 2026-12-21  
**Branch**: `feat/route-a-overhaul`  
**Audit Chain**:
- Independent Tier-L Read-Only Recheck (`tier_l_recheck_r2_report.md`, Codex `gpt-6.3-astra @ ultra` on `f557979d`): **`PASS_FOR_SERVICE_V2_SUMO (P0=0)`**
- Track 3B Residual P1 Closure + Upgraded MPC + 32-ep Live SUMO Network B (`3df047a0`): **`169 / 169` pytest PASSED (`0` failed, `0` skipped)**
- Tier-W Milestone #2 Review (`gpt_pro_milestone2_review.md` + `attachments/Route_A_Batch002_TierW_Review.md` + `Route_A_Batch002_Probes.zip`, ChatGPT `6.3 Astra Pro` max effort, `974.5 s`, zero downgrade, 792 independent paired fast runs): **`GO_FOR_PILOT_1C_NETB_PRIMARY`** (under prospective research-question amendment; unchanged Changsha `ROADMAP.md` gate remains **`HOLD`**)

---

## 1. Verified Batch 002 Closure Ledger

| Previous Batch 001 Issue | Status | Verified Evidence |
|---|---|---|
| `P0-S2-01` (Changsha physical service repair `route_a_service_v2` + 0 missed alightings + operational continuation) | **RESOLVED** | `0` missed alightings across 20/20 completed live SUMO 1.25.0 episodes (`b9101` & `b9102`), `533/533` trips in 2h continuation, `D_service(1.25) = +28.513 s/pax` quantified on live SUMO; `tier_l_recheck_r2_report.md` `PASS (P0=0)`; `169/169` pytest pass. |
| `P0-S2-02` (Same-block fast-vs-SUMO transfer qualification + Network B parity) | **RESOLVED** | Same-block `b9101` `A2 - A1` transfer error `-2.22 s` (finite 24k) / `-5.39 s` (continued 28.8k), `0.005–0.073 pp` completion error; Network B 32-ep live native SUMO 1.25.0 parity **`0/143,360` passenger diffs, `max |ΔY| = 0.000000000`**. *(Note: `F_closed - A2` showed a `-9.67 s` sign flip on `b9101` `1.25×` continued, flagged for any future city controller transfer.)* |
| `P1-S2-01` (Changsha Fast Control Opportunity Screen + `s*`/`P_s`/VoI/Linear/MPC) | **RESOLVED** | Upgraded `RollingMPC` passed `12/12` doubled-setting stability checks (`max |ΔY| = 0.52 s`, `0` rank reversals) and reduced `1.25×` background harm to `+2.83 s` (uncapped) / `+1.79 s` (`180 s` cap). Honest **`NO-GO`** on Changsha under both budgets (`G_net = -2.06 s` uncapped; `G_net = +8.14 s` / `G_live = +4.74 s` pooled under `180 s` cap). |
| `P1-S2-02` (Network B 2-line shared-trunk corridor + cross-line coordination) | **RESOLVED** | Built, audited (`P0=0, P1=0`), and verified across 336 fast manifests + 32 live SUMO 1.25.0 episodes (`H=360`: `G_live = +12.47 s` tuned / `+10.10 s` matched penalty `4.0` / `+11.60 s` live SUMO; `H=600`: `+10.99 s` tuned / `+8.94 s` matched / `+8.80 s` live SUMO). |

---

## 2. Critical Findings from `6.3 Astra Pro`'s 792 Independent Probes (Must Drive Round 3)

1. **Deployable Causal Forecast vs Launch-Revealed Delay (`P0-R3-01`)**:
   - `network_b/manifest.py` currently reveals trip `delay_s` at launch. Under a strictly causal deployable forecast (`link_one`: revealing delay only after observing the first affected link 0->1), matched-penalty (`p=4`) `G_live` drops from `10.10 -> 7.23 s/pax` (`H=360`) and `8.94 -> 6.17 s/pax` (`H=600`) without signals, and is **`+8.47 s/pax` (`H=360`) / `+7.49 s/pax` (`H=600`)** with traffic signals enabled (`6/6` positive days).
   - **Action**: Lock the **deployable causal forecast (`link_one` / observed-event + residual predictor)** as the primary Pilot 1C observation channel (retaining launch-revealed as an explicitly labelled optimistic upper-bound companion).
2. **Genuine Negative Control & Matched-Penalty Native Replays (`P0-R3-02`)**:
   - Current uncoupled `0.000000` is a structural algebra zero in `run_network_b_screen.py` (simultaneously changing eligibility, berths, and split lanes).
   - **Action**: In Pilot 1C, test (a) matched-penalty native SUMO replays, (b) an **actually enabled neural actor** on fixed-lane uncoupled twins (`flexible=0, berths=4`), and (c) a **matched-phase day-shuffle placebo** on the coupled corridor leaving physical operations untouched.
3. **Strong Low-Compute Opponents (`one_move` MPC, `own_skip6`, Supervised Action Student) (`P0-R3-03`)**:
   - `6.3 Astra Pro` proved that 1-step `one_move` MPC `(a, 0, 0, 0)` (125× fewer paths) loses only `0.66 s/pax` on `H=360` and beats 4-stage MPC by `-0.36 s/pax` on `H=600` (`1.06 s` pooled loss across 16 cells), and releasing `own_line_h_H` at discharge-only stop 6 (`own_skip6`) improves `own_line_h_H` by `+4.47 s/pax` pooled.
   - **Action**: Include `own_skip6`, `one_move` MPC, and a **supervised MPC action student** (`BC_MPC`) alongside full 4-stage `L0_MPC` / `L_MPC` on identical deployable observations and action sets.
4. **Overload Separation (`p = 1.4` Deficit), Changsha `J385`, and `speed_drop_validation` Bug (`P0-R3-04` / `P1-R3-01`)**:
   - At `pressure = 1.4` (`56 > 50` pax/trip), Network B has a guaranteed all-cohort deficit of `504–1,680` riders -> separate overload (`1.4`) from ordinary stable service (`p <= 1.15`) before any 27-cell expansion.
   - Changsha `run_changsha_screen.py:180-191` hardcoded `8400–9300` for speed shocks (missing `speed_drop_validation` onset `10800`) -> fix in Round 3.
   - Inherited Changsha junction `J385` caused policy-specific `4/4` failures on nominal `A1_h_H` (`9101` & `9102`) -> diagnose `J385` trajectories before any city confirmation (deferred until after bounded Network B Pilot 1C).

---

## 3. Strategic Fork — Prospective `ROADMAP.md` Amendment Requiring User Approval

Per `workflow/loop_state_code.json` (`pause_on_strategic_fork: true`) and `6.3 Astra Pro`'s explicit verdict (`GO_FOR_PILOT_1C_NETB_PRIMARY` under a prospective research-question amendment):

- **Recommended Option A (Adopt `GO_FOR_PILOT_1C_NETB_PRIMARY` — Prospective Research-Question Amendment)**:
  - **Reframed *TR-C* Question**: *"When Does Cross-Line Information Improve Bus Holding? Evidence from Timetable, Capacity, and Forecast Experiments"* — measuring (i) when cross-line information has genuine decision value beyond timetable retiming, static overlays, and own-line headway control, and (ii) whether a compact residual offline-to-online learned controller retains that value (`>= 80%` of `G_live`, `G_learn >= 0` vs full/one-move MPC & supervised student, `<= 0.10 pp` completion loss, `<= 5 s` per-regime harm) under **deployable causal forecasts (`link_one`)** and **bounded training interaction (`48` synthetic offline + `24` online fast episodes, validated on `32` fresh native SUMO 1.25.0 episodes)**!
  - **Role of Changsha**: Preserved as the high-impact **real-city empirical decomposition & external boundary benchmark** (`D_service = +28.51 s`, `93.4%` static `F_closed_v2` in live SUMO, `2×` finite-vs-continued protocol gap, stabilized `180 s`-capped MPC empirical ceiling `+8.14 s`), with city RL training formally **deferred** unless a resource-matched city mechanism later clears the bar.
  - **Immediate Round 3 Scope (Bounded Falsification Pilot, ~1 round)**: Lock amended `ROADMAP.md`, implement deployable `link_one` forecast + matched actuator + Architecture A Residual Discrete Q-Learning (offline discrete conservative cost warm start on 48 restricted-behavior training days + 24 online fast episodes, `L0` vs `L` twins + dropout + day-shuffle placebo) + strong cheap rivals (`own_skip6`, `one_move` MPC, `BC_MPC` student) + fresh-day fast evaluation + 32-episode fresh native SUMO 1.25.0 verification!
- **Alternative Option B (Strict Original Changsha Gate — `HOLD` RL & Pivot Directly to Forensic/Control Paper Without RL)**:
  - Keep the original Changsha `>= 10 s/pax` RL gate unchanged (status: `HOLD`), skip Pilot 1C RL training, finish the Changsha `J385` repair + capped-plan refit + Network B classical/MPC mechanism surface, and write a pure traffic-control & forensic-evaluation *TR-C* paper without claiming an RL advance.
- **Alternative Option C (Dual Pilot 1C — Network B Primary + Exploratory Changsha `180 s`-Capped RL)**:
  - Run Option A on Network B AND also run a small 1-seed exploratory Architecture A RL screen on `180 s`-capped Changsha (`s_star` refitted under cap) to check empirically whether nonlinear RL crosses `+10 s/pax` where 3-stop fluid MPC stopped at `+8.14 s` (`+10.47 s` at `1.25×`). *(Higher compute cost; `6.3 Astra Pro` advises deferring Changsha RL until Network B Pilot 1C proves RL adds value over `one_move` MPC & supervised distillation.)*
