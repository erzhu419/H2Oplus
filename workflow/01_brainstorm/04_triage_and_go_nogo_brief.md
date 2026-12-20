# Triage Decision & Go/No-Go Brief: Route A Blueprint Review (`6.3 Astra Pro`)

**Date**: 2026-12-20
**Reviewed Commit**: `803a861e65837091916afe7061afd3b9a70ae838` (`feat/route-a-overhaul`)
**External Review**: `workflow/01_brainstorm/gpt_pro_blueprint_review.md` + `attachments_gpt_blueprint/Route_A_Architectural_Review.md` + `Route_A_Intervention_Audit.csv` (`6.3 Astra Pro` max, `1,175 s`, zero downgrade)
**Neon Verdict**: **ACCEPT core architectural upgrades & P0 bug catches; GO into Phase 1 Falsification Study (`Stage 0 -> Pilot 1A -> Pilot 1B -> Pilot 1C`) pending user Go/No-Go sign-off.**

---

## 1. Neon Triage of `6.3 Astra Pro` Findings (Verified Against Local Code)

| Item | `6.3 Astra Pro` Finding | Neon Triage Verdict | Action in `ROADMAP.md` |
|---|---|---|---|
| **New P0-A** | `mdp_contract_v7.py:273-335` clips headway ratios at 5, making exact $h_H$ unrecoverable from canonical features | **ACCEPT (P0)** | Compute uncompressed $b(x)=h_H(x)$ before canonicalization and store current/next baseline actions |
| **New P0-B** | `collect_transit_v7.py:199-210` (`myopic-welfare`, 30 episodes) used leaked $\lambda$ to pick actions | **ACCEPT (P0)** | Quarantine/exclude those 30 episodes from clean offline reuse (210 clean episodes remain); also fix fast-sim `demand_scale` leak (`all_lines_sim_env.py:94-103`) |
| **New P0-C** | Speed profile `(s+i)%5` collides with `val=(i%5==1)` so all 6 val episodes in 30-ep schedule share 1 speed block | **ACCEPT (P0)** | Explicitly cross `(demand, speed_profile, exogenous_tape, policy)` across 24+ balanced complete episodes |
| **New P0-D** | `rl_bridge.py:963-992,1377-1386` swallows failed TraCI hold commands & silently falls back to `0` pax / cap `50`; fast sim `bus.py:283-305,593-618` prewrites completion at arrival and collapses 0s/1s holds; lexical vs integer tie ordering | **ACCEPT (P0)** | Implement Stage 0 Acceptance Fixtures (fail-closed actuation, exact release/dwell logging, unified tie-order, zero future-prefix dependence) |
| **New P0-E** | Independent audit of all 480 fidelity episodes shows `1.25x` Beta reversal (`+40.56 s` fast vs `-28.98 s` SUMO, `69.54 s` gap) is `52.66 s` waiting (`2ΔW`) + `16.88 s` riding (`ΔI`); Beta ignores `lambda`/headways, so shared-stop multi-line passenger choice (`2,201/15,947` legs pre-committed to one random line in fast sim) + open-door boarding clock + berth/signal mechanics are primary physical suspects | **ACCEPT (P0 — HUGE CATCH)** | Upgrade Pilot 1B to fix shared-stop first-feasible-service multi-line boarding, open-door boarding clock, and decision-time neighbor updates, verifying against `1.25x` Beta + 1A controls before RL training |
| **Mechanism 1A** | Add **Fixed Trip-by-Stop Holding Table `F` atop `h_H`** (same physical actuator, zero live state) + `Depot +150s` + train-optimized timetable $s^*$ + value-of-information test $\mathcal{V}$; run 12 SUMO episodes first (`1 block × {1.00, 1.25} × 6 arms`) before 54-ep expansion; separate accounting-horizon sensitivity (24k/27k) from operational continuation (common tail service) | **ACCEPT (P0)** | Adopt exact 12-ep -> 54-ep Pilot 1A protocol and explicit $G_{\text{plan}}$ vs $G_{\text{live}}$ estimand decomposition |
| **Credit Arch A** | Reject physical-time *discounting* $\gamma_k=e^{-\beta\Delta t_k}$ (crushes $t=18,000$ weight to `0.00674`!), replace with **Undiscounted Global Critic + Physical-Time Trace Decay** $\lambda_k=e^{-\Delta t_k/H}$ ($H \in \{600, 1800\}$ s) + MC anchor ($\omega=0.25$) + dense telescoping completion cost $c_k^u=(U(t_{k+1})-U(t_k))/N$ | **ACCEPT (MAJOR UPGRADE)** | Replace Blueprint M1 with Architecture A as primary scalable learner |
| **Credit Arch B** | Challenger **Paired-Action Counterfactual Difference Critic** $D_F^\pi(X,a)=\mathbb{E}_\xi[F^{a\to\pi}-F^{b\to\pi}\mid X]$ with local distillation | **ACCEPT (CHALLENGER)** | Test Architecture B on targeted paired continuations after Architecture A baseline is running |
| **Action Space** | Start with full-range deduplicated discrete residual grid $\mathcal{A}(o)=\text{unique}\{b, 0, 30, 60, [b\pm 5]_0^{60}, [b\pm 15]_0^{60}\}$ initialized at $\widehat D \equiv 0$ (exact $h_H$, zero boundary-gradient dead zones), then challenge with continuous asymmetric residual $a=b+(60-b)[z]_+ - b[-z]_+$ | **ACCEPT** | Adopt discrete full-range residual grid first, continuous asymmetric residual second |
| **M3 Dynamics Ratio** | Keep compact dynamics-ratio weighting (H2O+/DARC) strictly as a gated secondary ablation outside critical path (due to hidden-queue residual bias $\int (E_M[B|x,v]-E_S[B|x,v])p_M(dv|x)$) | **ACCEPT** | Demote M3 to secondary gated ablation (promote only if ESS > 30% + held-out moment improvement + paired SUMO gain over unit weights) |
| **Baselines & Sibling** | Add **schedule earliness control** (strongest completed-leg baseline in `tdag059`!), corridor-entry merge pacing on Network B, and reconcile `tdag059` adaptive rule formula + disclose prior preprint (`arXiv:2609.39868` if applicable) | **ACCEPT** | Add schedule earliness control & two-panel sibling comparison; start Network B with 9 corners+center before 27-cell expansion |
| **Advancement Gates** | Separate realistic non-inferiority/superiority hypothesis (`delta >= 10 s/pax` pooled gain, `m <= 0.10 pp` or `0.00 pp` completion margin, `<= 5 s/pax` single-regime harm cap) from strict all-cell dual superiority; flag that `10` blocks may need sizing up to `~20-25` blocks if true gain is near `10-20 s` | **DEFER TO USER SIGN-OFF** | Present explicitly in 1-page Go/No-Go Brief |

---

## 2. Two Decisions Requested From User Before Launching Phase 1 Code Edits

1. **Primary Hypothesis & Advancement Gate**:
   - **Option 1 (Recommended — Balanced Top-Venue Gate)**: Require `>= 10 s/pax` pooled welfare gain over key comparators (`h_H`, `h_H+60`, `Fixed Table F`, `MPC`), completion nondegradation (`<= 0.00 pp` or `<= 0.10 pp` loss per demand), and `<= 5 s/pax` max degradation in any single demand regime (with explicit applicability boundary if low demand is neutral).
   - **Option 2 (Strict Dual Superiority Everywhere)**: Require strict improvement on BOTH `Y` and `R_cmp` in every single demand regime (`0.75x`, `1.00x`, `1.25x`).
2. **Offline Dataset (`D_off`) Runtime Handling**:
   - **Option 1 (Recommended for Phase 1–2 Speed)**: Quarantine the 30 contaminated `myopic-welfare` episodes, regenerate strictly causal features on the remaining **210 clean episodes** (noting `1.27.1` collection vs `1.25.0` eval as a labeled mixed-runtime warm-start sensitivity, and deciding after Pilot 1C whether to recollect a pure-`1.25.0` set including gain-1 `h_H` / schedule control before Phase 5 final confirmation).
   - **Option 2 (Pure 1.25.0 From Day 1)**: Collect a fresh pure-`1.25.0` offline dataset (~210–240 episodes, ~70 CPU-hours on `jtl110gpu`/`jtl110gpu2`) before Phase 2 training.

---

## 3. Immediate Phase 1 Launch Plan Upon Approval

1. **Stage 0 (Codex `gpt-6.3-astra @ ultra` Harness)**: Implement causal arrival-rate prior (zero look-ahead), uncompressed raw $b(x) = h_H(x)$, fail-closed SUMO actuation & passenger-level boarding/denial/transfer instrumentation, unified tie-ordering, and acceptance test suite.
2. **Pilot 1A (12 SUMO episodes -> ~25 min wall-clock on `jtl110gpu`/`jtl110gpu2`, 10 workers)**: Run `Zero`, `h_H`, `Causal h_H+60`, `Fixed Table F + h_H`, `Depot +150s + h_H`, `Depot +150s + Causal h_H+60` on 1 fresh block × `{1.00, 1.25}` (+ 24k/27k snapshots). If clean, expand to 3 blocks × 3 demands (54 episodes) + demand-pulse shocks to decide `G_plan` vs `G_live`.
3. **Pilot 1B (Parallel Codex Track)**: Fix fast simulator shared-stop multi-line first-feasible-service boarding, open-door boarding clock, and completion-time neighbor observation; re-test against SUMO on 1A controls + `1.25x` Random Beta reversal.
4. **Pilot 1C (After 1A/1B Pass)**: Train **Architecture A** (undiscounted global critic with physical-time trace decay + dense telescoping completion cost + discrete full-range residual grid $\mathcal{A}(o)$) on 24 balanced, unconfounded complete simulator episodes; verify critic calibration, action-sign discrimination (`>= 70%`), and 3-block SUMO gain over `h_H`, `Causal h_H+60`, `Fixed Table F`, and `MPC`.
