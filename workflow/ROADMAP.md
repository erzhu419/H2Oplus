# H2Oplus Route A Research Roadmap (Top-Venue Overhaul)

**Project**: Completion-Aware & Dynamics-Aligned Residual Hybrid RL for Multi-Line Bus Holding
**Target Venues**: *Transportation Research Part C: Emerging Technologies* (primary) or fresh submission to *IEEE Transactions on Intelligent Transportation Systems*
**Git Branch**: `feat/route-a-overhaul` (branched from frozen rejected submission commit `e5f1f4fb` on `master`; sibling repos `../../offline-sumo` (`tdag059`) and `../../Catetorical-Feature-SAC-in-bus-simulation` (`tdag005`) are strictly READ-ONLY with 0 diff)
**Date Initiated**: 2026-12-20

---

## 1. Non-Negotiable Scientific North Star

The rejected IEEE T-ITS manuscript (`T-ITS-26-10-6104`) failed because:
1. **Undisclosed sibling overlap (R4 #1, AE #5)**: Failed to cite/differentiate/benchmark against same-author TSE 2026 papers (`10.1093/tse/tdag059` on the exact same Changsha 12-line SUMO benchmark, and `10.1093/tse/tdag005` on a bidirectional Python simulator).
2. **Learning added insufficient value over a heuristic rule (R2, R4 #2, AE #1)**: Raw learned policy (`Y = 2,623.19 s/pax`) lost to simple two-way linear headway feedback `h_H` (`2,519.73`) by `103.46 s`; adding the 60-s heuristic rule to `h_H` already captured `-93.22 s` (`2,426.52`), leaving only `-33.78 s` (`1.39%`) for the full RL+calibration pipeline — and RL lost at low demand (`+1.52 s`).
3. **Abandoned off-dynamics correction (R4 #3, R1 #3, AE #3)**: Domain discriminator collapsed on held-out trajectories (`AUC = 0.4520`), forcing fallback to unit weights and leaving standard IQL + mixed-replay SAC with ad-hoc stabilization and two hand-crafted inference wrappers (`Eq. 14` calibration + `Eq. 15` 60-s rule).
4. **Questionable rule physics & unverified thresholds (R3, R4 #4, R1 #5, AE #2)**: `I_b = 0` triggered 98.18% on regular trips at early stops 0–7 (shifting downstream arrivals +2.5 min later and worsening network headway SD), appearing tailored to the `T = 24,000 s` horizon cutoff; no sensitivity sweep over thresholds.
5. **Single network & missing external SOTA baselines (R1 #9, R2, R3, R4 #5, AE #4)**: Only Changsha 12-line network; missing rolling-horizon passenger-time MPC, distributional transit RL, MARL, and `tdag059` baselines (BC, CQL, RE-SAC, WSRL, RLPD).

**Route A Success Criterion (Hard Go/No-Go Gate before Confirmation/Paper)**:
A **clean, zero-leakage, service-invariant learning controller** trained using offline microscopic logs + bounded interaction in an aligned fast event-based simulator MUST:
1. **Strictly eliminate all P0 code/evaluation defects**: zero arrival-rate look-ahead leakage (`rl_bridge.py:480-484`), aligned event-simulator neighbor observation timing & completion denominator, frozen SUMO/libsumo `1.25.0` runtime across collection/evaluation, and verified signed intervention-response simulator fidelity.
2. **Achieve genuine, end-to-end learning dominance WITHOUT ad-hoc hand-crafted inference hacks** (no post-hoc `Eq. 14` guillotine, no hard-coded `I_b=0` 60-s override — OR if a lightweight safety shield is ablated, the *learned policy itself* must drive the primary gain):
   - Beat **Zero hold**, **Daganzo**, **Two-way linear `h_H`**, **Rolling-horizon Passenger-Time MPC**, **Legacy `h_H + 60-s rule`**, AND **offline/online/hybrid RL SOTA** (`BC`, `CQL`, `IQL`, `RE-SAC`, `Online SAC`, `RLPD`, `WSRL`, `DARC`, `QR-SAC`, `Event-driven MARL`) on **generalized passenger time `Y` AND completion rate `R_cmp`** across **ALL demand regimes (0.75×, 1.00×, 1.25×)** on **fresh, unseen Changsha SUMO test blocks** (never touching old v20 confirmation seeds 8101–8110/8201–8210 for dev tuning!).
3. **Demonstrate genuine cross-network generalization & applicability boundaries**:
   - Evaluate **A → A** (Changsha unseen), **A → B** (Changsha → independent synthetic 2-line shared-trunk SUMO corridor, zero-shot transfer!), and **B → B** (synthetic retrained), plus a **27-cell Domain of Applicability** response surface over `Headway (180/360/600 s) × Onboard-to-Boarding Ratio (Low/Med/High) × Demand (0.6/1.0/1.4)` + stop-spacing/capacity probes.
4. **Resolve ALL valid technical points from Reviewer 1 (R1-1 through R1-7, R1-9)** while **strictly rejecting R1-8's 4 coercive unrelated citations**.

---

## 2. Six Forensic Root Causes Discovered in Scouting (`workflow/00_scouting/`)

1. **P0 Look-Ahead Leakage (`scout_2_report.md` §4)**: `rl_bridge.py:480-484` & `stop.py:43-59` compute hourly arrival rate `lambda` from realized test episode passenger XMLs (in 112/1,152 nominal activations, ALL contributing passengers arrived in the future!). Enters both Eq. (15) and the 229-D canonical state!
2. **P0 Credit-Assignment Collapse (`scout_1_report.md` §1.3)**: Undiscounted 1-step TD (`gamma = 1.0`) over 13,686 asynchronous SMDP steps yields first-step `Q_min = -0.056` vs actual scaled episode return `-4,011.32` (70,000× miscalibrated!) and terminal MAE `157.61`! Seeds drifted wildly (`0.26 s` to `30.18 s` mean hold), causing `+189.42 s` extra onboard delay. Eq. (14) merely chopped 95.13% of positive raw proposals (slashing mean hold 81% from `12.79 s` → `2.41 s`).
3. **P0 <2-Episode Online Budget & Demand-Confounded Discriminator Split (`scout_1_report.md` §2.2)**: 25,000 events = 1.8 episodes (`13,686` events/ep). Trajectory 0 (`0.75x`) was the ONLY simulator training episode; Trajectory 1 (`1.00x`, truncated at 68%) was the ONLY simulator validation episode; **`1.25x` high demand was NEVER seen online!** Holding out SUMO gave AUC `0.9546`; holding out simulator gave `0.4515`; random transition split restored AUC to `0.8191`.
4. **P0 Simulator Semantics & Signed Intervention Fidelity (`scout_1_report.md` §4.1, `scout_2_report.md` §3 R1-7)**: Event simulator computes neighbor headways at arrival vs SUMO at base-service completion; simulator completion divides by generated journeys instead of `N_dep`; **10 of 21** intervention-demand cells in v7 had opposite signed response vs SUMO (e.g., at 1.25x, Random Beta was `+40.56 s` in sim vs `-28.98 s` in SUMO). Also manuscript cited v6 zero-hold numbers (`4.61%/8.75%`) instead of v7 (`1.85%/5.07%`).
5. **P1 True Physics of the 60-s Rule (`scout_2_report.md` §2)**: 98.18% (`1,131/1,152`) of 60-s activations occur on **non-final trips** at stops 0–7 (before the next scheduled trip launches from depot), shifting downstream arrivals ~+2.5 min later. At high demand, this shifts extra vehicle capacity past post-8,100 s demand peaks (e.g., `705S_13`) and delays final trips ~102 s; individual boarding/denial causal shares remain unmeasured.
6. **P1 Sibling Differentiation & Reusable Assets (`scout_3_report.md`)**: `tdag059` (`../../offline-sumo/`) shares exact Changsha SUMO XMLs but uses 16-D same-bus shaped headway reward + direct SUMO online interaction; `tdag005` uses a separate Python corridor simulator. `H2Oplus` already has v7 chronological-SMDP profiles for `bc`, `cql`, `iql`, `sac-online`, `rlpd`, `wsrl`, `h2oplus`, `h2oplus-no-ratio`, plus all 589 MB v7 HDF5 and SUMO 1.25.0 (`LSTM-RL` / `h2oplus-v6` conda envs) locally and on `jtl110gpu` / `jtl110gpu2`.

---

## 3. Competing Methodological Candidates (To Test Fairly on Dev Split)

We will NOT bet blindly on a single mechanism. All candidates share: (a) strictly causal historical arrival-rate features (zero look-ahead), (b) service-invariant state encoding (no 12-line one-hot IDs, enabling zero-shot cross-network transfer), (c) aligned fast event-based simulator with multi-episode coverage across all 3 demands (e.g., 15–30 complete episodes = ~200k–400k events, taking only ~10–20 min!), and (d) exact classical `h_H` residual initialization.

- **Candidate M1 — SMDP Continuous-Time Discounted + Multi-Step/MC-Anchored Residual Hybrid RL (Full-Range Expressive Residual)**:
  - Action: $h_\phi(s) = \mathrm{clip}(h_H(s) + \Delta h_\phi(s), 0, 60)$ initialized strictly at $\Delta h_\phi \equiv 0$ (exact $h_H$ reproduction at step 0), with full range $\Delta h_\phi \in [-60, +60]$ (or asymmetric $[-h_H, 60-h_H]$) plus an optional zero-residual hurdle gate so the agent can BOTH match $h_H$ exactly at low demand AND discover large capacity-timing holds up to 60 s when beneficial.
  - Credit Assignment: Replace broken 1-step undiscounted TD with SMDP physical-time discounting $\gamma(\Delta t_k) = e^{-\beta \Delta t_k}$ ($\gamma(0)=1$ on zero-duration intra-group transitions!) + $n$-step / $\mathrm{TD}(\lambda)$ or MC-anchored critic returns, normalizing rewards by expected departed passengers so Q-magnitudes are $O(1)$–$O(10)$ and horizon-calibrated.
- **Candidate M2 — Completion-Constrained Residual Hybrid RL (Terminal Unserved-Journey Cost / Dual Lagrangian)**:
  - Directly internalize the finite-horizon truncation bias into the learning objective instead of using a hard-coded 60-s rule:
    - **M2a (Principled Terminal Unserved Cost)**: Append physically grounded unserved-journey residual travel cost $-\alpha_{\text{un}} \cdot U_T$ (or per-unfinished-passenger remaining-trip estimate) at episode termination + optional stop-level denied-boarding shaping, keeping pure reward maximization aligned with $(Y, R_{\text{cmp}})$.
    - **M2b (Episode-Level Lagrangian Constraint)**: Separate completion-shortfall critic $Q_C(s, a)$ with episode-level dual update $\lambda \leftarrow [\lambda + \eta_\lambda(U_T/N_{\text{dep}} - \epsilon)]_+$ over multi-episode rollouts (now feasible with 15–30+ episodes!).
- **Candidate M3 — Compact-Physics Dynamics-Aware Off-Dynamics Correction (Revived H2O+ vs DARC vs Unit-Weight)**:
  - With multi-episode simulator coverage across all 3 demand regimes (fixing the 1-episode demand confound!), train a regularized **16-D compact physical transition discriminator** (headway ratios, targets, presence flags, load/capacity, causal demand rate, dwell, action, next headways/presence, $\Delta t/T$, with L2 weight decay + dropout + temperature calibration) on matched-policy transitions.
  - Gate strictly on held-out episode AUC, Brier calibration, and ESS (>30%); compare **Compact-H2O+ (TD weighting)** vs **Compact-DARC (reward shift)** vs **Unit-Weight Residual Hybrid RL** head-to-head. Prune if it shows zero net gain on SUMO dev split (Good Drift).

---

## 4. Phased Execution Plan & Hard Gates

| Phase | Milestone | Key Deliverables | Hard Exit Gate |
|---|---|---|---|
| **Phase 0** | Scouting & Blueprint Stress-Test | 3 Codex scouts (`scout_1/2/3_report.md`), `ROADMAP.md`, `route_a_blueprint.md`, ChatGPT Web `6.3 Astra Pro` (max) architectural critique | Blueprint & Day-1 falsification pilot locked after `6.3 Astra Pro` review + user sign-off if strategic fork |
| **Phase 1** | P0 Fixes + Mechanism Falsification Pilot | (1) Remove `lambda` look-ahead leak; (2) Align event simulator timing & denominator + re-audit signed intervention fidelity (`Y(hold)-Y(zero)`); (3) Instrumented SUMO + fast-sim mechanism probe (early-only vs last-trip-only vs uniform +150s depot shift vs extended horizon `T=27,000s` vs `Eq.14` alone) | Simulator signed intervention error drastically reduced; exact causal breakdown of the 60-s rule and R3 horizon-extension question established |
| **Phase 2** | Core Algorithm Development (Dev Split Only) | Implement & compare **M1, M2a/M2b, M3** (service-invariant Residual Hybrid RL + fixed credit assignment + compact discriminator) on Changsha **Dev Split** (fresh dev seeds, never touching new confirmation blocks) | **Full-Baseline Dominance Gate on Dev**: Winner beats `Zero`, `h_H`, `h_H+60s`, `MPC`, and `IQL/CQL/SAC` on BOTH `Y` and `R_cmp` across all 3 demands (including `0.75x`!) without ad-hoc inference hacks; critic calibration error <5%; Tier-L Codex + Tier-W `6.3 Astra Pro` audit pass |
| **Phase 3** | Full SOTA & Sibling Baseline Suite | Port/implement & tune fairly on Dev Split: `Zero`, `Daganzo`, `h_H`, `h_H+60s`, `Rolling-Horizon MPC`, `BC`, `CQL`, `IQL`, `RE-SAC (tdag059)`, `Online SAC`, `RLPD`, `WSRL (tdag059)`, `DARC`, `Active H2O+`, `QR-SAC (distributional)`, `Event-Driven CTDE MARL` | Every baseline verified bug-free under identical causal SMDP protocol, unified SUMO `1.25.0`, and matched budgets |
| **Phase 4** | Independent Synthetic Network & 27-Cell Applicability Domain | Build fresh signalized 2-line shared-trunk SUMO 1.25.0 + calibrated event simulator (`netgenerate`/`netconvert 1.25.0`), run **A→B zero-shot transfer**, **B→B retraining**, and **27-cell applicability matrix** (`Headway × Load/Boarding Ratio × Demand` + spacing/capacity probes) | Verified simulator agreement on Network B; clear empirical boundary showing where RL beats classical & MPC |
| **Phase 5** | Frozen Fresh Confirmation Sweep & R1 Audits | Generate **fresh independent Changsha confirmation blocks** (10 new traffic/demand seed pairs disjoint from v20's 8101–8110/8201–8210), pass Pre-Experiment + Plan-Fidelity + Scale-Safety Gates, run 5-seed full confirmation matrix, compute all R1 diagnostics (within-block SD, `N_dep` invariance, signed fidelity, random-vs-grouped AUC, sensitivity) | Dual-Model Convergence (`Codex read-only` + `ChatGPT Web 6.3 Astra Pro` `P0 = 0`), `code_stage_complete` |
| **Phase 6** | Paper Writing Relay (`paper-writing-relay`) | Clean, punchy TR-C / T-ITS manuscript with transparent `tdag059`/`tdag005` differentiation, crisp mechanistic figures, zero procedural bloat, and zero coercive R1-8 citations | Independent 3-Referee & Kill-Argument sign-off |

---

## 5. Archived Negative Results & Hard Constraints

- **Archived Failure 1**: Undiscounted 1-step TD (`gamma=1.0`) over 13,686 asynchronous network steps with raw `[0, 60]` Hurdle actor (`v14`) → severe critic miscalibration (`-0.056` vs `-4,011.32`) and wild over-holding (`14.80 s`, `Y=2,623.19`, 103 s worse than `h_H`). Never repeat raw 1-step undiscounted TD without credit-assignment redesign.
- **Archived Failure 2**: 25,000-event online budget (`< 2` episodes) with `trajectory_id % 5 == 1` validation and 229-D unregularized discriminator → 100% confounded demand/episode split (`0.75x` train vs truncated `1.00x` val, zero `1.25x` episodes). Never use `< 10` complete simulator episodes covering all demand levels for online training or domain ratio estimation.
- **Archived Failure 3**: Realized test-XML hourly arrival rates (`rl_bridge.py:480-484`) → future look-ahead leakage. Strictly banned in Route A.
- **Archived Failure 4**: Reviewer 1 Comment 8 DOIs (`10.1002/acs.3916`, `10.1177/09596518231199212`, `10.1080/00207721.2024.2409853`, `10.1007/s40998-026-01223-y`) → unrelated quadrotor/nonlinear fuzzy fault-tolerant control citation coercion. Strictly excluded forever.
