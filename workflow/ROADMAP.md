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

**Route A Success Criterion (User-Approved Go/No-Go Gates — Confirmed 2026-12-20)**:
A **clean, zero-leakage, service-invariant learning controller** trained using offline microscopic logs + bounded interaction in an aligned fast event-based simulator MUST:
1. **Strictly eliminate all P0 code/evaluation defects**: zero arrival-rate look-ahead leakage (`rl_bridge.py:480-484`, `all_lines_sim_env.py:94-103`), uncompressed raw $b(x)=h_H(x)$, fail-closed SUMO actuation & sensor handling, aligned event-simulator shared-stop multi-line boarding / neighbor timing / completion denominator, unified tie-ordering, and frozen SUMO/libsumo `1.25.0` runtime.
2. **Offline Dataset Policy (User Option 1)**: Quarantine the 30 contaminated `myopic-welfare` episodes in `D_off`; regenerate strictly causal features + uncompressed $b(x)$ on the remaining **210 clean episodes** (SUMO `1.27.1`, explicitly labeled as mixed-runtime warm-start sensitivity for Phase 1–2); decide after Pilot 1C whether to recollect a pure-`1.25.0` offline dataset (including gain-1 `h_H` & schedule control) before Phase 5 confirmation.
3. **Prospective Advancement & Dominance Gate (User Option 1 — Balanced Top-Venue Gate)**:
   - On pooled welfare across demands against each key comparator (`h_H`, `Causal h_H+60`, `Fixed Table F`, `Rolling-Horizon MPC`, and best offline/hybrid RL baselines): achieve **`>= 10 s/pax` net welfare improvement** (`\delta = 10 s/pax`),
   - Per-demand completion noninferiority: **`<= 0.10 pp` max completion loss per demand** (with strict `0.00 pp` nondegradation reported explicitly alongside),
   - Per-demand welfare harm cap: **`<= 5 s/pax` max degradation in any single demand regime** (explicitly mapping low-demand applicability boundaries rather than overclaiming universal dominance),
   - All evaluated on **fresh, unseen Changsha SUMO blocks** (Phase 1A/1B/1C dev blocks: fresh seeds `9101–9103` / `9201–9203`, completely disjoint from historical v14–v20 seeds `5101–8210`; Phase 5 confirmation blocks: fresh seeds `9501–9525` / `9601–9625`).
4. **Demonstrate genuine cross-network generalization & applicability boundaries**:
   - Evaluate **A → A** (Changsha unseen), **A → B** (Changsha → independent synthetic 2-line shared-trunk SUMO corridor, zero-shot transfer!), and **B → B** (synthetic retrained), staged **9 corners+center → 27-cell Domain of Applicability** over `Headway (180/360/600 s) × Through-to-Local Ratio (0.5/2/5) × Pressure (0.6/1.0/1.4)` + stop-spacing/capacity probes.
5. **Resolve ALL valid technical points from Reviewer 1 (R1-1 through R1-7, R1-9)** while **strictly rejecting R1-8's 4 coercive unrelated citations**.

---

## 2. Forensic Root Causes Discovered in Scouting & `6.3 Astra Pro` Review (`workflow/00_scouting/`, `workflow/01_brainstorm/`)

1. **P0 Look-Ahead Leakage & Contaminated Offline Behavior (`scout_2_report.md` §4, `Route_A_Architectural_Review.md` §5)**:
   - `rl_bridge.py:480-484` & `stop.py:43-59` compute hourly `lambda` from realized test passenger XMLs (in 112/1,152 nominal activations, ALL contributing passengers arrived in the future!); `all_lines_sim_env.py:94-103` also leaks scenario `demand_scale` into fast-sim actor input!
   - `collect_transit_v7.py:199-210` (`myopic-welfare`, 30 episodes) used leaked `lambda` to choose actions -> **must quarantine those 30 episodes** (210 clean episodes remain).
2. **P0 Data-Contract, Actuation & Tie-Order Bugs (`Route_A_Architectural_Review.md` §5–6)**:
   - `mdp_contract_v7.py:273-335` clips headway ratios at 5, making exact $h_H$ unrecoverable from canonical features -> must compute raw $b(x)=h_H(x)$ prior to compression.
   - `rl_bridge.py:963-992,1377-1386` swallows failed TraCI hold commands (logging requested hold anyway) and falls back silently to `0` pax / cap `50` on sensor error -> must fail closed.
   - `bus.py:283-305,593-618` prewrites completion at arrival and collapses 0 s / 1 s holds; tie-ordering differs (lexical in collection vs integer in fast sim).
3. **P0 Credit-Assignment Collapse (`scout_1_report.md` §1.3, `Route_A_Architectural_Review.md` §4)**:
   - 1-step undiscounted TD over 13,686 asynchronous steps yielded terminal MAE `157.61` and wild seed drift (`0.26 s` to `30.18 s` mean hold; `+189.42 s` extra onboard delay). Eq. (14) chopped 95.13% of positive raw proposals (`12.79 s -> 2.41 s`).
   - Physical-time *discounting* would crush $t=18,000$ weight to `0.00674` -> replaced by **Undiscounted Global Critic with Physical-Time Trace Decay** ($\lambda_k=e^{-\Delta t_k/H}$) + MC anchor + dense telescoping completion cost $c_k^u=(U(t_{k+1})-U(t_k))/N$.
4. **P0 Online Budget & Speed-Profile Split Confounds (`scout_1_report.md` §2.2, `Route_A_Architectural_Review.md` §5)**:
   - 25k events (`< 2` episodes) gave 1 `0.75x` train ep + 1 truncated `1.00x` val ep + ZERO `1.25x` eps -> AUC `0.4520`.
   - Even at 30 episodes, `P_i=(s+i)%5` + `val=(i%5==1)` confines all 6 val episodes to 1 speed-profile block -> must explicitly cross `(demand, speed_profile, exogenous_tape, policy)` across 24+ balanced complete episodes.
5. **P0 Simulator Waiting-Response Discrepancy (`Route_A_Intervention_Audit.csv`, `Route_A_Architectural_Review.md` §1, §6)**:
   - Independent recomputation of all 480 fidelity records shows `1.25x` Random Beta reversal (`+40.56 s` fast vs `-28.98 s` SUMO, `69.54 s` gap = `52.66 s` waiting `2ΔW` + `16.88 s` riding `ΔI`). Because Beta ignores `lambda`/headways, physical **shared-stop multi-line passenger choice** (`2,201/15,947` multi-line legs pre-committed to 1 random line in fast sim instead of first-feasible-service), open-door boarding clock, and berth/signal interactions must be fixed in Pilot 1B.
6. **P0 Timetable Phase-Shifting vs Genuine Dynamic Control (`scout_2_report.md` §2, `Route_A_Architectural_Review.md` §2)**:
   - `98.18%` of 60-s rule activations fired on non-final trips at early stops 0–7, shifting downstream arrivals ~+2.5 min later. Must separate predictable planning/timing (`G_plan` via Depot +150s / train-optimized timetable $s^*$ and **same-actuator Fixed Trip-by-Stop Holding Table `F`**) from genuine live adaptive control (`G_live` + value-of-information test $\mathcal{V}$) in Pilot 1A BEFORE large RL sweeps!

---

## 3. Competing Methodological Architectures (Updated After `6.3 Astra Pro` Review)

All architectures share: (a) strictly causal historical arrival-rate prior (zero look-ahead), (b) service-invariant encoder & tie handling, (c) aligned fast event-based simulator validated on signed intervention responses (including `1.25x` Beta & 1A controls), (d) 24+ balanced complete episodes crossing `(demand, speed_profile, tape)`, and (e) full-range residual action authority initialized strictly at exact $b(x)=h_H(x)$ (starting with deduplicated discrete grid $\mathcal{A}(o)=\mathrm{unique}\{b, 0, 30, 60, [b\pm 5]_0^{60}, [b\pm 15]_0^{60}\}$ and challenging with continuous asymmetric residual $a=b+(60-b)[z]_+ - b[-z]_+$).

- **Architecture A (Primary Scalable Learner) — Undiscounted Global Critic with Physical-Time Trace Decay + Dense Telescoping Completion Constraint**:
  - Exact per-passenger interval costs $c_k^Y = \frac{1}{NS}\int_{t_k}^{t_{k+1}} q(t)\,dt$ and dense telescoping completion cost $c_k^u = (U(t_{k+1})-U(t_k))/N$ (realized $N$ used for retrospective training labels only, hidden from deployed actor).
  - Trace decay $\lambda_k = \exp(-\Delta t_k / H)$ ($H \in \{600, 1800\}$ s; $\lambda_k=1$ on simultaneous zero-duration transitions) preserves the exact undiscounted fixed point:
    $$G_{k,\lambda}^j = c_k^j + (1-z_k)\big[(1-\lambda_k)\bar V_j^\pi(X_{k+1}) + \lambda_k G_{k+1,\lambda}^j\big]$$
  - MC-anchored loss ($\omega=0.25$) on frozen-policy complete rollouts; separate welfare & completion heads; constrained residual selection $\arg\min_{a\in\mathcal{A}(o)} [\widehat D_Y + \widehat D_{\mu u} + \kappa\widehat\sigma_D + \eta((a-b)/60)^2]$.
- **Architecture B (Scientific Challenger) — Local Actor with Centralized Paired-Action Counterfactual Difference Critic**:
  - Branch simulator from reachable states under baseline $b$ vs candidate $a$ with common exogenous tape $\xi$ and common continuation $\pi$ to directly regress $D_F^\pi(X,a) = \mathbb{E}_\xi[F^{a\to\pi}-F^{b\to\pi}\mid X]$ with $\widehat D_F(X,b)=0$, then distill cost vectors onto deployable local observations $o$.
- **Secondary Gated Ablation (M3 — Off-Dynamics Correction, Outside Critical Path)**:
  - Compare Unit-Weight vs Compact-Physics H2O+ (detached clipped TD weights) vs DARC (reward shift) ONLY under crossed demand/profile/tape validation; admit ONLY if raw ESS > 30%, held-out physical moments improve, AND paired SUMO policy beats identical unit weights.

---

## 4. Phased Execution Plan & Hard Gates (Updated After Batch 001 Tier-W Review: `0 -> 1A/1B-v1 -> 1A/1B-v2 + Control Screen || Network B -> 1C -> 2 -> 3 -> 4 -> 5`)

| Phase | Milestone | Key Deliverables | Hard Exit Gate |
|---|---|---|---|
| **Phase 0** | Scouting & Blueprint Stress-Test | 3 Codex scouts, `ROADMAP.md`, `route_a_blueprint.md`, `6.3 Astra Pro` review + `04_triage_and_go_nogo_brief.md` | **DONE** — user approved Option 1 Gate & `D_off` policy |
| **Phase 1A/1B-v1** | Stage 0 P0 Fixes + Initial 27-Ep SUMO Pilot 1A + 315-Ep Fast-Sim Alignment | Stage 0 Tier-L `PASS (P0=0)`; 27 SUMO 1.25.0 eps (`b9101`, `0.75/1.00/1.25×`, 9 arms); serial-alighting discovery eliminating 5/5 sign flips; 210-ep clean causal sidecar; Batch 001 Tier-W review caught `595–1,173` missed-alighting "completed" teleports & `F_closed` reproducing `80–100%` of `A2` | **DONE (`CONDITIONAL_GO_FOR_CORRECTED_PILOT_1A`; Pilot 1C training HELD)** |
| **Phase 1A/1B-v2** | Physical Service Repair (`route_a_service_v2`) + Operational Continuation + Clean Shocks + Fleet Blocks | Repair mandatory passenger service completion ($t_m$ epoch -> **0 missed alightings, 0 teleports**) in BOTH SUMO & fast sim; add 2h common tail-service Operational Continuation (protected core cohort $\mathcal{P}$ + background); add clean interior `±600 s` pulse & 15-min `30%` speed-cap shocks; add bipartite-matching fleet lower bound ($n_{\text{trips}} - |\mathcal{M}_{\max}|$) & common safety mask $\mathcal{A}_{\text{safe}}$; run 6-ep SUMO door-fix sentinel (`D_service`) & requalify fast sim on same-block paired contrasts | **ZERO missed alightings / teleports** verified via SUMO `--stop-output`/`--tripinfo-output`; exact no-op fork identity; exact continuation & shock prefix invariants |
| **Phase 1B-Screen** | Fast Control Opportunity Screen ($\mathcal{V}$ + Linear Rule + Rolling-Horizon MPC + `s*`/`P_s`) | Train-fit published timetable $s^*$ & optimized fixed overlay $P_s$; cross-fitted Value-of-Information $\mathcal{V}$; 3-feature linear causal rule ($L_{\text{lin}}$ + refitted twin $L_{0,\text{lin}}$); multi-step Rolling-Horizon Passenger-Time MPC ($L_{\text{MPC}}$ + twin $L_{0,\text{MPC}}$, doubled-horizon/beam stability check); sequential 6 -> 9 -> 15 SUMO live screen on `9102–9103` | Establish whether genuine dynamic headroom $G_{\text{live}} / G_{\text{net}} \ge 10\text{ s/pax}$ exists on Changsha under common fleet & protected cohorts before launching RL optimization |
| **Phase 1B-NetB** *(Parallel)* | Independent Synthetic 2-Line Shared-Trunk Corridor (`bus_h2o/network_b/`) | Single manifest compiled to BOTH SUMO 1.25.0 & zero-teleport fast sim (2 branches, 2 pre-merge holds, 4 shared berth-limited trunk stops, captive/flexible/through riders, warm-up + scored cycles + real tail); analytic optimal hold $a^*$ unit test; merge pacing; paired-world cross-line info test & uncoupled negative control | Verified SUMO/fast agreement, zero missed alightings/teleports, positive cross-line double-difference over uncoupled control |
| **Phase 1C** | Gated Architecture A Proof-of-Concept & 1-Seed Screen | *(Unlocked ONLY after Phase 1A/1B-v2 & Control Screen pass)* Service-invariant set encoder, exact uncompressed $b^\circ$, full-range feasible grid $\mathcal{A}$, undiscounted global critic + physical-time trace decay ($\lambda_k=e^{-\Delta t_k/H}$) + MC anchor ($\omega=0.25$) + deadline completion & duty-hour/fleet heads, trained on 24 balanced crossed episodes | Critic calibration (`<10%`), balanced action-sign accuracy (`>=70%`), pooled gain `>=10 s/pax` over `P_s`, `L_0`, linear rule, and `MPC` under common fleet & protected cohorts |
| **Phase 2** | Challenger B, Continuous Residual & Ablations | Limited Architecture B paired-difference critic challenge, continuous asymmetric residual challenger, offline-prior sensitivity (210-ep warm-start vs no-warm-start), and gated M3 (compact H2O+/DARC vs unit-weight) on Dev Split | Winner locked on Dev Split; Tier-L Codex + Tier-W `6.3 Astra Pro` Plan-Fidelity Audit pass |
| **Phase 3** | Full SOTA & Two-Panel Sibling Baseline Suite | Classical (`Zero`, `Daganzo`, `h_H`, `Causal h_H+60`, `Schedule earliness`, `s*`, `F_s`, `P_s`, `Linear causal`, `Rolling-Horizon MPC`), Offline (`BC`, `IQL`, `CQL`, `RE-SAC`), Hybrid (`Online SAC`, `WSRL`, `RLPD`), External Transit RL (`Async Graph-Critic MARL`, `QR-SAC`), plus two-panel `tdag059` historical-frozen & corrected-service adaptations | All comparators bug-free under identical causal SMDP contract, common fleet mask & matched budgets |
| **Phase 4** | Network B Applicability Surface (Staged 9 -> 27 Cells) | Staged center + pressure `{0.6, 1.0, 1.4}` -> 9 corners+center -> 27-cell Domain of Applicability over `H ∈ {180,360,600} × ρ ∈ {0.5,2,5} × pressure {0.6,1.0,1.4}`, testing **A→B zero-shot** & **B→B retrained** + stop-spacing/capacity checks | Clear empirical applicability surface & zero-shot transfer boundary |
| **Phase 5** | Frozen Fresh Confirmation Sweep & R1 Audits | Generate fresh independent Changsha confirmation blocks (sized via dev variance, e.g., 15–25+ new blocks disjoint from v20's 8101–8110), pass Pre-Experiment + Plan-Fidelity + Scale-Safety Gates, run 5-seed confirmation + all R1 diagnostics | Dual-Model Convergence (`Codex read-only` + `ChatGPT Web 6.3 Astra Pro` `P0 = 0`), `code_stage_complete` |
| **Phase 6** | Paper Writing Relay (`paper-writing-relay`) | Crisp TR-C / T-ITS manuscript with transparent `tdag059`/`tdag005`/preprint disclosure, honest boundary/decomposition findings, zero procedural bloat, zero coercive R1-8 citations | Independent 3-Referee & Kill-Argument sign-off |

---

## 5. Archived Negative Results & Hard Constraints

- **Archived Failure 1**: Undiscounted 1-step TD (`gamma=1.0`) over 13,686 asynchronous network steps with raw `[0, 60]` Hurdle actor (`v14`) → severe critic miscalibration (`-0.056` vs `-4,011.32`) and wild over-holding (`14.80 s`, `Y=2,623.19`, 103 s worse than `h_H`). Never repeat raw 1-step undiscounted TD without credit-assignment redesign.
- **Archived Failure 2**: 25,000-event online budget (`< 2` episodes) with `trajectory_id % 5 == 1` validation and 229-D unregularized discriminator → 100% confounded demand/episode split (`0.75x` train vs truncated `1.00x` val, zero `1.25x` episodes). Never use `< 10` complete simulator episodes covering all demand levels for online training or domain ratio estimation.
- **Archived Failure 3**: Realized test-XML hourly arrival rates (`rl_bridge.py:480-484`) → future look-ahead leakage. Strictly banned in Route A.
- **Archived Failure 4**: Reviewer 1 Comment 8 DOIs (`10.1002/acs.3916`, `10.1177/09596518231199212`, `10.1080/00207721.2024.2409853`, `10.1007/s40998-026-01223-y`) → unrelated quadrotor/nonlinear fuzzy fault-tolerant control citation coercion. Strictly excluded forever.
- **Archived Failure 5 (Batch 001)**: Inherited `SUMO_ruiguang` parallel-door dwell prediction `4 + max(1.5*n_alight, 2.5*n_board)` + premature `duration=0` release caused `595–620` (`1.00×`) and `1,146–1,173` (`1.25×`) missed-alighting passengers per episode to be counted as "completed" via SUMO vehicle-removal teleports, contributing `-18.83 s/pax` to `A2 - A1`'s high-demand `both_complete` contrast. Strictly repaired via `route_a_service_v2` mandatory service completion before any primary Route A claim.
- **Archived Failure 6 (Batch 001)**: Open-loop schedule-replay `F_open` (`2,222` cells) doubled holding (`11.37 s`) and inflated peak trips (`+15–16`); closed-loop `F_closed` (`1,186` cells, zero live state) reproduced `80.4% / 96.3% / 100.3%` of `A2_causal_h_H_60`'s gain atop `h_H`, falsifying the historical `I_b=0` 60-s rule as a live-adaptive learning mechanism. Never claim live sensing superiority without beating refitted closed-loop `F_s`, train-fit `s*` / `P_s`, and a refitted restricted-information twin $L_0(Z)$.
