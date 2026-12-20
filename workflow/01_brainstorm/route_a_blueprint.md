# Route A Overhaul Blueprint: From Rejected IEEE T-ITS Manuscript to Top-Venue Contribution

**Target**: Independent analytical audit & architectural stress-test by ChatGPT `6.3 Astra Pro` (max).
**Please respond in English only.**

---

## 1. Context: Why `T-ITS-26-10-6104` Was Rejected

Our manuscript *"Completion-Aware Bus Holding Using Hybrid Offline and Simulation-Based Reinforcement Learning"* (`T-ITS-26-10-6104`) received a **Direct Reject** from IEEE T-ITS (R1: Minor Revision with 8 sharp technical points + 1 coercive unrelated citation block; R2: Reject; R3: Major Revision for New Review; R4: Reject with References=1/5). The Associate Editor distilled five fatal defects:

1. **Undisclosed sibling overlap (R4 #1, AE #5)**: Failed to cite, differentiate, or benchmark against two 2026 *Transportation Safety and Environment* papers by the exact same author group:
   - `10.1093/tse/tdag059` (*Offline and offline-to-online RL for bus holding control*, Sept 2026 — exact same Changsha 12-line SUMO road/timetable/passenger network, 3.37M same-bus transitions, shaped headway reward, direct SUMO online interaction, evaluating BC/CQL/RE-SAC/WSRL/RLPD + 5 classical rules).
   - `10.1093/tse/tdag005` (*Single agent robust DRL for bus fleet control*, March 2026 — separate bidirectional Python corridor simulator).
2. **RL added minimal value over a heuristic rule (R2, R4 #2, AE #1)**:
   - Raw learned actor (`Y = 2,623.19 s/pax`, `R_cmp = 96.453%`) lost to simple two-way linear headway feedback `h_H` (`2,519.73`, `95.942%`) by **+103.46 s**!
   - Adding the 60-s heuristic rule to `h_H` already yielded `2,426.52` (`-93.22 s`, `+0.589 pp`), whereas the complete RL+calibration+rule pipeline only added `-33.78 s` (`1.39%`) and `+0.119 pp` — and performed *worse* at low demand (`+1.52 s`, `-0.003 pp`).
   - Worse, the primary preregistered comparison fixed the RL policy and calibration and only compared a 20-s vs 60-s rule!
3. **Abandoned dynamics correction (R4 #3, R1 #3, AE #3)**: Domain discriminator collapsed on held-out trajectories (`AUC = 0.4520`, `ESS = 6.15%`), forcing fallback to unit TD weights and reducing the learner to IQL + mixed-replay SAC with ad-hoc stabilization and two hand-crafted inference wrappers (`Eq. 14` calibration + `Eq. 15` 60-s rule).
4. **Unjustified rule physics & finite-horizon concern (R3, R4 #4, R1 #5, AE #2)**: `I_b = 0` rule appeared tailored to finite-horizon truncation (`T = 24,000 s`), worsened network headway SD (`0.2114` vs `0.1687`), and had zero threshold sensitivity analysis.
5. **Single network & missing external SOTA baselines (R1 #9, R2, R3, R4 #5, AE #4)**: Only Changsha 12-line network; missing rolling-horizon passenger-time MPC, distributional transit RL, MARL, and `tdag059` baselines.

Plus **Reviewer 1's valid technical critiques** (excluding R1-8 coercive citations):
- R1-1: Verify/report `N_dep` invariance across arms (verified: strictly invariant across all 1,410 evaluations!).
- R1-2: Hurdle deterministic rule is gate-and-median, not distribution mode.
- R1-3: Report random-transition-split discriminator AUC (distinguishing overfitting from absence of dynamics gap) and paired test of H2O+ vs unit weights.
- R1-4: Report Eq. (14) calibration modification fraction and isolate calibration-alone vs completion-rule effects.
- R1-5: Sensitivity analysis over rule thresholds (`load`, `window_start`, duration).
- R1-6: Report within-block variance and clarify 10-block independence unit.
- R1-7: Report simulator fidelity error directly on the *intervention difference* `Y(hold) - Y(zero)`.
- R1-9: Add an independent synthetic network varying stop spacing & frequency (paired with R3's request to map the domain of applicability over onboard-to-boarding ratio & headway).

---

## 2. Six Hidden Root Causes Uncovered by Local Forensic Code Audit

Three parallel forensic audits of the codebase (`workflow/00_scouting/scout_{1,2,3}_report.md`, attached) exposed **why everything broke** — and revealed that fixing them opens a genuinely compelling top-venue paper:

### Root Cause 1 — P0 Look-Ahead Leakage in Arrival Rate `lambda` (`scout_2_report.md` §4)
- `bus_h2o/sumo_env/rl_bridge.py:480-484` + `stop.py:43-59` precompute hourly stop arrival rates from the **realized test scenario passenger XML** before evaluation starts!
- In nominal replay, `112 / 1,152` 60-s activations occurred when **all** contributing passengers in that hourly bin had not even departed yet (e.g., bus `122X_4` at `t=4,012 s` seeing passengers starting at `6,466 s` and `6,587 s`). Worse, `lambda` enters the actor's 229-D canonical state!
- **Fix**: Replace with a strictly frozen historical/training O-D arrival-rate prior (or causal online estimator) completely blind to test realizations.

### Root Cause 2 — P0 Credit-Assignment Collapse Explaining the 103.46 s RL Failure (`scout_1_report.md` §1)
- Episode length is **13,686 asynchronous SMDP steps** (31.21% zero-duration simultaneous transitions), with **undiscounted 1-step TD (`gamma = 1.0`)**.
- Direct checkpoint probe of the 5 frozen v14 critics:
  - Actual scaled episode return: **`-4,011.32`**
  - First-transition mean `Q_min`: **`-0.056`** (off by **70,000×**!)
  - Terminal transition mean `Q_min`: `-515.84` vs exact target `-366.89` (**MAE = `157.61`**), because only `240 / 3,284,718` rows are terminal yet carry 98.07% of initial reward-only MSE!
- With near-zero long-horizon critic gradients, the Hurdle actor drifted arbitrarily across seeds: seed 6202 held `0.26 s` (2.14% nonzero, `Y=2,530`), while seed 6205 held `30.18 s` (90.54% nonzero, `Y=2,740`, with 72.71% of gate probabilities clustered in `[0.4, 0.6]`).
- On average, raw RL held **`14.80 s/decision`** vs `h_H`'s **`1.24 s/decision`**, incurring `+189.42 s` extra onboard time for only `-42.98 s` waiting savings (`+103.45 s` net loss!).
- Offline probe proved **Eq. (14) calibration modified `95.13%` of positive raw actor proposals**, slashing mean hold by 81% (`12.79 s → 2.41 s`). On matched v14–v16 dev runs, Eq. (14) alone cut `Y` by `-142.82 s` (`2,551.61 → 2,408.79`) while hurting completion `-0.294 pp`.

### Root Cause 3 — P0 Budget/Split Bug Explaining Discriminator AUC = 0.4520 (`scout_1_report.md` §2)
- Online simulator budget was **25,000 events** while 1 episode = **13,686 events** (`< 2` episodes total!).
- Simulator demand cycles `0.75 → 1.00 → 1.25` by trajectory ID, and discriminator holdout uses `trajectory_id % 5 == 1`.
- Result across ALL 5 seeds:
  - **Trajectory 0 (`demand = 0.75`, ~13,670 rows)** was the **ONLY simulator training episode**!
  - **Trajectory 1 (`demand = 1.00`, ~11,320 rows, truncated at 68% horizon)** was the **ONLY simulator validation episode**!
  - **Demand `1.25` was NEVER REACHED ONCE in online training!**
- Matched-checkpoint probe confirmed: holding out SUMO alone gave **AUC = `0.9546`**, holding out simulator alone gave **AUC = `0.4515`**, and random transition split immediately jumped to **AUC = `0.8191`**! The discriminator literally learned `"simulator == demand 0.75"`.
- Yet 1 fast-simulator episode takes only **42 seconds** (median)! Running 15–30 complete simulator episodes (~200k–400k events) across all 3 demand levels takes only **10–20 minutes**!

### Root Cause 4 — P0 Simulator Semantics & Signed Intervention Fidelity (`scout_1_report.md` §4.1, `scout_2_report.md` §3 R1-7)
- Recomputing `e = E[Y_sim(p) - Y_sim(0)] - E[Y_SUMO(p) - Y_SUMO(0)]` across the 21 archived v7 intervention-demand cells (`intervention_fidelity_audit_v7_formal_v3.json`):
  - **10 of 21 cells have OPPOSITE RESPONSE SIGNS** (including **8/12 headway interventions**)!
  - E.g. Random Beta at 1.25×: simulator `+40.56 s` vs SUMO `-28.98 s`; Uniform random at 1.25×: simulator `+116.24 s` vs SUMO `+13.45 s` (`+102.79 s` error, hidden as "3.11%" only because normalized by baseline `Y(0)`!).
- Root code discrepancy found: event simulator computes neighbor headways at **arrival**, whereas SUMO computes follower availability/position at **base-service completion** (`bus.py:283-305` vs `rl_bridge.py:1304-1362`); plus simulator completion denominator uses generated journeys instead of `N_dep`, and simulator randomly assigns eligible legs across lines.
- Also manuscript accidentally cited **v6** zero-hold discrepancies (`4.61% / 8.75%`) instead of **v7** (`1.85% / 5.07%`).

### Root Cause 5 — True Physics of the 60-s Rule (`scout_2_report.md` §2)
- Across the 3 proposed replays (`41,065` decisions), `98.18%` (`1,131 / 1,152` at 1.0x) of `I_b = 0 & hold = 60 s` activations occurred on **non-final trips**, overwhelmingly at **early stops 0–4** (`96.01%`), simply because the next scheduled trip had not yet launched from the depot (`launch_time > t`) while onboard load was `<= 12` pax (`c = 50`). Only `21 / 1,152` (`1.82%`) occurred on final trips!
- Effect: shifts non-final downstream service times **+144 to +157 s (~2.5 min) later** across stops `>= 5` (e.g., `705S_13` crosses stop 20 at `8,368 s` instead of `8,002 s`, moving an extra 50-seat bus into the post-8,100 s demand peak where capacity is binding!).
- All test passenger departures occur in `[0, 17,999 s]` and all 389 bus launches in `[0, 17,940 s]`, with zero active buses at `T = 24,000 s` — yet at `1.25x` demand, **1,403 passengers remain unfinished** (mean unfinished departure time `15,762 s`, proving severe mid-to-late corridor capacity stranding, NOT merely last-bus cutoff!). Still, a pure uniform schedule shift (+150 s depot delay) and horizon-extension (`T = 27,000 s`) have NEVER been tested to separate genuine dynamic holding value from static timetable phase shifting!

### Root Cause 6 — Sibling Differentiation & Reusable Assets (`scout_3_report.md`)
- `tdag059` (`../../offline-sumo/`) shares exact Changsha SUMO XMLs, but uses 16-D same-bus transitions, shaped headway reward, and 30,000 direct SUMO online steps. `H2Oplus` uses chronological network SMDP accounting (229-D / service-invariant), direct passenger-time ledger, bounded fast-simulator interaction (zero SUMO online training), and completion-aware control.
- `H2Oplus` ALREADY has v7 profiles for `bc`, `cql`, `iql`, `sac-online`, `rlpd`, `wsrl`, `h2oplus`, `h2oplus-no-ratio`, plus frozen `SUMO/libsumo 1.25.0` on WSL + `jtl110gpu` + `jtl110gpu2` and `netgenerate/netconvert 1.25.0` for building an independent synthetic corridor.

---

## 3. Proposed Route A Methodological Architecture (3 Competing Candidates)

We aim to eliminate BOTH hand-crafted inference hacks (`Eq. 14` guillotine and hard-coded `Eq. 15` 60-s rule) — or make the **learned policy itself** decisively beat `h_H`, `h_H + 60-s rule`, `Rolling-Horizon MPC`, and all RL baselines across all 3 demand regimes AND on an independent synthetic network!

### Shared Structural Foundation
1. **Zero-Leakage Causal Observation & Service-Invariant Encoder**:
   - Replace realized-XML `lambda` with strictly frozen training-set historical O-D prior (or causal online EWMA) in both SUMO and event simulator.
   - Remove the hard-coded 12-line one-hot service IDs (`SimpleSAC/transit_v7/networks.py:25-28,59-67`) so policies depend purely on normalized physical quantities (headway ratios, targets, presence flags, stop progress, onboard/capacity, waiting/capacity, causal `lambda*H/c`, dwell, horizon progress) — enabling **zero-shot A → B cross-network transfer**!
2. **Aligned Fast Event-Based Simulator & Multi-Episode Online Budget**:
   - Align event simulator neighbor headway measurement to base-service completion and completion denominator to `N_dep`, and diagnose/fix the cause of the 10/21 intervention sign reversals before training!
   - Increase simulator online budget from `25k` (`1.8` episodes) to **~20–30 complete episodes (`~270k–410k` events)** stratified evenly across `0.75x / 1.00x / 1.25x` (takes only ~15–25 min in the 42 s/ep simulator!).
3. **Full-Range Residual Action Parameterization Anchored at `h_H`**:
   - Instead of raw `[0, 60]` actor + ad-hoc `Eq. 14` guillotine:
     $$h_\phi(s) = \mathrm{clip}\!\left(h_H(s) + \Delta h_\phi(s),\, 0,\, 60\right)$$
   - Crucial design question for you: **How wide should $\Delta h_\phi$ be, and should we use a deterministic residual actor (TD3/DDPG-style with Gaussian exploration noise) vs stochastic Gaussian/Beta residual vs Hurdle residual?**
     - Note: If we cap $|\Delta h_\phi| \le 15\text{ s}$, then when $h_H(s) = 0$ (e.g., early lightly loaded stops or high-demand capacity timing), the actor can NEVER hold up to 60 s and might struggle to beat `h_H + 60-s rule` (`2,426.52 s`). Allowing full range $\Delta h_\phi \in [-60, +60]$ (or asymmetric $[-h_H, 60-h_H]$) with **zero-initialized final layer + trust-region / residual L2/KL penalty toward $\Delta h = 0$** gives day-1 safety (`h = h_H`) AND full expressiveness up to 60 s!

### Competing Hypotheses to Compare on Dev Split
- **Candidate M1 — SMDP Continuous-Time Discounting + Multi-Step / MC-Anchored Critic**:
  - Replace broken 1-step undiscounted TD (`gamma = 1.0` over 13,686 steps) with physical-time SMDP discounting $\gamma(\Delta t_k) = \exp(-\beta \Delta t_k)$ (automatically $\gamma(0) = 1.0$ on simultaneous zero-duration transitions, effective horizon $\tau = 1/\beta \in \{1800, 3600, 7200\}\text{ s}$!) + $n$-step / $\mathrm{TD}(\lambda)$ or auxiliary Monte-Carlo return regression, normalized by expected departed passengers.
  - Also consider a crucial structural question: **Is the 13,686-step global chronological SMDP (where action $k$ on Route 7S transitions to action $k+1$ on Route 406X 1 second later!) inherently too noisy for TD credit assignment compared to a *line-coupled / same-service* or *hybrid global+local* reward decomposition?!** Please analyze this deeply!
- **Candidate M2 — Explicit Completion-Aware Learning Objective (No Hard-Coded 60-s Rule)**:
  - **M2a (Physically Grounded Terminal Unserved Cost + Denied-Boarding Shaping)**: Add $-\alpha_{\text{un}} \cdot U_T$ (remaining post-horizon travel cost of unfinished journeys) to terminal reward, and/or instantaneous penalty on stop-level capacity-denied boardings (`strand_count`), directly eliminating finite-horizon truncation bias!
  - **M2b (Constrained Residual RL via Episode-Level Lagrangian Dual)**: Minimize $\mathbb{E}[Y]$ subject to $\mathbb{E}[U_T / N_{\text{dep}}] \le \epsilon$ using a separate completion-cost critic and episode-level dual multiplier $\lambda_{\text{cmp}}$ updated over the 20–30+ simulator episodes.
- **Candidate M3 — Compact-Physics Dynamics-Aware Off-Dynamics RL (Revived H2O+ / DARC vs Unit-Weight)**:
  - With balanced multi-episode simulator coverage across all 3 demands (fixing Root Cause 3), train a regularized **16-D compact physical transition discriminator** (with L2 weight decay, dropout, temperature calibration, and separate handling of $\Delta t = 0$ transitions).
  - Test **Compact-H2O+ (TD weights)** vs **Compact-DARC (reward shift)** vs **Unit-Weight Residual Hybrid RL** on SUMO dev split, strictly reporting held-out episode AUC, Brier score, and ESS.

---

## 4. Proposed Day-1 Falsification Pilot (Before Heavy Training / Full Sweeps)

Before launching multi-seed training or building the full synthetic SUMO network, we propose a fast, decisive **Phase 1 Diagnostic & Falsification Pilot** (1–2 days wall-clock):
1. **Pilot 1A — Causal Mechanism Disentanglement of the 60-s Rule (Fast Sim + 3-Block Causal SUMO Dev)**:
   - Compare on matched causal (zero-leakage) scenarios:
     1. `Zero hold`
     2. `Classical h_H`
     3. `Uniform depot launch shift (+150 s during [3600, 18000))` + `h_H` *(CRITICAL anti-cheating / timetable-artifact falsification test!)*
     4. `h_H + 60-s rule (final trips only)`
     5. `h_H + 60-s rule (non-final early stops 0–4 only)`
     6. `h_H + 60-s rule (full [0.15, 0.75))`
     7. **Horizon-extension test** (`T = 24,000 s` vs `T = 27,000 s` with passenger departures fixed in `[0, 18,000 s]`, directly answering R3!)
     8. Instrumented passenger-level audit: exact counts of **boarding during holding**, **capacity-denied boardings**, **missed transfers**, and **post-last-bus strandings**!
2. **Pilot 1B — Simulator Intervention-Fidelity Root-Cause Fix**:
   - Fix neighbor observation timing (arrival → base-service completion), completion denominator (`N_dep`), and causal `lambda` in the event-based simulator; re-run the 21-cell signed intervention fidelity audit (`Y_sim(p) - Y_sim(0)` vs `Y_SUMO(p) - Y_SUMO(0)`). Check whether sign reversals drop from `10/21` to near `0/21`!
3. **Pilot 1C — Fast-Sim Credit-Assignment & Residual RL Sanity Check (1-seed dev proof-of-concept)**:
   - On the aligned fast simulator + offline data, verify critic calibration error drops from 70,000× to `< 10%`, verify residual policy initialized at `h_H` improves smoothly without seed drift, and test whether **pure learned Residual RL (with ZERO hard-coded 60-s rule)** beats BOTH `h_H`, `h_H + 60-s rule`, AND `Rolling-Horizon MPC` on the 3-block causal SUMO dev split!

---

## 5. Specific Analytical Questions for `6.3 Astra Pro` (Please Critique Ruthlessly!)

Please inspect the attached three forensic scout reports (`scout_1_report.md`, `scout_2_report.md`, `scout_3_report.md`) and `ROADMAP.md`, plus the repository on branch `feat/route-a-overhaul`, and give us a sharp, constructive, mathematically rigorous verdict on:

1. **Fatal Trap Check on the 60-s Rule & Timetable Phase-Shifting**:
   - Look closely at Root Cause 5 (`scout_2_report.md` §2.4–2.6): if Pilot 1A reveals that a simple **+150 s uniform depot launch shift** captures most of the `-93 s` gain (because the Changsha timetable is slightly early relative to the 07:00–11:00 demand surge / 18,000 s cutoff), what does that imply for the scientific framing of the entire paper? How should we design the problem/evaluation so that **dynamic holding RL** is solving a genuinely dynamic, non-trivial transit control problem rather than exploiting a static timetable-demand phase mismatch?
2. **Credit Assignment over 13,686 Asynchronous Network Events (The Hardest RL Question)**:
   - Should we keep the **global chronological SMDP** with physical-time discounting $\gamma(\Delta t_k) = e^{-\beta \Delta t_k}$ + multi-step/MC anchoring, OR is a **per-service / corridor-localized credit assignment** (e.g., decomposing passenger-time rewards by line/corridor or using per-bus same-line successor transitions with a centralized critic, as in CTDE MARL) fundamentally better conditioned for RL? Give concrete mathematical pros/cons and propose **≥ 2 concrete, testable algorithmic architectures**.
3. **Residual Action Space, Offline Data Mismatch, and Off-Dynamics Correction**:
   - Notice `D_off` (240 SUMO episodes, 3.28M transitions) contains 80.22% zero holds and **does NOT contain gain-1 `h_H` or high-performing holding policies** (best offline behavior was gain-0.50 `Y = 2,525 s`). When initializing a Residual RL actor at `h_H` and pretraining critics on `D_off` + fine-tuning in the aligned fast simulator:
     - How should offline IQL/CQL critic pretraining and residual actor updates be formulated so offline data helps rather than pulls the residual policy back toward suboptimal zero holds?
     - Can compact-feature dynamics-ratio weighting (M3) realistically survive held-out episode validation and add value over unit weights once we fix the 1-episode budget bug AND the 10/21 simulator sign reversals — or should our primary algorithmic contribution be **Simulator-Aligned Residual Completion-Constrained RL** (treating compact dynamics-ratio weighting as an explicit ablation/diagnostic)?
4. **Refining the Day-1 Falsification Pilot & SOTA Baseline Scope**:
   - Are there any blind spots, hidden confounders, or wasted effort in Pilot 1A/1B/1C or our planned SOTA baseline matrix (MPC, RE-SAC, WSRL, RLPD, QR-SAC, CTDE MARL) and synthetic 2-line shared-trunk corridor? What is the **sharpest, highest-impact minimal viable design** that will survive TR-C / IEEE T-ITS peer review without taking 6 months of engineering?

Please organize your response cleanly with concrete equations, decision criteria, and at least 2 concrete competing architectural paths.
