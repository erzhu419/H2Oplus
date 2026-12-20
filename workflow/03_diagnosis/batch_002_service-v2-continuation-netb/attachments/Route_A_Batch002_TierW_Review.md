# Route A · Milestone 2 · Tier-W review

**Batch 002 | 21 December 2026 | [H2Oplus at 47acb773](https://github.com/erzhu419/H2Oplus/commit/47acb773e9f67f217953a72d126fe279a2f74636)**

**Decision — GO_FOR_PILOT_1C_NETB_PRIMARY, under a prospective change of research question.** Authorize one bounded Network B falsification pilot. Keep Changsha as an empirical decomposition and external stress test. Defer city RL optimization, full baseline sweeps, the 27-cell expansion and confirmation. An unchanged application of the existing [roadmap](https://github.com/erzhu419/H2Oplus/blob/47acb773e9f67f217953a72d126fe279a2f74636/workflow/ROADMAP.md#L72-L85) still yields HOLD. Keep that finding on the record.

The publishable question is when cross-line information has sufficient decision value to justify collecting it, and how much of that value a compact controller retains under realistic forecasting error and limited training interaction. The most useful feature of the new evidence is the ability to make this question falsifiable.

## Scope and evidence

The three attached reports match their pinned counterparts byte for byte. I inspected the controllers, passenger generator, two engines, service and resource checks, and paired tables. I recomputed the main contrasts from the [Changsha JSON](https://github.com/erzhu419/H2Oplus/blob/47acb773e9f67f217953a72d126fe279a2f74636/bus_h2o/route_a_control_screen/diagnostics/changsha_control_screen_report.json), [Network B JSON](https://github.com/erzhu419/H2Oplus/blob/47acb773e9f67f217953a72d126fe279a2f74636/bus_h2o/route_a_control_screen/diagnostics/network_b_control_screen_report.json) and both city sentinel summaries. I ran new paired fast experiments on already-open development days only. No new native SUMO runs, policy training, confirmation access, repository changes or independent rerun of the full pytest suite occurred.

The [Batch 002 dossier](https://github.com/erzhu419/H2Oplus/blob/47acb773e9f67f217953a72d126fe279a2f74636/workflow/03_diagnosis/batch_002_service-v2-continuation-netb/01_milestone2_dossier_for_gpt_pro.md) reports a later full 169-pass suite. The [committed Track 3B inventory](https://github.com/erzhu419/H2Oplus/blob/47acb773e9f67f217953a72d126fe279a2f74636/bus_h2o/route_a_control_screen/diagnostics/track3b_verification.md#L19-L34) records 135 passes and 34 unavailable tests in that environment. The [independent recheck](https://github.com/erzhu419/H2Oplus/blob/47acb773e9f67f217953a72d126fe279a2f74636/workflow/03_diagnosis/batch_002_service-v2-continuation-netb/tier_l_recheck_r2_report.md#L1-L20) concerns an earlier commit, followed by focused fixes. These can all be true. Archive the final full-run output, command, commit, input digests and runtime alongside the earlier report. The findings below concern the scientific claims and the next design. They do not overturn the reported unit-test results.

## Q1 · What the evidence supports

### Network B has enough signal for a research pilot

Let $J_{i,p,e}$ be mean cost under information set $i$, common control penalty $p$, and environment $e$. Use lower cost as better. For a fixed penalty, the incremental value realized by this algorithm is $G_p(e)=J_{0,p,e}-J_{1,p,e}$. Define the separately tuned system comparison $\widetilde G=J_{0,p_0,e}-J_{1,p_1,e}$. Then

$$
\widetilde G=G_{p_1}(e)+\left[J_{0,p_0,e}-J_{0,p_1,e}\right].
$$

The second term is the effect of changing the restricted twin's tuning at the evaluation distribution. In the two selected fast cells, $p_0=0.25,p_1=4$ yield respectively **12.466 = 10.095 + 2.371** and **10.987 = 8.943 + 2.045** s/pax. The coefficients were learned on separate training days. This is valid system selection. It does not isolate a sensor intervention. Even $G_p$ is realized policy value under a given predictor and decision class. It is neither a universal information bound nor the incremental value of RL.

| Development estimand | Gain, s/core passenger | Descriptive 95% interval |
|---|---:|---:|
| All eight H360 recurring cells | 3.581 | [2.145, 5.017] |
| All eight H600 recurring cells | 2.383 | [0.988, 3.779] |
| All 16 recurring cells | **2.982** | **[1.895, 4.069]** |
| Two highlighted cells | 11.727 | [8.182, 15.271] |
| Remaining fourteen cells | **1.733** | [0.859, 2.607] |
| H360, σ75, ρ0.5, p1.0 | 12.466 | [8.219, 16.713] |
| H600, σ120, ρ0.5, p1.0 | 10.987 | [6.482, 15.492] |

I averaged the paired costs across the named cells within each day before using a two-sided $t_5$ interval. Here p1.0 denotes demand pressure, distinct from the control penalty. All six daily pooled gains are positive. The intervals are exploratory, unadjusted for selection and based on six days. A 16/16 record of cell means does not create sixteen independent experiments. The two highlighted cells were already visible before this review. Even the original H360 matched-price-4 gain has a descriptive one-sided 95% lower limit of only 6.97 s/pax.

### The native verification is strong implementation evidence

The [native runner](https://github.com/erzhu419/H2Oplus/blob/47acb773e9f67f217953a72d126fe279a2f74636/bus_h2o/route_a_control_screen/network_b_live.py#L49-L126) recomputes actions with a separate tracker on each engine. I verified 32 equal passenger-digest pairs, 35,840 visits, 143,360 passenger records, no recorded metric or passenger discrepancies and **eight unique manifests on two already-open days**. The engines share a controlled service specification, tracker logic, inputs and outcome definitions. The rerun after correcting movement timing establishes conformance in these cases. It does not measure field validity or supply 32 independent replications.

| Two-day native paired result | H360 | H600 |
|---|---:|---:|
| Tuned $L_0-L$ welfare gain | 11.599 | 8.797 |
| Waiting reduction, s | 6.679 | 7.425 |
| Extra riding, s | 1.759 | 6.053 |
| Gain if waiting and riding are equally weighted | **4.920** | **1.372** |
| Extra active trip-hours vs restricted | **0.1935** | **0.2088** |
| Change in core denials | −59.0 | −22.5 |

The headline 11.60 applies to H360 only. The two-setting equal-weight mean is 10.198. Native tests used the separately tuned parameters. There is no native matched-penalty treatment contrast in this archive. The +0.027 h number describes the H360 recurring fast panel. Report waiting weight sensitivity, passenger mix, denial counts and actual block feasibility. The core completion rate in these native highlights saturates at 100%.

### Changsha is an informative boundary case

At high demand on 9101 the finite $D_{\rm service}=+28.513$ s/pax supports a material policy-by-service interaction. The rule's advantage shrinks but remains substantial against the base. A service repair changes both the trajectories and the decision epochs. The old “both complete” subgroup calculation was not a causal prediction of this interaction. At nominal demand A2−A0 is a different estimand because A1 failed.

On the two high-demand continued tapes I recover 93.447% and 93.358% of A2's improvement with the voted floor. The absolute A2 edge over the floor is 8.445 and 14.225 core seconds. Weight core and background passengers by their counts and these shrink to 2.818 and 6.382 seconds. Keep the core outcome primary if locked. This sensitivity matters when roughly one fifth of high-load background riders are unfinished. Completion of all 533 trips does not imply clearance of all riders. Block 9101 was previously exposed in Batch 001. Label both blocks development data. Only the floor is static because its executor retains $h_H$.

My reanalysis of the capped $s^*$ screen gives the following, with positive entries favoring the live MPC.

| Comparator | Pooled gain | Day-level 95% interval | Gain at 1.25× | Day-level 95% interval |
|---|---:|---:|---:|---:|
| Planned overlay | 8.138 | [5.289, 10.987] | 10.468 | [4.092, 16.843] |
| Restricted twin | 4.739 | [3.278, 6.201] | 7.272 | [4.251, 10.292] |
| Historical A2 | **6.117** | [4.240, 7.994] | **4.331** | [−1.812, 10.474] |

Four distinctions matter.

1. **The constrained baseline needs reoptimization.** The [plan and vote search](https://github.com/erzhu419/H2Oplus/blob/47acb773e9f67f217953a72d126fe279a2f74636/bus_h2o/route_a_control_screen/run_changsha_screen.py#L394-L487) uses the default uncapped baseline job. Evaluation projects the result under a cap. The cap increases planned cost by 43.312 and live cost by 33.111 seconds. The difference accounts for the entire change from −2.064 to +8.138, up to rounding. Independently refit the timetable and floor under the actual capped budget. Keep the frozen projection as a mechanism row. Include A2 in the strong feasible comparison.
2. **The equal-hold cap does not equalize fleet use.** Versus the restricted twin, the live controller increases the retrospective fleet lower bound and active hours in **72/72** capped cases. Mean changes are +3.042 and +3.680 h. Versus the plan they are −0.014 and −0.772 h. The [gate](https://github.com/erzhu419/H2Oplus/blob/47acb773e9f67f217953a72d126fe279a2f74636/bus_h2o/route_a_control_screen/run_changsha_screen.py#L939-L973) checks demand-level mean harm and completion, without an operational fleet constraint. The largest individual background harm vs plan is +11.617 s. Deployment needs a precommitted block or reserve dispatcher, directional deadhead and common recovery. [Path cover](https://github.com/erzhu419/H2Oplus/blob/47acb773e9f67f217953a72d126fe279a2f74636/bus_h2o/route_a/fleet_blocks.py#L28-L74) assumes zero default deadhead even for same-line reuse.
3. **Compare the same shock population.** The [finite arm](https://github.com/erzhu419/H2Oplus/blob/47acb773e9f67f217953a72d126fe279a2f74636/bus_h2o/route_a_control_screen/run_changsha_screen.py#L692-L698) includes only unshocked days. On the 18 matching unshocked rows, $(G_{\rm net},G_{\rm live})$ changes from $(14.723,11.480)$ to **$(6.844,3.959)$**. The published continued pooled pair $(8.138,4.739)$ includes three more shocks. The finite comparison also changes the handover rule, reserve, operating supply, demand and scoring end. Report a protocol interaction. To isolate the boundary, cross supply continuation with the same intervention cutoff, forecast and arrival population, then add the demand and reserve changes separately.
4. **Numerical stability is local to the optimizer.** All twelve doubled checks are useful. The three-stop decision depth remains fixed, so zero drift at 1,800 s may reflect a nonbinding horizon. Test actual depth 3 vs 5 and record changed first choices. The current same-tape continued high-load F−A2 effect reverses from +8.445 in SUMO to −1.222 in fast simulation. The −9.667 error is material to the question being decided. A tight A2−A1 error on one block cannot certify a different live controller.

For illustration, price the frozen policies by adding $3600(p_B B+p_KK_{\min})/N$ separately inside every day-cell. Prices are generalized passenger-hours per active bus-hour and per lower-bound vehicle for the study period. I obtain

$$
G_{\rm live}^{\rm proxy}=4.73949-0.953016p_B-0.777260p_K.
$$

At $p_B=5,p_K=0$, the gain is −0.026 s/pax. This sensitivity would need local prices and verified blocks for economic interpretation. Even if the online planner cannot observe the final $N$, paired evaluation can use it retrospectively.

**City stopping rule.** Keep development access for repaired native replication of $P_s$, A2, $L_0$ and $L$ on common capped plans, with matched unshocked, early-pulse and localized-disruption panels. The existing smaller opportunity is still valuable. Call it the best observed comparator and leave the city optimum unknown. Reopen city training only after a credible resource-matched contrast with the strongest comparator on fresh days, a matched transfer check on that contrast, and a plausible mechanism for a nonlinear controller to do better. A frozen B-to-Changsha evaluation is a useful later stress test if the observation adapter is genuinely available.

## New falsification probes on the pinned fast simulator

The accompanying scripts run the frozen controls on the six opened days 9941–9946. The two final result sets contain 504 targeted fast runs and 288 wider panel runs. Their scenarios overlap. They are not 792 independent data points. The selected regimes are H360/σ75 and H600/σ120 with $\rho=0.5$ and pressure 1.0. The table uses **penalty 4 in both arms** throughout. A positive value favors live rival information. I changed no fitted coefficients. These post hoc response tests use no new statistical replication.

| Forecast or physical intervention | H360 gain | H600 gain |
|---|---:|---:|
| Original launch information | 10.095 | 8.943 |
| Reveal shock after the first affected link | **7.227** | **6.171** |
| Use observed events and nominal remaining travel | 6.059 | 5.373 |
| Signals enabled, original launch information | 11.954 | 10.915 |
| Signals enabled, reveal after first link | 8.466 | 7.493 |
| Signals enabled, observed events and nominal travel | 7.162 | 7.026 |
| All local riders captive, one berth | −0.291 | 0.501 |
| Flexible local share 0.7, four berths | 4.573 | 5.578 |
| Optimize only the next command, retain all stage costs | 8.475 | 8.222 |

**Why the forecast test matters.** The [tracker](https://github.com/erzhu419/H2Oplus/blob/47acb773e9f67f217953a72d126fe279a2f74636/bus_h2o/network_b/manifest.py#L279-L327) receives the trip's realized delay at launch. The [compiler](https://github.com/erzhu419/H2Oplus/blob/47acb773e9f67f217953a72d126fe279a2f74636/bus_h2o/network_b/sumo_compiler.py#L140-L155) implements one speed factor for both affected links. In this designed world the shock can be treated as revealed at launch. In deployment, access to such a reliable two-link forecast is an assumption. My delayed probe zeros only the forecast delay before index 1, then restores the same true value. The physical trip, passenger manifest, observed times and both decision algorithms stay intact. With both twins forced to penalties 0, 0.25, 1 and 4, the ranges change from **10.095–10.435 to 7.227–7.805** at H360 and **7.410–9.152 to 4.244–6.240** at H600. With the originally fitted prices, delayed gains are 9.954 and 8.215. At price 4 both delayed comparisons still favor the live twin on all six days. This supports a meaningful information effect and rejects a robust 10-second claim across these forecast regimes.

**The putative negative control.** In [the predictor](https://github.com/erzhu419/H2Oplus/blob/47acb773e9f67f217953a72d126fe279a2f74636/bus_h2o/route_a_control_screen/run_network_b_screen.py#L124-L139), rival information enters only when flexible riders exist or there is one berth. When both conditions fail and prices match, the policies collapse to the same mapping. The exact zero is a good regression invariant. It has little independent evidentiary weight for a causal mechanism. The physical configuration simultaneously alters eligibility, berths and lane segregation. The new intermediate cells suggest that flexibility and a scarce berth can amplify one another. For example, the contrast of information effects $G_{.7,1}-G_{.7,4}-G_{0,1}+G_{0,4}$ is 5.813 and 2.865 seconds using the structural zero. That quantity is exploratory because lane separation also changes. Hold lanes constant before interpreting it as a factorial interaction. Supply observed rival features to an algorithm that is actually free to use them in an uncoupled environment. Test independent synthetic competitor times and a matched-phase day-shuffle placebo with physical operations untouched.

**The cheap opponent.** [Four-stage MPC](https://github.com/erzhu419/H2Oplus/blob/47acb773e9f67f217953a72d126fe279a2f74636/bus_h2o/route_a_control_screen/run_network_b_screen.py#L143-L228) models follower externalities but optimizes successive holds of one focal vehicle. It is not joint optimization of four interacting buses. In my restricted search I preserved the complete objective, all eight scenarios and downstream stages. For each candidate $a$ I evaluated only $(a,0,\ldots,0)$, executed the first command and replanned. At depth four this cuts the number of paths by 125 times. The speedup in actual execution still needs benchmarking.

- At H360 the cheaper live method costs **0.656 s more** per passenger. At H600 it costs **0.361 s less** in the selected cell.
- Across all 16 recurring cells, it costs **1.059 s more** on average. Full search wins 15/16 cell means, so retaining those extra stages can matter. All six day-level mean losses are positive. A loose 2-second average noninferiority margin could be met by this simple controller.
- At [discharge-only stop 6](https://github.com/erzhu419/H2Oplus/blob/47acb773e9f67f217953a72d126fe279a2f74636/bus_h2o/route_a_control_screen/run_network_b_screen.py#L243-L262) both MPCs release. The original headway rule can hold there. Forcing it to release there too improves that baseline by **4.474 s/pax pooled**. In the selected H600 case its cost drops from 828.636 to **823.116**, below the restricted tuned MPC at 825.886. The original 56/56 statement concerns the original implementation. Report both variants.
- New fast-only signal and generous-berth results require their own native validation. The generous-berth compiler uses a different parking convention in some configurations. The opened no-signal parity does not validate these cases.

## Q2 · Proposed Architecture A and binding pilot decision

### One prospective amendment before optimization

Preserve the historical proposition of at least 10 seconds against each comparator as unpassed. Amend only the new Network B pilot. Designate the original 16-cell recurring mixture with new days as a broad robustness estimand and the two highlighted high-coupling strata on fresh days as mechanism tests. Lock weights, operating regime, forecast availability, competing controls, latency hardware, model selection, rescue and stopping rules before observing the new outcomes. Set the primary fixed-weight portfolio to the 16 cells with equal weight and a single common loss function. Report the two selected cells separately. Keep the existing 9941–46 results developmental forever.

**Primary forecast for relevance.** Use observed events plus a predictor trained on prior-day link observations with a stated data delay. For the deterministic two-link special case a transparent calibration is twice the first observed link-time residual, applied only to the remaining link after the first arrival. Test independent second-link noise, missing messages and sensor lag. The launch-revealed version remains an explicitly optimistic companion. Benchmark exact and inferred signals separately.

### A traffic-based hypothesis that can fail

For a local, unsaturated queue model let $j$ index captive and flexible streams eligible for service. Let $g_j^-,g_j^+$ be the forecast front and rear service gaps under immediate release. Under constant arrival rates, unchanged service order, a single delay $a$ and the waiting-triangle approximation,

$$
C(a)-C(0)=w_q\sum_j\lambda_j\{a^2+(g^-_j-g^+_j)a\}+w_i n a
=\tfrac12 k a^2-b a .
$$

Here $k=2w_q\sum_j\lambda_j$ and $b=w_q\sum_j\lambda_j(g^+_j-g^-_j)-w_i n$. In this paragraph $b$ denotes the marginal benefit. I write the headway command as $h_H$. For $k>0$ define $u=b/k$. With common feasible menu $\mathcal A$ and $k$ measurable from the base information $Z$, let $\phi(u)=\max_{a\in\mathcal A}\{ua-a^2/2\}$. If $u$ is the live conditional marginal-benefit ratio, the expected value of observing the extra channel before this decision is

$$
\mathcal V_{\rm local}=E\{k[\phi(u)-\phi(E[u\mid Z])]\}\ge0.
$$

Completing the square gives the expression. Convexity of the maximum of affine functions proves the inequality. With a nonbinding continuous optimum it reduces to $E[k\,\mathrm{Var}(u\mid Z)]/2$. With discrete holds, positive information value requires changing the preferred action within a restricted-information stratum, apart from ties. A signal can substantially change forecasts yet rarely cross a decision threshold. If rates are themselves uncertain, form conditional expected $b$ and $k$ separately at each information set. Do not take the mean of their ratio in that case.

Treat this as a local prediction and baseline. The live environment has open-door boarding, capacity, endogenous dwell and interference. Test where those interactions create action changes beyond the approximation. Plot paired one-deviation values and sign changes against flexible demand, load, ETA uncertainty and berth competition. Preserve a full-policy comparison for network impact. This connects Changsha and Network B through the same measurable hypothesis.

### State, actions and architecture

- **Timing.** A service decision follows mandatory rider resolution. The [executed clock](https://github.com/erzhu419/H2Oplus/blob/47acb773e9f67f217953a72d126fe279a2f74636/bus_h2o/network_b/fast_sim.py#L32-L35) enforces a deadline $\max(t+\lceil a\rceil,t_{\rm last}+3)$, potentially extended by later service. Record nominal seconds, release target, realized dwell, denied boarding and blocked movement. Quantize and deduplicate feasible targets using information available at the decision. Do not collapse two commands merely because the realized future happens to coincide.
- **Common actuator.** Control premerge and the three shared boarding stops, release at the discharge-only stop. Start with $\{0,15,30,45,60,\lceil h_H\rceil,a_{\rm feeder}\}$ using the same feasible feeder opportunity as MPC. Include $h_H$ before ratio compression. Project onto the common budget and legal release set. Only after matching authority test finer residuals on both sides. Compare projected versus raw actions.
- **Observation.** Local input comprises normalized gaps, stop position, time to next scheduled pulse, actual queue, capacity fraction, through-load estimate, slack, forecast age and missingness. Each nearby vehicle gets relative ETA, update age, route compatibility, capacity signal if truly sensed, and berth conflict features. Share a two-layer 32-unit encoder across vehicles. Pool by sum and minimum ETA with masks. A 64-unit two-layer trunk predicts action cost differences. Test permutation and future-prefix invariance. No trip identifiers as features, random seed, pressure label, realized future or shock regime. A continuous state estimator or short recurrent history is a sensitivity if inter-event aliasing is material.
- **Twin design.** $L_0$ uses the same own observations and public service plan plus imputed rival variables. $L$ receives only the declared extra cross-line channels. Compare an independently trained restricted twin, a common-parameter model trained with randomized channel dropout and paired deployment masks, and a shuffled-channel placebo. Keep actor and training critic information matched for the primary attribution. Label a privileged centralized critic separately. No access to the simulator or optimizer at inference.

### Learning objective

Use cost heads $j$ for core welfare, background welfare, deadline noncompletion and operating time. Let $U$ be entered but unfinished core journeys and $N$ their locked manifest denominator.

$$
c^Y_k=N^{-1}\int_{t_k}^{t_{k+1}}(2Q_{\rm core}(t)+L_{\rm core}(t))dt,\qquad
c^u_k=\frac{U(t_{k+1}\wedge T_d)-U(t_k\wedge T_d)}N,\qquad
c^B_k=\frac1{3600}\int_{t_k}^{t_{k+1}}n_{\rm active}(t)dt .
$$

Use separate denominators for background. A fixed service deadline $T_d$ must follow cohort entry. Retain final clearance, plus a prespecified OD-relative reliability outcome where clearance saturates. Record initial costs, simultaneous decisions with $\Delta t=0$, and the full tail after the last control. Charge a committed vehicle once if a priced fleet variable is used. Impose hard vehicle feasibility in the dispatcher. The deployed actor never sees future $N$.

For the feasible headway reference $r$, use

$$
Q_j(o,a)=V_j(o)+d_j(o,a)-d_j(o,r).
$$

Initialize the last difference layer at zero and break ties in favor of $r$. Verify deterministic trace identity before training. Compare a plain model and one with the local quadratic difference as a fixed feature. Only the latter's incremental effect tests that structural prior. The primary policy minimizes a weighted sum of the action differences with common constraints and a small fixed uncertainty penalty calibrated on training data. Report every constituent head. A soft multiplier cannot repair a hard resource violation.

For each frozen policy iteration use horizon index $H_\lambda=600$ s with 1,800 s as a locked sensitivity. Use $\gamma=1$ and $\lambda_k=e^{-\Delta t_k/H_\lambda}$. With terminal indicator $z_k$ and frozen continuation $\pi$,

$$
G^\lambda_{jk}=c^j_k+(1-z_k)\left[(1-\lambda_k)
\sum_{a'}\pi(a'\mid o_{k+1})\bar Q_j(o_{k+1},a')+\lambda_k G^\lambda_{j,k+1}\right].
$$

Fit $0.75(Q_j-\operatorname{sg}G^\lambda_j)^2+0.25(Q_j-\operatorname{sg}G^{MC}_j)^2$ on complete on-policy trajectories, with stop-gradient targets. Refresh between policy iterations. An exploratory behavior suffix estimates that exploratory policy. Use its actual probabilities. Do not attach old behavior Monte Carlo returns to a new greedy policy. An observation-only critic may suffer partial observability, so verify action values with independent paired suffixes. Branch evaluation of $a$ versus $r$ must follow the same continuation and matched innovations. Report separately if these labels train the model.

**Offline pilot.** My proposed fixed dataset is 48 independent training days, three per original recurring cell, with unique seeds. Use a behavior mixture with full feasible support and recorded propensities, for example 40% feasible headway, 20% zero, 20% timetable/analytic, 20% uniform among unique feasible actions at each visit. Add probabilities for duplicate actions. Share the same physical trajectories and filter observations for each twin. To isolate actor information, generate the primary archive using only restricted-information behavior. Generate an optional separate teacher archive using the full MPC. Freeze training seeds disjoint from all development and confirmation seeds. Generate the main data in the corrected fast engine and describe them as synthetic pretraining. A separate matched-budget native SUMO archive for developing a true two-engine hybrid claim must use new training manifests. The verified 32 episodes are unavailable for training.

A simple reproducible offline warm start is discrete conservative cost learning. For $q$ in normalized cost units, add

$$
\mathcal R(q)=E_{o,a_D}\left[\tau\log\sum_{a\in\mathcal A(o)}
 e^{-q(o,a)/\tau}+q(o,a_D)\right]
$$

to a one-step fitted cost loss with a frozen behavior or explicitly learned continuation. The signs follow by replacing reward value with negative cost. A verified Cal-QL implementation is a separate comparator. This log-sum-exp term alone is not Cal-QL. Use warm-start-only as the primary hybrid test, removing offline Bellman targets in the online stage. Test continued replay separately with compatible targets. Keep an auxiliary-encoder-only control and no-pretraining control. Fix a small training-only hyperparameter budget. For example use standardized outcome heads, Adam at $3\times10^{-4}$, batch 256, 10,000 offline updates and 500 gradient steps after each four-episode batch, with common frozen normalization and validation rules. Treat these settings as initial design choices.

**Online budget.** Use 24 complete fast episodes per learned arm and training seed. For the pilot allocate two headways × two through/local ratios × two stable pressure levels × three independent days. Alternate the two headway-specific noise levels with a balanced rotation. This is a fractional screen. Run six frozen-policy batches of four days. Start with 10% feasible action exploration decaying to 2%, record the executed mixture and keep prediction-only evaluation deterministic. Report opportunities, unique executed actions, active simulation time and wall time. Count all reset/replay/fork costs and teacher calls. Keep distinct evaluation days for online checkpoints. A pooled replay row measures a different training design. Match offline data and online budgets where applicable, plus a 72-day scratch simulation control to price the extra 48 synthetic days.

**Off-dynamics.** Set transition weights to one in the main pilot. Exact agreement on the measured Network B support leaves little identified work for a discrepancy estimator. If a realistic native engine introduces a material gap, compare unit, clipped and normalized cross-fitted weights with held-out effect error, conditional overlap and effective sample size. Include H2O+ only when the objective warrants it. The 210 historical Changsha episodes are from another runtime, service epoch and horizon. Use them as a clearly labelled auxiliary encoder sensitivity with the same architecture trained from scratch. They should supply neither primary value targets nor an assumed benefit for the new corridor.

### Exact decision contract for the amended pilot

I propose the following thresholds for the new question. None have been passed by a learned policy. Use comparable fresh day blocks and report the broader and mechanism panels separately.

| Gate | Development criterion |
|---|---|
| Physical implementation | No unexplained invalid rides, missed exits, forbidden teleports, resource bypass, deferred-service exploit or post-decision leakage. Independent native scored actions for the learned and matched MPC twins. |
| Is there information worth retaining? | Under the deployed forecast and common cost settings, full MPC has positive paired mean value in each of two disjoint development panels. The learned live twin must beat its restricted counterpart in both. A 10-second claim requires a separate test against 10. |
| Does learning preserve the mechanism? | Predeclare an 80% retention target. Evaluate $G_{\rm live}^{RL}-0.8G_{\rm live}^{MPC}\ge0$ in the primary stressed panel. Pair with absolute performance gates so a weak restricted learner cannot win this test artificially. |
| Is learning competitive? | Primary point gate $G_{\rm learn}=J(L_{\rm MPC})-J(RL)\ge0$ on the declared new-day mixture and no worse than the best locked low-compute rival in mean. Include the one-move MPC and supervised student. For a separately declared engineering claim allow at most 1 s/pax loss against full MPC with a measured implementation benefit. A result inside that margin but below zero fails the point superiority gate. |
| Passenger and operations | No more than 0.10 pp completion loss and 5 seconds welfare harm by declared demand regime, interior/background group and against both planned and live rivals. Report strict completion, every violation, denials and resource use. A claim of matched fleet requires the same feasible blocks or dispatcher. |
| Compute | Single request, CPU batch one, fixed threads, state extraction, ETA construction, masks, action selection and synchronization included. Lock p99 ≤0.1 ms only as an engineering aspiration, also report p50/p95, maximum, cold start and missed actual deadlines. Compare optimized one-move MPC, vectorized full MPC and the smallest supervised student on the same hardware. |
| Diagnostic | Frozen-policy start-value error below 10% relative to independent rollouts, balanced action-sign accuracy ≥70% outside a prespecified indifference band, plus coverage and regret. Do not use these as substitutes for closed-loop gains. |

One seed can kill a weak method. Replicate a positive result with at least two additional training seeds before expanding and use more if training variance warrants. For confirmatory noninferiority with margin 1 require a one-sided lower bound for $G_{\rm learn}$ above −1. Superiority requires a bound above zero. The old Route A claim requires a bound above 10 if expressed as a population minimum. Apply the same logic to any information claim. Predeclare one primary mixture, independent traffic-day tuples shared across arms, and training-seed uncertainty. Resample whole day tuples and independent training runs, preserving paired cells. Do not treat 32 native runs, 96 day-cells or 143,360 passenger observations as independent test units.

Choose block count using a variance pilot and the actual distance to the decision margin. For example, under an assumed paired SD of 3 s, true zero difference, one-sided 5% and 80% power, a 1-second noninferiority margin takes approximately $(1.645+0.842)^2 3^2=55.7$ independent days before finite-sample or training variation adjustments. This is illustrative. A universal fixed 25-block claim would need justification. Reserve fresh confirmation seeds and leave already allocated sealed sets closed.

A fair first native screen after model selection uses four frozen policies ($M_0,M_1,RL_0,RL_1$), two headways and four new days, 32 episodes on the coupled mechanism strata under the deployable forecast. Add the winning cheap controller and student if claiming deployment superiority. Extend to held-out negative-control and perturbed cases before generalizing. Keep learning stochasticity separate from evaluation. Stop scaling if supervised distillation or the one-move planner yields equal performance and compute, or pretraining adds no material sample efficiency. A useful traffic result can survive a negative hybrid-RL result.

## Q3 · Applicability and comparators

### Retain the equal-penalty row permanently

For every headline contrast show the matched algorithm, the separately calibrated systems, and the common-prior or common-parameter dropout ablation. Choose the primary common penalty with training-only data using the average objective across twins or a designated published setting. Retain all four prices in the appendix. For the reviewed cells, price 4 is a diagnostic convention, selected here to reuse the fitted live setting. Report paired sign, interval, dwell, denied demand, wait, ride, background and operating differences. A rival-policy observation must never be allowed to encode tomorrow's shock through an ID, hidden simulator configuration or future trajectory.

### Stage the surface without changing what pressure means

1. **Before nine cells.** Repeat the two highlighted configurations as positive-control strata on fresh, frozen days. Add a low-value stratum, e.g. higher through/local ratio and light demand. Cross flexible share 0 or 0.7 with one or four berths, keeping lanes fixed in the mechanism panel. Separately identify the physical split-lane configuration. Vary phase, irregular within-hour arrivals, directional imbalance, sensor delays, independent second-link noise and signal offsets. A noisy causal ETA baseline and a train-fit phase/timetable plus fixed overlay are essential.
2. **Nine.** For the original design, use the eight corners of $\{180,600\}\times\{0.5,5\}\times\{0.6,1.4\}$ plus $(360,2,1.0)$. Neither highlighted cell is the center. Keep the two high-coupling cells as separate diagnostic anchors. At H180 first extend the [registered shock regimes](https://github.com/erzhu419/H2Oplus/blob/47acb773e9f67f217953a72d126fe279a2f74636/bus_h2o/route_a_control_screen/run_network_b_screen.py#L28-L69) and verify nonpathological service order. Fix a dimensionless disruption ladder such as target $\sigma/H\in\{0.125,0.20\}$ and report realized clipped means, dispersion, tail probabilities and rank inversions. Retain the original H360/75 as a distinct legacy stress. Avoid assigning one level of volatility to one headway.
3. **Twenty-seven.** Complete the Cartesian product including the middle levels. Estimate prespecified continuous interactions or hierarchical partial pooling and show raw paired cells. Use matched day tuples across the surface. Predeclare a simultaneous reporting method for cell-wise claims. Training on these headways and pressures and testing new days estimates within-design generalization. Reserve a separate topology, sensor regime or city-derived corridor for generalization.

**Capacity check.** The [generator](https://github.com/erzhu419/H2Oplus/blob/47acb773e9f67f217953a72d126fe279a2f74636/bus_h2o/network_b/manifest.py#L107-L118) uses expected load $0.8Cp$ per trip by default. Through riders board before the merge and all local riders board by stop 5 and alight at 6. Every requested journey crosses the same direction-specific 5→6 link. Thus, for all cohorts combined at $p=1.4$ with $C=50$,

$$
N_{\rm demand}=56\,n_{\rm trips},\quad
N_{\rm completed}\le 50\,n_{\rm trips},\quad
U_{\rm final}\ge6\,n_{\rm trips}.
$$

I checked the generated manifests. At H180, H360 and H600 the all-cohort deficits are at least **1,680, 840 and 504** people, respectively. An empty vehicle drain supplies no extra seats. A complete core can be purchased by displacing background riders. Use two prespecified panels. Keep 1.4 as a finite overload experiment with queue growth, denials, all-cohort accounting and a common supply recovery period. For an ordinary stable-service panel choose a high level below 1.25, e.g. 1.15 after feasibility checks. The original 27-cell overload results remain visible. Do not combine their truncated returns with routine full-clearance scores as if they measured the same phenomenon.

The default demand construction also changes hourly demand with $H$. Include a fixed-hourly-demand sweep to distinguish changes in service frequency from changes in load per bus. The [generator](https://github.com/erzhu419/H2Oplus/blob/47acb773e9f67f217953a72d126fe279a2f74636/bus_h2o/network_b/manifest.py#L191-L228) spaces ordinary arrivals nearly uniformly and times feeder batches deterministically. “Transfer” currently means arrival at an interchange. No physical upstream feeder claim is supported. Add a feeder leg if missed connections are central. A realistic stress panel should use held-out traces of approach-time residuals, service eligibility, queue saturation and berth obstruction from overlapping city segments.

### Minimum serious Phase 3 matrix

| Scientific comparison | Primary competitors | Reason to retain |
|---|---|---|
| Service and planning | Zero, schedule earliness, own-line headway with original and matched stops, train-fit schedule and fixed overlay, A2 on Changsha | Quantify predictable timing, avoid a weak action-set comparator |
| Classical traffic control | [Daganzo](https://doi.org/10.1016/j.trb.2009.04.002), [Bartholdi–Eisenstein](https://ideas.repec.org/a/eee/transb/v46y2012i4p481-491.html) with stated adaptation, merge pacing, analytical rule | Verify conventional operational value and restrictions |
| Closest multi-line traffic control | [Laskaris et al., TR-C 2021](https://doi.org/10.1016/j.trc.2021.103087), strong train-tuned joint/line-specific controller, both MPC twins, next-hold search and at least one joint two-vehicle planner on a targeted subset | Defend cross-line novelty, control quality and the purported computation gap |
| Transit learning | [Wang & Sun 2020](https://doi.org/10.1016/j.trc.2020.102661) joint-action PPO, [Wang & Sun 2021](https://www.ijcai.org/proceedings/2021/60) asynchronous graph critic, [Li et al., 2026](https://doi.org/10.1016/j.tre.2025.104603) graph-aware multi-line holding | The last is a close topical competitor. Prioritize it over adding another generic continuous-control variant |
| Learning necessity | Supervised MPC action student, cost-vector student where labels can be afforded, online-only identical encoder, discrete SAC and masked PPO | Test whether search imitation or plain online learning suffices |
| Offline and hybrid necessity | BC, IQL, [CQL](https://arxiv.org/abs/2006.04779), [Cal-QL](https://arxiv.org/abs/2303.05479) or a labelled adaptation, WSRL and RLPD, matched offline and update budgets | Required to defend an offline-to-online advantage |
| Historical overlap | [tdag059](https://doi.org/10.1093/tse/tdag059) schedule control, RE-SAC, online SAC, WSRL and RLPD with appropriate matched-architecture panels | First reproduce the original contract and identify differences. Then evaluate reimplemented controls under common corrected definitions |
| Gated extensions | TD3 with a continuous action comparison, additional distributional RL and [H2O+](https://arxiv.org/abs/2309.12716) under an identified dynamics gap | Add only when the claim needs these comparisons |

The 2020 Wang–Sun scheme is PPO-based. Its 2021 successor specifically addresses asynchronous operation. Record any unavoidable algorithm changes. Native-objective reproduction and shared-welfare retraining serve different questions. Give all arms the same observation availability, service rules and evaluation budget within each comparison. Match tuning effort and account for teacher rollout expense. A B-only trained controller cannot claim Changsha-to-B zero-shot transfer. Use B→B and a frozen B→unseen corridor label unless an actual city-trained model is tested.

## Q4 · J385

**Allow a logged road-yield exception in an explicitly labelled inherited-network sensitivity. Keep the repaired primary panel free of bus and passenger teleports.** If the only evaluable primary environment contains an exception, limit claims to that simulator intervention and report a separate strict feasibility outcome. Do not certify it as zero-teleport operation.

The [bridge](https://github.com/erzhu419/H2Oplus/blob/47acb773e9f67f217953a72d126fe279a2f74636/bus_h2o/sumo_env/rl_bridge.py#L1176-L1181) raises at the start of a bus teleport. Neither an adjacent-edge reinsertion nor an intact stop list proves unchanged arrival times, berth competition or passenger outcomes. [SUMO's documentation](https://eclipse.dev/sumo/docs/Simulation/Why_Vehicles_are_teleporting.html) describes the junction wait and movement mechanism. Four of four nominal A1 sentinel combinations fail, drawn from two underlying days, versus zero of the remaining twenty sentinel combinations. Missingness is highly policy-specific in this sample. There is no clean nominal A1 comparison on either day.

1. Preserve the original network. Diagnose turn priorities, conflict links, lane permissions, demand and spillback at J385 from trajectories before selecting a narrowly justified corrective variant. Keep network and demand inputs immutable per variant. Disabling teleportation alone can leave the intersection blocked.
2. Freeze the development-chosen road treatment, test other movements, nearby queues, travel times and insertion failures, then rerun **every** paired arm on it. Document it as a corrected scenario. No arm-specific modifications, success-conditioned redraws or post hoc seed replacement.
3. In the inherited sensitivity only, whitelist a verified cause, location and movement. Log start and end times, lane/edge and route indices, skipped distance, onboard identities, actual next stops and exchange clocks, resource and traffic impacts, and all other teleports. Fail on unrecognized events, person teleports, missed exits, skipped or affected stops, physical discontinuity or incomplete traces. Keep service recovery explicit.
4. Report failure probability by policy and day, original fallback outcomes, corrected outcomes, and all-policy clean intersections as sensitivity. If a policy can fail, define the operational fallback and failure cost before opening confirmation or present feasibility and conditional welfare separately. Do not discard precisely the blocks on which one controller gets stuck.

## Q5 · Editorial judgment and Round 3

**Promising TR-C program. Current evidence supports a mechanism and conformance paper in development. It does not yet establish a methodological advance in hybrid RL.** The central alternative explanation is that a powerful forecast of an imposed shock plus a good conventional controller captures most of the benefit. The much smaller pooled contrast, the success of short search, and the sensitivity to service accounting all strengthen that concern.

A coherent working title is *When Does Cross-Line Information Improve Bus Holding? Evidence from Timetable, Capacity and Forecast Experiments*. The novel contribution could be a testable account of the value of observations and the operating regimes where resource-feasible learned coordination retains that value. Changsha provides a real-network simulation boundary case. Network B identifies the mechanism. A calibrated, unseen shared corridor is the bridge between them. Avoid claiming completion-aware learning from the fully completed synthetic highlights. Avoid treating native SUMO agreement as observed field deployment.

If simple forecasting and planning survive while RL fails, retain the control result. If RL matches search quality, show why that matters beyond a small timing ratio. Current live MPC p99 of about 9.36 ms already fits a one-second simulation tick under the supplied measurement. Show simultaneous demand for decisions, constrained real hardware or a meaningful loss from forecast/model maintenance. The student and short planner should be difficult opponents. A policy using a detailed corridor forecast at inference has removed explicit online search, but it still depends on a dynamics predictor.

**P0 items are scoped to the affected claims.**

| Priority | Closure requirement |
|---|---|
| P0 before the learner | Version the Network B amendment, lock the deployable observation channel and matched action support, test that no evaluation seed, future speed or private simulator state enters an actor, and separate all training, development and confirmation tapes. |
| P0 before information attribution | Include matched-penalty native replays and a genuinely enabled negative control. Repeat under delayed and noisy measured ETAs. Attribute the current zero correctly. |
| P0 before resource or city confirmation | Resolve J385 with arm-complete comparisons. Refit under the cap, impose blocks or qualify resource proxies, and recheck same-tape policy contrasts on independent native days. |
| P0 before the 27-cell claim | Separate overload from stable service and establish all-cohort exposure and recovery. Native-verify changes to links, signals, lanes and boarding eligibility. |
| P1 before expanding | Extend the same-bus [joint probe](https://github.com/erzhu419/H2Oplus/blob/47acb773e9f67f217953a72d126fe279a2f74636/bus_h2o/route_a_control_screen/voi_probe.py#L81-L137) to post-onset interacting vehicles. Distinguish contingent second actions even when the first command ties. Compare deeper MPC and actual feasible service targets. |
| P1 before shift validation | The [fast shortcut](https://github.com/erzhu419/H2Oplus/blob/47acb773e9f67f217953a72d126fe279a2f74636/bus_h2o/route_a_control_screen/run_changsha_screen.py#L180-L191) gates speed shocks on 8400–9300 even though [the validation onset](https://github.com/erzhu419/H2Oplus/blob/47acb773e9f67f217953a72d126fe279a2f74636/bus_h2o/route_a/shocks.py#L6-L11) is 10800. Derive the interval from the selected shock and test actual exposure. This does not invalidate the published primary-onset runs. |
| P1 for evidence | Archive final test logs, engine versions, controller hashes, prospective budgets, workload latency and paired raw outcomes. Report selection, sensitivity and mixed-runtime limits explicitly. |

**Decision boundary.** Proceed with the single Network B pilot after locking the amended protocol. Do not run the original dual optimization program. The first new results should decide whether there is a useful learned contribution beyond the short planner, the supervised student and matched-sensor MPC.

**GO_FOR_PILOT_1C_NETB_PRIMARY**

