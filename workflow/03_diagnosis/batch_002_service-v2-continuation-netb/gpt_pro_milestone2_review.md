01_milestone2_dossier_for_gpt_pro.md文档changsha_control_screen_report.md文档network_b_control_screen_report.md文档

[Repository Context: Repo: [https://github.com/erzhu419/H2Oplus](https://github.com/erzhu419/H2Oplus) | branch: feat/route-a-overhaul | commit: 47acb773e9f67f217953a72d126fe279a2f74636 | verified: https://github.com/erzhu419/H2Oplus/commit/47acb773e9f67f217953a72d126fe279a2f74636]

Milestone #2 Tier-W Review Request (Route A, Batch 002, continuing our Batch 001 thread). Please respond strictly in English.

We have completed all Round 2 engineering & diagnostic gates recommended in your Batch 001 review (certified 0 P0 / 0 P1 by independent read-only Codex gpt-6.3-astra @ ultra audit + 169/169 pytest pass on pushed HEAD 47acb773):
1. Changsha route_a_service_v2 + 2h operational continuation (533/533 trips) + live SUMO 1.25.0 sentinel waves on two fresh blocks (9101, 9102): directly confirming D_service(1.25) = +28.51 s/pax (0 missed alightings vs 1,176-1,260 legacy), zero-sensing F_closed_v2 reproducing 93.45% (b9101) and 93.36% (b9102) of A2 at 1.25x (and strictly beating A2 by -5.63 s/pax at 1.00x on b9102!), and tight same-block fast-vs-SUMO fidelity (-2.22 s finite / -5.39 s continued on A2 - A1).
2. Upgraded, stability-certified Changsha Fast Control Screen (12/12 doubled checks PASS, max drift 0.52 s): honest NO-GO for >= 10 s/pax pooled live sensing under both uncapped (G_net = -2.06 s) and 180 s/trip budgets (passes EVERY welfare/interior/background/strict-completion/stability safeguard with G_net = +8.14 s pooled / +10.47 s at 1.25x, G_live = +4.74 s pooled).
3. Independent 2-line shared-trunk corridor Network B (H=360 s & H=600 s) with upgraded 4-stage causal MPC: L0_MPC beats own_line_h_H on 56/56 cells, L_MPC beats L0_MPC & every baseline on 16/16 coupled recurring cells, pure cross-line information value G_live = DD = +12.47 s/pax (H=360) and +10.99 s/pax (H=600) — holding at +10.10 to +10.44 s/pax even under matched equal penalties (0.00-4.00) with 0.000000 uncoupled control — AND verified bit-for-bit in 32 live native SUMO 1.25.0 episodes (0/143,360 passenger diffs, 0 premature/missed/teleports/warnings, max |Delta Y| = 0.000000000, live SUMO G_live = DD = +11.60 s/pax).

Please read the three attached Markdown files (especially 01_milestone2_dossier_for_gpt_pro.md Section 5 Q1-Q5) and provide your rigorous Tier-W review, exact answers to Q1-Q5, concrete Pilot 1C Architecture A specification (if ungated), and an explicit one-line verdict (GO_FOR_PILOT_1C_DUAL, GO_FOR_PILOT_1C_NETB_PRIMARY, or HOLD_PILOT_1C).

# Route A Milestone #2 — Tier-W architectural review

**My recommendation is to ungate Pilot 1C on Network B as the primary learning benchmark, retain Changsha as the real-network decomposition and external validation study, and defer Changsha RL training.**

This requires a prospective amendment to the original Route A success criterion. The existing 10 s/pax learning-superiority gate remains unmet.

I have completed the following independent review of [HEAD 47acb773](https://github.com/erzhu419/H2Oplus/commit/47acb773e9f67f217953a72d126fe279a2f74636):

- Verified all three attachments against their pinned repository counterparts byte for byte.
- Inspected the simulation, controller, observation, service, resource and evaluation implementations.
- Recomputed the principal results from the underlying JSON archives.
- Executed **504 targeted fast-simulator stress episodes and another 288 comparative panel episodes** using the pinned implementation. These experiments reuse development scenarios and include overlapping cases.

The complete review and reproducibility package are available here.

- Route_A_Batch002_TierW_Review.md — detailed mathematical review, proposed Architecture A, experimental protocol, baseline matrix and Round 3 gates.
- Route_A_Batch002_Probes.zip — three executable Python programs, individual experimental results, console outputs and reproduction instructions.

I did not modify the repository, train any policies, access confirmation seeds or run additional native SUMO episodes.

---

# 1. Executive assessment

The project has reached an important scientific transition.

Batch 001 established that the historical holding improvement was heavily confounded by predictable service timing and the passenger-service implementation. Batch 002 demonstrates a credible mechanism through which additional cross-line information can improve passenger outcomes.

However, my independent experiments uncovered **three significant qualifications**.

| Assessment | Independent verdict |
| --- | --- |
| Changsha mandatory-service repair | **PASS** on the reported successful sentinel episodes |
| Changsha historical-rule decomposition | **PASS**, with narrower interpretation |
| Changsha continued-operation dynamic opportunity | **NO-GO** for the original learning claim |
| Changsha resource-matched control | **OPEN** |
| Network B implementation parity | **PASS** on the specified native cases |
| Network B positive cross-line information value | **PASS** as development evidence |
| Network B robust ≥10 s/pax information value | **NOT ESTABLISHED** |
| Network B opportunity for learning | **GO FOR BOUNDED FALSIFICATION** |
| Hybrid RL methodological superiority | **UNTESTED** |

The strongest way forward is to investigate **when cross-line information changes the optimal holding decision and whether a compact learned controller can retain that information value under realistic forecasting uncertainty**.

That is substantially more defensible than committing immediately to a broad hybrid-RL superiority claim.

---

# 2. New independent findings

## 2.1 The ≥10-second Network B result is concentrated in two cells

I reconstructed the paired day-level comparisons from the complete [Network B diagnostic archive](https://github.com/erzhu419/H2Oplus/blob/47acb773e9f67f217953a72d126fe279a2f74636/bus_h2o/route_a_control_screen/diagnostics/network_b_control_screen_report.json).

| Evaluation population | $G_{\rm live}$ | Descriptive 95% interval |
| --- | --- | --- |
| H360 recurring, eight cells | +3.581 | [2.145, 5.017] |
| H600 recurring, eight cells | +2.383 | [0.988, 3.779] |
| **All 16 recurring cells** | **+2.982** | **[1.895, 4.069]** |
| Two highlighted cells | +11.727 | [8.182, 15.271] |
| Remaining 14 cells | **+1.733** | [0.859, 2.607] |
| H360/σ75/ρ0.5/p1.0 | +12.466 | [8.219, 16.713] |
| H600/σ120/ρ0.5/p1.0 | +10.987 | [6.482, 15.492] |

These intervals use the six independent day means, preserving paired scenarios within each day. They are exploratory and unadjusted for selection.

The 16/16 cell-mean wins are encouraging. Nevertheless, the evidence supports heterogeneous positive information value, with particularly valuable operating regimes.

It cannot yet support a general 10-second information advantage.

## 2.2 The forecast-information assumption materially affects the conclusion

This is the most important new experimental finding.

The [Network B ServiceTracker](https://github.com/erzhu419/H2Oplus/blob/47acb773e9f67f217953a72d126fe279a2f74636/bus_h2o/network_b/manifest.py#L279-L327) receives the sampled trip-specific approach delay at launch. That delay determines both affected approach links.

This is causal under your synthetic observation contract. Its availability and accuracy on an operational network require separate justification.

I reran the paired controllers with unchanged physical disturbances and frozen parameters, modifying only when the forecast could access that information.

### Independent sensitivity results

Both MPC twins use the identical bunching penalty of 4.0 throughout.

| Experimental intervention | H360/σ75 | H600/σ120 |
| --- | --- | --- |
| Original launch-revealed forecast | **10.095** | **8.943** |
| Reveal disturbance after the first affected link | **7.227** | **6.171** |
| Observed events with nominal remaining travel | **6.059** | **5.373** |
| Signals enabled, original forecast | 11.954 | 10.915 |
| Signals enabled, delayed revelation | 8.466 | 7.493 |
| Signals enabled, nominal remaining travel | 7.162 | 7.027 |

All values are $G_{\rm live}$ in seconds per passenger.

Furthermore, across all four equal-penalty settings:

| Forecast | H360 range | H600 range |
| --- | --- | --- |
| Original | 10.095–10.435 | 7.410–9.152 |
| Delayed revelation | **7.227–7.805** | **4.244–6.240** |

This is simultaneously good and bad news.

The positive coordination mechanism survives materially weaker forecasts. The 10-second threshold is sensitive to a particularly informative measurement assumption.

**I recommend making the delayed, observation-based ETA regime the principal deployment benchmark.** Retain the original launch-revealed regime as an optimistic companion.

## 2.3 A substantially cheaper MPC competitor is surprisingly strong

I implemented an additional opponent using your existing four-stage objective, scenario ensemble and physical simulator.

At each decision, it optimizes only the first hold:

$$
a_t^*
=
\arg\min_{a\in\mathcal A_t}
\widehat C_t(a,0,\ldots,0),
$$

then observes the next event and replans.

It preserves downstream passenger-cost forecasting. It simply fixes future discretionary commands to zero during the current optimization.

At depth four, this reduces the enumerated sequence count by a factor of 125.

| Scenario | Full MPC $Y$ | One-move MPC $Y$ | Additional cost |
| --- | --- | --- | --- |
| H360 highlighted cell | 618.969 | 619.625 | +0.656 |
| H600 highlighted cell | 814.898 | 814.538 | **−0.361** |
| All 16 recurring cells | — | — | **+1.059** |

Full MPC wins 15/16 cell means, so the additional planning depth has measurable value.

But this creates a serious challenge for the proposed RL contribution. A simple reduced-search controller already approaches the full planner's quality.

I would make this **a mandatory learning-necessity baseline**.

I also modified own_line_h_H to release at discharge-only stop 6, matching the MPC's action placement. This improved its average performance by **4.474 s/pax** across the recurring panel.

At H600 in the highlighted cell, it improved from 828.636 to 823.116, beating the originally tuned restricted MPC's 825.886.

The original 56/56 comparator statement remains correct for the original implementation. Its robustness to a stronger operational baseline is now questionable.

## 2.4 The uncoupled negative control is partly structural

In the [corridor predictor](https://github.com/erzhu419/H2Oplus/blob/47acb773e9f67f217953a72d126fe279a2f74636/bus_h2o/route_a_control_screen/run_network_b_screen.py#L124-L139), cross-line measurements are used only when flexible demand exists or a single berth creates competition.

Under zero flexibility and four berths, the two matched controllers collapse to the same computation.

Thus, the exact zero is an excellent implementation invariant. It supplies limited independent evidence of causal mechanism.

I ran the two missing intermediate configurations.

| Physical coupling | H360 | H600 |
| --- | --- | --- |
| Flexible riders, one berth | +10.095 | +8.943 |
| Captive riders, one berth | −0.291 | +0.501 |
| Flexible riders, four berths | +4.573 | +5.578 |
| Captive riders, four berths | 0.000 | 0.000 |

These are potentially more interesting scientifically than the original zero control.

They suggest that flexible passenger eligibility creates substantial coordination value, with scarce berth capacity potentially amplifying it.

The corresponding exploratory interaction is

$$
\begin{aligned}
I_{\rm coupling}
={}&G_{0.7,1}-G_{0.7,4}\\
&-G_{0,1}+G_{0,4},
\end{aligned}
$$

giving approximately **5.81 and 2.86 s/pax**.

Because lane segregation also changes in the existing uncoupled configuration, repeat this factorial experiment holding physical lane geometry constant before claiming causal interaction.

---

# 3. Q1 — Formal ungating strategy

## 3.1 Network B should become the primary learning benchmark

I would approve the following division of research effort.

| Workstream | Decision |
| --- | --- |
| Network B Architecture A prototype | **GO** |
| Network B matched-information RL twins | **GO** |
| Network B supervised MPC distillation | **GO, mandatory** |
| Network B forecast and coupling robustness | **GO** |
| Changsha physical-service and timetable decomposition | **GO** |
| Changsha capped MPC native replication | **GO** |
| Changsha standalone RL optimization | **HOLD** |
| Full 27-cell SOTA sweep | **HOLD until pilot passes** |
| Architecture B large-scale training | **HOLD** |
| H2O+ dynamics discrimination | **HOLD** |

The current [roadmap](https://github.com/erzhu419/H2Oplus/blob/47acb773e9f67f217953a72d126fe279a2f74636/workflow/ROADMAP.md#L72-L85) explicitly conditions Pilot 1C on the preceding Changsha screen and requires substantial superiority over MPC.

Therefore, the recommended Network B pilot should be registered as a prospective change of research question. Preserve the original failure transparently.

## 3.2 Why Changsha RL should remain gated

My independent recalculation of the 180-second capped $s^*$ experiment gives:

| Comparator | Pooled MPC gain | 1.25× MPC gain |
| --- | --- | --- |
| $P_s$ | +8.138 | +10.468 |
| Restricted MPC | +4.739 | +7.272 |
| **A2** | **+6.117** | **+4.331** |

The high-demand advantage over A2 has a descriptive day-level 95% interval of **[−1.81, +10.48]**.

Three further issues remain.

### The constrained plan needs refitting

The [baseline fitting implementation](https://github.com/erzhu419/H2Oplus/blob/47acb773e9f67f217953a72d126fe279a2f74636/bus_h2o/route_a_control_screen/run_changsha_screen.py#L394-L487) selects the timetable and overlay under the default uncapped configuration.

Imposing the cap increases the planned controller's cost by 43.312 s/pax and MPC's cost by 33.111 s/pax.

Their difference explains essentially the entire movement from −2.064 to +8.138.

Refit both the timetable and overlay under the actual cap before interpreting that improvement.

### The resource comparison is incomplete

Against the restricted twin, the live controller consumes more active hours and requires a higher retrospective fleet lower bound in **72/72 capped continued cases**.

Mean additional resources are:

- **+3.042** lower-bound vehicles.
- **+3.680** active bus-hours.

Using per-day normalization, I obtained the following resource-priced information gain:

$$
\boxed{
G_{\rm live}^{p}
=
4.73949-0.953016p_B-0.777260p_K
}
$$

where $p_B$ and $p_K$ are generalized passenger-hour prices per active bus-hour and per lower-bound vehicle.

At $p_B=5,p_K=0$, the information advantage becomes approximately −0.026 s/pax.

This is an illustrative price sensitivity. It does not establish the correct economic price.

### The finite-versus-continued comparison mixes populations

The finite screen uses unshocked cases only. The continued screen pools all four shock conditions.

My matched reanalysis gives:

| Regime | $G_{\rm net}$ | $G_{\rm live}$ |
| --- | --- | --- |
| Finite, unshocked | 14.723 | 11.480 |
| Continued, unshocked | **6.844** | **3.959** |
| Continued, all shocks | 8.138 | 4.739 |

This actually strengthens the substantive concern about finite evaluation. However, the intervention cutoff, handover reserve, service supply and demand also change.

Call this a **service-protocol interaction** until those components are separated.

The Changsha results are scientifically valuable. They currently establish the performance of the strongest tested policies under specific conditions. A dynamic-control ceiling remains unknown.

---

# 4. Q2 — Exact Architecture A specification

## 4.1 Proposed scientific contribution

I recommend developing the architecture around the following hypothesis:

> Cross-line sensing creates passenger value when new information changes the preferred feasible holding action, especially under uncertain service gaps, flexible passenger demand and competing berth occupancy.

There is a useful analytical foundation.

Suppose $j$ indexes eligible passenger streams. Under the local constant-arrival approximation,

$$
\Delta C(a)=
w_q\sum_j\lambda_j
\left[a^2+(g_j^--g_j^+)a\right]
+w_i n a.
$$

Write this as

$$
\Delta C(a)=\frac12ka^2-ba.
$$

Define $u=b/k$, and

$$
\phi(u)=\max_{a\in\mathcal A}
\left(ua-\frac{a^2}{2}\right).
$$

When curvature $k$ and the feasible menu are available under the restricted information $Z$, the local information value is

$$
\boxed{
\mathcal V_{\rm local}
=
\mathbb E\!\left[
k\left\{
\phi(u)-\phi(\mathbb E[u\mid Z])
\right\}
\right]\ge0.
}
$$

The result follows from convexity of the maximum of affine functions.

For an interior continuous optimum,

$$
\mathcal V_{\rm local}
=
\frac12\mathbb E
\left[k\,\mathrm{Var}(u\mid Z)\right].
$$

With discrete actions, useful observations must move the decision across action-selection boundaries.

This creates a testable connection between your Changsha and Network B findings. Capacity constraints, serial exchange, transfers and berth interference motivate learning the residual departures from the analytical model.

I would develop this argument further as the methodological foundation of the paper.

## 4.2 Controller design

| Component | Recommended specification |
| --- | --- |
| Decision epoch | Verified mandatory exchange completion |
| Action support | Common feasible set for RL and MPC |
| Encoder | Shared vehicle embeddings, two 32-unit layers |
| Aggregation | Masked set pooling and minimum relative ETA |
| Network trunk | Two 64-unit layers |
| Cost heads | Core welfare, background welfare, deadline completion, resources |
| Critic | Undiscounted, physical-time trace decay |
| Initial policy | Exact feasible headway controller |
| Training | Six frozen-policy iterations, four complete episodes each |
| Evaluation | Deterministic inference on independent days |

Use the MPC-matched action menu initially:

$$
\mathcal A(o)=
\operatorname{unique}
\left\{
0,15,30,45,60,
\lceil h_H(o)\rceil,
a_{\rm feeder}
\right\},
$$

followed by common feasibility projection.

Continuous residual actions should be a later ablation.

The critic retains the baseline-anchored formulation:

$$
Q_\theta^j(o,a)
=
V_\theta^j(o)
+d_\theta^j(o,a)-d_\theta^j(o,r).
$$

Initialize the difference head at zero and break ties at the reference $r$.

Use

$$
\lambda_k=e^{-\Delta t_k/H_\lambda},
\qquad H_\lambda\in\{600,1800\},
$$

and the original undiscounted trace target:

$$
G_{k,\lambda}^j
=
c_k^j+(1-z_k)
\left[
(1-\lambda_k)\bar V^\pi_j(o_{k+1})
+\lambda_kG_{k+1,\lambda}^j
\right].
$$

Retain the 25% Monte Carlo anchor only on compatible frozen-policy continuations.

The complete loss, resource accounting and implementation contract are in the attached review.

## 4.3 Mandatory information twins

Train the following policies:

- **RL-L0** with own-line observations, the published timetable and an imputed competing service.
- **RL-L** with the same information plus observed rival movements and causal ETA updates.
- **RL-dropout** with shared parameters and randomized cross-line channel availability.
- **RL-placebo** with phase-matched but independently shuffled cross-line observations.

Match architecture capacity, optimization effort, offline trajectories, online interaction and action support.

Primary information attribution should also match the training critics' information sets. A privileged centralized critic deserves a separate CTDE ablation.

## 4.4 Offline and hybrid learning

I recommend a deliberately modest first experiment.

### Offline dataset

Generate 48 independent training episodes covering the existing 16 recurring cells, three days per cell.

Use a behavior mixture such as:

| Behavior | Probability |
| --- | --- |
| Feasible headway rule | 40% |
| Zero | 20% |
| Timetable or analytical rule | 20% |
| Uniform feasible exploration | 20% |

Record the true aggregate action probabilities after deduplication.

Keep an MPC-teacher archive separate to distinguish imitation benefits from offline learning benefits.

### Online interaction

Use 24 complete simulator episodes per training seed:

$$
2H\times2\rho\times2p\times3\text{ days}=24.
$$

Rotate disturbance intensity independently through a balanced assignment.

### Algorithm selection

My primary recommendation is conservative offline initialization followed by the matched residual online learner.

CQL and Cal-QL are appropriate comparators, with Cal-QL specifically designed to address value calibration during offline-to-online transition. [arxiv.org](https://arxiv.org/abs/2006.04779?utm_source=chatgpt.com)

I would **not activate H2O+ dynamics weighting in the primary pilot**. H2O+ is motivated by discrepancies between the simulator and target dynamics. Your exact Network B parity results substantially weaken the immediate rationale for such a correction on the measured support. [arxiv.org](https://arxiv.org/abs/2309.12716?utm_source=chatgpt.com)

Require three ablations:

1. Identical online-only Architecture A.
2. Offline-initialized Architecture A.
3. A scratch simulator learner receiving the equivalent total interaction budget, including synthetic offline generation.

Otherwise, an apparent hybrid advantage could simply reflect additional simulation.

### Changsha's 210 historical episodes

Retain them as auxiliary encoder-pretraining sensitivity only.

Their service epoch, runtime, action coverage and continuation contract differ from the corrected system. They should supply neither primary Bellman targets nor the main empirical justification for hybrid learning.

---

## 4.5 Exact Pilot 1C stopping gates

I recommend the following new, explicitly prospective criteria.

| Gate | Required result |
| --- | --- |
| Physical validity | Zero unexplained invalid journeys, teleports or resource bypass |
| Incremental information | Positive $G_{\rm live}^{RL}$ on both independent development panels |
| Information retention | $G_{\rm live}^{RL}-0.8G_{\rm live}^{MPC}\ge0$ in the designated mechanism panel |
| Learning competitiveness | $G_{\rm learn}=J(L_{\rm MPC})-J(RL)\ge0$ on the declared development mixture |
| Cheap-controller comparison | Match or beat one-move MPC and the supervised student |
| Completion | Maximum loss ≤0.10 pp, with strict nondegradation reported |
| Welfare safeguards | ≤5 s/pax harm per declared regime and protected cohort |
| Critic diagnostics | <10% normalized value error and ≥70% balanced action-sign accuracy |
| Inference | Target p99 ≤0.1 ms, including observation processing and action projection |

For a separately registered engineering result, I would permit a **1 s/pax noninferiority margin** against full MPC, provided that compute savings are meaningful and independently demonstrated.

A 2-second margin is too generous given the performance of the simple one-move opponent.

Your existing full MPC already reports approximately 9.36 ms p99. A one-second simulation clock does not itself establish the necessity of 0.1 ms decisions. Demonstrate the operational advantage through concurrent decision workload, hardware limitations, forecast-maintenance costs or actual deadline misses.

---

# 5. Q3 — Applicability surface and SOTA baselines

## 5.1 Keep equal-penalty twins permanently

**Yes.**

Every headline MPC information comparison should include:

1. Common-penalty twins for sensor attribution.
2. Independently tuned twins for operational performance.
3. A forecast-quality sensitivity.
4. The uncoupled invariant and an additional genuinely enabled placebo.

The originally reported native SUMO verification uses the independently calibrated penalties. A matched-penalty native verification remains necessary before claiming pure cross-line information value in SUMO.

## 5.2 A serious hidden problem with the 27-cell design

The Network B demand generator uses

$$
\text{nominal load}=0.8Cp.
$$

At $p=1.4$ and $C=50$,

$$
0.8\times50\times1.4=56
$$

requested riders per scheduled vehicle.

Every generated journey crosses the common 5→6 trunk link in its direction.

Therefore, across all cohorts,

$$
U_{\rm final}\ge(56-50)n_{\rm trips}.
$$

I verified the generated manifests.

| Headway | Requested journeys | Total scheduled crossing capacity | Minimum deficit |
| --- | --- | --- | --- |
| 180 s | 15,680 | 14,000 | **1,680** |
| 360 s | 7,840 | 7,000 | **840** |
| 600 s | 4,704 | 4,200 | **504** |

These cases are structurally overloaded.

I recommend preserving $p=1.4$ as a distinct overload and recovery experiment. For the stable-service applicability panel, consider a high pressure below 1.25, such as 1.15 after feasibility checks.

Also add a fixed-hourly-demand sensitivity. The current pressure construction changes hourly passenger volume when headway changes.

## 5.3 Mandatory baseline matrix

| Family | Required representatives |
| --- | --- |
| Planning | Zero, schedule-earliness, $h_H$, matched-stop $h_H$, A2, optimized timetable, fitted overlay |
| Classical holding | Daganzo, Bartholdi–Eisenstein |
| Corridor coordination | Analytical holding, merge pacing, multi-line holding, optimized heterogeneous holding |
| Planning and MPC | Restricted and live MPC, one-move MPC, joint two-vehicle planner on a subset |
| Transit RL | Wang–Sun PPO, asynchronous graph-critic MARL, contemporary multi-line graph RL |
| Offline RL | BC, IQL, CQL, Cal-QL |
| Hybrid/online | Online SAC, PPO, WSRL, RLPD, architecture-matched online learner |
| Learning necessity | Supervised MPC imitation and cost-vector distillation |
| Sibling reconciliation | tdag059 original and corrected common-contract comparisons |

Three literature comparisons deserve particular attention.

- Laskaris et al. already addressed holding for diverging lines and multi-line coordination in TR-C. [pure.tudelft.nl](https://pure.tudelft.nl/ws/files/89328414/1_s2.0_S0968090X2100108X_main.pdf?utm_source=chatgpt.com#page=1)
- Wang and Sun's 2020 TR-C framework uses PPO, while their 2021 asynchronous formulation introduces a graph-attention critic. These are distinct technical comparators. [ScienceDirect](https://www.sciencedirect.com/science/article/abs/pii/S0968090X20305763?utm_source=chatgpt.com)
- **Li et al., Transportation Research Part E, 2026**, directly study graph-aware dynamic holding in busy multi-line corridors. This is probably your most important recent topical competitor. [ScienceDirect](https://www.sciencedirect.com/science/article/pii/S1366554525006313?utm_source=chatgpt.com)

I would prioritize a faithful adaptation of the latter above adding another generic TD3 variant.

The sibling tdag059 already compares offline and offline-to-online algorithms, including WSRL and RLPD, and explicitly distinguishes shaped return from passenger outcomes. Its differentiation must therefore rest on the new control mechanism, physical-service contract, information attribution and applicability boundaries. [tdag059.docx](https://academic.oup.com/tse/advance-article-pdf/doi/10.1093/tse/tdag059/71188784/tdag059.pdf?utm_source=chatgpt.com#page=12)

---

# 6. Q4 — J385 teleport treatment

**I would accept the proposed distinction for an explicitly identified inherited-network sensitivity panel. I would retain a zero-bus-teleport requirement for the primary corrected confirmation panel.**

The reason is treatment-dependent simulation failure.

Four nominal A1 sentinel combinations failed, across two underlying days and two operating regimes. The remaining twenty combinations completed.

That makes complete-case deletion scientifically dangerous.

Furthermore, SUMO's junction-wait teleport mechanism can alter subsequent vehicle trajectories and traffic interactions even when no stop is skipped. [SUMO Documentation](https://eclipse.dev/sumo/docs/Simulation/Why_Vehicles_are_teleporting.html?utm_source=chatgpt.com)

The [current bridge](https://github.com/erzhu419/H2Oplus/blob/47acb773e9f67f217953a72d126fe279a2f74636/bus_h2o/sumo_env/rl_bridge.py#L1176-L1181) aborts immediately when a bus teleport starts. It cannot establish downstream harmlessness from that aborted episode.

### Recommended two-panel protocol

**Primary corrected network**

- Diagnose and freeze a justified J385 junction correction using development data.
- Validate neighboring queues, approach travel times and traffic interactions.
- Rerun every paired controller under the same corrected network.
- Retain hard failures for bus teleports, person teleports, missed mandatory exits and physical journey discontinuities.

**Inherited-network sensitivity**

- Allow a narrowly specified, audited road-yield exception.
- Log the cause, location, route index, start and end times, onboard riders, skipped distance and subsequent exchange history.
- Report policy-specific failure rates and complete paired welfare outcomes under the declared recovery convention.
- Report the all-policy-clean subset separately.

Do not replace failed seeds or exclude difficult blocks from the primary estimate after observing which policy failed.

---

# 7. Q5 — Does the proposed paper reach the TR-C bar?

**Potentially yes. The current methodological contribution still needs demonstration.**

My principal reviewer concerns would be the following.

| Likely kill-argument | Required response |
| --- | --- |
| The important gain is concentrated in two selected synthetic cells | Independent confirmation and a prespecified heterogeneity analysis |
| Information value depends on unusually accurate knowledge of branch disturbances | Delayed and noisy ETA experiments |
| The zero negative control is guaranteed by the implementation | Enabled placebo and factorial coupling experiments |
| A simple controller already captures most MPC performance | One-move MPC and supervised-distillation comparisons |
| The hybrid component has no demonstrated necessity | Equal-budget scratch and offline-data ablations |
| The synthetic model's exact SUMO agreement reflects controlled construction | Independent signalized, stochastic and city-calibrated validation |
| Resource consumption differs between information twins | Feasible matched vehicle blocks or explicitly priced comparisons |
| The claimed contribution overlaps existing multi-line RL and tdag059 | Mechanism-based theory and direct literature-matched benchmarks |

I would consider the following working title:

> **When Does Cross-Line Information Improve Bus Holding? Evidence from Timetable, Capacity and Forecast Experiments**

The strongest eventual paper would contain three connected contributions.

1. **Structural decomposition.** Establish why a seemingly powerful dynamic policy can be reproduced by predictable operational timing in Changsha.
2. **Mechanism identification.** Characterize when cross-line information changes feasible holding decisions under uncertain demand, capacities and shared berths.
3. **Learning contribution.** Demonstrate the conditions under which a compact learned controller preserves or improves this coordination benefit with limited interaction and meaningful operational savings.

The two networks should answer the same scientific hypothesis.

---

# 8. Round 3 priorities

These are research-design priorities, distinct from the previously closed engineering defects.

| Priority | Item | Required before |
| --- | --- | --- |
| **P0-01** | Lock the Network B pilot amendment and preserve the original failed gate | Training |
| **P0-02** | Specify deployable forecast availability, latency and observation parity | Training |
| **P0-03** | Align controller action eligibility, including discharge-only stop 6 | Comparative training |
| **P0-04** | Matched-penalty native validation and meaningful negative controls | Information-attribution claims |
| **P0-05** | Resolve J385 and enforce or qualify fleet feasibility | Changsha confirmation |
| **P0-06** | Separate structurally overloaded scenarios from ordinary service | Applicability expansion |
| **P1-01** | Add one-move MPC and supervised distillation | Pilot advancement |
| **P1-02** | Refit $s^*$ and $P_s$ under the actual 180-second budget | Changsha advancement |
| **P1-03** | Extend the joint VoI probe to interacting buses after shock onset | Mechanism validation |
| **P1-04** | Correct the fast validation speed-shock window hard-coding | Shift validation |
| **P1-05** | Archive the final 169/169 test output alongside the earlier 135-pass/34-unrun inventory | Evidence freeze |

The last item is a provenance issue. The attached dossier reports the subsequent full pass, while the pinned Track 3B inventory documents the earlier environment-limited run. I have not independently rerun those 169 tests.

## Final recommendation

Proceed with one bounded, one-training-seed Network B prototype under the amended contract. Replicate a positive pilot with at least two additional training seeds before considering large-scale expansion.

Keep Changsha active as the empirical decomposition and resource-constrained validation study. Defer standalone city RL training.

The most encouraging independent finding is that cross-line information retains positive value even when the approach forecast is weakened. The most consequential challenge is that a dramatically simplified planner already captures much of the available performance. Those two results give Pilot 1C a clear and scientifically demanding purpose.

**GO_FOR_PILOT_1C_NETB_PRIMARY**

Route_A_Batch002_TierW_Review.mdRoute_A_Batch002_Probes.zip
