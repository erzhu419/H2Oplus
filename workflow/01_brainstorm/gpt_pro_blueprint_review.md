route_a_blueprint.md文档ROADMAP(2).md文档scout_1_report.md文档scout_2_report.md文档scout_3_report.md文档

[Repository Context: Repo: [https://github.com/erzhu419/H2Oplus](https://github.com/erzhu419/H2Oplus) | branch: feat/route-a-overhaul | commit: 803a861e65837091916afe7061afd3b9a70ae838 | verified: https://github.com/erzhu419/H2Oplus/commit/803a861e65837091916afe7061afd3b9a70ae838]

Please respond in English only.

We are launching a Route A top-venue (TR-C / fresh IEEE T-ITS) methodological overhaul of our rejected IEEE T-ITS manuscript (T-ITS-26-10-6104, "Completion-Aware Bus Holding Using Hybrid Offline and Simulation-Based Reinforcement Learning").

Attached are our Route A Blueprint (`route_a_blueprint.md`), living `ROADMAP.md`, and three independent read-only forensic code/data scout reports (`scout_1_report.md`, `scout_2_report.md`, `scout_3_report.md`) verified against commit `803a861e` on branch `feat/route-a-overhaul` of `https://github.com/erzhu419/H2Oplus`.

Please perform a deep, mathematically rigorous, ruthlessly constructive architectural review addressing the four questions in Section 5 of `route_a_blueprint.md`:
1. **Timetable phase-shifting vs genuine dynamic control trap** (Root Cause 5: `I_b = 0` fired 98.18% on non-final trips at stops 0-4, shifting downstream service +2.5 min later; how to test/eliminate timetable-artifact risk and frame a bullet-proof dynamic holding problem).
2. **Long-horizon credit assignment over 13,686 asynchronous network SMDP events** (Root Cause 2: 1-step undiscounted TD yielded `Q_min = -0.056` vs `-4,011.32` actual return! Compare physical-time SMDP discounting + n-step/MC anchoring vs line-localized/CTDE reward decomposition and propose >=2 concrete testable architectures with exact equations).
3. **Residual hybrid RL action space, offline data mismatch (`D_off` has 80.22% zero holds and no gain-1 `h_H`), and simulator fidelity / compact off-dynamics weighting** (Root Causes 3 & 4: `<2`-episode online budget confounded discriminator split, and 10/21 simulator intervention responses flipped sign vs SUMO).
4. **Sharpest minimal viable Day-1 Falsification Pilot (1A/1B/1C), SOTA baseline matrix (including sibling `tdag059` differentiation), and synthetic 2-line corridor design** so we prove genuine net gain of learning over `h_H`, `h_H + 60-s rule`, and `Rolling-Horizon MPC` before heavy multi-seed sweeps.

Be brutally honest about any hidden traps, and provide concrete equations, Go/No-Go decision gates, and >=2 competing architectural paths.

# Route A architectural review

**Verdict: CONDITIONAL GO for Phase 1. NO-GO for large-scale training and confirmation under the current blueprint.**

I reviewed all five attachments, verified that their contents match the [pinned GitHub commit](https://github.com/erzhu419/H2Oplus/commit/803a861e65837091916afe7061afd3b9a70ae838), inspected the implementation, and independently recomputed the intervention responses from all 480 archived simulator and SUMO episode records.

The complete methodological review, including mathematical derivations, implementation references, experimental protocols and reproduction code, is available here.

I did not rerun SUMO, load the remote binary checkpoints, or modify the repository. The checkpoint and individual passenger replay findings therefore remain scout-reported evidence.

---

## Executive assessment

The strongest potential contribution is:

> **Learning when additional holding creates passenger welfare beyond what an optimized timetable and conventional feedback can already achieve, while protecting journey completion under imperfect simulation.**

That is a substantially more interesting transportation research question than another application of hybrid offline-to-online RL.

My recommendations are as follows.

| Component | Verdict | Recommendation |
| --- | --- | --- |
| Timetable-artifact investigation | **P0** | Establish incremental dynamic value before training |
| M1 physical-time discounting | **Redesign** | Preserve undiscounted welfare and use physical-time trace decay |
| M2 completion constraint | **Primary** | Integrate into both competing architectures |
| M3 dynamics correction | **Secondary** | Require demonstrated incremental decision value |
| Residual action space | **GO** | Full feasible range with exact baseline initialization |
| Existing offline dataset | **Conditional reuse** | Remove contaminated behavior and address runtime mismatch |
| Global chronological accounting | **Retain** | Redesign credit assignment independently |
| Synthetic corridor | **GO, staged** | Start with nine informative regimes |
| Universal dominance gate | **Revise prospectively** | Separate superiority, noninferiority and applicability claims |

## 1. The timetable phase-shifting trap

### 1.1 The current evidence is more dangerous than the blueprint acknowledges

The nominal replay establishes three distinct observations.

- 98.18% of rule activations occur on non-final trips.
- 96.01% occur on non-final trips at stops 0–4.
- Subsequent non-final service is shifted approximately 150.78 seconds later.

However, these observations describe **one actor, one environment block, and the comparison between the wide 60-second rule and its narrower 20-second parent**.

They do not establish the mechanism responsible for the separate −93.22-second improvement of $h_H+60$ over $h_H$.

Furthermore, an activation frequency of 1.82% on final trips does not imply that these activations account for 1.82% of the welfare effect. One late bus can rescue disproportionately many stranded passengers.

### 1.2 The decisive experiment requires two different static controls

Your proposed +150-second depot shift is essential. It is insufficient by itself.

A depot shift changes the first boarding opportunity, passenger exposure to holding, traffic signal arrival phases and potentially scheduled target headways. Its failure would leave several static explanations intact.

I recommend the following controls.

| Controller | Scientific purpose |
| --- | --- |
| $h_H$ | Original feedback anchor |
| $h_H+60$ | Strong causal rule benchmark |
| Depot shift +150 s | Test predictable timetable mismatch |
| Training-optimized timetable + $h_H$ | Test the best inexpensive planning alternative |
| Fixed trip-by-stop holding table + $h_H$ | Test predictable holding with identical physical authority |
| State-conditioned shallow rule | Test whether useful adaptation requires sophisticated learning |
| Learned residual controller | Test incremental learning value |

**The fixed trip-by-stop holding table is the most important missing comparator.**

Estimate the typical early-stop hold pattern using independent training scenarios. Apply the resulting table on unseen days without observing realized demand or occupancy when selecting the additional hold.

A simple initial version would impose 60, 60 and 30 seconds at the first three designated stops of predetermined trips.

If that reproduces the benefit, the original rule is largely performing predictable service retiming.

### 1.3 Define the estimand explicitly

Let $J(s,\pi)$ denote expected passenger welfare cost under timetable $s$ and controller $\pi$. Let $s_0$ be the original timetable and $s^*$ a feasible timetable optimized exclusively on training days.

Define

$$
G_{\mathrm{plan}}
=J(s_0,h_H)-J(s^*,h_H),
$$

$$
G_{\mathrm{dynamic}}
=J(s^*,\pi_{\mathrm{static}})
-J(s^*,\pi_{\mathrm{live}}).
$$

Then

$$
\begin{aligned}
J(s_0,h_H)-J(s^*,\pi_{\mathrm{live}})
&=G_{\mathrm{plan}}\\
&\quad+J(s^*,h_H)-J(s^*,\pi_{\mathrm{live}}).
\end{aligned}
$$

This decomposition prevents the paper from accidentally attributing planning improvements to dynamic control.

### 1.4 A sharper mathematical falsification test

Consider one intervention opportunity with two possible actions, $h_H$ and 60 seconds. Let $D$ denote their paired difference in completion-priced passenger cost under a common continuation policy.

Let $Z$ contain predictable timetable information and the baseline action. Let $X$ contain additional causal operational information.

The value of additional information is

$$
\boxed{
\mathcal V=
E[\min(0,E[D\mid Z])]
-
E[\min(0,E[D\mid Z,X])]
\geq 0.
}
$$

The inequality follows from conditional Jensen's inequality.

The scientifically interesting question is whether the preferred action actually changes within otherwise comparable timetable situations.

Estimate both conditional decision rules on training scenarios and evaluate their decisions through independent paired continuations. Repeat for short vectors of early-stop actions to capture coordinated interventions.

If $\mathcal V$ is practically negligible even under independently varied demand pulses and traffic disturbances, the case for dynamic learning becomes weak.

### 1.5 Horizon extension needs a stronger interpretation

With no additional service, no new journeys and a constant remaining queue after $T$,

$$
\Delta Y_{T+h}-\Delta Y_T
=
\frac{2h}{N_{\mathrm{dep}}}\Delta W_T.
$$

Consequently, extending the horizon from 24,000 to 27,000 seconds adds six generalized seconds per passenger for every 0.1 percentage point of additional stationary waiting.

Under the illustrative assumption that the historical 0.5894 pp completion difference consists entirely of stationary waiting passengers, the extension would mechanically increase the apparent advantage by approximately **35.36 s/pax**.

A larger advantage at 27,000 seconds could therefore reinforce the horizon concern.

Run two separate tests.

1. **Accounting-horizon sensitivity.** Preserve the operating policy and extract both snapshots from one longer simulation.
2. **Operational continuation.** Introduce realistic common tail service and competing background demand, then follow the original scored passenger cohort to completion or an explicitly valued alternative.

Keep every policy window fixed in physical seconds. Otherwise changing $T$ also changes the controller.

**Go/No-Go.** If feasible retiming and fixed holding tables capture most of the causal rule benefit and leave negligible additional value under independent disturbances, redirect the paper toward capacity-sensitive service timing. Do not continue a broad RL sweep merely to recover a small numerical advantage.

---

## 2. Long-horizon credit assignment

### 2.1 My ruling on the existing critic

The current critic is seriously questionable. Nevertheless, the claimed 70,000-fold error is not a mathematically clean calibration measurement.

The [implemented backup](https://github.com/erzhu419/H2Oplus/blob/803a861e65837091916afe7061afd3b9a70ae838/SimpleSAC/transit_v3/trainer.py#L557-L585) mixes an IQL value estimate with a soft-policy continuation. The observed return comes from the logged behavior policies.

The terminal MAE of 157.61 is stronger evidence because terminal transitions have no continuation bootstrap.

There is another important qualification. Terminal rows account for 98.07% of the initial reward-only MSE proxy, but only **20.67% of its Huber counterpart**. The actual training loss matters.

Most importantly, accurate absolute values do not ensure accurate action preferences.

A critic predicting approximately 2,500 seconds per passenger could pass your proposed 10% calibration gate while completely failing to identify a beneficial 10-second intervention.

### 2.2 Preserve the original welfare objective

I would retain

$$
Y=\frac{1}{N}\int_0^T(2W(t)+I(t))\,dt,
\qquad
u_T=\frac{U_T}{N}.
$$

For demand regime $d$, define the constrained problem

$$
\boxed{
\min_\pi\sum_d p_d E_d[Y^\pi]
}
$$

subject to

$$
E_d[u_T^\pi-u_T^{r}]\leq m_d,
\qquad \forall d,
$$

where $r$ is a frozen strong reference policy and $m_d$ is the prespecified allowable completion loss.

For new trajectories, construct exact interval costs

$$
c_k^Y=
\frac{1}{NS}\int_{t_k}^{t_{k+1}}
(2W(t)+I(t))\,dt,
$$

$$
c_k^u=
\frac{U(t_{k+1})-U(t_k)}{N},
$$

where $U(t)$ is cumulative initiated journeys minus completed journeys, and $S$ is a fixed numerical scale.

The second equation provides an exact dense completion signal through telescoping. It avoids an arbitrary repeated penalty for denied boarding.

The final $N$ is available retrospectively for training labels. It must remain inaccessible to the deployed actor.

## Architecture A — Undiscounted global critic with physical-time traces

**This is my preferred first implementation.**

Retain the chronological network process, group simultaneous decisions, and use a critic with richer causal network context.

For each cost component $j$, define

$$
\lambda_k=\exp(-\Delta t_k/H).
$$

Use the return target

$$
\boxed{
G_k^j=c_k^j+(1-z_k)
\left[
(1-\lambda_k)\bar V_j(X_{k+1})
+\lambda_kG_{k+1}^j
\right].
}
$$

Here $z_k$ indicates termination. Simultaneous events satisfy $\lambda_k=1$.

Add an MC anchor,

$$
\mathcal L_j=
E\left[
(1-\omega)(Q_j-G_k^j)^2+
\omega\left(Q_j-\sum_{i=k}^{K-1}c_i^j\right)^2
\right].
$$

Initial development settings:

- $H=600$ and 1,800 seconds.
- $\omega=0.25$.
- Separate welfare and completion heads.
- Time-stratified replay with terminal diagnostics.
- Frozen-policy complete trajectories for MC supervision.

**Do not use historical behavior returns as unbiased MC targets for the current actor.** Use them for behavior-value initialization and auxiliary representation learning.

Your proposed physical-time discounting changes the welfare objective. For example,

| Time constant | Weight of cost at 18,000 s |
| --- | --- |
| 1,800 s | 0.000045 |
| 3,600 s | 0.00674 |
| 7,200 s | 0.08208 |
| Undiscounted | 1.00000 |

This is particularly problematic for a paper emphasizing late passenger completion.

Physical-time trace decay preserves the intended undiscounted fixed point under correct on-policy evaluation while changing how information propagates through the critic.

## Architecture B — Centralized paired-action critic with local execution

**This is the scientifically more ambitious challenger.**

The central idea is to learn the incremental consequence of holding directly.

At a reachable state $X$, branch the simulator into a baseline action $b=h_H(X)$ and an alternative $a$. Follow the same continuation policy in both branches, with common exogenous disturbances.

For $F\in\{Y,u\}$, learn

$$
D_F^\pi(X,a)
=
E_\xi[
F^{a\rightarrow\pi}
-
F^{b\rightarrow\pi}
\mid X].
$$

Parameterize

$$
\widehat D_F(X,a)=f_F(X,a)-f_F(X,b),
$$

which guarantees

$$
\widehat D_F(X,b)=0.
$$

The centralized training critic can observe neighboring vehicles, competing services, downstream seat availability, transfer demand and berth occupancy. Distill the estimated action-cost differences into an actor using deployable information.

This removes much of the unrelated network-wide cost variation when paired outcomes are sufficiently correlated.

For truncated continuations, use a common physical horizon and add the predicted difference in remaining cost.

One concrete engineering constraint is that both current simulator adapters explicitly reject snapshot-based resets. Counterfactual experiments initially require deterministic prefix replay or a newly validated state-cloning mechanism.

### Should you use line-localized rewards?

Only with explicit treatment of externalities.

An exact same-service backup at successor $\sigma(k)$ can use

$$
Q^\pi(X_k,a_k)=
E_\pi\left[
\sum_{i=k}^{\sigma(k)-1}c_i+
V^\pi(X_{\sigma(k)})
\mid X_k,a_k
\right].
$$

This is valid under a fixed continuation policy, with appropriate terminal handling.

If the actor instead optimizes only its own line's cost, the omitted action effect is

$$
\operatorname{Bias}(X,a)=
\sum_{\ell\ne\ell_k}D_\ell^\pi(X,a).
$$

That quantity can be material when passengers board competing lines or transfer between services.

| Criterion | Architecture A | Architecture B |
| --- | --- | --- |
| Engineering difficulty | Moderate | Higher |
| Existing data reuse | Strong | Partial |
| Long-horizon propagation | Improved | Direct action differences |
| Cross-line externalities | Global critic | Paired network outcomes |
| Additional simulation cost | Moderate | Potentially substantial |
| Scientific novelty potential | Moderate | Higher |

My preferred strategy is to implement A first and use a limited B experiment to determine whether direct counterfactual credit offers enough advantage to justify expansion.

Asynchronous graph-based transit RL, distributional MARL and multi-line shared-corridor control already have substantial precedents. Recent offline bus-control research also uses local and global graph critics. A new credit architecture must demonstrate an identifiable improvement beyond those existing approaches. [arxiv.org](https://arxiv.org/abs/2105.00376?utm_source=chatgpt.com)

---

## 3. Residual actions, offline mismatch and simulator fidelity

### 3.1 Use full-range residual authority

I reject $\lvert\Delta h\rvert\le15$ seconds as the primary action restriction.

For the first implementation, use a deduplicated candidate set

$$
\mathcal A(s)=
\operatorname{unique}
\left\{
b,0,30,60,
[b\pm5]_0^{60},
[b\pm15]_0^{60}
\right\}.
$$

Then select

$$
\boxed{
a^*=\arg\min_{a\in\mathcal A}
\left[
\widehat D_Y+
\mu\widehat D_u+
\kappa\widehat\sigma_D+
\eta\left(\frac{a-b}{60}\right)^2
\right].
}
$$

Initialize all difference predictions to zero and break ties in favor of $b$.

This provides exact classical initialization, explicit access to both endpoints and interpretable action comparisons.

For a continuous challenger, use an asymmetric deterministic residual with

$$
a=b+(60-b)[z]_+-b[-z]_+,
\qquad z=\tanh f_\phi(s).
$$

Test boundary gradients carefully. A differentiable bounded actor initialized exactly at its minimum can have zero gradient there. The existing zero-heavy problem makes this especially serious.

I would postpone Gaussian/Beta and hurdle residuals until the simpler architecture works.

### 3.2 Three additional implementation defects

**P0-A. Exact $h_H$ cannot always be reconstructed from canonical observations.**

The [canonicalizer](https://github.com/erzhu419/H2Oplus/blob/803a861e65837091916afe7061afd3b9a70ae838/bus_h2o/mdp_contract_v7.py#L273-L335) clips headway ratios at five.

With target headways of 180 seconds, observed pairs $(900,1260)$ and $(900,900)$ both become $(5,5)$. Their true classical holds are 60 and zero seconds.

Compute the baseline before compression and store the exact current and successor baseline actions.

**P0-B. Replacing the stored arrival-rate feature does not fully repair the offline data.**

The [myopic behavior collector](https://github.com/erzhu419/H2Oplus/blob/803a861e65837091916afe7061afd3b9a70ae838/collect_policy/collect_transit_v7.py#L199-L210) used the leaked arrival rate to select its historical actions.

Those actions and induced trajectories retain the consequences of privileged information.

Quarantine or causally recollect those 30 episodes. The remaining 210 episodes are candidates for reuse after further verification.

The [historical dataset](https://github.com/erzhu419/H2Oplus/blob/803a861e65837091916afe7061afd3b9a70ae838/bus_h2o/datasets_v7/formal_v2_full/transit_smdp_v7_formal_v2.h5.summary.json#L470-L507) was also collected under SUMO 1.27.1. Strict 1.25.0 runtime identity requires a new collection or an explicitly separated mixed-runtime experiment.

**P0-C. Your proposed 30-episode extension preserves another discriminator confound.**

The [fast simulator](https://github.com/erzhu419/H2Oplus/blob/803a861e65837091916afe7061afd3b9a70ae838/bus_h2o/sim_core/sim.py#L1155-L1190) selects one of five speed profiles through

$$
P_i=(s+i)\bmod5.
$$

The [validation split](https://github.com/erzhu419/H2Oplus/blob/803a861e65837091916afe7061afd3b9a70ae838/SimpleSAC/transit_v3/replay_buffer.py#L314-L332) uses

$$
i\bmod5=1.
$$

Thus, the six validation trajectories among 30 episodes cover all three demands but share **one speed-profile source block per fixed training seed**.

Explicitly cross demand, speed profile, exogenous realization and frozen behavior policy. Separate new-trajectory validation from held-profile generalization.

### 3.3 My independent numerical intervention audit

The archived evidence contains a more informative result than the raw 10/21 reversal count.

| Intervention at 1.25× | Fast ΔY | SUMO ΔY | Error | Archived 95% gap interval |
| --- | --- | --- | --- | --- |
| Headway gain 0.50 | −4.03 | −12.70 | +8.67 | [−4.16, 21.25] |
| Random Beta | +40.56 | −28.98 | **+69.54** | [53.66, 84.50] |
| Random uniform | +116.24 | +13.45 | **+102.79** | [77.45, 128.74] |

All welfare quantities are seconds per passenger.

I recovered the following from the [480 archived episodes](https://github.com/erzhu419/H2Oplus/blob/803a861e65837091916afe7061afd3b9a70ae838/bus_h2o/calibrated_env/intervention_fidelity_audit_v7_formal_v3.json).

- Eight of ten opposite-sign cells have response-gap bootstrap intervals containing zero.
- High-demand Beta improves welfare in **10/10 SUMO** scenarios but only **1/10 fast-simulator** scenarios.
- Mean commanded holds are almost identical at 7.536 and 7.505 seconds.
- Against gain-0.50 feedback, Beta improves SUMO welfare by 16.29 seconds while worsening fast-simulator welfare by 44.59 seconds.

For Beta, the error decomposition is

$$
69.54=\underbrace{52.66}_{2\Delta W}
+\underbrace{16.88}_{\Delta I}.
$$

For uniform holding,

$$
102.79=\underbrace{86.84}_{2\Delta W}
+\underbrace{15.95}_{\Delta I}.
$$

**The primary simulator discrepancy is associated with waiting-time response.**

Random Beta ignores the observed arrival rate and headways. Correcting those features alone cannot explain its reversal if event eligibility and physical transitions remain unchanged.

Prioritize the following physical mechanisms.

1. Shared-stop passenger eligibility and competition. The calibrated demand contains 2,201 multi-line legs out of 15,947.
2. Boarding during open-door holding and the actual boarding service clock.
3. Berth blocking, follower interference and signal phase.
4. Commanded versus physically realized additional dwell.
5. Policy-dependent changes in random-number consumption.

I also verified that the current SUMO bridge catches a failed holding command and subsequently records the requested action as assigned. The [execution path](https://github.com/erzhu419/H2Oplus/blob/803a861e65837091916afe7061afd3b9a70ae838/bus_h2o/sumo_env/rl_bridge.py#L963-L992) needs to fail closed during scientific evaluation.

### 3.4 Can M3 rescue dynamics correction?

Possibly, but I would not make it the primary contribution.

For compact transition features $v$ and observation-action context $x$,

$$
w(x,v)=\frac{p_M(v\mid x)}{p_S(v\mid x)}.
$$

Even if this ratio is estimated perfectly, the residual bias for a TD target $B$ is

$$
\boxed{
E_M[B\mid x]-E_S[wB\mid x]
=
\int
\left(
E_M[B\mid x,v]-E_S[B\mid x,v]
\right)p_M(dv\mid x).
}
$$

A compact discriminator cannot eliminate differences in hidden passenger processes conditional on its selected features.

This matters especially when the next chronological event belongs to another bus.

Retain H2O+ and DARC as controlled alternatives, recognizing that probability weighting and reward correction represent distinct mechanisms. [arxiv.org](https://arxiv.org/abs/2006.13916?utm_source=chatgpt.com)

Require all of the following before promoting M3.

- Matched-policy, held-episode and held-profile validation.
- Conditional mean-weight and weighted physical-moment checks.
- Raw ESS fraction above 30% in important strata.
- Improvement in held-out intervention predictions.
- Paired SUMO improvement over an otherwise identical unit-weight learner.

AUC alone is incapable of establishing any of these.

---

## 4. Revised Day-1 falsification pilot

### Pilot 1A — Mechanism first

Start with one fresh environment block at nominal and high demand.

| Arm | Controller |
| --- | --- |
| A0 | Zero holding |
| A1 | $h_H$ |
| A2 | Causal $h_H+60$ |
| A3 | Fixed trip-by-stop holding table |
| A4 | Depot +150 s and $h_H$ |
| A5 | Depot +150 s and causal $h_H+60$ |

This requires **12 SUMO episodes**, approximately 3.42 aggregate worker-hours at the archived median runtime.

If the accounting and execution checks pass, expand to three blocks and three demands, giving 54 episodes including the initial 12.

Add early-only, final-only, remaining-stop, threshold and continuation diagnostics on selected matched cases.

### Pilot 1B — Intervention fidelity

Before repeating the complete historical matrix, build deterministic fixtures for commands of

$$
0,\;1,\;2,\;5,\;15,\;30,\;60\text{ seconds}.
$$

Include empty vehicles, nearly full vehicles, arrivals immediately before door closure, simultaneous services, follower launch during dwell and blocked berths.

Then test signed responses for the controllers in 1A and the high-demand Beta intervention.

My proposed practical fidelity requirement is tied to the meaningful policy gain $\delta$. For critical paired contrasts, require the response-error equivalence interval to fall inside

$$
[-\delta/2,\delta/2].
$$

For example, if the intended incremental gain is 10 seconds per passenger, a simulator with an unresolved 50-second intervention discrepancy cannot support that claim.

Three blocks may be insufficient to establish equivalence. Record an inconclusive result and collect targeted additional evidence.

### Pilot 1C — Learning feasibility

Use 24 complete balanced simulator training episodes initially, eight per demand, with independently scheduled speed profiles and separate validation scenarios.

The 42-second rollout figure is optimistic for learned-policy training. Scout 1 reports roughly 107–111 seconds per learned-policy rollout. The repository's native RLPD profile also specifies 20 updates per interaction, implying approximately 6.57 million updates for 24 episodes before warm-up adjustments.

Benchmark actual optimizer throughput before committing resources.

### Proposed advancement gates

These are prospective recommendations that should be fixed before the new development results are examined.

| Gate | Proposed criterion |
| --- | --- |
| Information integrity | Zero future-prefix dependence |
| Execution | No silently failed commands |
| Initialization | Exact closed-loop reproduction of $h_H$ |
| Critic calibration | Under 10% normalized error on meaningful held-out strata |
| Action discrimination | At least 70% correct signs on independently resolved material probes |
| Welfare | At least 10 s/pax pooled incremental gain against each key comparator |
| Completion | No more than 0.10 pp loss per demand |
| Demand robustness | No more than 5 s/pax welfare deterioration in any regime |
| Replication | Repeat the successful configuration with two additional training seeds before scale-up |

I would **not silently replace your roadmap's strict joint-superiority requirement** with these gates. They represent a different, more defensible primary hypothesis.

If you retain universal superiority on both endpoints in every regime, that stronger claim must be tested explicitly and reported as failed when any required comparison fails.

Three favorable independent blocks yield a one-sided exact sign-test $p=0.125$. Day 1 can falsify the proposal and justify further work. It cannot establish statistical superiority.

---

## 5. Minimal credible SOTA matrix

| Priority | Methods |
| --- | --- |
| Immediate transportation controls | Zero, $h_H$, $h_H+60$, schedule earliness, optimized retiming, fixed table, shallow causal rule |
| Essential optimization benchmark | Rolling-horizon passenger-time MPC |
| Offline learning | BC, IQL, CQL, RE-SAC |
| Hybrid learning | Simulator-only SAC, WSRL, RLPD |
| External transit RL | Asynchronous graph-based MARL and a distributional adaptation |
| Conditional dynamics experiments | H2O+, identical unit-weight control, DARC |
| Contribution ablations | No offline prior, no completion constraint, no residual anchor, restricted information, A versus B |

### MPC must be genuinely competitive

Optimize multiple coupled decisions over forecast scenarios,

$$
\min_{\mathbf a\in\mathcal F}
\frac1K\sum_{j=1}^K
\left[
\int_t^{t+H_M}\widehat q_j(v)\,dv
+\widehat V_{\rm tail}(\widehat X_j)
+\mu\widehat U_{T,j}
\right].
$$

Model neighboring vehicles, queues, capacity, boarding during holds and terminal continuation. Execute only the first decision and reoptimize.

Test whether doubling search depth, horizon or solver budget changes the ranking. Capacity-aware rolling-horizon holding has established transportation precedents. [ScienceDirect](https://www.sciencedirect.com/science/article/pii/S0191261512000653?utm_source=chatgpt.com)

### Sibling differentiation is more demanding than citation

I independently checked the published tdag059 paper. Its schedule-based rule reported the lowest total completed-leg passenger time among the transportation controls and also outperformed the reported learning controllers on that particular metric. This makes schedule holding indispensable. [tdag059.docx](https://academic.oup.com/tse/advance-article-pdf/doi/10.1093/tse/tdag059/71188784/tdag059.pdf?utm_source=chatgpt.com#page=1)

Separate the sibling comparison into two panels.

1. Compatible frozen historical policies evaluated under the new passenger ledger, with their original training access disclosed.
2. RE-SAC, WSRL and RLPD adaptations trained under the common Route A protocol.

The sibling's 3,374,285 transitions, 16-dimensional inputs, shaped reward and 30,000 direct SUMO decisions define a distinct experiment. [tdag059.docx](https://academic.oup.com/tse/advance-article-pdf/doi/10.1093/tse/tdag059/71188784/tdag059.pdf?utm_source=chatgpt.com#page=1)

I also found a discrepancy between the printed adaptive rule and Scout 3's description of its implemented rectification. Reconcile that before reproduction. [tdag059.docx](https://academic.oup.com/tse/advance-article-pdf/doi/10.1093/tse/tdag059/71188784/tdag059.pdf?utm_source=chatgpt.com#page=1)

Finally, disclose both tdag005 and the existing public cross-fidelity preprint, which already reports the deterministic reserve-versus-parent result. The new manuscript should explicitly reconcile its methodological advances and corrections with all three prior works. [oup.silverchair-cdn.com](https://oup.silverchair-cdn.com/article-minimal/8530551?utm_source=chatgpt.com)

---

## 6. Synthetic two-line corridor

I recommend a staged design.

| Parameter | Initial configuration |
| --- | --- |
| Lines | Two bidirectional branching lines |
| Stops per direction | 3 approach + 6 shared + 3 exit |
| Signals | Independent background traffic and signal phases |
| Headway | 180, 360, 600 s |
| Through-to-local demand ratio | 0.5, 2, 5 |
| Demand multiplier | 0.6, 1.0, 1.4 |
| Capacity | 50 initially |
| Spacing | 500 m initially |
| Additional sensitivity | 30/80 seats and 300/800 m |
| Shared stops | Physical common queues and finite berths |

Introduce a corridor-entry pacing rule as an additional inexpensive comparator. Recent transportation research shows that entrance holding can mitigate curbside bus queues and associated passenger delays, creating another plausible mechanism for beneficial holding. [sciencedirect.com](https://www.sciencedirect.com/science/article/abs/pii/S0965856425003854?utm_source=chatgpt.com)

Start with the eight extreme corners and the center of the three-factor design. Expand to 27 cells only after identifying an informative boundary.

Crucially, distinguish fixed hourly demand from fixed demand relative to service capacity. Changing headway while leaving everything else unchanged simultaneously alters crowding and service frequency.

Evaluate three separate claims.

- **A → A** for unseen Changsha scenarios.
- **A → B** with frozen policy, normalization and parameters.
- **B → B** with independent retraining.

Removing line one-hot identifiers alone does not establish transferability. Tie ordering, network-size-dependent normalizations, topology, stop progress, speed profiles and demand estimation all require verification.

---

# Final strategic recommendation

I would organize Route A around a single central research question.

> **Under what operational conditions does state-dependent learning improve passenger welfare beyond optimized service timing and conventional feedback, and can those improvements survive transfer from an imperfect simulator?**

The strongest paper would establish three results.

1. **A mechanism result** separating predictable service retiming from genuine adaptive holding.
2. **A methodological result** demonstrating reliable passenger-level credit assignment and completion-constrained policy improvement.
3. **A transportation result** establishing when the learned controller outperforms strong operational alternatives across different capacity and demand regimes.

My recommended execution order is **1A → 1B → Architecture A → limited Architecture B → competitive MPC comparison → independent corridor → fresh confirmation**.

Keep M3 outside the critical path.

The greatest risk is that the 60-second rule has discovered an inexpensive timetable correction and the proposed RL overhaul is attempting to relearn it at considerably greater cost. Your next experiment should make that explanation as difficult as possible to dismiss. If learning survives that test, Route A becomes a credible top-venue research project.

Route_A_Architectural_Review.mdRoute_A_Intervention_Audit.csv
