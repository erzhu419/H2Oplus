# Route A after Batch 001

## Evidence, decision gates and the next SUMO runs

**Independent technical review · 20 December 2026 · [H2Oplus, 86e723fc](https://github.com/erzhu419/H2Oplus/commit/86e723fccd2633341f733d81ce26f04b1a773cf8) · T-ITS-26-10-6104**

**Decision.** Proceed with a corrected passenger-service benchmark and the inexpensive information and control tests. Build the learner's interfaces in parallel. Hold policy optimization, the old 54-run expansion and any claim of simulator equivalence. The best possible result for the next sprint is a reproducible answer to one question. **Under a feasible plan chosen before the day, can observations available today change an action often enough to save passenger time without shifting the cost to another cohort or buying extra service?**

The fast simulations suggest predictable timing can replicate much of the apparent control benefit. There is also a newly exposed route by which a hold can complete required passenger service. A learned controller exploiting that route could be highly effective at the wrong task. A clean negative answer in Changsha would be useful evidence for the boundary of dynamic control.

**Scope.** I compared the three supplied files with their pinned repository contents, checked the bridge, simulator, timetable, decision, scoring and learning interfaces and inspected the relevant SUMO 1.25.0 source. I recomputed the CSV results and fast JSON diagnostics. I did not run new traffic simulations, inspect hidden confirmation data, change the repository or verify every passenger trajectory. References to §3B bands, §4B–C additional arms, fitted tables, shock outcomes and sidecar support are dossier evidence unless explicitly identified as recomputed. Numerical thresholds labelled proposed below are design choices.

## 1. What survives independent checks

### Aggregate arithmetic passes. The causal interpretation remains open

All 36 snapshots and 144 unordered within-cell comparisons reconcile, including the four group counts, their completion transitions, integer generalized passenger-second contributions and overall cost. The 24,000 and 27,000 s snapshots come from the **same 18 episodes**. All policy comparisons share one SUMO block. The three uploaded texts match the sources at this commit. Aggregate files cannot prove that a particular person got off at the right stop.

Use lower cost as better throughout. Define $Y=(2W+I)/N$ with total seconds waiting and riding, and let $R$ be the engine completion fraction for this section. A1 uses $b=h_H$, A2 adds the guarded 60 s rule, A4 delays depot launches by 150 s with A1, A5 does so with A2. A3 in the CSV uses the **original** replay floor.

| Demand | Contrast at 24k | ΔY, s/pax | ΔR, pp | Δ active trip-hours | Δ peak active trips | Saved generalized passenger-hours |
|---|---|---:|---:|---:|---:|---:|
| 1.00 | A2 − A1 | −62.029 | +0.4709 | +18.019 | +4 | 259.82 |
| 1.00 | A4 − A1 | −12.517 | +0.2719 | +0.226 | 0 | 52.43 |
| 1.00 | A5 − A4 | −112.685 | +0.6035 | +17.966 | +5 | 472.00 |
| 1.25 | A2 − A1 | −152.757 | +0.8164 | +14.227 | +4 | 795.23 |
| 1.25 | A4 − A1 | −73.245 | +0.6190 | −1.576 | 0 | 381.30 |
| 1.25 | A5 − A4 | −118.170 | +0.6777 | +18.821 | +5 | 615.17 |

The high-load A2 effect is $2(-84.58)+16.41$ s/pax. Nominally it is $2(-46.49)+30.95$. Report the onboard trade-off, the assumed factor of two and an unweighted sensitivity. There is no direct SUMO resource row for the revised floor.

**The entire later horizon change is explained by extra waiting.** In each of 18 episodes the passenger status counts, vehicle hours and riding cost stay constant and

$$
Y_{27000}-Y_{24000}=\frac{6000\,n_{\rm waiting}(24000)}{N}.
$$

In A1 versus A2 the waiting counts fall from 455 to 379 and 1,437 to 1,293. Extending the accounting clock by 3,000 s mechanically enlarges the apparent A2 benefit by **30.24 and 46.10 s/pax**. This extension measures sensitivity to a penalty on stranding. It supplies zero additional operating service. Between 8 and 31 people per snapshot are classified as other active. Explain their stages and any uncharged time.

At 1.25× A5−A2 is −38.659 s/pax. Of 18,741 people, 17,389 complete under both and contribute **+10.527**. The 132 newly complete contribute −61.674, the 42 newly incomplete +15.548, and the remaining 1,178 contribute −3.060. These are contributions divided by **all** passengers. Group membership depends on outcomes. Use this breakdown for diagnosis only. Keep cohort comparisons indexed by exogenous entry, including noncompleters. The dossier's high-load interior changes from eight unfinished to five. Only the nominal A1/A2 interior has zero unfinished in both. The first band worsens by 35.9 and 27.6 s/pax in §3B. Protect it too.

### Three claims to revise before a manuscript reaches review

1. **The incremental rule appears predictable.** The current [A3 executor](https://github.com/erzhu419/H2Oplus/blob/86e723fccd2633341f733d81ce26f04b1a773cf8/bus_h2o/route_a/pilot_1a_runner.py#L115-L140) returns $\max\{b,F(\ell,j,k)\}$. The fitted floor has no day-specific sensor input. Its executor still responds to headways. A2 also truly reads current load and neighbor presence. What is weakened is the attribution of its advantage to that extra sensing. Write “a static overlay reproduced most of the improvement given common live headway feedback.” A wholly open-loop test would remove $b$ too. A poor imitation table is a weak baseline. The schedule replay may have worked exactly as specified.
2. **The evidence varies by regime.** From §4B, $(Y_b-Y_F)/(Y_b-Y_{A2})$ is about 80.4%, 96.3% and 100.3% at 0.75, 1.00 and 1.25. Nominal completion is 97.504% versus 97.511%. At 1.25, +450 actually loses to A2 by 5.02 s/pax and +600 wins by 25.51. On the one early high-load pulse, the fitted floor itself worsens the interior by 1.3 s relative to A1. A2 worsens it by 3.1 s on the nominal early pulse. Uniform shifts can win on total cost while hurting an interior cohort. That result does not exclude a line-specific timetable or even prove the total ranking would reverse with continuation.
3. **Serial exchange is a major mechanism. Fidelity remains unresolved.** In the [1B diagnostics](https://github.com/erzhu419/H2Oplus/blob/86e723fccd2633341f733d81ce26f04b1a773cf8/bus_h2o/route_a_sim/diagnostics/pilot_1b_fidelity_report.md#L36-L134) one of five available nonzero legacy mean effects has the wrong sign. All five signs agree after alignment. Two aligned point errors lie within 5 s/pax. **Zero of five** joint 90% interval checks pass. The Beta change of −124.30 is the incremental fast-model contrast after shared boarding and clock changes. Aligned Beta still differs by −23.82 s/pax at high demand. The historical references are SUMO 1.27.1, while the new block is 1.25.0. Random actions tied to event order can change their recipient between variants. For a tighter causal ablation assign random draws by trip, stop and visit independent of event order.

### Decision-relevant transfer is weaker than absolute scores suggest

Let $I=(Y_5-Y_4)-(Y_2-Y_1)$. A negative value means that the operating delay strengthens the incremental rule. The [five-seed fast counterpart](https://github.com/erzhu419/H2Oplus/blob/86e723fccd2633341f733d81ce26f04b1a773cf8/bus_h2o/route_a_sim/diagnostics/pilot_1a_fast_summary.json) and SUMO yield the following.

| Cost contrast, s/pax | Fast 1.00 | SUMO 1.00 | Fast 1.25 | SUMO 1.25 |
|---|---:|---:|---:|---:|
| A2 − A1 | −102.72 | −62.03 | −172.14 | −152.76 |
| A3 original − A2 early | +6.04 | +20.71 | **−20.85** | **+32.76** |
| Interaction $I$ | **+24.05** | **−50.66** | +31.52 | +34.59 |

The eight-arm order coincides only at nominal demand. All five fast seeds favor A3 over early-only at high demand, and all five nominal interactions are positive. The nominal interaction discrepancy is 74.70 s/pax, over seven times the advancement margin. Different tapes, population realizations and one SUMO block prevent attributing this solely to simulator bias. Recheck paired effects on common inputs. A fitted model can reproduce absolute levels and still choose the wrong policy.

## 2. Repair passenger service before choosing the champion

**Adopt option (ii) on both networks.** Keep the original Changsha setup frozen for historical comparisons including the sibling tdag059. Also port its algorithm to the common corrected environment. Explain configuration differences and never pool historical and repaired scores.

### Why correct ID totals are insufficient

The [bridge](https://github.com/erzhu419/H2Oplus/blob/86e723fccd2633341f733d81ce26f04b1a773cf8/bus_h2o/sumo_env/rl_bridge.py#L1366-L1390) uses a predicted ready time. It protects the stop then [rewrites remaining duration](https://github.com/erzhu419/H2Oplus/blob/86e723fccd2633341f733d81ce26f04b1a773cf8/bus_h2o/sumo_env/rl_bridge.py#L1049-L1059), including zero for a zero command, with a [separate isolated-bus release](https://github.com/erzhu419/H2Oplus/blob/86e723fccd2633341f733d81ce26f04b1a773cf8/bus_h2o/sumo_env/rl_bridge.py#L1442-L1451). The [legacy bookkeeping](https://github.com/erzhu419/H2Oplus/blob/86e723fccd2633341f733d81ce26f04b1a773cf8/bus_h2o/sumo_env/rl_bridge.py#L678-L732) can record alighting on arrival. The physical miss check at departure is a stronger signal. [Engine arrival](https://github.com/erzhu419/H2Oplus/blob/86e723fccd2633341f733d81ce26f04b1a773cf8/bus_h2o/sumo_env/rl_bridge.py#L1165-L1188) closes the person without proving exit location.

In [SUMO 1.25.0](https://github.com/eclipse-sumo/sumo/blob/v1_25_0/src/microsim/devices/MSDevice_Transportable.cpp#L174-L208) alighting uses the next-person boarding clock and can extend a stop for started work. Service times depend on vehicle and passenger configuration. At [vehicle removal](https://github.com/eclipse-sumo/sumo/blob/v1_25_0/src/microsim/devices/MSDevice_Transportable.cpp#L261-L277) a rider can be teleported to the intended edge, with the journey advanced. The [launcher](https://github.com/erzhu419/H2Oplus/blob/86e723fccd2633341f733d81ce26f04b1a773cf8/bus_h2o/sumo_env/rl_bridge.py#L336-L346) suppresses warnings and discards logs. Enable them. The [fast bus](https://github.com/erzhu419/H2Oplus/blob/86e723fccd2633341f733d81ce26f04b1a773cf8/bus_h2o/sim_core/bus.py#L287-L325) unloads remaining riders at retirement and [journey logic](https://github.com/erzhu419/H2Oplus/blob/86e723fccd2633341f733d81ce26f04b1a773cf8/bus_h2o/sim_core/sim.py#L1409-L1433) can close a journey or create its next leg. All these mechanisms allow perfect ID balance with physically incorrect journeys. They do not identify how many actual episodes contain teleports. Treat the shared clock, configured rate and premature release as a joint hypothesis. Avoid asserting a universal door ordering for every vehicle and tick.

Let $M$ count distinct missed riders, $C$ engine completers and $U=N-C$. For $E$ the count in both sets,

$$
\max(0,M-U)\le E\le \min(M,C).
$$

This follows because at most $U$ flagged riders can be unfinished. At nominal 24k the lower bounds are **174 under A0, 140 under A1 and 241 under A2**. A2's net completion improvement is 71. The 683 and 1,260 are A0 event counts, corresponding to 678 and 1,253 distinct riders. Even observing identical event counts across policies would not establish identical affected riders, severity, transfer effects or durations.

As a diagnostic only, count engine completions without any miss. Applying the intersection bounds to $(C_2-E_2)-(C_1-E_1)$ yields **[−2.805,+2.878] pp** at nominal and **[−5.389,+7.214] pp** at high load. These are combinatorial ranges for a proxy. They are neither confidence intervals nor effects of changing the door protocol. A missed exit followed by valid recovery requires scoring the actual recovery.

**Zero new episodes first.** Use [the stored snapshot fields](https://github.com/erzhu419/H2Oplus/blob/86e723fccd2633341f733d81ce26f04b1a773cf8/bus_h2o/route_a/baseline_contract.py#L240-L261). Cross-tabulate $(C_1,C_2,M_1,M_2)$ by ID and sum paired cost differences over each of the 16 cells, including transfer status and intended stop when available. Publish both the intersection and the union of miss histories. Never drop flagged people from the causal denominator. The companion program implements this optional cross-tab. Engine stop output supplies visit-level counts and person trip information supplies stage traces. Add an independent per-ID boarding, physical exit, edge, stop, next-leg and teleport ledger. Compare [stop output](https://sumo.dlr.de/docs/Simulation/Output/StopOutput.html) and [trip information](https://sumo.dlr.de/docs/Simulation/Output/TripInfo.html) against this ledger.

### A testable decision epoch

At arrival $t_0$ freeze the due exit set $D_v$ from actual ride legs and the eligible waiting set $Q_v$ at a documented cutoff. Resolve shared-service eligibility by FIFO and first feasible boarding, removing passengers already taken by another vehicle. Record eligible denials at capacity. Define $t_m$ as the first service-ready tick satisfying the minimum mechanical dwell, no pending due exits, mandatory eligible boarding resolved, and no protected service in progress. Freeze the mandatory queue so arrivals cannot extend the requirement indefinitely. Test the interaction with native SUMO boarding. If it cannot enforce the cutoff, control eligibility explicitly or describe and bound the actual rule. Never quietly release on a timeout.

Issue the action at $t_m$ after refreshing the observation. Under open doors allow arrivals through the specified discretionary cutoff, finish initiated exchanges, and distinguish door closure from blocked movement. For a realized hold request $a$ require

$$
t_{\rm move}\ge t_{\rm close}\ge \max\{t_m+a,\ t_{\rm last\ accepted\ exchange\ ends}\}.
$$

Log base, commanded, quantized, exchange overrun and blocked time separately. Confirm 0/1/2/5/15/30/60 s in empty visits, simultaneous exits and boarding, full buses, late arrivals, transfers, blocked berths, isolated stops and terminals. Test raw native service without an early duration reset. Use $4+2.5(B+A)$ as a predictive initialization or sensitivity. It cannot guarantee a valid release under step rounding, dynamic boarding and partial service already performed. Do not retrospectively compute the action epoch from eventual boardings.

**Gate.** Zero unexplained due riders carried past their stops, wrong-destination teleports, discontinuous transfers, duplicated riders and missing mandatory visits. Every forced ending is an explicit failure, never successful arrival. If the physical trace cannot be verified, withhold the completion claim.

**Cheapest policy diagnostic.** Preserve the legacy schedule, horizon, capacity and tapes. On 9101 run only corrected A1 and A2 at 1.00 and 1.25, four episodes. Add A0 at both loads for two useful sentinel episodes. Compare

$$
D_{\rm service}(d)=[Y_{A2}-Y_{A1}]_{\rm corrected,d}
                 -[Y_{A2}-Y_{A1}]_{\rm old,d}.
$$

A positive difference means the inherited regime overstated the benefit on that tape. This is a total protocol interaction including changed decision times, loads and future traffic. It is not a mediation fraction. Rebuild the aligned model and all new fitted decisions on the corrected protocol.

## 3. Path A. Separate timing, additional information and the algorithm

### Define continued operations before looking at new gains

Freeze a core cohort $\mathcal P$ by demand manifest and original entry time, before applying a shock or policy. Use the same passenger IDs, OD and route eligibility in every paired comparison. Keep original entry bands as primary and show shifted-entry bands as a check. Preserve the 389 core slots. Define a separately versioned background cohort and fixed tail slots, including transfers, seats and traffic. Create the tail **before reset** so launches, missing followers, final-trip flags, plan priors, target gaps, through services and reserve needs are all defined correctly. The prior must have explicit support for the extended clock. A gap in the prior cannot silently become zero.

A concrete starting design appends two service hours at the final published frequencies, with a frozen post-window demand profile, then a predeclared drain period for the core and background riders. Check on training days that the tail covers the longest transfer chains and the stressed spillover. Double the tail once as sensitivity. Fix the length before comparison. Enforce minimum gaps into the common tail by tapering core shifts near its boundary. All arms use the same continuation dispatch and control law, for example $h_H$ after the intervention window, including for displaced core vehicles still in service. Preserve the actual physical state. No resets, free rescue trips, policy-specific extensions or removing background demand solely to make queues clear.

The [existing check](https://github.com/erzhu419/H2Oplus/blob/86e723fccd2633341f733d81ce26f04b1a773cf8/bus_h2o/route_a/pilot_1a_runner.py#L161-L173) requires exactly 389 completed trips at snapshots from 24k. Replace it with time-appropriate checks of core and continuation manifests plus full final conservation. Audit if new operations spill over. A hard stop with unresolved riders calls for explicit failure or a precommitted residual cost model and sensitivity. Excluding them rewards the policy that strands them.

For the primary continued-service cost at common end $T_f$ use

$$
Y^\circ=\frac1{N_{\mathcal P}}\left[
 \int_0^{T_f}\{2Q_{\mathcal P}(t)+L_{\mathcal P}(t)+w_{\rm walk}W_{\mathcal P}^{\rm walk}(t)\}\,dt
 +\sum_{i\in\mathcal P\ {\rm unresolved}}p_i(T_f)\right].
$$

Here $Q,L,W^{\rm walk}$ count waiting, onboard and walking passengers, respectively. Keep $w_{\rm walk}=0$ as a bridge to the original criterion, report elapsed journey time and a prespecified positive walking weight when transfer routes vary. Prefer full valid clearance, so $p_i$ is unnecessary. Count every stage, including other active. Report the same welfare for the background cohort, the combined population, exogenous entry bands, tail waiting, denied boarding and transfer failures. Require no material harm to background or interior users. Predeclare any additional veto as an amendment.

Define $R_{\rm phys}(T_d)$ from physically valid completions by an exogenous deadline, e.g. 24k for comparability. Also report a rider-relative reliability outcome $P(T_i^{\rm valid}-t_i^{\rm entry}\le \tau_{\rm OD})$ with thresholds frozen on training data. A fixed 24k deadline may saturate under continuation. If so, retain it and designate a useful, independently chosen service deadline before new tests. Full clearance is a validity check. It destroys variation in terminal unfinished counts. A genuinely last-service problem deserves its own finite-service experiment.

The effect of the boundary is itself testable. On matched fast runs cross corrected finite versus continued service with A1, A2, the fitted floor and +600. For comparator $r$, report $[Y_p-Y_r]_{\rm finite}-[Y_p-Y_r]_{\rm continued}$ by band. This estimates sensitivity to the whole operating regime, including changed final-trip information. To separate rescue after cutoff, also run a diagnostic replay identical through a fixed cutoff followed by a common dispatch policy. That replay must hide newly appended service from both pre-cutoff controllers. Keep it separate from the operational benchmark.

### Make the planned comparator difficult to beat

The current [depot code](https://github.com/erzhu419/H2Oplus/blob/86e723fccd2633341f733d81ce26f04b1a773cf8/bus_h2o/route_a/depot_shift.py#L126-L138) delays operations and preserves published headway targets. A redesigned timetable changes targets consistently. Name both. Keep $s_0$, a delayed-operation sentinel and an optimized published $s^*$. Restrict $s^*$ to an implementable, train-only family, for instance line-direction offsets at 3–4 time knots with interpolation, fixed endpoint slots, minimum/maximum gaps, valid blocks and a common fleet. Include the uniform shifts and a simple frequency-group model where feasible. A heterogeneous hold rule must face heterogeneous plan options.

Under the corrected protocol refit $F_s$ for **each** plan on disjoint training blocks. First reproduce the nominal vote. State how missing opportunities, nondecisions and ties enter the denominator. Freeze the stable trip ID mapping, counts of actual overrides $F_s>b$, effective added seconds, visit eligibility and cell support. Distinguish a 60 s command that $b$ already issues from an incremental override. The [pinned fitter](https://github.com/erzhu419/H2Oplus/blob/86e723fccd2633341f733d81ce26f04b1a773cf8/bus_h2o/route_a/fixed_table.py#L162-L219) includes schedule replay and a log path that checks nominal manifests. The [cached lookup](https://github.com/erzhu419/H2Oplus/blob/86e723fccd2633341f733d81ce26f04b1a773cf8/bus_h2o/route_a/fixed_table.py#L20-L42) uses a single path. Pass an immutable table object per run keyed by payload, service and plan. Pin the specific 1,186-cell artifact, five training manifest hashes, fast fitting adapter, §4B–C shock transform and per-seed output. I could verify the older artifact and eight-arm counterpart at this SHA, but could not reproduce those additional runs from the pinned materials.

An imitation floor targets A2 actions. Welfare optimization is a separate test. Also optimize a low-dimensional fixed overlay $f$ with the same actuator and planning constraints. Let $J(s,p)$ denote mean $Y^\circ$ under frozen demand and shock weights with fixed resource and passenger constraints. Select

$$
(s^*,f^*)\in\arg\min_{s\in\mathcal S,\,f\in\mathcal F_s}
  \widehat J_{\rm train}(s, \max(b_s,f)),
$$

with the zero floor and the vote included. Validate on separate development days. No per-test-day refits, scenario labels or ex post best arm. Use a single robust plan across latent demand regimes unless a predispatch forecast is actually supplied equally to all arms. Denote the selected planned controller by $P_s$ and retain the vote $F_s$ as a named comparator if they differ. Report $s_0$ and $s^*$ crossings for all fast arms. A human shift fitted after observing the test shock is an oracle.

### Three different quantities need three comparisons

For each plan use restricted information $Z$ comprising published schedule and trip/stop variables, raw $b$, common clock and required feasibility information. Let $X$ be additional causal live observations. Train $L_0(Z)$ and $L(Z,X)$ with the same capacity, search budget, working prior and feasible set. Retrain the restricted twin. Merely masking inputs at inference can break a fitted model. If the common feasibility filter reads live resources, describe all gains as incremental to that filter.

$$
\begin{aligned}
G_{\rm plan}&=J(s_0,b_0)-J(s^*,b_*),\\
G_{\rm overlay}(s)&=J(s,b_s)-J(s,P_s),\\
G_{\rm live}(s)&=J(s,L_0)-J(s,L),\\
G_{\rm net}(s)&=J(s,P_s)-J(s,L),\\
G_{\rm learn}(s)&=J(s,\mathrm{MPC})-J(s,\mathrm{RL}).
\end{aligned}
$$

The decomposition of baseline-to-live improvement is $G_{\rm plan}+G_{\rm overlay}(s^*)+G_{\rm net}(s^*)$. $G_{\rm live}$ identifies the contrast of two fitted information sets within one algorithm family. It can differ from $G_{\rm net}$ in either direction. $G_{\rm live}(s^*)-G_{\rm live}(s_0)$ tests planning substitution. An MPC advantage establishes an opportunity for control. For an RL superiority claim against MPC by 10 s/pax, if MPC already beats $P_s$ by $g>0$, RL must beat $P_s$ by **at least $g+10$** on the same weighted population. A low-latency imitation result is a different paper.

### Shock design and a useful ceiling

For one pulse, select an OD-time subset by stable IDs before drawing the day, e.g. a 10-minute band centered at 7,200 s. Move those arrivals by −600, 0, +600 s, preserving counts, OD, within-pulse spacing and full cohort membership. Choose an interior band that will not clip. Ensure exact common prefixes until the first possible changed arrival. Independently perturb one approach for 15 minutes, e.g. a 30% speed cap reduction beginning at 8,400 s. Calibrate the realized delay under congestion and use a second location or onset in validation. Keep signs, affected locations and onset labels hidden. Condition forecasts on observed arrivals and traversals with published sensor latency. Do not feed a future speed trajectory, future incident end, exact queue from unsensed stops or demand scale to any controller. Test an onset and release with identical pre-disruption actions for each policy. Freeze streams by passenger, link, trip, visit and innovation type. A shock is a stress scenario until its actual frequency is defended.

Using only the rounded §4C data and equal ±600 probabilities at 1.00×, A2−F is +15.0 in the early case and −34.9 in the late case. The mean effects versus A1 are −95.8 for A2, −85.85 for F and −103.3 for perfect whole-day switching. Thus

$$
\min_{p\in\{A2,F\}} E Y_p - E\min_{p\in\{A2,F\}}Y_p
 = 7.5\ \mathrm{s/pax}.
$$

At 1.25× the same quantity is zero because F wins both. These are in-sample clairvoyant ceilings for **choosing one of two policies once** on that seed. They do not bound per-stop control, a new policy, or population performance. A 49.9 s interaction does not by itself promise 10 s of available information value.

## 4. The cheapest control screen that can change the decision

### Value of additional information

Choose reachable decision prefixes under $P_s$. Sample a prespecified mix of early-stop timing opportunities, shared-stop capacity conflicts and ordinary visits. Reweight to the declared population of prefixes. Fork feasible actions $a$ using matched exogenous innovations and the same frozen continuation $\pi$ after the intervention. Keep the future hidden from policies. With a common reference action $r=P_s(Z)$ let $D_a=C^{a\to\pi}-C^{r\to\pi}$ include all downstream passengers, spillovers and priced resources on the same tape. Hard constraints apply to both. Define

$$
\mathcal V=
 E\min_a E[D_a\mid Z] - E\min_a E[D_a\mid Z,X]\ \ge 0 .
$$

The result follows from conditional Jensen because the pointwise minimum is concave. Give both information sets the same feasible action menu, conditioning on it or applying the same operational projection. In the binary case include $D_r=0$. Positive value requires genuine conditional changes in the optimal action with no single common minimizer across the relevant $X$ values. Variance of individual outcomes alone is insufficient.

For a concrete first pass, sample 12 independent fast day blocks, four prefixes per block, and compare release, the reference and a 60 s alternative wherever distinct. Add a joint probe for one early-stop pair or two interacting vehicles per block. A paired vector must be a predeclared causal rule for the second trigger and define what happens if that trigger never occurs. Cross-fit by **entire day block**, keeping all shock siblings together. On each held-out paired continuation estimate

$$
\widehat V_{\rm fitted} =
 \frac{\sum_i w_i[D_{i,\widehat a_0(Z_i)}-D_{i,\widehat a_1(Z_i,X_i)}]}
 {\sum_i w_i}.
$$

Fit the two decision maps without those blocks. This signed estimate can be negative and is a comparison of fitted choices. Inserting the realized minimum is clairvoyant. Never multiply a single-decision value by 13,686. With multiple changes, later states and opportunities change. Price one joint intervention as a unit and evaluate full policies from reset. A weak local probe with a strong joint or full-policy result warrants a coordination study. A weak local result alone cannot rule one out.

The [current fast adapter](https://github.com/erzhu419/H2Oplus/blob/86e723fccd2633341f733d81ce26f04b1a773cf8/bus_h2o/envs/all_lines_sim_env.py#L217-L223) explicitly rejects snapshot reset. Start with deterministic prefix replay or implement full snapshot, pending events, person legs, RNG and resource restoration. For a no-op fork require identical subsequent keyed events, feasible actions, stage histories and final ledgers. Separate counterfactual suffix cost from the 24 training episodes. Never use a future from the actual test tape as a forecast inside MPC.

### A low-dimensional causal opponent

Use the fixed policy $r=P_s$ as a warm start. Let $C_v$ be capacity, $n_v$ passengers onboard, $A^-_{j,300}$ eligible observed arrivals in the last five minutes and $\Lambda^-_{j,300}$ the frozen historical expected count. Let $\widehat h^{\rm next}$ be a causal ETA gap to the next substitutable service with usable capacity at a prespecified downstream stop, relative to the current bus. An explicit three-feature residual is

$$
x_1=1-n_v/C_v,\quad
x_2=\frac{A^-_{j,300}-\Lambda^-_{j,300}}{\sqrt{1+\Lambda^-_{j,300}}},\quad
x_3=\operatorname{clip}\left(\frac{\widehat h^{\rm next}-h^{\rm plan}}{\max(1,h^{\rm plan})},-2,2\right).
$$

$$
a_{\rm lin}=\Pi_{\mathcal A_{\rm safe}}\left(r+\alpha^\top\phi(Z)+\beta^\top x\right).
$$

$\phi$ can be an intercept and the planned floor indicator. Coefficients are seconds, output projects to the common feasible grid and ties prefer $r$. Let the residual remove a scheduled hold as well as add one. Fit a regularized low-dimensional search on training days, then refit with $\beta=0$. A real-time passenger count requires a sensor. If unobserved arrivals are unavailable, freeze an explicitly weaker boarding-innovation proxy and label its capacity censoring. For missing next service use a frozen schedule fallback. Run a day-shuffled innovation placebo matched by service phase, retaining real safety and headway inputs. Single-feature ablations separate load gating from forecast value.

### Rolling-horizon passenger-time MPC

At an event create a causal forecast ensemble conditional on the allowed history. Represent the current bus, its follower and any competing service in a shared queue. Simulate other operations under a common fallback. Extend through several interacting decision opportunities and at least the next meaningful downstream conflict. For total passenger-second stage rate $q$ and remaining-horizon cost $\Phi$, solve

$$
\min_{\nu\in\mathcal U_{\rm causal}}\frac1M
\sum_{m=1}^{M}
\left[
\int_t^{t+H_p} q^{m,\nu}(v)\,dv+
 \Phi(X^{m,\nu}_{t+H_p})+
 3600\left(p_B\Delta B^{m,\nu}+p_K\Delta K^{m,\nu}\right)
\right]
$$

subject to vehicle blocks, passenger service and common budget constraints. Use raw passenger-seconds and convert prices once. Include forecast deadline penalties or corresponding constraint multipliers in $\Phi$ and charge cost already crossing a deadline exactly once. Approximate $\Phi$ with a common baseline rollout or a training-only residual value for queue clearance, stranded transfers, carried loads and future dispatch commitments. A short horizon with no terminal value can export waiting and duty violations.

A concrete cheap starting point is 900 s, beam 8, eight forecast scenarios, at least two optimized interacting actions where available, and the same grid as the learner. A simple feasible nonanticipative search uses one common action template across scenarios indexed by designated trip/stop triggers. Optimize a common first action, execute only that action, observe and replan. Do not average scenario-by-scenario optimal futures that know the hidden shock. If using a tree, enforce equal actions on indistinguishable histories. For $L_0$ filter both the initialization and forecast update to $Z$ and estimate missing conditions from training. Feeding exact hidden simulator state to the restricted optimizer through a rollout is leakage.

Audit a fixed stratified sample with 1,800 s and beam 16, varying one parameter at a time, then both. Compare realized paired regret of different first actions, scenario count stability, fraction with two actual decision stages, constraint errors, p50/p95/p99 latency, fallback frequency and full-day cost. A proposed tolerance is 2 s/pax change in mean full-policy cost with no feasibility or gate change. If unstable retain the stronger setting. Model the actual decision deadline and use the same feasible fallback on timeout. Compare both uncapped performance and deployable compute.

### A sequential SUMO budget

Freeze after the fast screen. Let $L$ be the one preselected live champion among the linear rule and MPC. $L_0$ is its refitted twin. Pick the champion on training/validation data only. $P$ is the best locked planned overlay. Use the same $s^*$ in each comparison. If the vote and $P$ differ, include the vote as a separate named arm before claiming superiority to it. Avoid a repeated arm if hashes and execution coincide.

| Wave | New episodes | Exact cells and decision |
|---|---:|---|
| Reconciliation | 0 | CSV and optional joint ID audit. Freeze corrected service, plan and tape manifests. Pass fixtures first. |
| Door sensitivity | 4 | 9101, two demands, corrected A1/A2, old finite operation. Add 2 for A0 if needed. No testing inference from this block. |
| Historical bridge, optional | 2 or 5 | Only if preserving the old F claim. Add the exact original fitted vote on 9101 at both loads. To include 0.75 also run A1, A2 and F at that load. Do not compare a new-service F to old A2. |
| Fast decision gate | 0 SUMO | Corrected service, finite and continued panels, both plans, three demands, no shock, ±600 and speed shock. Test baseline, A2, vote, $P$, linear and MPC with restricted twins. Gate before expanding. |
| First live screen | **6** | 9102/9202 at 1.00×, both pulse signs, $P,L_0,L$. Maximum information about the observed reversal. Add 2 if the other live algorithm is required immediately, and 2 if the vote is distinct and needed immediately. |
| Matched controls and transport | **9** | Same block and three arms. Nominal no shock plus high demand with and without the speed shock. The matched controls isolate shock interaction within each load. |
| Repeat | **15** | Repeat the same five scenarios on 9103/9203 with all three frozen arms. Change nothing after inspecting 9102. |
| Optional plan crossover | **4 per block** | Repeat the two pulse cells with $L_0,L$ on $s_0$ for the planning interaction, fitting twins per plan on training inputs only. Add $P$ for 2 more if a net plan comparison is required. |

**Budget interpretation.** Four corrected episodes plus six stressed episodes buy the first two decisions, with a stop between them. Two blocks of the pared-down three-arm experiment cost 30 operational episodes after the service check. A fourth arm across the same two blocks adds 10. For a direct linear and MPC comparison use $P,L_0,L$ and the other live method. Its own information effect would require its own restricted twin. Each added scenario costs one run per distinct arm and block. Before any broad claim add 0.75, cross demand and disruption type and include both named historical challengers under corrected service. A 1.00 pulse versus 1.25 speed comparison cannot identify a main effect of disruption type.

**What this buys.** A six-run wave can show a broken assumption, a missing action response or a transfer sign conflict. It cannot prove a 10 s population advantage. Do not stop for lack of pulse value if only the independent speed or coupled probe showed credible headroom. In that case prospectively run the high-load no-shock and speed pair first at the same price. If only one method or shock is chosen after seeing development outcomes, all such results remain developmental. Use fresh development blocks for any revision that needs an independent screen. Keep confirmation blocks sealed.

## 5. Fleet and service hours must enter the decision

The [resource ledger](https://github.com/erzhu419/H2Oplus/blob/86e723fccd2633341f733d81ce26f04b1a773cf8/bus_h2o/route_a/baseline_contract.py#L183-L201) integrates active trip count and its peak. The [reuse pool](https://github.com/erzhu419/H2Oplus/blob/86e723fccd2633341f733d81ce26f04b1a773cf8/bus_h2o/sumo_env/rl_bridge.py#L1699-L1745) can allocate another vehicle. A trip concurrent with four more trips at a peak does not prove the scheduled fleet must increase by four. Idle vehicles, recovery, turnbacks, deadhead and line compatibility matter. Conversely an unchanged peak can hide infeasible reuse.

**First pass.** Store every trip's actual start and finish time, terminals and vehicle eligibility. For fixed realized intervals construct an acyclic connection graph $i\to j$ if the vehicle is compatible and

$$
e_i+\tau^{\rm deadhead}_{ij}+\tau^{\rm recovery}_{ij}\le d_j.
$$

Without further depot or labor constraints, the minimum fleet for these fixed intervals is $n_{\rm trips}-|\mathcal M_{\max}|$, where $\mathcal M_{\max}$ is a maximum matching from the left to right copies of the trips. Matched links concatenate trips into disjoint vehicle paths. Each link saves one vehicle and acyclicity precludes a free cycle. This is a retrospective lower bound for a controller subject to additional restrictions or nonanticipation. The snapshot omits actual completion times although the bridge tracks them. Persist those timestamps. Do not infer fleet from passenger outcomes.

**Primary result.** Use a published blocking plan or a frozen causal dispatcher, fixed vehicle inventory $K_0$ including reserves, and a common duty budget $B_0$ including tail, deadhead and paid recovery under a stated definition. If those data are unavailable, present a declared stylized fleet and separately label the current active-hour sensitivity. Derive budgets on corrected training operations, never from the realized future A1 in an evaluation day. No automatic creation. Identical rules for delay propagation, emergency reserves, cancellations, and charging service failures. Required passenger exchange cannot be shortened to meet a cap.

For a proposed action define unspent per-trip discretionary seconds $r_i$, a conservative upper forecast of the present block's ready time $\bar e_i(a)$ and remaining duty need $\bar B_{\rm rem}(x,a)$. A screening mask is

$$
\mathcal A_{\rm safe}(x)=
\{a\in\mathcal A:\ a\le r_i,\quad
 \bar e_i(a)+\tau_{ij}\le d_j \ \text{for the assigned next trip},\quad
 B_{\rm used}+\bar B_{\rm rem}(x,a)\le B_0,\quad
 \text{inventory and reserve plan feasible}\}.
$$

Drop the successor test only for a genuinely last block duty. Account for alternative feasible dispatches if allowed. Forecast quantiles support a chance-constrained approach with residual violation risk. A hard cap requires bounded disturbances and a feasible continuation or explicit real-time resource enforcement. If even release fails, log the exogenous infeasibility and execute the declared rescue rule. Report the frequency, impacts and extra resources. Audit projection rates by arm. A 60/120/180 s per-trip hold budget is a useful sensitivity but cannot ensure any of the above. Keep it common. If a shield clips $b$, report the feasible baseline $b^\circ$ separately from raw $b$.

**Secondary result.** Refit feasible policies along a small preregistered frontier, e.g. the training reference budget, +3%, +6% hours and 0, 2, 4 additional vehicles where feasible. Compare at each same budget. For prices in generalized passenger-hours per duty hour and per committed vehicle for the service period, use

$$
J_p=E\!\left[Y^\circ+\frac{3600}{N_{\mathcal P}}(p_B B+p_K K)\right].
$$

If scoring core riders alone, guard externalized background cost. For system welfare use the full denominator throughout. Apply the same per-day normalization to the objective and contrasts. Avoid double-charging resources already in the hour rate. Separate fixed fleet purchase from deployment and peak active capacity. If actual currency is available, convert with a stated value of generalized passenger time. Do not choose a price to rescue a losing model.

Using *only* the old active-hour and peak proxies, A2 breaks even against A1 when

$$
18.0192p_B+4p_K=259.815\quad(1.00),\qquad
14.2272p_B+4p_K=795.227\quad(1.25).
$$

Below each line the corresponding observed old welfare gain exceeds the proxy charge. At $p_K=0$, the breakpoints are about 14.42 and 55.90 generalized passenger-hours per active bus-hour. These trade-offs are descriptive. Prices need independent justification. Extra bus-hours may be worth buying. Efficiency at a common fleet must be demonstrated separately.

## 6. Pilot 1C. Build the measurement system now and gate optimization

### Interfaces that can proceed immediately

- Explicitly version corrected doors and continued operations beyond the existing alignment flag. Require the frozen physical-stop prior used by [PilotEnv](https://github.com/erzhu419/H2Oplus/blob/86e723fccd2633341f733d81ce26f04b1a773cf8/bus_h2o/route_a_sim/pilot_1a_fast_counterpart.py#L37-L41). The [generic environment](https://github.com/erzhu419/H2Oplus/blob/86e723fccd2633341f733d81ce26f04b1a773cf8/bus_h2o/envs/all_lines_sim_env.py#L86-L100) allows a different fallback. Fail on unregistered missing bins. Authored zeros are distinct.
- Replace the [numeric line ID and rank-dependent slots](https://github.com/erzhu419/H2Oplus/blob/86e723fccd2633341f733d81ce26f04b1a773cf8/bus_h2o/mdp_contract_v7.py#L68-L102) with shared embeddings of relative positions, capacities, gaps, observed loads, recent demand and incident innovations, remaining scheduled service and block slack. Aggregate compatible service and transfer neighbors as a set. Expose exact uncompressed $b$ and common mask separately. Apply line renaming, tie-permutation, stage reconciliation and prefix-invariance tests. A canonical order can still encode identity. Deployable inputs exclude latent demand, realized horizon denominator, unseen future and simulator seeds.
- Include exact timestamp, successor observation and successor anchor, trip/stop identity for logging, feasible menu, commanded and executed tick, stage increments, duty state, policy version, behavior probability and explicit terminal flag in each transition. Split intervals at deadline events. Never lose cost after the last decision or before the first. For simultaneous decisions define joint feasibility or a common declared sequential allocation.
- Reuse the 210 sidecar episodes only for auxiliary representation sensitivity with an identical no-warm-start control. The reported $P(|a-b|\le5\mid b=60)$ is 6.31%, and long commands are 0.67% overall. Quarantine the 30 invalid episodes. No imitation of proposed residuals or transport of old return targets through a service change. If the paper retains a hybrid-data claim, show incremental benefit under a fixed simulator budget and collect corrected-runtime examples near the decisions that matter. A sensor-clean archive can still have the wrong transition kernel. Do not use a density ratio to repair forced exits.

### Exact targets for a testable architecture

Use cost minimization. Keep the proposed full-range grid, add the feasible planned action and deduplicate after projection and actuator quantization.

$$
\mathcal A=\mathrm{unique}_{\rm tick}\,\Pi_{\rm feasible}
  \{b,0,30,60,[b\pm5]_0^{60},[b\pm15]_0^{60},P_s\}.
$$

If $P_s$ is a binary floor it is already represented. Project both sides consistently and verify effective 0/1 s separation. Use $r=b^\circ$ for the literal roadmap experiment and $r=P_s^\circ$ for an explicitly labelled strong-initialization sensitivity. A baseline-anchored parameterization is

$$
Q^j_\theta(x,a)=B^j_\theta(x)+d^j_\theta(x,a)-d^j_\theta(x,r),\quad D^j_\theta(x,r)=0.
$$

Initialize the action-dependent output at zero. Break ties at $r$. Confirm exact deterministic baseline reproduction. A zero residual and greedy tie-breaking generate no action coverage. Use stratified feasible deviations or a frozen exploratory policy with logged positive probability and a separate deterministic evaluation. Count every continuation call.

For stage cost in undiscounted seconds per passenger, use $c^Y_k=N^{-1}\int_{t_k}^{t_{k+1}}q(t)dt$ with any terminal residual charged once. If scaling by $S$, scale prices and duals in the same units and invert for reporting. Let $U(t)$ count entered but physically unfinished core journeys. For $T_d$ after all core entries define

$$
c^u_k=\frac{U(t_{k+1}\wedge T_d)-U(t_k\wedge T_d)}{N},\quad
c^B_k=\frac1{3600}\int_{t_k}^{t_{k+1}}n_{\rm duty}(t)\,dt,\quad
c^P_k=P(t_{k+1})-P(t_k).
$$

$P$ is the running maximum of concurrency and includes every within-interval peak. If pricing true fleet use instead, charge newly committed inventory once. Include initial constants in total accounting and terminal costs after the last decision. $c^u$ sums to $U(T_d)/N$ for $U(0)=0$. At universal clearance an unrestricted telescoping count sums to zero for every policy. Track deadlines separately. These signed increments are an accounting identity, not automatically informative credit assignment. For pre-entry conditions define $N$ by the locked manifest, hidden from the actor if it reveals the scenario.

Use $\gamma=1$ and $\lambda_k=\exp[-(t_{k+1}-t_k)/H]$, $H=600$ or $1,800$ s. For frozen $\pi$, terminal flag $z_k$, and each cost head, set

$$
\begin{aligned}
\bar V^\pi_j(x)&=\sum_a\pi(a\mid o)\bar Q_j(x,a),\\
G_{k,\lambda}^j&=c_k^j+(1-z_k)[(1-\lambda_k)\bar V^\pi_j(x_{k+1})+\lambda_kG_{k+1,\lambda}^j],\\
\mathcal L_j&=0.75(Q^j_\theta-\operatorname{sg}G_{k,\lambda}^j)^2+
 0.25(Q^j_\theta-\operatorname{sg}G_{k,\rm MC}^j)^2 .
\end{aligned}
$$

Here $\operatorname{sg}$ stops gradients and the Monte Carlo return runs to the proper endpoint for that head. The trace product decays with elapsed time, including unit weight for zero-duration ties. At the true on-policy value, conditional expectation of the suffix given the next Markov state equals that value, so mixing it with the bootstrap preserves the expectation. That argument needs adequate state or history and on-policy continuations. It does not justify fitting a greedy target to mixed old behavior returns. Fit one frozen policy per iteration, improve, and refresh. Include the active clock, commitments, observed history and outstanding queues in the centralized training state. Project cost differences onto causal observations before minimizing for deployment.

For a constrained improvement step, choose the feasible action minimizing

$$
\widehat D_Y+\mu\widehat D_u+\rho_B\widehat D_B+
 \rho_K\widehat D_K+\kappa\widehat\sigma_D+\eta((a-r)/60)^2 .
$$

Set the reference uncertainty for a difference with itself to zero. Apply prices once in consistent units. Use fixed expected constraints and validation on the matched baseline, for example $\mu\leftarrow[\mu+\alpha(\widehat u_\pi-\widehat u_{\rm ref}-0.001)]_+$ per prespecified training regime. Do not use the true hidden regime to choose an action. Fit a shared deployable policy against stratified training constraints. For constraints against several comparators keep separate multipliers or enforce the tightest completion floor estimated on the training panel. Dual updates do not enforce hard inventory caps.

**Competing architecture.** If global return calibration passes while action rankings fail, fit a central paired-difference critic to $C^{a\to\pi}-C^{r\to\pi}$ on common prefixes and innovations, with one common continuation. Distill conditional expected cost differences to local observations and validate under the resulting policy's own occupancy. This estimates smaller effects directly and has higher simulation cost. Keep branch regression separate from Architecture A if used for training. Compare under matched total simulated time, including replay and branches. A sign error near indifference matters less than an expensive erroneous hold that destroys a later dispatch.

### Requalify the simulator for the decisions it will train

For each predeclared pair $(p,r)$ form a same-block difference of differences

$$
e^Y_b(p,r)=[Y^\circ_{b,p}-Y^\circ_{b,r}]_{\rm fast}
-[Y^\circ_{b,p}-Y^\circ_{b,r}]_{\rm SUMO}.
$$

Define $e^R$ similarly in percentage points. Share the OD manifest, departure tape, operating plan, tail service and incident by construction. Validate travel-time disturbances by realized link-time response. If exact tapes differ, estimate the difference between two independent paired-effect means with the appropriate variance. Seed equality alone does not justify the paired formula. A simple block interval with approximate independent normal day effects is $\bar e\pm t_{0.95,n-1}s_e/\sqrt n$. At one block it is undefined. Freeze the critical set before measuring it. I would include repaired A2 versus A1, the vote versus A2, $L$ versus $L_0$, $L$ versus $P$ and the planning interaction for the primary challenger. The limited first screen only covers a subset. Budget the missing contrasts before a formal exit. Repeat the existing random-action checks as sentinels, without dropping a failing historical gate after seeing results.

### Training release and evaluation

A proposed 24-run design is $3$ demands × $4$ shock conditions (none, early, late, local slowdown) × $2$ independent replicates. Balance speed profiles across cells by rotation independent of day and explorer, log the assignments and hold out independent tapes. This is a fractional pilot. A full crossing of five profiles, three demands, four shocks and two replicates costs 120 episodes before validation. Exploit pairing across methods while keeping training, policy selection, calibration and test blocks separate.

Assess normalized value error and signed action value separately. For example, predeclare start-of-day $\sum|\widehat V-G|/\sum|G|<10\%$ against matched frozen-policy samples, plus time-binned calibration. For action pairs measure balanced sign accuracy ≥70% on independent, decision-relevant probes with a frozen practical dead band, report ambiguous mass, coverage, class prevalence and cost-weighted regret. Define regret as expected cost of the selected action minus the best conditional expected action among the probed feasible alternatives. Use independent continuations to estimate it, and label realized hindsight regret separately. Include false-improvement rates versus doing nothing, projected actions, uncertainty, clustered intervals and full-day outcomes. A calibrated global value can ignore action entirely.

| Decision | Advance | Stop, narrow or diagnose |
|---|---|---|
| Physical validity | Verified exit, transfer, accounting, mandatory service, block, continuation, information and branch invariants | Any failure blocks primary welfare comparisons. Fix the environment. |
| Fast opportunity, proposed development screen | Across at least two disjoint held-out panels, positive matched information value in both, pooled full-policy net gain ≥10 s/pax against the plan, acceptable cost and completion guardrails. To claim 10 from sensing require the same size against the twin. | If neither linear nor stable MPC nor joint probes support the effect, do not commission a generic RL sweep. If signals conflict, diagnose sensor, forecast or projection failure first. |
| SUMO transfer | Same-direction useful effect on independently paired developmental blocks with protected cohorts and resources. Lock response errors for relevant contrasts before expansion. | A sign reversal at consequential magnitude, a disappearing continuation gain, unsupported actuator or unstable MPC is a redesign trigger. A wide interval is unresolved. |
| Formal 1B gate | For critical contrasts declared in advance, the complete 90% error intervals lie within ±5 s/pax and ±0.05 pp, with no robust consequential reversal. | Current evidence fails to establish equivalence. Add paired validation blocks based on a precision calculation. If 9101–9103 cannot supply precision, reserve additional development blocks. Do not repurpose confirmation blocks. |
| Pilot 1C | After required gates, release one 24-episode developer prototype, test calibration and closed-loop outcomes against each named rival, then replicate per roadmap. | Delay any superiority claim until the named comparators share the evaluation contract and budget. |

Use one day as a **stop-loss** for engineering work. The transfer decision requires separate evidence. A useful development screen can motivate further calibration even when formal 1B is unresolved. The [approved roadmap](https://github.com/erzhu419/H2Oplus/blob/86e723fccd2633341f733d81ce26f04b1a773cf8/workflow/ROADMAP.md#L19-L29) and [phase exits](https://github.com/erzhu419/H2Oplus/blob/86e723fccd2633341f733d81ce26f04b1a773cf8/workflow/ROADMAP.md#L74-L81) should remain explicit. If the team wants exploratory policy fitting while equivalence is unresolved, label it as a governance amendment and quarantine the outputs. My recommendation is to spend that compute on paired calibration first.

For each comparator $c$ and independent day block $b$, compute $D_{bc}=\sum_{d,\zeta}w_{d,\zeta}(Y^\circ_{b,d,\zeta,c}-Y^\circ_{b,d,\zeta,L})$ with prespecified weights. Keep a separate unchanged no-shock estimand and a balanced stress panel unless externally justified probabilities exist. Preserve pairings in all resampling. The independent unit is the exogenous day, with all demand variants, shocks, arms and snapshots inside its cluster. Training randomness is an additional source of uncertainty. Never bootstrap people as independent experimental units or count evaluation of three training seeds on one day as three traffic days.

The prospective development gate is pooled gain ≥10 against **each** named comparator, per-demand completion loss ≤0.10 pp with strict nondegradation reported, and ≤5 s/pax harm per demand. A separate interior and background harm cap of 5 is my proposed addition. Show counts and raw cell estimates. For a confirmatory statement of **at least 10**, require a lower one-sided confidence bound above 10, plus analogous completion and harm bounds. For superiority alone the lower bound is zero. Simultaneous bounds across the reported family are a conservative option. For a single conjunction use a prespecified intersection-union test. Do not silently replace the current roadmap's point gate with a significance claim.

For planning, if the anticipated true paired advantage is $g>10$ with block SD $\sigma$, a normal approximation is $n\approx [(z_{1-\alpha}+z_{1-\beta})\sigma/(g-10)]^2$. At $g=15$, $\sigma=15$, one-sided 5% and 80% power, about **56 independent blocks** are required even before additional protection. At 25 blocks the corresponding single-contrast detectable mean is about 17.46. The example assumes a variance for planning purposes. For equivalence the available half-width is the margin minus the absolute expected bias. More samples cannot rescue a persistent bias outside the margin. Plan around the least precise consequential outcome and lock the analysis before opening the designated 9501–9525 series.

## 7. Path B. A separate, testable coordination hypothesis

Build the topology and service tests in parallel. Shift the primary learning claim only if the clean Changsha experiment fails or the scientific contribution becomes coordination. Retain Changsha as an explicit decomposition and transfer study. The original broad Route A criterion would then remain unmet. A synthetic network can also suffer timetable confounding.

A minimal corridor uses two branches, two upstream holding points just before a merge, four shared stops with a capacity-limited berth, then a divergence. Separate captive riders from those who can board either line for the same OD. Include riding passengers who incur the full hold delay. Generate a periodic service with a warm-up, several scored cycles and real following service. Randomize the common time origin, optimize the relative line phase on training days and hold fleet and capacity fixed across controls. Independent interior branch-delay shocks and shared-demand pulses must reach the decision point after being observable with realistic latency.

For consecutive substitutable-service gaps $g_-,g_+$, constant arrival rate $\lambda$, delay $a$ of the middle bus and no overtaking or denials, expected waiting cost changes by

$$
\frac{w_q\lambda}{2}\{(g_-+a)^2+(g_+-a)^2-g_-^2-g_+^2\}
=w_q\lambda[a(g_--g_+)+a^2].
$$

With $n$ riders already onboard, the first-order riding cost is $w_i n a$. In this controlled idealization,

$$
a^*=\Pi_{[0,\min(60,g_+)]}
\left[\frac{g_+-g_-}{2}-\frac{w_i n}{2 w_q\lambda}\right],\qquad\lambda>0.
$$

Use this as an analytic unit test and baseline. Binding capacity, variable dwell, additional downstream passengers and multiple competing stops require a richer model. With $\lambda=0$ and positive through load choose zero. At a well-phased deterministic plan with equal gaps it predicts zero. A delay in the other line can change the sign while the focal line's own headways are unchanged. That is an incisive reason for cross-line information to matter.

Create paired worlds with identical focal observations, capacity, own-line forecast and action feasibility, but a left versus right shift of the competing arrival beyond the merge. Verify with counterfactual rollouts that the preferred action changes. Compare own-line and cross-line versions of the **same** control algorithm. Then remove flexible demand and berth coupling while retaining own-line loads and disturbances. Holding externalities should largely vanish in that negative control, provided there is no remaining traffic coupling. Report the double difference between coupled and uncoupled information gains. A large persistent advantage in the uncoupled case calls for a leakage or residual-coupling audit.

Start at the roadmap center, then test pressure 0.6 and 1.4 at fixed headway and through/local ratio. Reserve corners and the full 27 cells for a passed mechanism. A pressure above one may be structurally overloaded. Report queue growth, horizon sensitivity and a finite-overload recovery experiment. Do not call it steady state. Distinguish Changsha-trained zero-shot deployment from training on Network B. If B informs model selection, lock a fresh held-out topology or regime for any transfer claim.

**Publication decision.** A convincing learning paper needs incremental information value, a credible competitor and feasible service. If only the static solution survives, publish the boundary and timetable findings on their own merits. If MPC wins and learning only matches its quality at lower latency, test a preregistered noninferiority and compute claim. If only the coupled corridor shows gains, state the mechanism and the failure domain. None of those conclusions can be inferred from the initial 18 runs alone.

## Reproducibility

The accompanying Python 3 program reads the two supplied CSVs. From the pinned repository root it also locates the 80-run and 315-run diagnostic JSONs automatically. An explicit path may be used for each. The historical episode option needs the original four A1/A2 JSONs for the two demands. It prints aggregate intersections and never prints rider IDs.

~~~bash
python Route_A_Batch001_Probes.py
python Route_A_Batch001_Probes.py /path/to/csv_folder --episodes /path/to/full_episode_jsons
~~~

I ran the CSV and diagnostic JSON checks and tested the optional joint-ID logic with a synthetic 16-cell fixture and a failing consistency case. Per-ID episode files were unavailable in the supplied inputs. The pulse illustration in the program uses rounded dossier values. Raw pulse events were unavailable. The pinned [batch dossier](https://github.com/erzhu419/H2Oplus/blob/86e723fccd2633341f733d81ce26f04b1a773cf8/workflow/03_diagnosis/batch_001_stage0-pilot1a-pilot1b/05_plan_fidelity_and_integrity_audit.md) remains the source for those reported experiments.

