# Route A architectural review

**Completion-aware holding after timetable adjustment**  
Research decision memo • 20 December 2026 • [H2Oplus, 803a861e](https://github.com/erzhu419/H2Oplus/commit/803a861e65837091916afe7061afd3b9a70ae838) • TR-C / IEEE T-ITS

**Decision. Proceed with a falsification study. Defer full-scale training, ratio correction and confirmation.** The strongest prospective contribution is a credible estimate of the value of reacting to realized demand and service disruptions after an operator has already exploited predictable variation. A demonstration of that value would justify a completion-constrained residual policy. If the value disappears, report the operating conditions under which service retiming explains the benefit and stop claiming that learning is necessary.

The [blueprint][blue], [roadmap][road] and [Scout 1][s1], [Scout 2][s2] and [Scout 3][s3] reports match the corresponding GitHub files at the pinned commit. I inspected the actual collection, simulator, evaluation and training code and recomputed the 21 intervention responses from 480 archived episode records. I did not run SUMO or training, reload the binary checkpoints, or independently inspect the remote machines and sibling checkouts. The original replay counts, classical contrasts and checkpoint probes below come from the scouts. Thresholds in this review are prospective study-design choices. No new result establishes that Route A beats a comparator.

## 1. What the evidence identifies

| Quantity | Evidence and interpretation |
|---|---|
| +103.45 s per departed passenger | Scout 1 §1.1. The raw actor lost to gain-one feedback because $2(-42.98)+189.42 \simeq 103.46$. Five very different holding policies produced this average. Establish the cause of the action choices experimentally. |
| −92.12 s and +0.466 percentage points (pp) | The [registered comparison][registered] changed an execution rule on the same trained actor. The parent already had calibration and a later 20 s floor. The comparison changed window and duration together. |
| About −93.22 s and +0.589 pp | Scout 2 §4. Adding a rule to the classical controller is a different comparison. Recompute both with causal observations. |
| −33.78 s and +0.119 pp | The historical complete pipeline versus feedback with the same rule. This includes calibration and interactions. At low demand the signs went the other way. |
| 1,131/1,152 non-final and 1,106/1,152 non-final at stops 0–4 | One nominal replay of one actor in one block. The +150.78 s downstream shift compared that actor's wide reserve with its narrower parent. Frequencies cannot apportion the −93.22 s effect. A rare final trip can matter more than many early events. |

### New numerical check of simulator response

I formed policy-minus-zero differences **within** each engine by simulator seed or SUMO realization block. The two engines have distinct samples. The [archived bootstrap][boot] sampled the two sets separately. Each response has ten observations. The following intervals for the gap are the archive's pointwise percentile intervals converted back to seconds using the saved SUMO zero mean. All figures below are historical and exploratory.

| Demand and intervention | Fast ΔY | SUMO ΔY | Fast − SUMO and 95% interval | Error in 2W | Error in I | Error in Δcompletion |
|---|---:|---:|---:|---:|---:|---:|
| 0.75, myopic | +0.003 | −3.535 | +3.54 [−4.66, 11.88] | +5.10 | −1.56 | −0.004 pp |
| 1.25, gain 0.5 | −4.03 | −12.70 | +8.67 [−4.16, 21.25] | +8.66 | +0.01 | −0.058 pp |
| 1.25, random Beta | +40.56 | −28.98 | +69.54 [53.66, 84.50] | +52.66 | +16.88 | −0.336 pp |
| 1.25, random uniform | +116.24 | +13.45 | +102.79 [77.45, 128.74] | +86.84 | +15.95 | −0.468 pp |

- The 21-cell mean absolute error is 16.52 s/pax. Of ten opposite point signs, eight have a **gap** interval spanning zero. That does not establish agreement. Only high-demand Beta shows opposite signs with both individual paired 95% t intervals excluding zero. These are unadjusted diagnostics with small samples.
- At 1.25×, Beta improves on zero in **10/10 SUMO** runs and **1/10 fast** runs. Mean commanded holds are 7.536 and 7.505 s. Against gain 0.5, Beta changes $Y$ by **−16.29 s in SUMO and +44.59 s in the fast simulator**, while improving completion by +0.499 and +0.220 pp respectively. Beta ignores the observed headways and arrival rate. Recomputing those features cannot by itself explain this reversal if eligibility and the physical transitions are unchanged. Check waiting, passenger choice, dwell, missed boarding and downstream congestion first. Uniform has matching signs and the largest absolute error.
- Picking the cheapest policy by fast mean among the same eight archived policies, including zero, costs an empirical **3.53 / 0.00 / 16.29 s** relative to the best SUMO mean across increasing demand. Restricting SUMO to [blocks 5–9][fidelity] gives **4.70 / 0.35 / 20.13 s**. This is descriptive selection regret, with noisy sample minima and previously inspected data. Those five blocks were reserved for an earlier zero-hold exercise. They are not a fresh Route A test set.
- The archived set lacks gain one, the completion rule, MPC and residual policy. The old normalized 10% test would tolerate roughly 330 s error at high demand. It cannot resolve a 10–30 s policy improvement. Replace the decision threshold before collecting new outcomes.

## 2. Distinguish schedule adjustment from live control

### Policies and feasible comparisons

Use the uncompressed scheduled gaps to define

$$
b(x)=h_H(x)=\left[\{I_b(H_b-T_b)-I_f(H_f-T_f)\}/2\right]_{0}^{60}.
$$

The [bridge][neighbours] uses the next **scheduled** trip's active status. Split the absent-follower flag into no later trip, future scheduled launch, due but still unlaunched, and other missing/retired cases. Also log observed order and overtaking. Replace the rule by a fully specified causal comparator $R$ that sets 60 s exactly when $3600\le t<18000$, $I_f=1$, $I_b=0$, $\widehat\lambda>0$ and $L/C\le 0.25$, otherwise $b$. Implement this directly. Calling the [v19 wrapper][rule] invokes a [20-second parent][parent] and [Eq. 14][cal], which can change the base action. Verify the original classical implementation separately. If the old comparator differed, preserve both labels.

Separate two decisions. A planning office can change a timetable $s$. A dispatcher can choose an extra open-door dwell $a\in[0,60]$ after mandatory service, with $s$ fixed. A depot delay also changes who reaches the first stop, target gaps at window boundaries, signal phases, and who pays onboard time. It is a useful benchmark for the planner and an imperfect substitute for a dispatcher.

1. **Planning control.** Test the exact +150 s perturbation to trips with original launches in $[3600,18000)$. Preserve all 389 trips, including launches shifted beyond 18,000. Synchronize route XML, bus objects, timetable, adjacency and rate allocation. For a delayed operation use the old published targets. For a redesigned timetable recompute them and identify it as such. Check first and last gaps, realized departure profiles, missed launches and peak vehicle requirements. Fit a small family of feasible offsets on training days only, including zero, e.g. common offsets −150, 0, +75, +150, +225 s and a regularized line-by-time-band alternative. Reject infeasible orders, short turns or broken minimum gaps. Freeze one $s^*$ before the diagnostic comparison. Give *all* controllers access to it.
2. **Same action authority.** Estimate an added hold or floor indexed by scheduled trip, stop and scheduled time band on independent training days. Apply the fixed table atop the same $b$ without conditioning the increment on the realized state. Also replay whole early-stop action vectors from another randomly paired training day, respecting feasible visits and retaining correlations. A simple starter is a 60/60/30 s floor at stops 0/1/2 for predesignated departures. Match mean exposure and downstream shifts on training data only. Empty or skipped visits implement the common feasibility rule and count in the report. Do not condition analysis on common post-treatment visits alone.
3. **Live information.** Train a restricted policy with plan variables and $b$ only, and an otherwise identical policy with causal load, recent arrival innovations, follower delay, transfer arrivals and downstream seat pressure. The restricted arm still has the same headway feedback. It measures the extra information beyond $b$. For a pure open-loop control, remove $b$ as well. Shuffle whole residual profiles across independent days as a placebo. Compare with a tuned low-dimensional causal threshold or linear rule using the same useful state.
4. **Disturbances.** Cross a balanced early/late shift of a within-day demand pulse (e.g. ±600 s) with an independent localized travel-time disruption. Preserve OD totals and passenger IDs, locate pulses away from window edges, and keep the pre-shock history identical. Hide future signs and shock labels. Include the original unperturbed timetable and schedule. Demand jitter in the [current generator][demgen] perturbs the same template, clips at endpoints and keeps every nominal passenger. Ten new jitter seeds establish conditional replication only. Score scheduled departures under unchanged clock-based demand and add a schedule-following arrival sensitivity when interpreting timetable redesign.

Write $J(s,p)=E[Y(s,p)]$, with completion and resources constrained. Let $F$ denote the frozen same-actuator table plus feedback, $L$ the learned controller and $L_0$ its restricted counterpart. Positive gains below favor intervention.

$$
G_{\rm plan}=J(s_0,b)-J(s^*,b),\quad
G_{\rm rule}(s)=J(s,b)-J(s,R),\quad
G_{\rm live}(s)=J(s,L_0)-J(s,L).
$$

Estimate $J(s,F)-J(s,L)$ and the response interaction $G_{\rm rule}(s_0)-G_{\rm rule}(s^*)$. Compare $L$ with $R$ and MPC on **each** same timetable. The identity $J(s_0,b)-J(s^*,L)=G_{\rm plan}+[J(s^*,b)-J(s^*,L)]$ makes the planning and operational contributions explicit. These are policy contrasts. A ratio of two gains is unstable near zero and is never an identified mediation fraction.

**A cheap value-of-information test.** On a fixed distribution of predecision states under $b$, choose one intervention occasion, a fixed continuation, and two feasible actions (e.g. $b$ versus 60). Let $D$ be the resulting paired difference in $Y+\mu u$, where $u$ is the unfinished fraction. Let $Z$ contain the schedule and baseline action, $X$ add deployable information. For a fixed multiplier,

$$
\mathcal V=E[\min(0,E[D\mid Z])]-E[\min(0,E[D\mid Z,X])]\ge0.
$$

This follows by conditional Jensen because the minimum of two affine functions is concave. Strict benefit requires a change in the preferred action within some schedule cells, allowing ties. Cross-fit both decision rules on training blocks and evaluate the chosen actions on independent paired continuations. Taking a minimum after seeing each realized future yields a clairvoyant bound. A null for this action pair and continuation does not rule out coordinated multi-stop changes. Repeat once for a short early-stop vector. This is the fastest direct test of whether state information could justify the engineering effort.

**Decision.** If +150 captures most of the historical effect, first re-estimate the causal $G_{\rm rule}$ in the new experiment. If the best feasible retiming and same-actuator table leave less than a predeclared meaningful improvement, including under the shocks, stop the dynamic superiority claim. If retiming is operationally prohibited, document that constraint and retain the fixed-table test. If the rule still beats its well-matched table, there is evidence that conditioning the rule on live information has value. A separate comparison must establish value for learning.

## 3. Keep the welfare criterion aligned across clocks

For block $i$, demand $d$, count initiated passenger journeys once. Let $N$ be the final departed count, $A(t)$ cumulative starts, $D(t)$ cumulative final completions, $W(t)$ waiting and $I(t)$ riding. Use $q(t)=2W(t)+I(t)$, $U(t)=A(t)-D(t)$ and

$$
Y_T=\frac{1}{N}\int_0^T q(t)\,dt,\qquad
u_T=\frac{U(T)}{N}=1-R_{\rm cmp}.
$$

Keep the same passenger set under all policies within a comparison. Reconcile issued, started, waiting, riding, transfer walking, other active, completed and lost IDs. If initiation becomes policy dependent, fix the cohort ex ante and cost failures to initiate. Never improve a denominator by suppressing journeys. Positive unclassified residuals can pass [the current balance check][balance]. The [offline discrepancy][gap] averages 14.67 people and reaches 39. Count transfer journeys once, log transfer time separately, and show sensitivity to charging it if absent from $Y$. An unresolved 15 people among 15,079 are about 0.10 pp, the scale of the claimed incremental completion effect.

**Two clocks and a continuation.** Keep the control clock, rate windows, actor features and policy fixed. Simulate once to 27,000 s and extract 24,000 and 27,000 s snapshots with prefix equality. Prevent early exit and accidental rescaling of fractions by the scoring horizon. If after $T$ everyone remaining in the ledger is waiting, the queue is constant and no service or other transitions occur, then for policies $p,r$ in one scenario,

$$
(Y_{T+h}^{p}-Y_{T+h}^{r})-(Y_T^p-Y_T^r)
=\frac{2h}{N}(W_T^p-W_T^r).
$$

At $h=3000$ an extra 0.1 pp of passengers kept waiting costs another 6 s/pax. A 0.5894 pp completion gain would mechanically add 35.36 s/pax of apparent benefit **if** the whole difference were stationary waiting. This is a sensitivity calculation. It is not a measured improvement or evidence against horizon dependence. Use actual terminal categories and integrate if any move.

Also run an operational continuation. Keep the scored passenger cohort fixed, add realistic common tail service and competing passengers, follow a fixed continuation policy and score the cohort to completion or a declared fallback. In a second screen keep services unchanged and charge a common alternative-mode cost from the last feasible opportunity. Avoid counting the same time twice. Report gains by departure band, especially an interior cohort whose trips have ample time to complete. A sustained-service simulation with warm-up and clearance is the strongest test against a manufactured closing rush. If all such passengers finish, evaluate completion at a service deadline separately. Never manufacture scarce service to induce a strict completion improvement.

**Physical mechanism.** Record planned and realized times at stop entry, mandatory service end, decision, command, door close, berth release and downstream departure. At every eligible visit log load, open seats, new arrivals during holding, boarded IDs, capacity-denied IDs versus non-capacity misses, transfers, line options and final outcome. Count both repeated denials and distinct people. In matched arms report gained and lost completions separately and split total $Y$ by both-complete, newly complete, newly incomplete and neither-complete cohorts. These categories describe where the gain occurred. Interventions are needed to identify causal mechanisms. Distinguish riders arriving after the final possible service from earlier riders denied by capacity. One more bus at a downstream cut adds at most 50 potential places. Actual extra completions require passenger records. A controlled open-door versus closed-door experiment with identical requested delays helps isolate passenger exchange, conditional on feasible door semantics.

**Resource constraint.** [The bridge][fleet] can allocate another fleet object when a pool is empty. The number of launches alone cannot establish fixed resources. At minimum compute simultaneous vehicle commitments including layover and deadhead, feasible vehicle blocks across terminals, extra bus-hours, per-trip cumulative holds, punctuality, headway CV, bunching and upper-tail passenger cost. Apply common caps or report the trade-off explicitly. A 60 s limit per stop allows 300 s across five stops.

## 4. Two competing learning architectures

Use a single **network accounting process** under both designs. At its decision times $t_k$, take $X_k$ to be the full causal history or a sufficient latent state, $o_k$ the deployable observation and $z_k$ true termination. A 229-vector describing the current batch and two totals is generally a partial observation. Different downstream queues and vehicles can give it identical values. One centralized critic on that vector still faces aliasing. Include history, nearby vehicle ETAs, downstream queue and capacity summaries, relevant transfers, and vehicles already committed to ongoing holds. Do not pass simulator seeds, future manifests or sampled-but-unobserved travel times to an actor.

### Exact costs and completion constraint

After an episode closes, label intervals in per-passenger units. Let $S$ be a fixed scale such as 1,000 s/pax for numerical training.

$$
c^Y_k=\frac{1}{NS}\int_{t_k}^{t_{k+1}}q(t)\,dt,\qquad
c^u_k=\frac{U(t_{k+1})-U(t_k)}{N}.
$$

Adding the pre-first-event prefix gives sums $Y_T/S$ and $u_T$ exactly. This redistributes the completion signal without an arbitrary penalty for each denial. With only episode summaries, put $u_T$ once at closure instead. New traces are needed for the dense version. The [current training return][prefix] omits the prefix, which is appropriate as an action-independent constant only for a fixed schedule and initial law. Include it in all policy scores. Use realized $N$ as a retrospective label only, keep it out of the live state, and replay complete episodes with the intended block and demand weights. Dividing by a fixed expected count does not implement $E[Y]$ in general.

Let $r$ be a preselected strong feasible comparator and $m_d$ the allowed increase in the unfinished fraction in demand $d$. With fixed weights $p_d$ solve

$$
\min_\pi\sum_d p_d E_d[Y^\pi],\qquad
g_d(\pi)=E_d[u^\pi-u^r]-m_d\le0.
$$

Use common demand and traffic realizations for comparator differences. With unscaled $\mu_d$ in seconds per unit unfinished fraction, the per-event scalar cost for a known demand is $c^Y_k+(\mu_d/S)c^u_k$. Update
$\mu_d\leftarrow\Pi_{[0,\mu_{\max}]}(\mu_d+\eta\widehat g_d)$
once per complete balanced batch using the same frozen policy. Do not reveal the demand label to deployment. If hidden, fit the conditional expectation of the **product** $\mu_d c^u$ given available information, e.g. distill scenario-weighted training targets into one actor. A dual cap aids computation and cannot guarantee feasibility. Monitor each constraint and reject its violation. With 20–30 episodes use a short fixed price grid and an independent feasibility screen first. Several dual updates cannot establish convergence.

M2 is an objective choice shared by both architectures. Adding a terminal price $\alpha U_T/N$ changes the objective and assumes the same residual generalized cost for every unfinished passenger. Use it as an explicit valuation sensitivity or fit a continuation value by terminal state using training continuations. A raw denial penalty double counts some waiting and changes the optimum. For objective-preserving shaping use $c'_k=c_k+\Phi(X_{k+1})-\Phi(X_k)$ with $\Phi_T=0$, restoring $\Phi(X_k)$ to the predicted remaining cost. One testable potential is a training-only estimate of residual stranded waiting cost. A certified stationary tail can be accrued exactly when no later service is possible. Never use future realized denials to form a deployable feature.

### A. Global critic with physical-time traces and a residual policy

**First scalable implementation.** Group decisions made on the same physical snapshot into an unordered batch. Use a shared actor for each bus and a centralized cost critic for the joint action, or keep a common deterministic sequence and carry previous accepted commands. Only the last serialized step advances the clock. Simultaneous steps have no physical reward, no elapsed decay and no spurious waiting. Validate group-order invariance when joint actions are conditionally independent. Keep identifiers as relational keys where needed, outside the policy representation.

For either cost component $j$, freeze a rollout policy $\pi$ through complete episodes. Write $\bar V_j^\pi(X)=E_{a\sim\pi}\bar Q_j(X,a)$, with slowly updated target parameters. Use a physical-time stopping index $m$ at the first group boundary at least $H$ seconds later, or the terminal boundary. Two candidate targets are

$$
G_{k,H}^j=\sum_{i=k}^{m-1} c_i^j + {\bf1}_{m<K}\bar V_j^\pi(X_m).
$$

$$
G_{k,\lambda}^j=c_k^j+(1-z_k)[(1-\lambda_k)\bar V_j^\pi(X_{k+1})+\lambda_k G_{k+1,\lambda}^j],
\quad \lambda_k=e^{-(t_{k+1}-t_k)/H}.
$$

Here $K$ is the terminal boundary. Use the first or second estimator, start at $H=600$ s and compare one longer value such as 1,800 s. On a zero-duration transition $\lambda_k=1$. A training loss for the trace version is

$$
\mathcal L_j=E\!\left[(1-\omega)(Q_j-G_{k,\lambda}^j)^2+
\omega\left(Q_j-\sum_{i=k}^{K-1}c_i^j\right)^2\right].
$$

Detach targets, start with $\omega=0.25$, and compare MC-only and no-MC variants. Stratify by time remaining and include terminal rows, correcting the sampling probability for the intended loss or using a separate terminal head. Repeated sampling cannot create new terminal days. Start with fresh rollouts on the frozen collection policy and one conservative improvement at a time. For exploratory collection use policy evaluation of that **actual** stochastic policy, followed by improvement and independent deterministic evaluation. Legacy behavior MC targets estimate behavior returns. Do not attach them to a different target policy. Restrict stale data to auxiliary prediction or supported one-step backups, or implement validated off-policy traces with known behavior probabilities and overlap.

**Why conventional discounting is a secondary experiment.** For a genuinely discounted passenger objective use both

$$
\gamma_k=e^{-\beta\Delta t_k},\qquad
c_{\beta,k}=\frac{1}{NS}\int_0^{\Delta t_k}e^{-\beta v}q(t_k+v)\,dv.
$$

Then the bootstrap is $\gamma_k(1-z_k)\bar V_{k+1}$. Changing only the bootstrap treats the entire final interval as if its cost arrived at its start. A 3,600 s time constant gives a weight of 0.00674 to cost at 18,000 s relative to time zero. Even 7,200 s gives 0.0821. Unmodified $Y$ gives unit weight to both. Use discounted returns for auxiliary short-term prediction or report the changed objective explicitly. Trace decay changes the bootstrap horizon while preserving the undiscounted fixed point under correct on-policy evaluation. It cannot guarantee a good approximation under partial observation.

**What to falsify.** The [recorded return][conditioning] is the behavior return at scale $10^{-4}$. The [critic target][backup] mixes a value estimate with an entropy-adjusted backup. Neither policy nor quantity matches the scout's initial comparison. Do not report “70,000× critic error” as a calibrated estimate or causal explanation. The terminal MAE of 157.61 from Scout 1 is much stronger evidence. At initialization 98.07% is the MSE share of a zero-prediction proxy. The corresponding Huber share is 20.67%. The actual loss and iteration matter. Even a poor absolute value can rank actions correctly, and a near-perfect mean can rank them backwards.

### B. Local actor with a centralized critic of paired action differences

**Preferred scientific challenger.** At selected reachable nodes under a frozen $\pi$, change one action from $b$ to $a$ and then follow the same feedback law on both resulting states. Use the same exogenous tape $\xi$, retain the other simultaneous actions under the chosen information contract, and let downstream decisions respond freely. For $F\in\{Y,u\}$ train

$$
D_F^\pi(X,a)=E_\xi[F^{a\to\pi}-F^{b\to\pi}\mid X],\qquad
\widehat D_F(X,a)=f_F(X,a)-f_F(X,b).
$$

Use squared regression on paired outcomes. The baseline term is independent of the candidate, so exact differences preserve the minimizing action. Pairing reduces variance only to the extent that the outcomes are positively correlated. Estimate this correlation. For truncated branches use a **common physical time** $t+H$ and add $\bar V_F(X^a_{t+H})-\bar V_F(X^b_{t+H})$ in the same units. Include active commitments and past deposits in the correct cost convention. Audit truncation on a subset of full continuations. If the value function is only defined at event boundaries, train an arbitrary-time continuation head or use exact continuation to the next event in each branch.

Train the central model with the current bus, leader, follower, competing services, transfers and downstream queues. Regress its paired **cost vectors** onto local $o$ before taking a minimum. Distilling choices made with privileged information can select the wrong action for a partially informed actor. Refresh the state distribution after each policy improvement and validate the full policy. A one-deviation advantage under $b$ need not survive simultaneous application throughout the network. The [fast][snapfast] and [SUMO][snapsumo] adapters both reject snapshot resets. Start with paired prefix replays or short deterministic fixtures. A fork requires reproducing the unperturbed future exactly with all environment state and random streams restored. Charge continuation calls to the training budget.

**When same-service transitions are valid.** At the next decision $\sigma(k)$ of the same vehicle or corridor, evaluation of a fixed policy can use

$$
Q^\pi(X_k,a_k)=E_\pi\left[\sum_{i=k}^{\sigma(k)-1} c_i+
{\bf1}_{\sigma(k)<K} V^\pi(X_{\sigma(k)})\mid X_k,a_k\right].
$$

Use the global cost and let intervening agents act under $\pi$. If the vehicle retires, follow the network to $K$ or bootstrap the continuing network at retirement. The induced kernel changes whenever other agents change. Overlapping windows are training targets and cannot be summed as new episode rewards. For line-level auxiliary heads, let nonnegative shares $\alpha_{p\ell}(t)$ sum to one for each counted passenger. Define $q_\ell=\sum_p\alpha_{p\ell}(2{\bf1}_{p\text{ waiting}}+{\bf1}_{p\text{ riding}})$. Then $\sum_\ell q_\ell=q$. Assign shared waiters by a causal rule or a shared-stop bucket. If training on the ego component alone, the omitted action bias equals $\sum_{\ell\ne\ell_k}D_\ell^\pi(X,a)$. It is zero only when omitted expected effects cancel. Estimate this remainder on shared stops. This is the direct test of whether simpler local credit is adequate.

**Decision between A and B.** A is inexpensive per episode and uses existing chronological logs. B directly learns small differences and captures externalities, with more rollout expense and greater sensitivity to counterfactual fidelity. Compare under equal simulated event or physical-time budgets including forks, equal causal deployment inputs, identical action grids and completion prices. If B improves rank predictions but loses closed-loop, inspect distribution shift and interaction between successive interventions before scaling. A centralized critic of network accounting with auxiliary local heads is a useful intermediate ablation.

### A theorem worth aiming for

A more useful target than an unconditional dynamics ratio is a bound on the error in the **incremental cost of deviating from the reference**. Fix a feasible timetable, initial law, demand stratum, and comparator policy $r$. Let $\mathcal C=Y+\mu u$ for a fixed price, and use a true history state including the information needed to price the cost. Collapse tied actions to joint actions or condition on the preceding commitments. Use complete trajectories with bounded event counts and an absorbing terminal state of zero continuation cost. Define $A_M^r(x,a)=Q_M^r(x,a)-V_M^r(x)$ using the SUMO continuation $r$. For a common action-independent prefix,

$$
J_M^{\mathcal C}(\pi)-J_M^{\mathcal C}(r)
=E_{M,\pi}\sum_{k<K_\pi} A_M^r(X_k,a_k).
$$

Indeed, substitute $Q_M^r=E[c_k+V_M^r(X_{k+1})\mid X_k,a_k]$ and telescope the expected continuation terms. A random number of actions and zero-duration transitions pose no difficulty. The state occupancy on the right is generated by the **new** policy. If the target action effect is approximated by a fast-simulator estimate $\widehat A$ with $|A_M^r-\widehat A|\le e$ on this support, then

$$
J_M^{\mathcal C}(\pi)-J_M^{\mathcal C}(r)
\le E_{M,\pi}\sum_{k<K_\pi}(\widehat A(X_k,a_k)+e(X_k,a_k)).
$$

For deterministic $r$, set the difference and error identically to zero for unchanged actions. For $r$ other than $b$, construct the branch against that reference and follow $r$ in both continuations. A paired probe following a different continuation usually estimates a different quantity. Validate component-wise for constraints. The sup-norm bound can be vacuous because 1,000 altered decisions with only 0.01 s/pax error each consume an entire 10 s/pax margin. Estimate errors under shifted occupancies and on matched action clusters. A single behavior-policy fidelity table cannot certify this bound. This is a standard performance-difference argument and a design principle. A publishable new theorem would need a justified, sharper error control derived from the transport model or sampling design.

## 5. Residual actions, historical logs and dynamics correction

### Begin with the smallest policy that has the needed authority

Use the full state-dependent feasible range $[-b,60-b]$. Start with a finite, deduplicated action set

$$
\mathcal A(o)=\operatorname{unique}\{b,0,60,30,[b-15]_0^{60},[b-5]_0^{60},[b+5]_0^{60},[b+15]_0^{60}\}.
$$

Keep $b$ unrounded wherever the original command is continuous. In engines that quantize commands, define equivalence classes only after execution tests. Start with all difference scores zero and break ties for $b$. Freeze that policy for initial baseline episodes. Collect exploration separately as a logged mixture of the incumbent and random alternatives with known propensities, e.g. 5% at eligible visits, stratified around both early and downstream states. Varying actions at 5% of visits is already hundreds of deviations per episode. Use rarer single-site probes to isolate credit.

For A, subtract the predicted cost at the baseline from the predicted cost at each alternative, holding the other current actions fixed. For B, use the paired difference model. In both cases, average over the privileged information given the deployable observation before selecting an action. For estimated local differences in seconds per passenger, use the improvement operator

$$
\pi^+(o)=\arg\min_{a\in\mathcal A(o)}
\left\{\widehat D_Y(o,a)+\widehat D_{\mu u}(o,a)
+\kappa\,\widehat\sigma_D(o,a)+\eta[(a-b)/60]^2\right\}.
$$

$D_{\mu u}$ includes the hidden demand-specific price in training. Form paired ensemble differences, with zero difference and uncertainty at $b$. This is a learned decision criterion. The uncertainty term is a heuristic until calibrated, and neither it nor the anchor guarantees safety. Ablate both and report what fraction of actions they change. Size penalties in units of **one action's** effect. Delaying 12 existing riders by 60 s adds about 0.048 s/pax at $N=15{,}079$ before downstream effects. A 1 s/pax per-action penalty could freeze the policy. An alternative is a trust region on mean squared deviation, tuned to measured changes in total holding and cumulative holds per trip.

For continuous comparison use a deterministic TD3-style residual with $z=\tanh f_\phi(o)$ and
$a=b+(60-b)[z]_+-b[-z]_+$, so either endpoint is approachable. Use projected exploration with explicit endpoint probes. A ReLU implementation can have zero derivative exactly at initialization, and a bounded differentiable action map at its minimum must have zero derivative there. Test gradients at $b=0,60$ and use supervised warm-start from discrete improvement, or a categorical gate with explicit atoms for $b,0,60$ and a continuous interior. A pure Beta or squashed Gaussian does not put mass on those atoms. A clipped Gaussian has boundary masses. KL to a deterministic point mass is infinite for a deviating policy. Use squared physical deviation or a reference with full support. The grid avoids these issues and provides a clean 15 s restriction ablation. Retain an unrestricted 0–60 s grid or continuous baseline of comparable capacity to isolate the benefit of anchoring.

**Exact identity is a data-contract requirement.** With both targets 180 s and both flags present, forward/backward pairs $(900,1260)$ and $(900,900)$ both produce [clipped ratios][clip] $(5,5)$, yet [feedback][headway] returns 60 and 0. Compute $b$ from raw observations, store it for current and successor states and expose it to the deployed policy. Store accepted commands in the common critic action units, along with proposal, actual dwell, command status and exogenous extra delay as separate fields. Actual downstream blockage is an outcome, never a decision-time predictor. Test exact baseline equivalence over saturation, missing neighbors, one-tick actions, tied events and complete policy trajectories.

### Quarantine and reuse offline data

1. The [summary][dataset] contains 240 trajectories across 30 environment cells, with 80.22% exact zeros. Gain one is absent as a policy. This does not mean all its individual actions lack support. Audit conditional action neighbors by $b$, load, time to next scheduled launch, demand history, queue and downstream pressure. Scout 2 found 73 exact 60 s and 509 at least 59 s among 409,212 old guard states. Recompute after repairing features, and count independent source blocks. Uniform short-range noise will not identify a 60 s effect at $b=0$.
2. [The bridge][leak] passes the full passenger dictionary into the rate construction. [The fast actor input][fastlambda] incorporates the scenario demand scale. Fit time-of-day, stop and eligible-destination priors on training days alone. Estimate actual transfer-leg arrivals by leg-ready time. If possible update with a lagged, logged estimator of eligible arrivals whose inputs exist at deployment. Never infer true demand solely from served boardings at saturation. Reveal only forecasts available to all arms. Smooth positive priors can effectively remove the legacy $\lambda>0$ gate. Test a structural-zero-preserving prior and an explicit no-rate variant.
3. Rebuild **every** active current and next slot, normalizer and behavior-policy input. Test two scenarios with identical history and arbitrary different future passenger XML, holding schedule, traffic prefix and action random numbers fixed. All controller inputs and outputs through the common prefix must agree. Repeat with future travel disturbances changed, IDs permuted, and a different scoring horizon. With simulated hidden variables, isolate the controller interface from future manifests.
4. The [myopic collector][collect] uses the [rate in its action][myopic]. Replacing that feature cannot undo historical actions, their prior-action slots or induced trajectories. Exclude those 30 episodes from the clean primary set unless causally recollected. The remaining 210 are candidates after feature regeneration, behavior verification and runtime checks. The 1.27.1 historical archive cannot be presented as a 1.25.0 collection. If strict runtime identity is retained, collect a smaller fresh 1.25.0 set with fixed, predeclared behavior policies. A mixed-version warm-start requires a labeled sensitivity and a separate clean comparator. New fixed logs count as microscopic data cost. Adaptive recollection after inspecting policy results constitutes additional target interaction.
5. [The HDF5 schema][schema] supports rebuilding raw baselines and linking vehicles, but cannot reconstruct arbitrary counterfactual next states, dense journey status or complete histories for free. Fit shared representations only on features available in both datasets, with explicit missingness flags where needed. Use auxiliary heads for immediate cost, occupancy, dwell and same-bus successors. Do not fabricate unobserved stop-level labels. Compare the full learner with the **identical** learner trained without the offline prior. If both perform alike, remove the hybrid-benefit claim.

For a clean IQL initializer switch temporarily to reward $r=-c$, using a fixed price or welfare only. With $\tau>0.5$ and $d=\min_j\bar Q_j(x,a)-V(x)$,

$$
L_V=E_{\rm off}[|\tau-{\bf1}_{d<0}|d^2],\qquad
L_Q=\sum_jE_{\rm off}[(Q_j-r-(1-z)\bar V(x'))^2].
$$

A CQL alternative for bounded actions adds
$\alpha\,E_x[\log\int \exp Q(x,a)\,\nu(da\mid x)-E_{a\sim D\mid x}Q(x,a)]$
to a reward-critic Bellman loss, with a declared reference measure covering the grid or continuous interior and atoms, evaluated per state. Do not snap logged actions to grid labels while keeping their old returns. Use a continuous action-conditioned critic for pretraining or an encoder-only transfer. IQL learns an expectile of data actions and CQL deliberately depresses unsupported values. Neither supplies a calibrated estimate of gain-one continuation. Freeze the identity actor, reuse the encoder and re-evaluate the baseline from complete simulator trajectories before releasing policy updates. If imitation is included, use it as a diagnostic or auxiliary restricted to supported, independently beneficial alternatives. Avoid regressing the primary actor to all logged holds.

### Ratio correction is a gated ablation

The [existing classifier][ratio] subtracts two logits. With balanced domain priors, $x$ denoting state/history and command, $v$ the modeled outcome, $M$ SUMO and $S$ the fast simulator,

$$
\ell(x,v)=\operatorname{logit}P(M\mid x,v)-\operatorname{logit}P(M\mid x)
=\log\frac{p_M(v\mid x)}{p_S(v\mid x)}.
$$

This identity requires the matching joint and marginal sampling laws, calibrated logits and overlap. With $w=\exp\ell$ and TD target $B$, even perfect compact ratios leave

$$
E_M[B\mid x]-E_S[wB\mid x]
=\int (E_M[B\mid x,v]-E_S[B\mid x,v])\,p_M(dv\mid x).
$$

The right side generally survives if the next event is an unrelated bus and hidden queues determine the reward. Omitting elapsed time, reward, terminal state or the relevant successor can invalidate correction. Using a same-bus classifier to weight chronological TD has no such justification. A reduced model is most credible for a local transition head whose output it actually describes. Separate deterministic zero-time serialization from physical transitions. If event occurrence or duration itself is stochastic, include its conditional mass. Never apply a single one-step weight to an entire multi-step return as if it corrected path dynamics.

- **Unit-weight primary.** No ratio gradient or intervention in the policy. Maintain a conventional H2O+ baseline and its otherwise identical no-ratio counterpart using the same mixed backup, samples, seeds and actor update clocks.
- **Compact weighting.** For a matched one-step physical kernel use detached clipped $w$ on simulator TD residuals only. Report clipping bias, raw and clipped ESS, and tails. For **DARC** on the reward scale use $r'_S=r_S+\alpha_D\operatorname{clip}(\ell,-c,c)$ with explicit units, terminal handling and no fictitious reward on tie serialization. Its regularized objective differs from probability reweighting. Never modify the scored passenger ledger.
- **Remaining split confound.** With a fixed seed and constant reset offset, [profile selection][speed] is $(s+i)\bmod 5$, [validation][split] is $i\bmod5=1$, and [demand][sampler] cycles every three episodes. For 30 episodes the six validation IDs 1, 6, 11, 16, 21, 26 cover all demands twice but share **one observation-speed source block**. Randomize and record a crossed schedule of demand, profile, frozen policy, training stage and independent exogenous tape. Group all relatives of a calibration source across engines. Use rotating held-profile tests separately from new-tape tests and a genuinely untouched calibration lineage for validation. A second set of tapes using the same profiles provides no new profile blocks.
- **Admit only if useful.** Report same-checkpoint joint and marginal AUC, log loss, Brier and reliability, random-row versus grouped refits at equal training budgets, and conditional $E_S[w\mid x]\approx1$. Inspect weighted held-out moments of passenger cost, durations, load, long holds and terminal outcomes. Require no unsupported critical stratum, adequate independent block coverage and a predeclared raw ESS fraction, e.g. $(\sum w)^2/(n\sum w^2)>0.30$ per important stratum. High AUC can indicate separation or policy drift. AUC near 0.5 may be appropriate for matched domains. Only retain a correction if it improves held-out physical prediction **and** paired SUMO policy performance over identical unit weights. Otherwise report the negative result. The old 0.8191 random-split diagnostic used a shorter separate fit. It does not validate out-of-episode transfer. Historical v14 and H2O+ differ in multiple training choices.

## 6. Falsification pilot and stopping rules

I propose the following operating thresholds for a development screen. Choose final margins before opening fresh blocks. For concreteness, let a meaningful policy gain be $\delta=10$ s/pax, maximum completion loss $m=0.001$ (0.10 pp, about 15 nominal passengers), and maximum per-regime welfare harm 5 s/pax. Use zero loss if nondegradation is the scientific requirement. Do not inherit 0.003 by convenience. The roadmap's strict all-arm, all-demand, dual-superiority gate is a different, much stronger claim. Keep it as a separate test if retained. Noninferiority cannot be relabeled strict dominance.

### 0. Acceptance fixtures before expensive runs

| Test | Required result |
|---|---|
| Information | No future-prefix dependence. No test-derived lookup, unannounced demand multiplier, realized future ETA or false zero load on sensor error. |
| Closed-loop identity | Baseline reproduction at initialization, identical executed history on a common tape, replay reconstruction of all current/next anchors and tie-order tests. [Collection][ties] sorts bus IDs lexically while [fast sampling][tiessim] uses integers. Even after removing one-hot features, rank can proxy identity. |
| Actuation | Check 0, 1, 2, 5, 15, 30 and 60 s in empty and near-full stops with riders arriving around door closure, follower launch during dwell, simultaneous vehicles and berth blocking. Record time quantization and release deviations. Zero silently failed commands. |
| Accounting | Identical cohort IDs per paired arm, exact journey partition and one-second ledger reconciliation, exactly one terminal closure, common service resources and both score snapshots. Propagate the accounting clock even if no further decision occurs. |
| Runtime | Pin SUMO, libsumo, network tools and configs. Record old versus new runtime sensitivity. Preserve immutable source artifacts and isolate generated inputs from shared sibling paths. |

[SUMO][act] logs a hold even after a caught command exception. It [steps after queuing][step] and can silently substitute [0 passengers or capacity 50][fallback]. The fast simulator [writes a future completion at arrival][prewrite] and treats nonempty [history][presence] as presence. Publish only completed service records and recompute all neighbors at decision time. Distinguish service completion used for feedback from actual passenger-facing departure. In the fast [dwell path][tick], 0 and 1 s reach the same release branch. [Open-stop boarding][doors] takes all eligible waiting passengers up to capacity immediately. Test whether SUMO does the same. A command failure is an implementation fault. A late release caused by traffic is a physical outcome.

### 1A. Find out whether live control has room to help

**First batch.** Use one fresh block at 1.00 and 1.25 with six arms. Run zero, $b$, $R$, $F$, +150 with $b$ and +150 with $R$. This is 12 SUMO episodes. If valid, complete the three-block by three-demand matrix for these arms (54 total including the first 12). Freeze all templates and policy selection rules before this screen. Use the separate training-selected $s^*$ when it differs from +150. Supplement a small matched subset with non-final early-only, final-only and remaining non-final stops, and one common-service continuation. Include the full rule above each restricted variant. To quantify interactions between early and remaining gates, also run the complement of early-only. For gain function $g$, a two-group additive allocation to early action is $[g(E)-g(\varnothing)+g(E\cup O)-g(O)]/2$. This convention averages two orders. It is not an individual causal share.

**Second batch.** Use the strongest frozen table, rule and feedback under the selected timetable. Repeat with paired earlier/later pulse and traffic shocks, including a train-fit observable feedback comparator. Change one threshold at a time around load 0.25, start 3,600 s and duration 60 s (for example 0.15/0.35, 1,800/5,400 s and 30/50 s), then one joint stress case. Restrict the historical Eq. 14 audit to a small matched raw, calibrated, raw-plus-rule and calibrated-plus-rule factorial. Record raw, calibrated and final actions. Scout 2's 49.34% of all and 95.13% of positive proposals are offline diagnostics.

**Stop or proceed.** A useful red flag is at least 80% recovery by a planned alternative when the causal rule gain is sizable. The decisive screen is absolute residual benefit. For example, predefine a small rule using the onboard fraction, time to the next scheduled launch, and forecast downstream demand less available seats over one headway, each computed using information available at the stop. Tune the three coefficients of a linear residual on development days. Evaluate the selected rule on different days from those used to fit it. If retiming and the table are within $\delta$ with comparable completion, and neither a causal rule nor the information probe reveals useful residual variation under shocks, stop the scheduled broad RL sweep. If uncertainty spans meaningful gains, buy additional diagnostic blocks. If only the stressed regime shows value, lock a conditional hypothesis on new blocks and keep the other regimes as harm checks.

### 1B. Validate interventions in the region the actor can use

Run the two engines on shared passenger manifests and matched declared policies. Use exogenous random draws keyed by journey/leg, trip/segment and time-indexed traffic fields. A common sequential RNG seed breaks coupling as trajectories reorder. Preserve endogenous congestion response. Pair across engines only when matched exogenous blocks truly exist. Start with 1A's controls and a high-demand Beta/zero stress pair. Prioritize the following controlled changes.

1. Matching decision time, predecessor history, follower launch, observation clock, exact hold and release. Count eligibility changes separately.
2. Matching boarding clocks, real shared-stop queues, competing acceptable lines, transfer ready times, berth constraints and departures at closing. [2,201 of 15,947 legs][od] permit multiple lines, and 868 journeys transfer. [Sampling one line][leg] before boarding cannot represent a first-feasible-service queue. Verify the actual SUMO boarding rule. All 15,079 templates in the pinned file have departure upper bounds at or before 17,999.08. Under normal full runs [generation and injection][injection] should give equal initiated and generated counts. Fix the definition and measure the discrepancy before attributing sign errors to it.
3. [Calibrated travel][runtime] samples segment runtimes by hour and demand and returns before the explicit signal model. Validate headway-dependent delay, correlation, traffic spillback, passing and missed greens. If needed, condition a compact delay model on berth occupancy, phase and leader proximity, then validate on held-out perturbations. Use incremental and selected factorial checks to avoid attributing a simultaneous repair to one cause.
4. Verify $R-b$, $F-b$, MPC versus $b$, selective long holds versus $b$ and the frozen candidate versus the strongest control. Add the old 21 cells as a regression panel once the localized tests pass. Use the correct v7 zero-hold lineage (1.85% generalized, 5.07% waiting), separately from signed responses.

Let $e_{p,r,d}=\Delta Y^{S}_{p,r,d}-\Delta Y^{M}_{p,r,d}$ and likewise for $u$. A useful prospective equivalence gate for each critical contrast is a 90% paired-block interval inside $[-\delta/2,\delta/2]$ and a completion-error interval inside $[-m/2,m/2]$, plus no robust sign reversal of a consequential contrast. If only **each policy versus a common reference** is validated to $\epsilon$ uniformly, simulator selection regret is bounded by $2\epsilon$ over that finite policy set, by adding and subtracting the two simulated means. No such guarantee extends automatically to a newly optimized actor. Require uncertainty bounds or hold out the candidate separately. Three blocks will often leave equivalence unresolved. Treat that as inconclusive. Before formalizing a uniform guarantee use simultaneous bounds. If critical reversals persist, restrict the action domain or simulator's role to pretraining and re-evaluate the research claim.

### 1C. One-seed mechanism check, followed by a small replication

**Minimum useful work.** Build a cheap planning baseline in parallel with 1A. Collect 24 complete fast training episodes, balanced as eight per demand in randomized triplets, with complementary observation-speed profiles and independent tapes. For instance use one triplet for baseline evaluation, one for stratified behavior probes, four for frozen-policy evaluation/improvement cycles and two for repeat diagnostics. Count all of these as training data. Reserve separate evaluation tapes and report their cost. If profiling limits the pilot, compare MC-only against A on exactly the same trajectories and B on a small set of paired continuations. A rigorous branch learner or a mature MPC is unlikely to be built, tested and confirmed on day one.

**Critic screen.** Evaluate a frozen deployed policy on held-out trajectories it actually generates, using the same scale, remaining interval and entropy convention. Report first-decision bias, time-stratified errors, terminal absolute error, and normalized absolute error $\sum|\hat G-G|/\sum|G|$ with near-zero strata in raw units. Use <10% as an initial screen for nontrivial strata, then compare with a state/time-only predictor. A mean predictor of 2,500 s can easily pass a 10% test while missing a 10 s difference. Estimate advantage signs and regret on independent paired action probes. As a diagnostic aim for ≥70% correct signs on independently resolved, materially different pairs and lower mean opportunity loss than the always-$b$ decision. Use a separate pilot to define the action-level indifference band and report unresolved pairs and coverage. Avoid conditioning evaluation on its own noisy signs.

**Policy screen.** Freeze one candidate and evaluate against $b,R,F$, a low-dimensional state rule and real rolling-horizon MPC on the same blocks. Aggregate within demand and block. Advance to two additional training seeds only if the candidate saves at least $\delta$ on the prespecified pooled welfare criterion against each key comparator, respects the per-demand completion and harm budgets, improves over its restricted version under matched shocks, and shows a consistent direction in at least two of three pooled blocks. Treat an uncertain close result as a reason for targeted replication. A clear resource violation or reproducible loss to the cheap rule stops scale-up. The pilot supports no general superiority claim. If the original roadmap is binding, any failure of strict dual superiority in a demand cell also fails **that** gate.

**Budget reality.** At Scout 1's median 17.10 min per SUMO episode, 12 runs cost 3.42 aggregate worker-hours and 54 cost 15.39, excluding MPC and setup. At 107–111 s per learned-policy fast rollout, 24 cost 43–44 min **before** optimizer time. The [native profiles][profiles] and [update rule][updates] imply roughly 6.57 million RLPD and 1.31 million WSRL updates at 24 × 13,686 events, before warm-up adjustments. Benchmark 1,000 updates on the actual machines. Use complete episodes as the stopping unit, disclose actual event counts, cap update/search budgets prospectively and give separate source-configuration sensitivities.

## 7. Strong controls, transfer and confirmation

### Minimum credible comparison matrix

| Priority | Controllers | What the contrast buys |
|---|---|---|
| Before expansion | Zero, gain-one feedback, feedback + causal 60 s, schedule earliness, train-fit retiming, same-actuator table, small causal rule, rolling-horizon MPC | Evidence against predictable timing and elementary live-control explanations. Include a forward Daganzo-inspired rule and the exact sibling heuristics at low cost. |
| Core algorithm claims | Unrestricted versus residual, no offline prior, no continuation training, no completion term, restricted information, A versus B | Separates learning, anchoring, data value, credit, adaptivity and feasibility. Use one-at-a-time ablations of the frozen winner. |
| Common protocol | BC, IQL, CQL, RE-SAC, online-only SAC, WSRL, RLPD | Compare the strongest fixed-log and hybrid alternatives with the same causal contract, per-method search budget and recorded UTD. Freeze losers before confirmation and report the complete dev table. |
| External transit | One asynchronous graph critic with shared actor, then its quantile version or a separate QR-SAC | A risk-neutral quantile mean is the clean base. Label adaptations precisely. IQNC-M includes implicit quantiles and meta-learning. A generic quantile head is a partial comparison. |
| Conditional | H2O+ / unit control and DARC, paired within family | Test the correction hypothesis with everything else fixed. If the ratio gate fails, publish the diagnostic and avoid attributing gains to correction. |

**MPC quality floor.** Optimize an action sequence for the subject and relevant neighboring buses under several common forecast tapes. With a local prediction state $\hat X$, optimize

$$
\min_{\mathbf a\in\mathcal F}\frac1K\sum_{j=1}^K\left[
\int_t^{t+H_M}\widehat q_j(v)\,dv+
\widehat V_{\rm tail}(\widehat X^j_{t+H_M})+
\mu\,\widehat U^j_T\right].
$$

Use passenger-seconds throughout, a tail term excluding the separately priced shortfall, and enforce the same physical and completion requirements. Optimize at least two coupled decisions, propagate queues, open-door service, alighting, capacity, transfers and berth competition. Use nonanticipative first and planned future decisions, e.g. a common open-loop sequence over scenarios followed by replanning. Test a 0/15/30/45/60 s grid plus exact $b$ and local refinement. Look through at least one following service when possible. Search with a beam initialized by $b$, $R$ and the fixed table, execute the first command and repeat. Verify tiny instances by enumeration and test a doubled horizon, beam and runtime. If the stronger search changes the ranking, the short MPC is underpowered. A myopic surrogate or replay of future XML is inadmissible. Report forecast fit, p50/p95 latency, timeout fallbacks, and total solver cost.

**Sibling and prior-work disclosure.** The [published tdag059][sibling] shares Changsha infrastructure. Its 16 inputs, shaped headway reward, 3,374,285 transitions, 18,000 s evaluation, 30,000 direct SUMO decisions for interacting learners and completed-leg outcomes define a different experiment. Its schedule control had particularly strong completed-leg total time. Use two panels. Re-score compatible frozen historical policies on the new passenger ledger with original information and training budgets disclosed. Separately train explicitly labeled common-protocol adaptations. Check the printed adaptive rule $[0.75e_f-0.35e_b]_0^{60}$ against Scout 3's implementation $[0.75[e_f]_+-0.35[e_b]_+]_0^{60}$ for $e_i=T_i-H_i$. Keep distinct until reconciled. Match RE-SAC's pessimistic ensemble, and distinguish the sibling's primary twin-critic WSRL/RLPD from native defaults. Do not convert same-bus logs into chronological network data by relabeling a reward.

[tdag005][sibling2] covers categorical single-agent control on a separate bidirectional model. [The existing cross-fidelity preprint][preprint] already reports the deterministic reserve comparison. Disclose that lineage, overlapping authors, common network assets, distinct logs and any revised validity conclusions. Explain the leakage, historical version mismatch and v6/v7 fidelity correction prominently. [Asynchronous transit RL][async], [distributional transit RL][quant], [shared corridors][shared] and an [offline graph-critic preprint][gmac] already occupy related space. A shared actor or a shared trunk alone is a weak novelty claim. [Rolling-horizon holding][mpc] and [corridor entrance control][merge] motivate two distinct operational benchmarks. [H2O+][h2o] and [DARC][darc] motivate the mechanistic ablations.

### Network B with identifiable stress factors

Generate a single network manifest, isolated from Changsha, and compile it into both simulators. Use two branching bidirectional lines with 3 approach + 6 common + 3 exit stops per direction, four directional services, signals and independent traffic. Stagger line departures by $H/2$ for equal line headways. Start at 500 m spacing and 50 seats. Vary the common-line passenger fraction, through riders and an explicit transfer stream. Implement physical shared queues, line-specific eligibility, capacity-limited boarding, a finite berth and a generous-berth sensitivity. Add a cheap merge control. If a bus is early relative to the last common eligible departure, hold by $[\kappa/(\sum_\ell f_\ell)-g_{\rm trunk}]_0^{60}$ at entry, with $f_\ell$ in buses/s and $g_{\rm trunk}$ elapsed seconds. Tune $\kappa$ on development only. Include line-specific as well as combined headways.

For independent factors define target offered flow per vehicle $B_0$ at a reference trunk stop and through-to-local ratio $\rho$. For a planned total pressure $B_0$, set through flow per bus $B_0\rho/(1+\rho)$ and new boarders $B_0/(1+\rho)$. Convert to hourly OD rates using the combined frequency for flexible riders and line frequency for captive riders. Construct upstream and downstream ODs with that cut in mind. Verify achieved values under zero holding, report saturation and unserved demand, and never classify policy effects by post-action load. Treat demand factors as **load relative to supply** if rates scale with frequency. Add a fixed-hourly-demand slice to identify actual frequency changes. Do not let frequency, trip length and crowding collapse into a single axis.

First run the eight low/high corners and center of $H\in\{180,360,600\}$ s, $\rho\in\{0.5,2,5\}$ and pressure multiplier $\{0.6,1,1.4\}$, with nominal pressure e.g. $0.8C$ at the center. The upper corner stresses infeasibility. Report a seat-cut lower bound on unmet demand before testing constraints. Add 300/800 m and 30/80-seat checks at the center and near reversals. Expand to 27 only for the winner and strongest controls. The nine-cell screen cannot identify all nonlinear interactions.

Freeze A → A and A → B with the same weights, units, normalization, architecture and threshold choices before viewing B outcomes. Use only declared B timetable/geometry and available forecasts. If B-specific logs are fitted, report that as calibration-assisted transfer alongside strict zero-shot. B → B uses separate calibration/train/development/test days. Independent B SUMO can test frozen A directly before a B training simulator exists. Parameterize the [12-way encoder][net], station indices, 16-event cap, network hashes, traffic light assumptions, speed-profile grid, capacity and trip counts. An ID-invariant actor also needs invariant tie handling, network-size normalization, topology and interpretable physical features.

### Confirmation contract

For a fixed comparator $r$ use $D^Y_{ibd}=Y^L_{ibd}-Y^r_{ibd}$ with block $i$, training seed $b$ and demand $d$. Form $\bar D_i=\sum_d p_d B^{-1}\sum_b D^Y_{ibd}$. Evaluate deterministic rules once per block–demand. Show raw within-cell seed SD and block-level paired differences. With independent scenario blocks and a fixed ensemble, block inference is conditional on the trained policies. To generalize over training randomness use a crossed seed-by-block analysis or two-way resampling and display leave-one-seed-out sensitivity. There are neither 150 independent blocks nor independent demand draws within a reused block.

For a **mean** superiority claim require the one-sided upper confidence bound of $E[\bar D]$ below $-\delta$ against each locked key comparator. For each demand require the upper bound of $E[u_L-u_r]$ below $m_d$ and of excess $Y$ below the harm margin. If demanding strict dual superiority everywhere, require both excess-cost upper bounds below zero for every comparator and demand. A prespecified conjunction can use an intersection–union test. Adjust individual discovery claims across arms or cells, for example by Holm. An exact sign test addresses block win probability. Mean seconds require separate inference. Three unanimous independent blocks yield one-sided $p=0.125$ and cannot prove superiority.

Estimate variance on separate development blocks, account for training-seed variation and size confirmation for the hardest contrast. Under a normal approximation $n\approx[(z_{1-\alpha}+z_{1-\beta})s_D/(g-\delta)]^2$ for a true gain $g>\delta$. At one-sided 5%, 80% power, $s_D=20$ and $g-\delta=10$ s, about 25 blocks are needed before small-sample and joint-power adjustments. This is an illustrative design calculation. Keep old v20 seeds historical, never choose checkpoints on confirmation and register the consequences of an inconclusive or unfavorable result.

**Publication decision.** A substantial retiming effect and a small extra welfare effect can still make a good operations paper if the boundary is identified honestly. If the controller only matches MPC but is cheaper, require a predeclared welfare and completion noninferiority test plus measured computational benefit. If it cannot beat a comparably informed small rule, do not sell it as a learning advance. Both engines are simulations. Field welfare remains unverified.

## Appendix. Reproduce the numerical audit

Use the [pinned intervention archive][archive]. Save the Python block as `reproduce.py` and supply that JSON file as the sole argument. It uses Python 3.9+ and the standard library. It outputs the 21 rows to standard output and comparative policy diagnostics to standard error. The accompanying CSV uses seconds per departed person except for completion (pp), hold (seconds per decision), counts and flags. Lower ΔY means improvement. The last column uses only SUMO blocks 5–9. Single-engine intervals use the two-sided t critical value with nine degrees of freedom on paired policy-minus-zero differences. Gap limits are the original 10,000-draw percentile intervals rescaled by the archived denominator. All intervals are pointwise and conditional on the historical generators. They do not cover selection, model misspecification or all cells jointly.

```python
"""Usage: python3 reproduce.py path/to/intervention_fidelity_audit_v7_formal_v3.json > audit.csv"""
import csv, json, math, sys
from statistics import fmean, stdev
from collections import defaultdict

with open(sys.argv[1], encoding="utf-8") as fh:
    data = json.load(fh)
keys = ["generalized_seconds_per_person", "wait_seconds_per_person",
        "in_vehicle_seconds_per_person", "completion_rate", "mean_hold_seconds"]
def index(records, field):
    cells = defaultdict(dict)
    assert len(records) == 240
    for r in records:
        d, p, i = float(r["demand_scale"]), r["policy_name"], r[field]
        v = tuple(r["metrics"][k] for k in keys)
        assert i not in cells[d, p] and abs(v[0]-2*v[1]-v[2]) < 1e-8
        cells[d, p][i] = v
    assert len(cells) == 24
    return cells
S = index(data["simulator_episodes"], "simulator_seed")
M = index(data["sumo_rows"], "realization_block_id")
assert S.keys() == M.keys()
def delta(A, d, p, q="zero", k=0, minimum=0):
    u, b = A[d,p], A[d,q]
    assert u.keys() == b.keys() and len(b) == 10
    return [u[i][k] - b[i][k] for i in sorted(b) if i >= minimum]
def interval(x):
    h = 2.2621571628540993 * stdev(x) / math.sqrt(10)
    return fmean(x)-h, fmean(x)+h

w = csv.writer(sys.stdout, lineterminator="\n")
w.writerow(("demand policy sim_dY sim_low95_t sim_high95_t sumo_dY sumo_low95_t "
            "sumo_high95_t sim_wins_vs_zero_n10 sumo_wins_vs_zero_n10 sign_flip "
            "dY_gap archived_gap_low95_boot archived_gap_high95_boot gap_2W gap_I "
            "sim_dR_pp sumo_dR_pp gap_R_pp sim_mean_hold_s sumo_mean_hold_s "
            "sumo_dY_blocks5_9").split())
for d, p in sorted(S):
    if p == "zero":
        continue
    x, y = delta(S,d,p), delta(M,d,p)
    g = data["comparison"]["comparisons"][format(d,"g")][p]["metrics"][keys[0]]
    lo, hi = (v*g["sumo_zero_mean"] for v in g["gap_bootstrap_95_ci"])
    def mean(A, k):
        return fmean(delta(A,d,p,k=k))
    gap = fmean(x)-fmean(y)
    dw, di = 2*(mean(S,1)-mean(M,1)), mean(S,2)-mean(M,2)
    assert abs(gap-g["response_gap"]) < 1e-8 and abs(gap-dw-di) < 1e-8
    out = [d,p,fmean(x),*interval(x),fmean(y),*interval(y),
           sum(v<0 for v in x),sum(v<0 for v in y),int(fmean(x)*fmean(y)<0),
           gap,lo,hi,dw,di,100*mean(S,3),100*mean(M,3),100*(mean(S,3)-mean(M,3)),
           mean(S,4),mean(M,4),fmean(delta(M,d,p,minimum=5))]
    w.writerow([round(v,6) if isinstance(v,float) else v for v in out])
for d in [0.75, 1.0, 1.25]:
    actions = sorted(p for scale,p in S if scale == d)
    selected = min(actions, key=lambda p: fmean(delta(S,d,p)))
    for i in (0,5):
        scores = {p:fmean(delta(M,d,p,minimum=i)) for p in actions}
        print(d, "SUMO blocks", i, "to 9", selected, min(scores,key=scores.get),
              "empirical regret", round(scores[selected]-min(scores.values()),3),
              file=sys.stderr)
    for name,engine in [("fast",S),("SUMO",M)]:
        b = delta(engine,d,"random-hurdle-p0.5-beta1-3","headway-gain-0.5")
        c = delta(engine,d,"random-hurdle-p0.5-beta1-3","headway-gain-0.5",3)
        print(d, name, "Beta minus gain 0.5, seconds and pp",
              round(fmean(b),3), round(100*fmean(c),3), file=sys.stderr)
```

[sibling]: https://doi.org/10.1093/tse/tdag059
[sibling2]: https://doi.org/10.1093/tse/tdag005
[preprint]: https://arxiv.org/abs/2609.39868
[async]: https://arxiv.org/abs/2105.00376
[quant]: https://arxiv.org/abs/2111.01946
[shared]: https://doi.org/10.1016/j.trc.2023.104309
[gmac]: https://arxiv.org/abs/2610.14632
[mpc]: https://doi.org/10.1016/j.trb.2012.04.005
[merge]: https://doi.org/10.1016/j.tra.2025.104752
[h2o]: https://arxiv.org/abs/2309.12716
[darc]: https://arxiv.org/abs/2006.13916
[registered]: https://github.com/erzhu419/H2Oplus/blob/803a861e65837091916afe7061afd3b9a70ae838/paper/CLAIM_EVIDENCE_MAP_V20.md#L6-L58
[boot]: https://github.com/erzhu419/H2Oplus/blob/803a861e65837091916afe7061afd3b9a70ae838/reproducibility/audit_simulator_intervention_fidelity_v7.py#L456-L543
[fidelity]: https://github.com/erzhu419/H2Oplus/blob/803a861e65837091916afe7061afd3b9a70ae838/bus_h2o/calibrated_env/fidelity_audit_v7_formal_v4.json#L44-L78
[neighbours]: https://github.com/erzhu419/H2Oplus/blob/803a861e65837091916afe7061afd3b9a70ae838/bus_h2o/sumo_env/rl_bridge.py#L1273-L1362
[rule]: https://github.com/erzhu419/H2Oplus/blob/803a861e65837091916afe7061afd3b9a70ae838/SimpleSAC/evaluate_transit_v19_completion_safety_reserve.py#L80-L132
[parent]: https://github.com/erzhu419/H2Oplus/blob/803a861e65837091916afe7061afd3b9a70ae838/SimpleSAC/evaluate_transit_v17_tail_service_reserve.py#L65-L108
[cal]: https://github.com/erzhu419/H2Oplus/blob/803a861e65837091916afe7061afd3b9a70ae838/SimpleSAC/evaluate_transit_v16_headway_reserve.py#L42-L85
[demgen]: https://github.com/erzhu419/H2Oplus/blob/803a861e65837091916afe7061afd3b9a70ae838/reproducibility/build_passenger_scenarios.py#L35-L85
[balance]: https://github.com/erzhu419/H2Oplus/blob/803a861e65837091916afe7061afd3b9a70ae838/SimpleSAC/transit_v5/evaluation.py#L14-L54
[gap]: https://github.com/erzhu419/H2Oplus/blob/803a861e65837091916afe7061afd3b9a70ae838/reproducibility/h2oplus_v19_completion_safety_design_audit_v2.json#L34-L50
[fleet]: https://github.com/erzhu419/H2Oplus/blob/803a861e65837091916afe7061afd3b9a70ae838/bus_h2o/sumo_env/rl_bridge.py#L1539-L1599
[prefix]: https://github.com/erzhu419/H2Oplus/blob/803a861e65837091916afe7061afd3b9a70ae838/SimpleSAC/evaluate_transit_v7.py#L779-L867
[conditioning]: https://github.com/erzhu419/H2Oplus/blob/803a861e65837091916afe7061afd3b9a70ae838/bus_h2o/datasets_v7/formal_v2_full/reward_conditioning_v7_formal_v2.json#L456-L500
[backup]: https://github.com/erzhu419/H2Oplus/blob/803a861e65837091916afe7061afd3b9a70ae838/SimpleSAC/transit_v3/trainer.py#L557-L585
[snapfast]: https://github.com/erzhu419/H2Oplus/blob/803a861e65837091916afe7061afd3b9a70ae838/bus_h2o/envs/all_lines_sim_env.py#L176-L182
[snapsumo]: https://github.com/erzhu419/H2Oplus/blob/803a861e65837091916afe7061afd3b9a70ae838/bus_h2o/envs/all_lines_sumo_env.py#L56-L61
[clip]: https://github.com/erzhu419/H2Oplus/blob/803a861e65837091916afe7061afd3b9a70ae838/bus_h2o/mdp_contract_v7.py#L273-L335
[headway]: https://github.com/erzhu419/H2Oplus/blob/803a861e65837091916afe7061afd3b9a70ae838/SimpleSAC/transit_v4/policies.py#L32-L55
[dataset]: https://github.com/erzhu419/H2Oplus/blob/803a861e65837091916afe7061afd3b9a70ae838/bus_h2o/datasets_v7/formal_v2_full/transit_smdp_v7_formal_v2.h5.summary.json#L470-L507
[leak]: https://github.com/erzhu419/H2Oplus/blob/803a861e65837091916afe7061afd3b9a70ae838/bus_h2o/sumo_env/rl_bridge.py#L480-L484
[fastlambda]: https://github.com/erzhu419/H2Oplus/blob/803a861e65837091916afe7061afd3b9a70ae838/bus_h2o/envs/all_lines_sim_env.py#L94-L103
[collect]: https://github.com/erzhu419/H2Oplus/blob/803a861e65837091916afe7061afd3b9a70ae838/collect_policy/collect_transit_v7.py#L199-L210
[myopic]: https://github.com/erzhu419/H2Oplus/blob/803a861e65837091916afe7061afd3b9a70ae838/SimpleSAC/transit_v4/policies.py#L58-L115
[schema]: https://github.com/erzhu419/H2Oplus/blob/803a861e65837091916afe7061afd3b9a70ae838/collect_policy/build_transit_v7_dataset.py#L693-L727
[ratio]: https://github.com/erzhu419/H2Oplus/blob/803a861e65837091916afe7061afd3b9a70ae838/SimpleSAC/transit_v3/domain_ratio.py#L17-L30
[speed]: https://github.com/erzhu419/H2Oplus/blob/803a861e65837091916afe7061afd3b9a70ae838/bus_h2o/sim_core/sim.py#L1155-L1190
[split]: https://github.com/erzhu419/H2Oplus/blob/803a861e65837091916afe7061afd3b9a70ae838/SimpleSAC/transit_v3/replay_buffer.py#L314-L332
[sampler]: https://github.com/erzhu419/H2Oplus/blob/803a861e65837091916afe7061afd3b9a70ae838/SimpleSAC/transit_v7/sampler.py#L175-L191
[ties]: https://github.com/erzhu419/H2Oplus/blob/803a861e65837091916afe7061afd3b9a70ae838/collect_policy/collect_transit_v7.py#L144-L150
[tiessim]: https://github.com/erzhu419/H2Oplus/blob/803a861e65837091916afe7061afd3b9a70ae838/SimpleSAC/transit_v7/sampler.py#L43-L49
[act]: https://github.com/erzhu419/H2Oplus/blob/803a861e65837091916afe7061afd3b9a70ae838/bus_h2o/sumo_env/rl_bridge.py#L963-L992
[step]: https://github.com/erzhu419/H2Oplus/blob/803a861e65837091916afe7061afd3b9a70ae838/bus_h2o/sumo_env/rl_bridge.py#L1119-L1129
[fallback]: https://github.com/erzhu419/H2Oplus/blob/803a861e65837091916afe7061afd3b9a70ae838/bus_h2o/sumo_env/rl_bridge.py#L1377-L1386
[prewrite]: https://github.com/erzhu419/H2Oplus/blob/803a861e65837091916afe7061afd3b9a70ae838/bus_h2o/sim_core/bus.py#L283-L305
[presence]: https://github.com/erzhu419/H2Oplus/blob/803a861e65837091916afe7061afd3b9a70ae838/bus_h2o/sim_core/bus.py#L684-L717
[tick]: https://github.com/erzhu419/H2Oplus/blob/803a861e65837091916afe7061afd3b9a70ae838/bus_h2o/sim_core/bus.py#L593-L618
[doors]: https://github.com/erzhu419/H2Oplus/blob/803a861e65837091916afe7061afd3b9a70ae838/bus_h2o/sim_core/bus.py#L234-L263
[od]: https://github.com/erzhu419/H2Oplus/blob/803a861e65837091916afe7061afd3b9a70ae838/bus_h2o/calibrated_env/simulator_demand_calibration.json#L1-L16
[leg]: https://github.com/erzhu419/H2Oplus/blob/803a861e65837091916afe7061afd3b9a70ae838/bus_h2o/sim_core/sim.py#L1274-L1326
[injection]: https://github.com/erzhu419/H2Oplus/blob/803a861e65837091916afe7061afd3b9a70ae838/bus_h2o/sim_core/sim.py#L1328-L1343
[runtime]: https://github.com/erzhu419/H2Oplus/blob/803a861e65837091916afe7061afd3b9a70ae838/bus_h2o/sim_core/bus.py#L322-L353
[profiles]: https://github.com/erzhu419/H2Oplus/blob/803a861e65837091916afe7061afd3b9a70ae838/SimpleSAC/transit_v3/protocols.py#L233-L313
[updates]: https://github.com/erzhu419/H2Oplus/blob/803a861e65837091916afe7061afd3b9a70ae838/SimpleSAC/train_transit_v3.py#L391-L405
[net]: https://github.com/erzhu419/H2Oplus/blob/803a861e65837091916afe7061afd3b9a70ae838/SimpleSAC/transit_v7/networks.py#L25-L78
[archive]: https://github.com/erzhu419/H2Oplus/blob/803a861e65837091916afe7061afd3b9a70ae838/bus_h2o/calibrated_env/intervention_fidelity_audit_v7_formal_v3.json
[blue]: https://github.com/erzhu419/H2Oplus/blob/803a861e65837091916afe7061afd3b9a70ae838/workflow/01_brainstorm/route_a_blueprint.md
[road]: https://github.com/erzhu419/H2Oplus/blob/803a861e65837091916afe7061afd3b9a70ae838/workflow/ROADMAP.md
[s1]: https://github.com/erzhu419/H2Oplus/blob/803a861e65837091916afe7061afd3b9a70ae838/workflow/00_scouting/scout_1_report.md
[s2]: https://github.com/erzhu419/H2Oplus/blob/803a861e65837091916afe7061afd3b9a70ae838/workflow/00_scouting/scout_2_report.md
[s3]: https://github.com/erzhu419/H2Oplus/blob/803a861e65837091916afe7061afd3b9a70ae838/workflow/00_scouting/scout_3_report.md
