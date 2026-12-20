# Forensic audit — Route A methodological overhaul

**Repository** `H2Oplus` · **Commit** `e5f1f4fb` · **Mode** Read-only

I inspected the implementation, training logs, archived checkpoints, HDF5 dataset, evaluation results and deployment records. I also verified asset availability directly on all three remote nodes and performed in-memory numerical diagnostics. No files were modified.

## Executive findings

| Finding | Verdict |
|---|---|
| Raw RL underperformance | Predominantly excessive holding, with substantial seed-dependent action instability |
| Critic reliability | Severe long-horizon value miscalibration, including demonstrable terminal prediction errors |
| Discriminator failure | Critically confounded by simulator demand and trajectory partitioning |
| Reviewer 1 random-split check | **Locally feasible and provisionally completed** |
| Dataset and checkpoints | All required training assets exist locally |
| Residual RL | Technically feasible without redesigning either simulator |
| Completion-aware learning | Exact journey-level terminal constraints are feasible with existing accounting |

**My recommendation is to prioritize residual control, long-horizon credit assignment and balanced simulator coverage before attempting to rescue importance weighting.**

### Citation shorthand

The following repository-relative prefixes are used throughout.

- `R/` = `reproducibility/`
- `D/` = `bus_h2o/datasets_v7/formal_v2_full/`
- `B{s}/` = `reproducibility/h2oplus_v14_terminal_taper_results/branches_v1/h2oplus_v14_terminal_quarter_seed{s}/`
- `F/` = `reproducibility/h2oplus_v20_formal_confirmation_results/evaluation_v4/single_jtl110gpu/`
- `P/` = `paper/TITS_Bus_Holding_Complete/`
- `A` = `bus_h2o/calibrated_env/intervention_fidelity_audit_v7_formal_v3.json`

---

## 1. Why the raw learned policy lost to classical feedback

### 1.1 Direct explanation of the 103.46-second gap

I independently aggregated all 150 raw-actor confirmation episodes and matched them against the 30 deterministic classical episodes, averaging the five learned seeds within each scenario.

| Metric | Classical \(h_H\) | Raw v14 RL | RL − classical |
|---|---:|---:|---:|
| Generalized time, s/pax | 2,519.73 | 2,623.19 | **+103.45** |
| Waiting time, s/pax | 736.87 | 693.89 | −42.98 |
| In-vehicle time, s/pax | 1,046.00 | 1,235.42 | **+189.42** |
| Completion | 95.942% | 96.453% | +0.511 pp |
| Mean hold, s/decision | 1.24 | 14.80 | +13.56 |
| Nonzero hold rate | 12.25% | 56.85% | +44.60 pp |

The objective is \(Y=2W+I\). Thus,

\[
\Delta Y=2(-42.9837)+189.4216
=\boxed{103.4541\ \mathrm{s/pax}}.
\]

The reported 103.46 comes from subtracting the rounded controller means.

**The raw policy saves waiting time but imposes disproportionately large onboard delays.** It loses in all 30 matched scenario cells after seed averaging.

The problem is particularly pronounced under lower demand.

| Demand multiplier | Raw RL penalty, s/pax |
|---|---:|
| 0.75 | +169.18 |
| 1.00 | +115.50 |
| 1.25 | +25.68 |

**Evidence**

- `P/data/figure_source/classical_controller_means.csv:1–5`
- `P/data/classical/summary.json:15–1094`
- `R/h2oplus_v20_formal_confirmation_results/formal_confirmation_analysis_v1.json:149–163,1363–6279`
- `F/v20-formal-confirmation-01/h2oplus-v14-terminal-quarter-seed6201-events000025000/demand_0p75_jitter120s_seed8201/sumo_seed8101.json:1167–1177,1805–1841` and corresponding 149 results.
- Classical holding statistics were additionally computed from the 30 remote `paper/revision_v2_20261031/remote_results/*/*/classical-headway.json:1167–1177` files on `jtl110gpu`.

### 1.2 Hurdle actor and action instability

The five trained actors behave remarkably differently.

| Seed | Mean hold (s) | Nonzero rate | \(Y\) (s/pax) |
|---|---:|---:|---:|
| 6201 | 20.67 | 92.26% | 2,614.20 |
| 6202 | **0.26** | **2.14%** | 2,530.17 |
| 6203 | 7.68 | 31.07% | 2,594.91 |
| 6204 | 15.19 | 68.24% | 2,636.19 |
| 6205 | **30.18** | **90.54%** | 2,740.47 |

These are recomputed confirmation results from the same 150 files cited above.

The actor implements

\[
p_\phi(s)=\sigma(g_\phi(s)),\qquad
h_\phi(s)=
\begin{cases}
0 & p_\phi(s)<0.5,\\
60\sigma(\mu_\phi(s)) & p_\phi(s)\geq0.5.
\end{cases}
\]

Training uses a Bernoulli gate and a continuous logistic-normal positive branch. Evaluation hard-thresholds the gate at 0.5.

- `SimpleSAC/transit_v7/networks.py:149–188`
- `SimpleSAC/transit_v4/networks.py:35–43,73–78,114–145,198–218`
- `SimpleSAC/evaluate_transit_v14_terminal_taper.py:175–182`

**Additional checkpoint probe.** On the same 16,384 randomly sampled offline states, the deterministic positive-action rate ranged from 4.45% to 80.67% across seeds. For seed 6205, 72.71% of gate probabilities fell between 0.4 and 0.6. Even when classical feedback prescribed zero holding, this actor held approximately 80% of the time.

This demonstrates substantial sensitivity to deterministic gate thresholding.

The effective target entropy is indeed zero. Across the final logged minibatches of the five seeds, mean temperature was 0.0110, mean hybrid entropy was 0.877 and mean hold probability was 0.512.

- `B6201/metadata.json:604–651`
- `B6201/summary.json:182–185` overrides the nominal profile value of −1.
- `B{6201…6205}/metrics.jsonl:40`
- `SimpleSAC/transit_v3/trainer.py:958–1015,1048–1055`

**Interpretation.** There is no universal zero-action collapse. One seed nearly stops holding, whereas others hold almost continuously. The entropy objective does not directly regulate physical holding duration, and deterministic deployment amplifies differences around the probability threshold.

### 1.3 Reward conditioning and critic miscalibration

The actual online target is

\[
y_k=10^{-4}r_k+
(1-z_k)\left[0.1V(s_{k+1})+
0.9B_{\mathrm{soft}}(s_{k+1})\right],
\]

with unit nonterminal discount, twin-critic minimum, entropy backup and Huber loss.

- `bus_h2o/mdp_contract_v7.py:114–126,148–153,568–580,607–632`
- `SimpleSAC/transit_v3/trainer.py:439–490,559–586,1259–1277`
- `B6201/metadata.json:619–649`

| Quantity | Verified value |
|---|---:|
| Mean decisions per offline episode | 13,686.33 |
| Mean scaled reward | −0.2931 |
| Median absolute scaled reward | 0.1359 |
| Largest absolute scaled reward | 860.63 |
| Mean scaled episode return | **−4,011.32** |
| Terminal rows | 240 / 3,284,718 |
| Zero-duration rows | 1,025,206 (31.21%) |
| Final logged mean data Q, five-seed average | **−47.71** |

Sources: `D/reward_conditioning_v7_formal_v2.json:457–513`, `D/transit_smdp_v7_formal_v2.h5.summary.json:474–507`, `B{6201…6205}/metrics.jsonl:40`.

#### Direct critic verification

I loaded the actual five `checkpoints/latest.pt` critics and evaluated their minimum Q on every offline episode's first and terminal transitions.

| Diagnostic | Five-seed result |
|---|---:|
| First-transition mean \(Q_{\min}\) | −0.056 |
| Actual mean logged episode return | −4,011.32 |
| Terminal mean \(Q_{\min}\) | −515.84 |
| Exact terminal mean target | −366.89 |
| Terminal mean absolute error | **157.61** |
| Terminal predictions above exact target | 21.25% |

The terminal comparison is particularly informative because no bootstrap is involved. The first-transition comparison is diagnostic only, since logged behavior returns differ from soft-policy values.

The evidence establishes **poor value calibration and weak long-horizon credit propagation**. It does not establish uniform Q-overestimation. Terminal predictions are predominantly pessimistic.

Another concern is that only 240 transitions carry the entire remaining end-of-horizon cost. They account for 98.07% of the initial reward-only MSE proxy and 20.67% of its Huber counterpart.

`D/reward_conditioning_v7_formal_v2.json:473–490`

**Engineering recommendation**

- Preserve the undiscounted welfare objective.
- Compare one-step TD against multi-step returns, TD(\(\lambda\)) and Monte Carlo auxiliary value regression.
- Normalize returns consistently with the per-passenger evaluation objective.
- Add horizon-stratified critic calibration, terminal-error and action-advantage diagnostics.
- Evaluate terminal-aware replay sampling with appropriate sampling corrections.

Changing \(\kappa\) alone is unlikely to resolve this problem.

### 1.4 Offline dataset quality

The dataset contains eight policies with 30 episodes each. I independently reconstructed the following behavioral performance from the collection summaries.

| Behavior | Mean hold (s) | Collection \(Y\) (s/pax) |
|---|---:|---:|
| Zero | 0.00 | 2,535.93 |
| Headway gain 0.05 | 0.21 | 2,532.22 |
| Headway gain 0.10 | 0.34 | 2,529.99 |
| Headway gain 0.25 | 0.62 | 2,528.22 |
| Headway gain 0.50 | 0.88 | **2,525.28** |
| Myopic welfare | 0.14 | 2,534.93 |
| Random hurdle Beta | 7.53 | 2,561.06 |
| Random hurdle uniform | 15.01 | 2,635.06 |

These are collection-environment results, separate from confirmation results.

Overall, **80.22% of offline actions are exactly zero**, mean holding is 3.09 seconds, and the classical gain-1 controller is absent.

- `D/combined_matrix_manifest.json:2–58,176–17755`
- `D/transit_smdp_v7_formal_v2.audit.json:4–565,643–663`
- `A:14850–19892`

The dataset provides marginal action coverage, but substantial long-hold experience comes from comparatively poor random policies. IQL's advantage-weighted imitation depends on reliable value estimates, making the critic problem especially consequential.

`SimpleSAC/transit_v3/trainer.py:875–891,1057–1075`

**Recommendation:** augment development data with gain-1 feedback, gain-1 plus completion control, bounded perturbations around those policies and targeted tail-service interventions.

### 1.5 Training history and calibration

The progression from v7 through v14 focused heavily on stabilizing the offline-to-online transition.

| Version | Intervention |
|---|---|
| v7–v8 | Chronological SMDP, IQL initialization, few-shot milestones |
| v9 | Reliability-gated ratio correction |
| v10 | Delayed actor-state/replay interventions and unit weights |
| v11 | Freeze actor and temperature through 10k events |
| v12 | Actor learning-rate release ramp |
| v13 | Parameter anchoring to the 10k actor |
| v14 | Terminal learning-rate taper to 25% |

Relevant implementation: `SimpleSAC/train_transit_v8_fewshot.py:1–5,134`, `transit_v9/trainer.py:49–68`, `transit_v10/trainer.py:55–119`, `transit_v11/trainer.py:22–77`, `transit_v12/trainer.py:31–44`, `transit_v13/trainer.py:136–161`, `transit_v14/trainer.py:154–196` under `SimpleSAC/`.

The v14 candidate failed its development screening gate. Its endpoint was 2,551.61, compared with 2,452.88 for v10 delayed actor and 2,504.74 for v13 proximal strong.

`R/h2oplus_v14_terminal_taper_results/terminal_taper_analysis_v1.json:22–30,331–343`

#### Equation 14 implementation

For raw proposal \(h_\phi\), the implemented calibration is

\[
h_{\text{base}}=
\begin{cases}
\min(h_\phi,\max(h_\phi/8,h_H)),&\rho<0.75,\\
h_\phi/8,&\rho\geq0.75.
\end{cases}
\]

`SimpleSAC/evaluate_transit_v16_headway_reserve.py:42–86`

The calibration is an inference-time transformation. It cannot increase holding above the raw proposal, and a zero raw proposal remains zero.

The development evidence strongly supports excessive duration as a failure mechanism.

| Same frozen actors | Development \(Y\) |
|---|---:|
| Raw v14 | 2,551.61 |
| v15, multiply holding by 1/8 | 2,411.04 |
| v16, 1/8 plus headway reserve | 2,408.79 |

Sources: `R/h2oplus_v15_hold_calibration_results/hold_calibration_analysis_v1.json:337–349`, `R/h2oplus_v16_headway_reserve_results/headway_reserve_analysis_v1.json:337–346`.

The later v17/v19 completion floors are separate interventions capable of increasing holding.

`SimpleSAC/evaluate_transit_v17_tail_service_reserve.py:41–108`, `SimpleSAC/evaluate_transit_v19_completion_safety_reserve.py:55–132`.

---

## 2. Discriminator failure and Reviewer 1 Comment 3

### 2.1 Actual architecture

The relevant implementation is `TransitDynamicsRatioV7`, inherited from `FactoredDynamicsRatio`.

| Component | Actual implementation |
|---|---|
| Raw/canonical state | 245 / 229 dimensions |
| State representation | Five global features, 16 simultaneous-event slots |
| Slot encoder | 27-dimensional input, 128-dimensional embedding |
| Fusion | Five pooled views plus global prefix → 256 |
| Marginal classifier | \([f(s),a]\), 257 inputs |
| Joint classifier | \([f(s),a,f(s'),\Delta t/24000]\), 514 inputs |
| Classifier heads | 128–128, LayerNorm, SiLU |
| Parameters | 385,282, independently counted |
| Training | Balanced BCE, Adam \(10^{-4}\), gradient norm clipping 5 |
| Explicit dropout / weight decay | None |

Sources:

- `SimpleSAC/transit_v7/networks.py:25–85,100–146,292–317`
- `SimpleSAC/transit_v3/networks.py:40–65`
- `SimpleSAC/transit_v3/domain_ratio.py:38–83,108–197`

The conditional log ratio is the difference between joint and marginal classifier logits. Raw weights exponentiate that difference after numerical clipping to \([-30,30]\).

**The final v14 learner uses unit TD weights.** The classifier failure therefore cannot directly explain v14's optimization failure.

`SimpleSAC/transit_v10/trainer.py:55–86,107–119`

### 2.2 Critical discovery — the split confounds demand with domain generalization

The offline discriminator holdout groups complete demand-realization/SUMO-seed pairs. The online holdout assigns trajectory IDs satisfying `trajectory_id % 5 == 1`.

`SimpleSAC/transit_v3/replay_buffer.py:17–64,249–262,314–332`

The simulator demand schedule cycles through \(0.75,1.0,1.25\) by episode.

`SimpleSAC/transit_v7/sampler.py:175–191`, `B6201/metadata.json:485–490`.

However, the 25k interaction budget covers fewer than two episodes.

| Actual simulator replay | Discriminator usage |
|---|---|
| Trajectory 0, 13,663–13,682 rows, demand 0.75 | Training |
| Trajectory 1, 11,316–11,335 rows, demand 1.00 | Validation |
| Demand 1.25 | **Never reached** |

I verified these counts directly in all five full checkpoint replay payloads. The second trajectory ends around 68% of its horizon.

The offline holdout contains 48 complete episodes and 656,916 rows. The simulator side has only one training trajectory and one partial validation trajectory per seed.

Demand directly affects both observed arrival rates and calibrated speed profiles.

`bus_h2o/envs/all_lines_sim_env.py:93–103`, `bus_h2o/sim_core/sim.py:1172–1188`.

**This is the strongest identified discriminator failure mechanism.** Demand shift, episode identity, policy drift and horizon coverage are inseparable under the existing design.

It also exposes an important RL limitation. The online actor learns from a very narrow simulator experience distribution.

### 2.3 Published AUC comparison needs correction

The reported training AUC is taken from ratio pretraining, whereas validation AUC comes from the final training checkpoint.

`R/audit_h2oplus_v17_data_environment_convergence_v1.py:376–384`, `SimpleSAC/train_transit_v3.py:2665–2685,2915–2920`.

The archived numbers are correct, but the comparison mixes evaluation times.

I therefore performed a matched-checkpoint inference audit using 8,192 transitions per domain and partition, across all five final checkpoints.

| Diagnostic | Mean joint AUC |
|---|---:|
| Published training minibatch | 0.9477 |
| Published final validation minibatch | 0.4520 |
| **Final checkpoint, training partitions** | **0.9540** |
| **Final checkpoint, held-out partitions** | **0.4502** |
| Hold out SUMO only | 0.9546 |
| Hold out simulator only | **0.4515** |

The degradation follows the simulator partition almost entirely.

The marginal classifier also deteriorates from 0.9360 to 0.4480. This indicates a strong state-action distribution problem before any attempt to estimate transition differences.

Mean raw ESS fraction was 2.14% on the larger diagnostic samples, compared with the published 6.15% on 256-row validation minibatches. ESS estimates are sensitive to sample size and extreme weights.

Published evidence: `R/h2oplus_v17_data_environment_convergence_audit_v1.json:439–472`.

### 2.4 Random-transition split — completed exploratory check

**Yes, the required files are local.** I ran fresh paired discriminator fits entirely in memory using the existing v7 network and BCE update implementation.

Protocol:

- Five seeds, 6201–6205.
- 163,840 sampled offline transitions and each seed's archived simulator replay.
- Identical initialization and partition sizes between comparisons.
- 512 Adam updates, 128 transitions per domain per update.
- Evaluation on 4,096 transitions per domain per partition.

| Split | Train AUC | Held-out AUC |
|---|---:|---:|
| Original grouped split | 0.8584 | **0.4306** |
| Random transition split | 0.8197 | **0.8191** |

This answers the immediate feasibility question and provides preliminary evidence for Reviewer 1. Random splitting restores apparent classification performance because both partitions contain experience from the same simulator trajectories.

**Limitation:** this is a short diagnostic refit using static replay and functional Adam in memory. The archived learner performed 6,000 ratio optimizer updates. A publication-quality replication should reproduce that budget and record uncertainty across independent episodes.

### 2.5 Recommended compact discriminator

A 16-dimensional joint representation is immediately available.

| Features | Dimensions |
|---|---:|
| Forward/backward headway ratios | 2 |
| Forward/backward target headways | 2 |
| Forward/backward presence flags | 2 |
| Stranded/capacity and onboard/capacity | 2 |
| Eligible demand per target headway/capacity | 1 |
| Base dwell | 1 |
| Executed action | 1 |
| Next headway ratios and presence flags | 4 |
| Elapsed time | 1 |
| **Total** | **16** |

`bus_h2o/mdp_contract_v7.py:68–104,273–348`.

The current and next events can belong to different buses. The chronological sampler explicitly serializes simultaneous network decisions.

`SimpleSAC/transit_v7/sampler.py:317–358`.

Consequently, next-event headways must be interpreted as network-transition features. Estimating the controlled bus's physical response requires an additional same-bus event linkage.

**Recommended redesign**

1. Collect multiple complete trajectories at every demand level in both train and validation.
2. Match behavior policies, demand and horizon coverage across domains.
3. Compare regularized logistic regression, a small 32–32 MLP and the original structured model.
4. Diagnose zero-duration transitions separately.
5. Report AUC, Brier score, calibration, log-weight quantiles and ESS on fixed held-out samples.
6. Retain unit weights until independent validation demonstrates reliable correction.

The existing v9 reliability gate is reusable, although its archived intervention never activated.

`SimpleSAC/transit_v9/trainer.py:49–68`, `R/h2oplus_v9_adaptive_results/adaptive_analysis_v3.json:80–86`.

---

## 3. Asset and compute inventory

### 3.1 Verified local and remote availability

I checked remote file and directory existence through read-only SSH.

| Asset | Local | jtl110gpu | jtl110gpu2 | jtl311linux |
|---|---|---|---|---|
| Full v7 HDF5 | Yes | Yes | Yes | Backup |
| Calibrated simulator | Yes | Yes | Yes | Backup |
| Full v14 training checkpoints | All five | 6201/03/05 | 6202/04 | Unverified |
| Exported v14 actors | All five | All five | Training branches | All five in backup |
| v20 development scenarios | Yes | Yes | Unverified | Backup |
| Frozen v20 confirmation | Yes | Yes | Unverified | Unverified |

#### Local paths

**Offline dataset**

`bus_h2o/datasets_v7/formal_v2_full/transit_smdp_v7_formal_v2.h5`

- 589,504,302 bytes.
- 240 trajectories, 3,284,718 transitions.
- Verified SHA-256 `6724dc9fd00f983d93fe5216bf559ccbdf4bbb70f1f31b7fc1b5146387b93899`.

`D/transit_smdp_v7_formal_v2.h5.summary.json:474–507`.

**Checkpoints**, for each seed 6201–6205:

| Path under `B{s}/` | Contents |
|---|---|
| `v14_policies/online_events_000025000.pt` | Deployable actor |
| `v14_checkpoints/online_events_000025000.pt` | Networks, optimizers, RNG |
| `checkpoints/latest.pt` | Full learner including online replay |
| `checkpoints/runtime_epoch000040.pkl` | Simulator runtime state |

All five full checkpoint hashes match their recorded summaries.

`B6201/v14_policies/policy_manifest.json:4–23`, `SimpleSAC/train_transit_v14_terminal_taper.py:881–925`, `SimpleSAC/transit_v3/trainer.py:1588–1592`.

**Use `checkpoints/latest.pt` for discriminator reconstruction.**

**Simulator**

- `bus_h2o/calibrated_env/`
- `bus_h2o/envs/all_lines_sim_env.py`
- `bus_h2o/sim_core/`
- `bus_h2o/calibrated_env/segment_runtime_calibration_v7_v4.json`
- `bus_h2o/calibrated_env/observation_speed_profiles_v7_v1.npz`
- `bus_h2o/calibrated_env/simulator_journeys_v1.json`

`B6201/metadata.json:505–506,556–590`.

#### Remote deployment roots

Both GPU hosts use repository root `/home/erzhu419/mine_code/sumo-rl/H2Oplus`.

| Purpose | Repository-relative remote path |
|---|---|
| Training data and simulator | `R/deployments/h2oplus_v14_terminal_taper_pilot_v1/workspace/` |
| Training checkpoints | `R/deployments/h2oplus_v14_terminal_taper_pilot_v1/remote_results_v1/h2oplus_v14_terminal_quarter_seed{s}/` |
| v14 evaluation | `R/deployments/h2oplus_v14_terminal_taper_evaluation_v1/workspace/H2Oplus/` |
| v20 development | `R/deployments/h2oplus_v20_full_control_evaluation_v1/workspace/H2Oplus/` |
| v20 confirmation | `R/deployments/h2oplus_v20_formal_confirmation_evaluation_v4/workspace/H2Oplus/` |

Sources: `R/submit_h2oplus_v14_terminal_taper.py:23–29`, `R/sync_h2oplus_v14_terminal_taper_branches_v1.py:31–34`, `R/submit_h2oplus_v20_full_control_evaluation.py:20–22`, `R/submit_h2oplus_v20_formal_confirmation_v4.py:18–27`.

`jtl311linux` contains verified archived workspaces under:

```text
/home/erzhu419/wsl_cleanup_backup_before_delete_20260914
/home/erzhu419/mine_code/sumo-rl/H2Oplus/reproducibility/deployments/
```

The two lines concatenate into one absolute path. The ordinary project root was absent on this node.

`docs/cleanup/2026-09-14-high-confidence-space-reclaim/MANIFEST.md:3–14`, `backup-plan.tsv:16–17,27,65`.

### 3.2 Development versus confirmation scenarios

| Scenario directory under `bus_h2o/` | Local manifests | Purpose |
|---|---:|---|
| `development_scenarios_v8/` | 24 | Earlier development |
| `development_scenarios_v9/` | 6 | Adaptive pilot |
| `development_scenarios_v10/`, `v11/`, `v12/` | 9 each | Actor stabilization |
| `development_scenarios_v18/`, `v19/`, `v20/` | 9 each | Execution-rule development |
| `formal_confirmation_scenarios_v20/v1/` | 30 | Original confirmation |

The v14 evaluation specifically reused `development_scenarios_v12/staged_release_v1/`.

The v20 development design uses demand seeds 7601–7603 and SUMO seeds 7501–7503, with demand multipliers 0.85/1.00/1.15. Confirmation uses 8201–8210 and 8101–8110, with 0.75/1.00/1.25.

`R/h2oplus_v14_terminal_taper_evaluation_source_freeze_v1.json:31–35`, `R/h2oplus_v20_full_control_environment_v1.json:2–40`, `R/h2oplus_v20_formal_confirmation_environment_v1.json:2–110`.

**For Route A, create a fresh independent confirmation set.** The original confirmation outcomes have already informed the redesign.

### 3.3 Measured runtime and expected budget

| Workload | Wall-clock time |
|---|---:|
| Fast simulator, 240 behavioral-policy episodes | **42.05 s median**, 44.90 s mean |
| Fast simulator with learned-policy rollout and replay | Approximately 107–111 s/episode |
| SUMO/libsumo, 150 raw v14 evaluations | **17.10 min median**, 18.85 min mean |
| 50k offline IQL updates | 13.9–22.5 min |
| Shared prefix through 10k events | 4.3–4.6 min |
| v14 continuation from 10k to 25k events | 12.3–15.7 min |
| **Estimated complete training per seed** | **30.6–42.8 min** |

The complete training estimate combines measured phase times because v14 reused previously trained initializers and prefixes. Queueing, transfer and SUMO evaluation are excluded.

Evidence:

- `A:3063–14823`
- `B6201/summary.json:220–238`
- `F/host_execution.json:1088–1094`
- `F/v20-formal-confirmation-01/h2oplus-v14-terminal-quarter-seed6201-events000025000/demand_1_jitter120s_seed8201/sumo_seed8101.json:2582–2586,3368–3372`
- `R/h2oplus_v8_fewshot_results/training/h2oplus_seed6201/timings.json:7`
- `R/h2oplus_v12_staged_release_results/evidence_prefix_v2/scheduler_evidence_prefix_v2.json:31–169`
- `R/h2oplus_v14_terminal_taper_results/evidence_branches_v1/scheduler_evidence_branches_v1.json:256–457`

**Compute implication:** five original-budget training runs require roughly 2.6–3.6 aggregate GPU-hours. A single five-seed, 30-cell SUMO evaluation requires approximately 47 aggregate CPU-worker hours at the observed mean runtime.

SUMO evaluation is the dominant experimental cost.

---

## 4. Residual RL and completion-aware learning feasibility

### 4.1 Exact classical feedback is available in both environments

**Yes.** The existing implementation already computes

\[
h_H(s)=\operatorname{clip}
\left(
\frac{I_b(H_b-T_b)-I_f(H_f-T_f)}{2},
0,60
\right).
\]

The reusable implementation is `headway_balance_hold_seconds_v4()` with gain 1.

| Component | Evidence |
|---|---|
| Classical formula | `SimpleSAC/transit_v4/policies.py:32–55` |
| Existing v7 invocation | `SimpleSAC/evaluate_transit_v7.py:271–289` |
| Fast simulator observations | `bus_h2o/envs/all_lines_sim_env.py:105–165` |
| SUMO adapter | `bus_h2o/envs/all_lines_sumo_env.py:36–51` |
| SUMO physical features | `bus_h2o/envs/sumo_gym_env.py:231–282` |
| Raw-state reconstruction | `bus_h2o/mdp_contract_v7.py:410–447` |

Compute the baseline from raw observations before canonicalization. Canonical headway ratios are clipped and cannot always reconstruct the exact physical baseline.

`bus_h2o/mdp_contract_v7.py:273–288,308–311`.

**Important simulator discrepancy.** The fast simulator computes neighbor information at arrival, while SUMO measures follower availability and position around service completion.

- `bus_h2o/sim_core/bus.py:283–305,410–416,540–548,698–717`
- `bus_h2o/sumo_env/rl_bridge.py:1304–1308,1321–1362`

This deserves a dedicated alignment test. Existing fidelity evidence already contains a policy-response sign reversal at 1.25× demand. Random Beta holding worsened simulated welfare by 40.56 s but improved SUMO welfare by 28.98 s relative to zero holding.

`A:1926,2612,2663–2678`.

### 4.2 Completion-aware reward and constraints

The event-based simulator already has most required accounting.

| Available signal | Implementation |
|---|---|
| Network waiting and onboard counts | `bus_h2o/sim_core/sim.py:597–609` |
| Causal journey loading | `bus_h2o/sim_core/sim.py:776–791` |
| Completed journeys versus transfer legs | `bus_h2o/sim_core/sim.py:1357–1382` |
| Unfinished, waiting, onboard, pending transfers | `bus_h2o/sim_core/sim.py:1383–1433` |
| Terminal journey summary | `bus_h2o/sim_core/sim.py:1561–1565` |
| Stop-level stranded counters | `bus_h2o/sim_core/bus.py:226–263` |
| Boarding during extended holding | `bus_h2o/sim_core/bus.py:600–616` |
| SUMO passenger completion | `SimpleSAC/transit_v5/evaluation.py:14–23,45–54` |

I also verified that all 240 offline collection summaries exist and satisfy `unfinished = departed − completed`. These labels can be joined to offline trajectories without regenerating SUMO data.

`collect_policy/collect_transit_v7.py:512–524,756–764`.

Two implementation caveats matter:

1. Simulator completion currently uses generated journeys. Align the denominator with departed passengers, excluding journeys that have not departed.
2. `stop_strand_l` records remaining queues. Unique denied-boardings require additional departure-time instrumentation keyed by journey, leg and stop visit.

#### Recommended constrained formulation

\[
\min_\pi \mathbb E_\pi[Y],
\qquad
\text{subject to }
\mathbb E_\pi\left[\frac{U_T}{N_{\rm dep}}\right]\leq\epsilon.
\]

Use a separate cost critic and update the nonnegative dual variable after complete episodes:

\[
\lambda\leftarrow
\left[\lambda+\eta_\lambda
\left(\frac{U_T}{N_{\rm dep}}-\epsilon\right)\right]_+.
\]

Preserve the existing physical passenger-time ledger. Append the completion cost once at terminal transition closure, before automatic reset.

`SimpleSAC/transit_v7/sampler.py:227–249,293–310,361–375`.

The current one-complete-episode online budget is inadequate for reliable dual learning.

### 4.3 Clean Residual Hybrid RL implementation

I recommend a bounded signed residual with an identity initialization:

\[
h(s)=\operatorname{clip}
\left[h_H(s)+b\tanh(f_\phi(s)),0,60\right],
\]

starting with \(b=10\) or \(15\) seconds as development candidates. An optional dedicated gate can preserve the classical action exactly.

| File or module | Required modification |
|---|---|
| `SimpleSAC/transit_v7/networks.py:149–188` | Introduce a signed residual actor initialized to zero deviation. |
| `SimpleSAC/transit_v7/sampler.py:327–358` | Calculate raw-state baseline and execute the composed physical action. |
| `SimpleSAC/transit_v7/replay_buffer.py:9–18` | Store baseline values for current and next states. |
| `collect_policy/build_transit_v7_dataset.py:657–669` | Derive offline baselines from existing raw observations. |
| `SimpleSAC/transit_v3/trainer.py:439–490` | Bootstrap using composed next actions. |
| `SimpleSAC/transit_v3/trainer.py:958–1055` | Optimize the actor against Q evaluated on executed actions. |
| `SimpleSAC/transit_v3/trainer.py:1057–1075` | Adapt offline imitation to feasible residual targets. |
| `SimpleSAC/evaluate_transit_v7.py:271–289,350–365` | Share the identical residual composition at evaluation. |

The critical invariants are:

- Zero residual exactly reproduces \(h_H\).
- Critics and replay use the executed normalized action.
- Simultaneous-decision history contains executed actions.
- Offline actions outside residual support remain available to the critic, with explicit handling during actor imitation.
- If retaining SAC entropy, account for boundary probability masses caused by clipping. A deterministic residual actor is a simpler initial experiment.

---

## 5. Recommended Route A experiment sequence

| Priority | Experiment | Decision criterion |
|---|---|---|
| **P0** | Fix simulator demand coverage and observation timing | Multiple complete trajectories per demand level and consistent feature semantics |
| **P0** | Residual actor initialized at \(h_H\) | Exact classical reproduction before learning |
| **P0** | Multi-step and Monte Carlo critic calibration | Reduced horizon-stratified and terminal value errors |
| **P1** | Completion-constrained residual learning | Improved passenger time with prespecified completion noninferiority |
| **P1** | Compact discriminator and matched-domain validation | Generalization, calibration and acceptable ESS |
| **P2** | Fresh independent SUMO confirmation | Improvement over strong classical and hybrid controls |

The strongest existing comparator for the overhaul is **classical feedback plus the identical 60-second completion rule**, which already achieves **2,426.52 s/pax and 96.531% completion**. The existing complete controller achieves 2,392.73 s/pax, leaving a 33.78-second incremental advantage to investigate.

`P/data/figure_source/classical_controller_means.csv:2–5`.

That comparison should be central to Route A. It provides a substantially stronger test of the incremental contribution of learning and a clearer foundation for a fresh TR-C or T-ITS submission.