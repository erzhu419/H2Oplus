# Forensic Scout 3 — Sibling papers, baseline recovery and network generalization

**Overall verdict: Route A is technically feasible.** The repository contains substantially more reusable infrastructure than the rejected manuscript suggests. The strongest revision would combine a new completion-aware learning formulation, genuinely competitive transportation and RL baselines, and an independent synthetic SUMO benchmark.

Three findings materially change the revision plan.

- **Only `tdag059` shares the Changsha SUMO benchmark.** `tdag005` uses a separate, bidirectional Python transit simulator.
- **The actual `tdag059` revision code exists locally in `../../offline-sumo/`.** The similarly named `../offline_sumo/` directory is an older implementation.
- **H2Oplus already implements chronological-SMDP versions of BC, CQL, IQL, RLPD, WSRL and SAC.** The highest-priority new implementations are passenger-time MPC, RE-SAC, distributional RL and DARC.

All inspections were read-only. No files were modified, training jobs submitted or simulations started.

Throughout this report, relative paths start at `/home/erzhu419/mine_code/sumo-rl/H2Oplus/`.

---

## 1. Exact technical mapping of the sibling papers

### 1.1 Published studies and recovered implementations

| Paper | Verified implementation |
|---|---|
| [Zhang et al., TSE 2026, tdag059](https://academic.oup.com/tse/advance-article-pdf/doi/10.1093/tse/tdag059/71188784/tdag059.pdf) | `../../offline-sumo/` — holding-only revision, including dataset, training scripts and evaluation results |
| [Zhang et al., TSE 2026, tdag005](https://academic.oup.com/tse/article/8/2/tdag005/8530551) | `../../Catetorical-Feature-SAC-in-bus-simulation/` — local checkout of the [paper's public implementation](https://github.com/erzhu419/Categorical-Feature-SAC-in-bus-simulation) |
| Rejected T-ITS manuscript | `paper/TITS_Bus_Holding_Complete/main_gemini.tex` and `SimpleSAC/transit_v7/` through later development versions |

The strongest evidence for the `tdag059` mapping is that the local holding-only HDF5 file's SHA-256 exactly matches `../../offline-sumo/paper/revision_evidence_map.md:7–15`.

### 1.2 Feature-by-feature comparison

The following combines the published methods with direct inspection of the corresponding local implementations. [tdag059, Sections 2.4–2.5](https://academic.oup.com/tse/advance-article-pdf/doi/10.1093/tse/tdag059/71188784/tdag059.pdf) and [tdag005, Sections 3–5](https://academic.oup.com/tse/article/8/2/tdag005/8530551) establish the published specifications.

| Feature | `tdag059` | `tdag005` | H2Oplus current protocol |
|---|---|---|---|
| Simulator | SUMO 1.25.0 | Custom Python discrete-event simulator | Offline SUMO + calibrated event simulator + SUMO evaluation |
| Network | Changsha, 12 directional services | One bidirectional corridor | Same Changsha network as `tdag059` |
| Routes | 7, 102, 122, 311, 406, 705, each S/X | Two directions, two terminals | Same six routes, 12 services |
| Stops | 353 physical, 459 service-stop entries | 22 stops, 20 intermediate | 353 physical, 459 service-stop entries |
| Timetable | 389 trips | 360-s headway, 180-s directional offset | 389 trips |
| Horizon | 18,000-s evaluation | 06:00–19:00 dispatch window, then trip completion | 24,000 s, including clearance |
| Demand | Fixed OD inputs, evaluation scale 1.0, ten SUMO seeds | Hourly OD, Poisson arrivals | 0.75×, 1×, 1.25×, journey-start jitter ±120 s |
| Traffic perturbation | SUMO stochasticity | Segment-speed noise, train/test \(\sigma\in\{1,1.5,2\}\) | Microscopic traffic seeds and calibrated runtime samples |
| State | 15 operational features + previous hold | Seven published features, 28 in released code | 245 raw physical fields → 229 canonical inputs |
| Action | Continuous hold 0–60 s, speed fixed at 1 | Continuous hold 0–60 s in code | Continuous hold 0–60 s, explicit zero-hold probability |
| Transition | Same bus at its next eligible stop | Same bus at its next eligible stop | Next chronological network decision |
| Reward | Shaped headway regularity | Shaped headway regularity | Negative integrated system passenger-time |
| Offline data | 3,374,285 transitions | Online replay only | 3,284,718 transitions, 240 episodes |
| Main metrics | Return, headway deviations, bunching, holding, completed-leg passenger times, compute | Episode reward, robustness, convergence, bunching trajectories and frequencies | \(Y,W,V\), completion, unfinished journeys, headway statistics |
| Online interaction | 30,000 SUMO decisions | Direct interaction with corridor simulator | Nominal 25,000 event-simulator decisions |
| Evaluation | Five training seeds, ten SUMO seeds, selected and final checkpoints | Cross-noise and representation experiments | Five policy seeds, ten environment blocks × three demands |

**Network identity is confirmed.** I compared file hashes between the `tdag059` network under `../_standalone_f543609/SUMO_ruiguang/` and the current `../SUMO_ruiguang/`. The SUMO configuration, road network, stops, timetable, background traffic, both passenger files and all six initialization XML files match byte for byte.

The shared infrastructure must be acknowledged explicitly.

### 1.3 Exact `tdag059` state, reward and dataset

The 16-element input contains five categorical fields and eleven numerical/history fields.

| Group | Variables |
|---|---|
| Categorical | Line, bus, within-line stop ordinal, hour, direction |
| Headways | Forward, backward, timetable reference, forward deficit |
| Operations | Waiting passengers, mandatory dwell, simulation time |
| Network | Two co-line headways, segment speed |
| History | Previous normalized holding action |

Source: `../../offline-sumo/env/envs/sumo_gym_env.py:190–252` and `../../offline-sumo/utils/bus_sampler.py:278–312`.

For both neighbours present, define \(d_f=|H_f-T_f|\), \(d_b=|H_b-T_b|\), \(w=d_f/(d_f+d_b+10^{-6})\), and \(R=T_f/T_b\).

The implemented reward is

\[
r_{059}=-wd_f-(1-w)d_b
-\frac{|H_f-RH_b|}{1+R}
-\max(0,P_f+P_b),
\]

where

\[
P_i=20\tanh\left(\frac{d_i-0.5T_i}{30}\right).
\]

Missing neighbours receive single-sided treatment. The no-neighbour fallback is −50.

**Verified dataset**

`../../offline-sumo/data/datasets_hold_v3/merged_all_hold_v3.h5`

| Collection policy | Transitions |
|---|---:|
| Strong heuristic | 675,210 |
| Weak heuristic | 675,351 |
| Random | 676,089 |
| SAC | 674,665 |
| Zero hold | 672,970 |
| **Total** | **3,374,285** |

Five seeds were used per collection policy. The revision removed the ineffective speed component from the earlier logged actions.

Relevant files include `../../offline-sumo/RERUN_HOLD_V3.md:5–59`, `scripts/build_hold_v3_dataset.py:96–120` and `data/datasets_hold_v3/file_manifest.json`.

**Important forensic discrepancy.** Direct HDF5 inspection found 307,372 observations beyond 18,000 s, with maximum time 22,970 s. All terminal and timeout flags are zero. The published 18,000-s evaluation horizon therefore cannot automatically be attributed to the collection dataset.

### 1.4 Exact `tdag005` specification

The published observation consists of bus ID, station ID, time period, direction, forward headway, backward headway and segment speed.

The released implementation contains additional information. Its seventh feature is a queue/travel-time proxy, followed by 21 directional segment speeds, producing **28 raw inputs**.

For the two-neighbour case, its reward is

\[
r_{005}=-wd_f-(1-w)d_b
-0.5|H_f-H_b|
-20\mathbf1\{\max(d_f,d_b)>180\},
\]

with \(T_f=T_b=360\) s.

The experiments compare embedding-SAC, DDPG, TD3, MADDPG with and without parameter sharing, and uncontrolled operation. The paper also compares full embeddings, one-hot encoding and omitted categories. [Published experiments](https://academic.oup.com/tse/article/8/2/tdag005/8530551)

Verified code under `../../Catetorical-Feature-SAC-in-bus-simulation/`:

| File | Finding |
|---|---|
| `env/sim.py:30–65,164–176,237` | Timetable, 60-s action bound, state dimension and trip-completion termination |
| `env/bus.py:230–265` | Actual observation and reward |
| `env/route.py:11–25` | Speed noise, clipping and integer conversion |
| `env/station.py:56–66` | Poisson arrivals |
| `env/sim.py:93–97` | Additional reverse-direction demand reduction to 40% at X13–X15 |
| `sac_v2_bus.py:229–243,544–573` | Embeddings and same-bus replay assembly |

The workbook contains 262 scheduled launches through 46,980 s. The configuration updates demand every 20 seconds and speed every 300 seconds. These implementation details should accompany any attempted reproduction.

---

## 2. Scientific boundary for Route A

The most defensible contribution is **completion-constrained passenger-time control under simulator mismatch, with independently validated cross-network applicability**.

| Scientific question | Already addressed | Route A opportunity |
|---|---|---|
| Can a shared SAC control heterogeneous buses? | `tdag005` | Treat as established |
| Can offline data support network-wide holding? | `tdag059` | Treat as established |
| Does additional SUMO interaction improve offline policies? | `tdag059` | Study bounded interaction exclusively with a cheaper, imperfect simulator |
| Can headway-shaped return improve passenger outcomes? | Both siblings address aspects | Optimize the passenger-time accounting directly |
| Does the policy protect unfinished passengers? | Limited evidence | Explicit completion constraint and mechanism analysis |
| When is holding beneficial? | Limited systematic evidence | Headway × onboard-to-boarding ratio × demand experiments |
| Does the method transfer to another network? | Unresolved | Frozen zero-shot and independently retrained evaluation |

### The strongest technical distinction

I inspected both actual replay files.

| Property | `tdag059` HDF5 | H2Oplus v7 HDF5 |
|---|---:|---:|
| Observation dimension | 16 | 229 |
| Action dimension | 1 | 1 |
| Same-bus successor | 100% | Approximately 0.044% of nonterminal transitions |
| Explicit terminal records | 0 | 240 |
| Zero-duration transitions | No dedicated duration field | 1,025,206 |
| Passenger-time ledger | Absent | Present |
| Exact zero-hold share | — | 80.22% |

The current objective is

\[
r_k=-\int_{t_k}^{t_{k+1}}(2N_w(u)+N_v(u))\,du,
\qquad
Y=\frac{2\int_0^T N_w\,du+\int_0^T N_v\,du}{N_{\rm dep}}.
\]

Simultaneous decisions receive zero-duration intermediate transitions. The final decision in each group advances the physical clock. The undiscounted continuation is \(1-z_k\).

Sources:

- `bus_h2o/mdp_contract_v7.py:29–126,299–347,568–632`
- `collect_policy/collect_transit_v7.py:136–159,213–260`
- `bus_h2o/datasets_v7/formal_v2_full/transit_smdp_v7_formal_v2.h5`
- `paper/TITS_Bus_Holding_Complete/main_gemini.tex:104–145`

**This distinction is experimentally meaningful.** The sibling dataset cannot be converted into the chronological SMDP merely by relabelling rewards. It lacks the intervening network-wide decisions and passenger-time ledger.

### Recommended primary hypothesis

Learn a bounded residual around strong classical feedback,

\[
h_\phi(s)=\operatorname{clip}
\bigl(h_H(s)+\Delta h_\phi(s),0,60\bigr),
\]

and minimize generalized passenger-time subject to completion noninferiority against a strong classical comparator.

The current evidence makes this especially important.

| Existing controller | \(Y\), s/passenger | Completion |
|---|---:|---:|
| Raw learned actor | 2,623.19 | 96.453% |
| Classical \(h_H\) | 2,519.73 | 95.942% |
| Classical \(h_H\) + 60-s rule | 2,426.52 | 96.531% |
| Final learned configuration | 2,392.73 | 96.650% |

The final configuration's incremental advantage over classical-plus-rule is only **33.78 s/passenger**. At low demand, the learned configuration performs slightly worse.

Sources: `paper/TITS_Bus_Holding_Complete/main_gemini.tex:425–457` and `data/figure_source/classical_controller_means.tex:5–6` within that package.

Route A should isolate this incremental learning contribution directly.

---

## 3. Baseline implementation recovery

### 3.1 Where the reusable algorithms actually live

| Location | Contents | Assessment |
|---|---|---|
| `../offline_sumo/train/train_cql.py` | Legacy CQL | Avoid direct port |
| `../offline_sumo/RORL/train_rorl.py` | External RORL dependency | Optional robustness baseline |
| `../../offline-sumo/train_bc.py` | Holding-only BC | Reusable loss |
| `../../offline-sumo/train_cql.py` | Holding-only CQL | Reusable conservative-loss reference |
| `../../offline-sumo/train_resac_offline.py` | RE-SAC | Strongest missing sibling offline comparator |
| `../../offline-sumo/train_rlpd.py` | Sibling RLPD | Adapt update protocol |
| `../../offline-sumo/train_wsrl.py` | Sibling WSRL | Adapt warm-start protocol |
| `../../offline-sumo/eval_revision_metrics.py` | Five transportation rules | Straightforward formula recovery |
| `../LSTM-RL-legacy/dsac_bus.py` | Distributional SAC | Reusable quantile critic components |
| `../BusBunching-sumo/` | PPO/TRPO with hold, skip and proceed | Different action and network contracts |
| `../docs/`, `../experiments/` | General SUMO-RL and signal-control examples | Limited bus-control reuse |
| `../reference/` | JTT and snapshot/reset material | No direct competitive holding baseline |

The older `../offline_sumo/train/train_cql.py:294–299` samples one random action per state and applies `logsumexp` across the batch. This is unsuitable as the principal CQL implementation.

### 3.2 Existing H2Oplus baseline infrastructure

The correct entry point is **`SimpleSAC/train_transit_v7.py`**.

Its implementation chain is:

```text
SimpleSAC/train_transit_v7.py
  → SimpleSAC/train_transit_v3.py
  → SimpleSAC/transit_v3/protocols.py
  → SimpleSAC/transit_v7/trainer.py
  → SimpleSAC/transit_v7/networks.py
  → SimpleSAC/transit_v7/sampler.py
```

The following implementations are already registered.

| Profile | Existing implementation |
|---|---|
| `bc` | Offline behavioural cloning |
| `cql` | Offline twin-critic CQL |
| `iql` | Offline IQL |
| `sac-online` | Simulator-only SAC |
| `sac-mixed` | Mixed-replay SAC |
| `rlpd` | Ten critics, 50/50 replay, UTD 20 |
| `wsrl` | CQL initializer, ten critics, 5,000-event frozen warm-up, online-only replay, UTD 4 |
| `h2oplus` | IQL initialization, mixed backup, active dynamics weights |
| `h2oplus-no-ratio` | Unit-weight comparison |
| `h2oplus-source` | Source-aligned comparison |

Sources: `SimpleSAC/transit_v3/protocols.py:73–154,233–471,515–529` and `reproducibility/METHOD_PROTOCOL_AUDIT_V7.md`.

**Recovered assets:** `reproducibility/formal_results_v7_v7r1/server_baselines/` contains 35 final actors across seven methods and five seeds.

These historical runs used different interaction budgets. Furthermore, `reproducibility/formal_results_v7_v7r1/rlpd_long_horizon_stability_audit.json:1–40` flags four of five RLPD seeds. Fresh matched-budget training is necessary.

### 3.3 Legacy H2Oplus scripts

| File | Compatibility issue |
|---|---|
| `bus_h2o/daganzo_policy.py:112–118,175–220` | Legacy 15-D observation and two-action output, default two-sided rule |
| `SimpleSAC/train_iql_bus.py:89–90` | 17-D state, two actions |
| `SimpleSAC/train_awac_bus.py:64–80` | 17-D state, two actions |
| `SimpleSAC/train_offline_only.py:93–94` | Legacy AWR pretraining interface |
| `SimpleSAC/conservative_sac_main.py` | Generic Gym/D4RL training |
| `SimpleSAC/darc_main.py` | Generic Gym/D4RL training |
| `SimpleSAC/darc.py:300–331` | Useful domain-classifier correction equations |

Reuse the v7 pipeline for all primary comparisons.

---

## 4. Proposed external and internal SOTA baseline matrix

Estimated effort assumes one engineer familiar with the repository. Training and evaluation runtime are additional.

| Priority | Baseline | Implementation strategy | Engineer-days |
|---|---|---|---:|
| Essential | Zero hold | Existing `--zero-hold` | <0.5 |
| Essential | Daganzo forward feedback | Implement strict forward-only deficit | 0.5 |
| Essential | Two-way \(h_H\) | Existing `--headway-balance-gain 1` | <0.5 |
| Essential | \(h_H\) + identical completion rule | Existing classical evaluator | <0.5 |
| Essential | Myopic passenger-time | Existing `--myopic-welfare` | <0.5 |
| Essential | Rolling-horizon passenger-time MPC | New causal lookahead optimizer | 4–8 |
| Essential | BC, CQL, IQL-only | Native v7 profiles | 0.5–1 shared |
| Essential | RE-SAC | Port sibling ensemble/LCB/BC losses | 2–4 |
| Essential | Online-only SAC | Native `sac-online` | <0.5 |
| Essential | RLPD | Native profile plus stability assessment | 1–2 |
| Essential | WSRL | Native CQL-initialized profile | 1 |
| Essential | Active H2O+ | Native `h2oplus` | 0.5–1 |
| Essential | Unit-weight H2O+ | Native `h2oplus-no-ratio` | <0.5 |
| Essential | DARC | Add reward correction to simulator SAC | 2–4 |
| Essential | QR-SAC | Distributional critic with shared hurdle actor | 3–6 |
| Strongly recommended | Event-driven MARL | Shared local actors and centralized critic | 5–10 |
| Strongly recommended | `tdag059`-style WSRL/RLPD | Separate sibling-matched profiles | 2–4 shared |
| Secondary | Other sibling rules | Heuristic, schedule and adaptive | 1–2 |

### 4.1 Classical controllers

Let \(e_f=T_f-H_f\), \(e_b=T_b-H_b\), and let \(I_f,I_b\) indicate neighbour availability. All expressions are clipped to \([0,60]\) seconds.

| Controller | Holding formula |
|---|---|
| Zero | \(0\) |
| `tdag059` heuristic | \(I_f[e_f]_+\) |
| Schedule | Positive timetable earliness |
| Daganzo-style | \(0.6I_f[e_f]_+\) |
| `tdag059` adaptive, implemented | \(0.75[e_f]_+-0.35[e_b]_+\) |
| Current \(h_H\) | \((I_fe_f-I_be_b)/2\) |

The `tdag059` implemented adaptive rule rectifies the individual deficits before subtraction. Preserve this detail when recreating its published baseline.

Sources:

- `../../offline-sumo/eval_revision_metrics.py:146–205`
- `SimpleSAC/transit_v4/policies.py:32–116`
- `SimpleSAC/evaluate_transit_v7.py:266–304`
- `paper/TITS_Bus_Holding_Complete/experiment_code/classical/evaluate_classical_controls.py:12–21`

The forward rule should be described as [Daganzo-inspired proportional control](https://doi.org/10.1016/j.trb.2009.04.002). The current two-way controller is a schedule-adjusted linear feedback adaptation related to [Xuan et al.](https://doi.org/10.1016/j.trb.2011.07.009).

The schedule comparator needs particular care because absolute stop-timetable deviation is absent from the standard 229-D representation. Supply equivalent schedule information to every controller or report it as an additional-information comparator.

### 4.2 Rolling-horizon passenger-time MPC

**This is the most important missing transportation baseline.**

The existing `myopic_welfare_hold_seconds_v4()` is a closed-form, single-event quadratic surrogate. A genuine MPC baseline should optimize a sequence of decisions.

Recommended implementation:

1. Predict movement and passenger exchange over the next 2–3 downstream stops for the controlled bus and neighbouring vehicles.
2. Use training-derived travel-time, arrival-rate, alighting and dwell estimates.
3. Evaluate candidate initial holds \(0,5,\ldots,60\) s with downstream hold optimization using a small beam search.
4. Propagate queues, capacity limits, onboard loads, boarding during holding and subsequent dwell.
5. Minimize

\[
\widehat J=
\mathbb E\left[
\int_t^{t+L}(2\widehat N_w+\widehat N_v)\,du
+\widehat C_{\rm terminal}
\right].
\]

6. Execute the first action and reoptimize at the next decision.

The terminal term should approximate remaining passenger cost beyond the prediction horizon. It prevents artificial incentives to postpone service.

This follows the operational motivation of [Delgado et al.](https://doi.org/10.1016/j.trb.2012.04.005), [Sánchez-Martínez et al.](https://doi.org/10.1016/j.trb.2015.11.013) and [Andres & Nair](https://doi.org/10.1016/j.trb.2017.06.013).

The existing `bus_h2o/sumo_env/case/e_8_gurobi_test_considerbusnum_V3.py:15–24,244` references a missing optimization helper. A lightweight new optimizer is preferable.

### 4.3 Exact sibling-matched RL comparisons

The native implementations and `tdag059` implementations have important differences.

| Method | `tdag059` | Existing H2Oplus |
|---|---|---|
| BC | Supervised holding imitation | Hurdle-policy imitation |
| CQL | Twin critics, 100k updates, \(\gamma=.99\) | Hybrid-action CQL, default 250k updates |
| RE-SAC | Ten critics, LCB coefficient −2, BC coefficient 0.005, L1 coefficient \(10^{-5}\) | New implementation required |
| RLPD | Twin Q + V, 50% offline, UTD 1 primary | Ten critics, UTD 20 |
| WSRL | 100k AWR-style initialization, twin Q + V, UTD 1 primary | 250k CQL initialization, ten critics, UTD 4 |
| Online SAC | SUMO interaction, V-function backup | Event-simulator interaction |

Exact sibling sources under `../../offline-sumo/`:

- `train_bc.py:142–150`
- `train_cql.py:174–218`
- `train_resac_offline.py:60–69,212–253`
- `train_rlpd.py:58–83,263–324,436–449`
- `train_wsrl.py:134–158,303–344,406–430`
- `scripts/train_wsrl_pipeline.py:38–82`
- `scripts/make_revision_manifest.py:61–113`

**Recommendation:** retain distinct labels for sibling-matched adaptations and literature-aligned implementations of [RLPD](https://proceedings.mlr.press/v202/ball23a.html) and [WSRL](https://arxiv.org/abs/2412.07762).

All adaptations should replace legacy discounting, reward normalization, per-bus replay and previous-action encoders with the common Route A contract. Preserve the defining algorithmic differences.

### 4.4 DARC and H2O+

The existing conditional log-ratio implementation is directly reusable.

`SimpleSAC/transit_v3/domain_ratio.py:17–30` computes

\[
\ell=
\log\frac{p_{\rm SUMO}(s',\Delta t\mid s,a)}
{p_{\rm sim}(s',\Delta t\mid s,a)}.
\]

- **[DARC](https://arxiv.org/abs/2006.13916):** add a detached, clipped log-ratio correction to simulator rewards, with correction magnitude expressed consistently in training reward units.
- **[H2O+](https://arxiv.org/abs/2309.12716):** use conditional dynamics ratios to weight simulator TD residuals alongside the mixed value backup.
- **Unit-weight control:** preserve the same learner with correction disabled.

The previous final controller used unit weights. `paper/CLAIM_EVIDENCE_MAP_V20.md` explicitly records that held-out ratio classification failed. Any new claim about dynamics correction requires independent held-out discrimination and effective-sample-size evidence.

### 4.5 Distributional and multi-agent transit RL

**Recommended first implementation — QR-SAC.**

Reusable components exist in `../LSTM-RL-legacy/dsac_bus.py:108–141,233–266,388–426`.

Implement:

- Twin critics with 32 quantiles per action.
- Pairwise quantile Huber loss.
- Existing v7 hurdle actor and structured state encoder.
- Chronological passenger-time targets.
- Expected-Q actor objective for the primary risk-neutral comparison.

The legacy code defaults to risk-sensitive settings. Explicitly disable these for the main comparison.

[Wang & Sun's distributional transit method](https://arxiv.org/abs/2111.01946) incorporates implicit quantile critics, multi-agent learning and meta-learning. QR-SAC should therefore be identified as a **distributional transit adaptation**.

For stronger reviewer coverage, add an asynchronous centralized-training/decentralized-execution comparator inspired by [Wang & Sun 2021](https://arxiv.org/abs/2105.00376) and their [2023 shared-corridor study](https://doi.org/10.1016/j.trc.2023.104309). Use a shared actor operating on the active bus's local event information and a centralized critic using the complete chronological state.

### 4.6 Mandatory fairness protocol

- Same v7 offline dataset wherever offline access is allowed.
- Same 229-D canonical representation and underlying physical quantities.
- Same hold bounds, action timing, simultaneous-event serialization and terminal handling.
- Same undiscounted passenger ledger, with common numerical scaling.
- Same nominal 25,000 simulator-event budget, including warm-up, for interacting learners.
- Separate disclosure of offline gradient steps, UTD and compute.
- Five training seeds, fresh paired evaluation blocks and fixed final checkpoints.
- Deterministic rules evaluated once per scenario.
- Compare raw policies and policies receiving identical execution corrections separately.
- No SUMO training interaction for the main offline-to-simulator comparison.
- Evaluate all methods against \(h_H\), \(h_H+\)completion rule and MPC.
- Report primary \(Y\) and completion alongside unfinished passengers, waiting, onboard time, headway variability, bunching, holding and inference latency.

The previous v20 confirmation scenarios should remain historical evidence. Route A needs fresh confirmation scenarios after development.

---

## 5. Synthetic network and multi-regime feasibility

### 5.1 Existing network architecture

| Component | Verified finding | Reusability |
|---|---|---|
| `bus_h2o/sim_core/sim.py:127–150,258–265` | Reads route, stop, OD and timetable spreadsheets. Supports directional services | High |
| `bus_h2o/sim_core/route.py:6–56` | Segment lengths, speed profiles and calibrated runtime samples | High |
| `bus_h2o/sim_core/station.py:23–44,88+` | Passenger queues and observation-speed profiles | High |
| `bus_h2o/sim_core/timetable.py:1–7` | Explicit launch time, direction and trip order | High |
| `bus_h2o/sim_core/passenger.py:1–25` | Appearance, boarding and arrival timestamps | High |
| `bus_h2o/sim_core/bus.py:51,234–265` | Capacity, stranded passengers, boarding during holds | High after parameterization |
| `bus_h2o/data/generate_calibrated_data.py:103–104,206–240` | Hard-coded 7X/7S and approximate OD generation | Template only |
| `bus_h2o/data/extract_sumo_network.py:168–266` | Fixed line names and placeholder demand | Partial |
| `bus_h2o/envs/all_lines_sim_env.py:43–72` | Formal simulator requires calibrated runtime JSON | Adaptation required |
| `bus_h2o/sumo_env/rl_bridge.py` | All-line SUMO event bridge | Adaptation required |
| `Network/` | Neural-network definitions | No road-network assets |

The three spreadsheets in `bus_h2o/data/` contain **27 stop rows, 51 route rows and 50 timetable rows**. They are legacy single-route inputs.

The actual multi-line inputs live under:

```text
bus_h2o/calibrated_env/data/<service>/
    route_news.xlsx
    stop_news.xlsx
    time_table_sumo.xlsx
    passenger_OD_sumo.xlsx
```

I verified 459 service-stop entries, 447 segments and 389 departures. Scheduled gaps already range from 180 to 1,800 s, although the timetable stays fixed across experiments.

The nominal passenger scenario contains 15,079 journeys, 15,947 ride legs and 868 transfers.

Source: `bus_h2o/calibrated_env/simulator_demand_calibration.json:4–16`.

### 5.2 Existing SUMO assets

The physical network is defined through:

```text
../SUMO_ruiguang/
├── b_network/
│   ├── 5g_changsha_bus_network_with_signal_d.net.xml
│   └── 3_bus_station.add.xml
├── c_social_vehicle_rou/
├── d_bus_rou/2_bus_timetable.rou.xml
├── e_passenger_rou/
└── online_control/
    ├── control_sim_traci_period.sumocfg
    ├── initialize_obj/save_obj_*.add.xml
    └── intersection_delay/a_sorted_busline_edge.xml
```

Two alternative templates exist.

| Template | Assessment |
|---|---|
| `../sumo_rl/nets/3x3grid/3x3Grid2lanes.net.xml` | Nine signalized junctions, usable road-network starting point, requires transit services |
| `../BusBunching-sumo/sumo/traffic/ring.net.xml` | Twelve stops and six buses, unsignalized ring, incompatible passenger and control assumptions |

**Recommendation:** generate a fresh signalized, two-line corridor with a shared trunk. This creates meaningful headway, capacity and multi-line interactions while keeping the benchmark interpretable.

### 5.3 Engineering blockers that must be addressed

| Blocker | Exact location | Required change |
|---|---|---|
| Fixed 12-line one-hot encoding | `SimpleSAC/transit_v7/networks.py:25–28,59–67` | Service-invariant encoder or predefined identity masking |
| Fixed 12-element station normalization and dataset hash | `SimpleSAC/evaluate_transit_v7.py:253–336` | Separate source-policy provenance from target-network metadata |
| Changsha physical-stop mapping | `bus_h2o/sim_core/sim.py:926–952` | Configurable network XML |
| Hard-coded 15 speed profiles | `bus_h2o/sim_core/sim.py:1116–1184` | Manifest-driven calibration grid |
| Hard-coded 12 services and 389 trips | `reproducibility/collect_observation_speed_trace_v7.py:247`, `audit_simulator_intervention_fidelity_v7.py:269` | Network-specific expected counts |
| Capacity fixed at 50 | `bus_h2o/sim_core/bus.py:51`, `bus_h2o/sumo_env/case/e_8_gurobi_test_considerbusnum_V3.py:67` | Synchronize SUMO vehicle type, dwell model and simulator |
| Assumed traffic lights | `../SUMO_ruiguang/online_control/sim_obj/bus.py:108–112` | Guard empty TLS lists or provide appropriate signals |
| Early termination | `bus_h2o/sumo_env/rl_bridge.py:1505–1509` | Preserve the complete evaluation horizon |
| Maximum 16 simultaneous decisions | `bus_h2o/mdp_contract_v7.py:29–32` | Validate every generated network |
| Shared sibling symlink | `bus_h2o/sumo_env/initialize_obj` | Generate completely isolated network artifacts |

Changing only the spreadsheets will not produce an independent, validated benchmark.

### 5.4 Recommended synthetic benchmark

Generate one network specification and compile it into both SUMO and event-simulator inputs.

| Parameter | Proposed values |
|---|---|
| Geometry | Two branching lines, shared central corridor |
| Directional services | Four |
| Stops per direction | 12–16 |
| Shared stops | 5–8 |
| Stop spacing | 300, 500, 800 m |
| Scheduled headway | 180, 360, 600 s |
| Passenger-demand multiplier | 0.6, 1.0, 1.4 |
| Capacity | 30, 50, 80 passengers |
| OD pattern | Local, mixed, through-heavy |
| Passenger generation | First 18,000 s |
| Evaluation horizon | Initially 24,000 s, subject to clearance validation |
| Traffic | Signalized intersections, independent background traffic seeds |

Reuse the existing processing logic in:

- `reproducibility/build_simulator_demand.py`
- `reproducibility/build_passenger_scenarios.py`
- `reproducibility/build_simulator_runtime_calibration_v7_v4.py`
- `reproducibility/collect_observation_speed_trace_v7.py`
- `reproducibility/audit_simulator_intervention_fidelity_v7.py`

Generate new calibration traces using training scenarios only. Validate passenger-time levels and intervention effects against independent SUMO realizations.

---

## 6. R1-9 and R3 experimental design

### 6.1 Cross-network generalization

| Experiment | Training | Evaluation | Interpretation |
|---|---|---|---|
| A → A | Changsha | Unseen Changsha scenarios | Within-network generalization |
| A → B | Changsha | Synthetic SUMO | Frozen zero-shot transfer |
| B → B | Synthetic logs and simulator | Unseen synthetic SUMO | Independent retraining |
| A+B → held-out regimes | Both networks | Unseen frequencies, OD patterns and capacities | Multi-regime generalization |

Zero-shot transfer requires source training with transferable features. The current arbitrary 12-way service identity encoding creates a major confound.

Preserve normalized headways, stop progress, capacity ratios, time progress and demand per scheduled headway. Mask or randomize service identity consistently during source training and evaluation.

### 6.2 Domain of applicability

Define the operational load ratio

\[
\rho=\frac{L}{\lambda H+\epsilon},
\]

where \(L\) is onboard load, \(\lambda\) is eligible passenger arrival rate and \(H\) is scheduled headway.

The existing state already contains the necessary physical quantities.

Source: `bus_h2o/mdp_contract_v7.py:68–81,291–347`.

For experimental identification, vary upstream through-passenger demand and trip-length distributions while keeping local boarding demand controlled. Measure the achieved ratio under zero holding before comparing policies.

| Factor | Levels |
|---|---|
| Headway | 180 / 360 / 600 s |
| Target onboard-to-boarding ratio | Low / medium / high |
| Demand intensity | 0.6 / 1.0 / 1.4 |

This gives **27 primary regime cells**. Repeat selected boundary cells with alternative spacing and capacity.

At ten independent scenario blocks, the core design requires 270 episodes per deterministic controller or 1,350 episodes per five-seed learned method.

Report response surfaces for

\[
\Delta Y=Y_{\rm RouteA}-Y_{\rm comparator},
\qquad
\Delta R_{\rm cmp}=R_{\rm RouteA}-R_{\rm comparator}.
\]

Include observed boarding counts, denied boarding, additional boarding during holds, transfer completion and horizon-censored journeys.

Two important safeguards:

1. `bus_h2o/sumo_env/rl_bridge.py:1193–1230` obtains eligible arrival rates from scheduled OD information. Verify that test-realization information cannot leak into controllers. Include a historical-rate or noisy-rate sensitivity.
2. Distinguish expected boardings \(\lambda H\) from realized boardings, especially under saturation. Otherwise capacity effects can distort the apparent domain of applicability.

---

## 7. SUMO installation verification

I directly checked the executables and imported `libsumo` using read-only local and remote commands.

| Machine | Environment | `sumo` | `libsumo` |
|---|---|---:|---:|
| WSL | System `/usr/bin` | 1.27.1 | Unavailable in system Python |
| WSL | `~/.conda/envs/h2oplus-v6` | 1.25.0 | 1.25.0 |
| WSL | `~/anaconda3/envs/LSTM-RL` | 1.25.0 | 1.25.0 |
| `jtl110gpu` | `~/anaconda3/envs/LSTM-RL` | 1.25.0 | 1.25.0 |
| `jtl110gpu` | `~/.conda/envs/h2oplus-v6` | 1.25.0 | 1.25.0 |
| `jtl110gpu2` | System | 1.18.0 | — |
| `jtl110gpu2` | `~/anaconda3/envs/LSTM-RL` | 1.25.0 | 1.25.0 |
| `jtl110gpu2` | `~/.conda/envs/h2oplus-v6` | 1.26.0 | 1.25.0 |
| `jtl110cpu` | Windows `F:\v\Scripts\` | 1.26.0 | 1.26.0 |

WSL also has working `netgenerate` and `netconvert` **1.25.0** in the `h2oplus-v6` environment.

**Recommended runtime:** freeze SUMO, libsumo, netconvert and netgenerate at 1.25.0 throughout Route A. The current provenance code already specifies this version in `bus_h2o/sumo_provenance.py:21–26`.

The CPU server requires a matching environment before inclusion in the same formal evaluation pool. Installation checks establish availability only. Full synthetic-scenario execution remains untested.

---

## 8. Estimated implementation roadmap

| Work package | Engineer time |
|---|---:|
| Recover native baseline matrix and enforce matched budgets | 2–4 days |
| Sibling-specific RE-SAC, WSRL and RLPD adaptations | 4–7 days |
| Classical controls and MPC | 5–9 days |
| DARC and QR-SAC | 5–10 days |
| Additional asynchronous MARL | 5–10 days |
| Synthetic event-simulator prototype | 2–4 days |
| Independent SUMO network and evaluator | 1–2 weeks |
| Complete calibrated simulator pair, including validation | 3–5 weeks total network work |

**Overall estimate:** approximately 7–12 engineer-weeks for the complete baseline and network infrastructure, excluding large-scale training, evaluation and manuscript revision. Several work packages can proceed in parallel.

### Final recommendation

Prioritize these five deliverables:

1. **Cite both sibling papers** and explicitly disclose the shared Changsha inputs.
2. **Rebenchmark BC, CQL, IQL, RE-SAC, WSRL and RLPD** under the chronological passenger-time protocol.
3. **Add genuine rolling-horizon MPC and distributional transit RL**, preferably including asynchronous MARL.
4. **Demonstrate incremental learning benefit over \(h_H\) with identical completion logic.**
5. **Build the independent synthetic corridor and publish the 27-cell applicability analysis**, including zero-shot and retrained results.

The existing repository supports this programme. The central scientific risk is whether the learned component consistently adds value over strong classical and optimization-based controls across independent operating regimes. That should become the primary research question of Route A.