# Network B Pilot 1C, Round 3E

Run from the worktree root in the pinned LSTM-RL environment with Torch 2.4.1 and SUMO 1.25.0. The test filter excludes legacy control-screen cases using closed seeds or their stored results. It leaves the Network B and Pilot 1C suites intact.

```bash
python -m bus_h2o.network_b_pilot1c.run_pilot1c --seeds 42 43 44
python -m bus_h2o.network_b_pilot1c.verify_ledgers
python -m pytest -q bus_h2o/network_b/test_network_b.py bus_h2o/network_b_pilot1c/ \
    bus_h2o/route_a_control_screen/test_control_screen.py \
    -k "not (changsha_pulse or common_delays_and_uncoupled or optimized_scheduler_against or \
    finite_live_positions or frozen_comparators_and_budget or network_b_paired_results or \
    changsha_report_is_complete or fused_stage_reproduces or screen_worker_resets or b9101_snapshot)"
```

The trainer fixes the synthetic behavior archive at seed 42 across replicates. Each replicate has its own weight initialization, exploration and optimization stream. `--evaluate-only` reads the matching training manifest from the local artifacts directory and verifies the selected checkpoint hashes. Running again replaces the generated results. The Torch and OpenMP thread counts are one per worker. The default worker count is 16 and can be changed with `--workers`.

## P2-3E-01 encoder verification

Before loading any checkpoint or opening an evaluation day, `checks.verify_training(path)` compares the saved contract and its SHA-256 with a fresh `canonical_encoder_contract()`. A separate digest binds the complete training records, including fitted scales and checkpoint identities, to that contract. Missing, malformed and stale manifests raise `ValueError`. The only simulator input used by the verifier is the assigned offline training day 11001. Its fixture hashes the restricted and live arrays, including shapes, types, padded actions and reference indices, at the first stop 3 decision after 2,300 seconds under `own_skip6`.

The encoder sorts each line's candidates by absolute offset and then the complete row. The model sums embeddings of valid selected tokens and separately averages all embeddings tied at the minimum **signed** offset across both lines. A recent future forecast can win the absolute ranking while an earlier departure determines the second pooled vector.

For an untouched copy of the original Round 3E artifact directory, `python -m bus_h2o.network_b_pilot1c.bind_round3e` performs an explicit one-time upgrade. It requires the exact original manifest, frozen report, archived data, checkpoint files, encoder source digests and canonical fixture. It replaces only the local `training.json`. Evaluation never attempts migration. This worktree has already passed the upgrade. To verify the binding without running the legacy evaluation or rewriting its report, run

```bash
python -c 'from bus_h2o.network_b_pilot1c.checks import verify_training; from bus_h2o.network_b_pilot1c.trainer import ARTIFACTS; print(verify_training(ARTIFACTS / "training.json")["contract_sha256"])'
```

## Round 3E audit corrections

- **P0-01** The three training archives and all learned policies use an 8 × 7 vehicle tensor. Slots 0–3 hold own-line tokens and slots 4–7 hold rival tokens. Each line ranks candidates independently by absolute normalized ETA, breaking ties by the complete row. Unused slots stay zero and masked. At every learned placebo decision, the evaluation checks the local vector, own-line bytes and validity bits against the live and timetable views of that same recipient state. The JSON records the number checked per arm in `own_token_checks`.
- **P1-01** For each method and training seed, the numerical gate tests the pooled stressed cells, H360 and H600 separately. Let `M` be matched restricted MPC cost minus matched live MPC cost. The raw gain is learned restricted cost minus learned live cost. The anchored gain is `min(learned restricted cost, matched restricted MPC cost) − learned live cost`, using stratum means. Each stratum requires `M > 0` and both gains minus `0.80 × M` to be nonnegative. The scorecard shows all six margins in seconds per passenger.
- **P2-02** Only a live actor can call a donor. The information checks run both frozen checkpoints of each learned pair with a restricted mask and a donor that raises if called.

Use the full training command when upgrading from the earlier joint token ranking. The tensor shape alone cannot distinguish the encodings. The [Round 3C baseline](diagnostics/round3c_baseline.json) is unchanged. The report compares it with `round_comparison.round3e` after frozen evaluation.

## Learning and evaluation

The actor reads all 19 local features, the masked vehicle set and the menu features. The last three local entries are the nominal network rate times headway divided by twice capacity, and the published captive and shared rates times headway divided by capacity. The restricted and live encodings have identical local vectors. The actor combines them with 64 pooled vehicle features. The independent critic uses the same local vector plus normalized time and remaining core fraction.

Each MLP uses two Linear, LayerNorm and SiLU stages. Standard initialization gives nonconstant action scores from the start. Subtracting the reference score makes its difference exactly zero. The actor minimizes differences and breaks ties in favor of `own_skip6`. Vehicle pooling accumulates in double precision.

### Architecture A, unbranched trajectory-only RL

Offline RL uses only the restricted-mixture archive. Each 500-update block freezes 600-second physical-time trace targets. The action regression and discrete conservative penalty use the same per-cost advantage scale. Each online batch adds four days to cumulative replay. The new days supply mean-bootstrapped traces and Monte Carlo targets. Older days receive fresh one-step targets. The warm-start learners retain only weights and scaling information from offline fitting. Validation over days 11201–11208 selects the conservative weight and compares batch zero with every updated checkpoint.

The action label subtracts the same value function used for continuation. Offline and older replay rows use the lower expectile. The newest online rows use the mean. The report recomputes both subtractions on identical archived reference actions and frozen weights to isolate the algebraic offset. A logged reference action can still have a nonzero realized residual.

`RL1_online24` and `RL1_scratch72` use cold-initialized weights and share offline return normalization (`mu`, `sd`) estimated from the behavior archive (P2-01). They use `own_skip6` for initial validation and epsilon-greedy exploration around it for the first batch. If no update improves validation, the saved checkpoint keeps the reference policy. RL gradients are clipped to norm 1.

### Search-distilled students

The JSON key `BC_MPC_student` denotes the live `BC_MPC_student_L1` trained on `L_MPC_matched` decisions. The restricted `BC_MPC_student_L0` learns from `L0_MPC_matched`. Both complete 10,000 AdamW updates with batch size 256, weight decay 0.0001 and cosine decay from 0.001 to 0.0001. They retain the minimum validation cost among five checkpoints spaced 2,000 updates apart. The final training CE, accuracy and command counts use the full archive before restoring the validation winner. Neither student trains the value heads.

### Architecture B, paired-branch simulator RL

Each independent fit starts at `own_skip6` and consumes 24 coupled ONLINE days in three balanced eight-day iterations. Each covers all eight headway × demand ratio × pressure combinations. One base pass selects the second decision in each direction, control stop and 900-second core interval. A singleton contributes its first visit. Missing strata stop the run. Eight intervals, four stops and two directions yield 64 snapshots per day. The entire tape is sampled before splitting disjoint directions. Both interacting lines stay together. Every feasible hold runs to the horizon with the same exogenous tape and frozen continuation. The simulator checks the branch matching the base command against the four base costs.

The primary action target is `ΔY_stationary = ΔY_core + (N_bg / N_core) × ΔY_bg`, in seconds per core passenger. Each passenger's waiting and riding seconds receive the same weights through the warmup and tail. For zero background differences the primary target equals the core difference exactly. The three auxiliary targets are unchanged. All valid actions contribute to the four training SDs across the cumulative buffer of 512, 1,024 and 1,536 states. Sampling weights halve with each iteration of age. The loss combines primary MSE, 0.1 times mean auxiliary MSE and 0.1 times softmin cross-entropy with temperature 0.25 and a range weight capped at 2 in standardized units.

The separate critic learns core and auxiliary Monte Carlo returns on all base trajectories. The restricted twin never uses a live continuation. The dropout arm shares each random visit mask across forks and draws either training channel with equal probability. Each iteration performs 3,000 AdamW updates with batch size 64, weight decay 0.001, gradient norm clipping at 1 and cosine decay from 0.001 to 0.0001. Validation compares core Y every 1,000 updates, averaging both masks for dropout. Each iteration's winner supplies the next continuation and the best of all nine checkpoints is deployed. All 12 fits can run in one wave. This training uses no MPC teacher or fluid surrogate. Deployment makes no simulator calls.

Training work includes every base day and every simulated suffix from command through physical drain. Each day's equivalent episodes equal one plus suffix vehicle-seconds divided by base vehicle-seconds. Steps count every command, including forced releases. Validation episodes and held-out audits have separate counts. The 24 base days alone understate the simulator cost.

### Frozen evaluation

All three paradigms finish selection before evaluation. Both four-day panels use all 16 cells under `link_one`. The two stressed cells also have forecast companions, donor-day placebo and uncoupled controls. Each RL policy's Panel A audit measures start MAPE, balanced sign accuracy and paired MAE against the primary core outcome. The same 128 pairs also supply a stationary sign and MAE comparison. Only the core outcome enters the ROADMAP gates. Native reconciliation covers nine policies on eight Panel A day-cell pairs per training seed, for 216 episodes across the three seeds.

## Evidence

- [Pilot report](diagnostics/pilot1c_report.md) and [machine-readable scores](diagnostics/pilot1c_report.json) contain the primary and companion results. Paired intervals use whole traffic days within each seed. The final scorecard reports means and sample standard deviations across training seeds and identifies which gates passed for every seed.
- [Round 3C baseline](diagnostics/round3c_baseline.json) preserves the comparison metrics and prior report digest. The report renderer reads it after frozen evaluation. The two rounds use the same evaluation panels.
- [Merge audit](diagnostics/merge_audit.json) preserves the first physics discrepancy and its frozen-checkpoint replay. Pilot manifests enable SUMO right of way at the coupled merge. The default legacy simulator keeps insertion order. The fast-only fixed-lane and split-lane comparisons test irrelevant rival observations.
- [Online audit](diagnostics/online_audit.json) records pre-decision costs and verified actions. The Architecture A replay reconstructs queues, clocks, commands and costs without invoking a model. The paired-branch simulator RL audit checks all 64 strata, reconstructs each directional passenger ratio, verifies exact reference identities and cumulative training scales, and reconciles fleet times against branch bus-hours.
- `diagnostics/artifacts/` holds generated NumPy archives, Torch weights, the training manifest and raw evaluation records. It is excluded from version control.

## Data contract

The behavior and two teacher archives use trajectory offsets. The leading observation dimensions are decision and mask, with the restricted channel first. Each action index addresses a unique hold in seconds. Padding uses −1 for commands and zero probability. Online records are grouped by day and direction. `live` records the realized mask. `dt` spans the time from each decision to the next one in that direction, including the final tail. Add the direction's initial costs to the sum of its decision intervals for an episode total. Use `n_core` to weight the two directions for a daily teacher cost.

The four cost columns are core 2W + V, background 2W + V, change in the unfinished core fraction, and active bus-hours. The first two divide by their separate fixed direction counts. The actor only receives numeric features from the causal encoder. Simulation identifiers support joins and event histories outside the network. The forecast, physical merge priority and policy information mask are separate choices.

The `*_forks.npz` files store one row per snapshot. `ref` indexes `menu`, `command` is the base hold in seconds, and `delta` has shape (states, actions, 4) in raw physical units. `bg_ratio` records the directional background-to-core passenger ratio. `prefix_vehicle_seconds` covers the elapsed part of that direction, including buses still running. The `decision_steps` and `vehicle_seconds` arrays are per suffix. Only positions with nonnegative menu entries count toward the loss, normalization or resource totals.
