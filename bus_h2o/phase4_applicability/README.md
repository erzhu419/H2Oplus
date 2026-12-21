# Phase 4 applicability foundation

Use the pinned LSTM-RL environment from the repository root. The commands regenerate the teacher rollouts, checkpoints, native comparisons, diagnostic probes and published reports. They run sequentially, with eight workers for the first training run, six for the repeat and two for the native pool. The Pilot training manifest and the original local student checkpoint are required for native comparisons.

~~~bash
export PATH=/home/erzhu419/anaconda3/envs/LSTM-RL/bin:$PATH
export PYTHONPATH=. LIBSUMO_AS_TRACI=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1 PYTEST_ADDOPTS="-p no:cacheprovider"
export TMPDIR="$PWD/bus_h2o/phase4_applicability/diagnostics/artifacts"
mkdir -p "$TMPDIR"
python -m bus_h2o.phase4_applicability.controllers_p4 --workers 8
python -m bus_h2o.phase4_applicability.controllers_p4 --verify-repeat --workers 6
python -m bus_h2o.phase4_applicability.native_p4 --workers 2
python -m bus_h2o.phase4_applicability.audit --write-artifacts
python -m bus_h2o.phase4_applicability.report --include-repeat
python -m pytest -q bus_h2o/phase4_applicability/
~~~

For read-only verification of the published comparison matrix, use
`python -m bus_h2o.phase4_applicability.audit --live --workers 6`. This runs
all 150 native comparisons and ten tie fixtures. The default audit checks the
archived native matrix. Both modes compare 256 complete bridge trajectories
against the frozen engine and repeat the native saturation probes. The Stage
4.1 JSON separates deterministic `scientific_evidence` from `runtime_metadata`.
The original Markdown retains the recorded timings, so use the archived
metadata when checking its bytes after a new training run.

## Using the model

~~~python
from bus_h2o.phase4_applicability.controllers_p4 import bind
from bus_h2o.phase4_applicability.fast import FastSimulator
from bus_h2o.phase4_applicability.forecasts import Sensor, calibrate
from bus_h2o.phase4_applicability.protocol_p4 import make_tape_p4

cell = (360, 75, 0.5, 1.0)
tape = make_tape_p4(14001, cell, layout="panel4b", berth_capacity=2, flexible_share=0.35)
sim = FastSimulator(tape)
episode = sim.run(bind("L_MPC_cap", sim.tracker))
ledger = episode["mechanisms"]

physical = make_tape_p4(14001, cell, kappa=0.5)
forecast = Sensor(calibrated=True).factory(calibrate(0.5))
sim = FastSimulator(physical, forecast_mode=forecast)
episode = sim.run(bind("L_MPC_p4", sim.tracker))
errors = episode["forecast_errors"]
~~~

The Phase 4 simulator subclasses the frozen Network B engine. The original class and Trip remain unchanged because the Pilot contract verifies their source bytes before loading a checkpoint. Use the Phase 4 simulator for all new tapes. Its default information set is link one. The native adapter in native_p4.py passes the same information set and recomputes each action.

- The protocol accepts fresh development and donor days, plus only the assigned OFFLINE and VAL_P4 cells. Use the canonical pairs in Pilot OFFLINE and Phase 4 VAL_ALLOCATION for fitting.
- Use layout="coupled" for historical eligibility and inline B=1, "panel4b" for nested eligibility with shared parking and "bridge" for its matched inline B=1 comparison. "split_lanes" and "captive_four" are separate controls.
- The shared-capacity challenger prices forecast occupancy with a first-free-berth queue. Its forecast dwell windows are approximations. The frozen pair retains the original price-four objective and single-berth indicator.
- For recovery, compare the original manifest with physics.with_recovery(tape) and use physics.recovery_metrics to verify the prefix before scoring extra service. The native suite does this automatically.
- The telemetry router holds privileged event buffers. Bind controllers through controllers_p4.bind, which gives them only the current policy view. Dedicated deterministic streams feed link-two innovations, rider ranks, telemetry noise, missing updates and feeder jitter.

Fast occupancy is half-open, [arrival, departure). Every delayed admission
reserves a slot per platform. All paths recheck occupancy before service,
including the rear shortcut, validation and teacher collection with
`ledger=False`. Four eastbound launches at 0, 20, 30 and 71 seconds with
60-second holds at EB_trunk0 peak at two on B=2. A separate native fixture
still violates capacity at tick 378. That trajectory remains excluded.
See [the native audit](diagnostics/stage41_physics_native_report.md) and
[per-run evidence](diagnostics/stage41_physics_native_report.json).

## Stage 4.2 benchmark bridge and Panel 4A

Read the [development report](diagnostics/panel4a_report.md) and
[paired estimates and integer ledgers](diagnostics/panel4a_report.json).
From the repository root in the pinned environment, run these commands sequentially.

~~~bash
export PATH=/home/erzhu419/anaconda3/envs/LSTM-RL/bin:$PATH
export PYTHONPATH=. PYTHONDONTWRITEBYTECODE=1 LIBSUMO_AS_TRACI=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m bus_h2o.phase4_applicability.panel4a --workers 8
python -m bus_h2o.phase4_applicability.report_panel4a
python -m bus_h2o.phase4_applicability.audit_panel4a --cache --manifests --workers 8
PYTEST_ADDOPTS="-p no:cacheprovider" python -m pytest -q bus_h2o/phase4_applicability/
git diff --check
~~~

The runner needs the bound Pilot 1C training file, frozen checkpoints, Phase 3
comparator fits and RL artifacts, and Stage 4.1 dropout checkpoints. It verifies
the encoder contract first, including its mandatory training-day fixture.
All evaluation tapes use days 14001–14016 and their paired donors 14901–14916.
Each distinct cell and day has a single writer. Rerunning the first command
resumes completed controller keys in the same generation. Source and frozen
input hashes define a generation. Checksummed JSONL files live under the
ignored `diagnostics/artifacts/panel4a/` directory.

Round 5 retains the original checksummed rows. The only permitted transitions
between original and verification generations are the three exact digest
pairs in `report_panel4a.ARCHIVED`. A and C run inline. For B, the verification
also pins the original two-berth integer and occupancy columns and requires
full replay receipts. The original production bindings are in Panel 4A
`inputs` and Panel 4B/4C `cache_inputs`. Current verification bindings are
in `verification_inputs` and `inputs`, respectively. A fresh full panel run
uses its own generation. Both reports and audits use
`scipy.stats.t.ppf(0.975, n - 1)` and reconcile intervals with absolute
tolerance 1e-9 and zero relative tolerance.

The standalone command `python -m bus_h2o.phase4_applicability.audit_panel4a`
needs only the published reports and the code environment. It rebuilds summaries
and intervals from the embedded integer columns, checks the original release
criteria and compares the Markdown bytes. The optional `--cache` flag also
checks checkpoint bindings, raw ledger equality and overlapping Stage 4.1 SUMO
sentinels. The `--manifests` flag regenerates the exogenous tapes and noise
statistics without running the controllers.

Under `results`, each stratum lists its cells and the three day blocks. The
`outcomes` keys with an `@seed` suffix give individual fits. Unsuffixed learned
arms average seeds inside each day-cell. Paired cost triples contain the mean,
lower and upper 95% limits. For `ledger`, use `protocol.fields` and, only at
pressure 1.4, `protocol.overload_suffix`. The original 14,400-second clock
remains the cutoff for accrued outcomes. Recovery starts after that cutoff
with an unchanged passenger roster and ends at 19,800 seconds.

## Stage 4.3 mechanism and forecast experiments

The [report](diagnostics/panel4b_4c_report.md) and
[ledger and estimates](diagnostics/panel4b_4c_report.json) cover the two new
development panels. The [Phase 5 contract](diagnostics/phase5_preregistration_contract.json)
records a sealed design. Its writer reads the hash-pinned archived Phase 3
integer welfare ledger to recover the seven daily sample SDs. It archives
full-precision multipliers 1, k₁₆ and k₈, with kₙ = √((n−1)/χ²₀.₀₅,ₙ₋₁).
No historical traffic is regenerated. The one-time `preregister_p5 --supersede`
transition accepts only the prior file identified by `supersedes_contract_sha256`.
Normal verification preserves the timestamp and fails on source drift.
Phase 5 remains `SEALED_HOLD` with `authorized=false`. Future checkpoint
bindings, independent sign-off and explicit release remain pending.

Use the pinned environment and Stage 4.2 inputs, including the complete
Panel 4A cache. Run these commands in sequence from the repository root.

~~~bash
export PATH=/home/erzhu419/anaconda3/envs/LSTM-RL/bin:$PATH
export PYTHONPATH=. PYTHONDONTWRITEBYTECODE=1 LIBSUMO_AS_TRACI=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTEST_ADDOPTS="-p no:cacheprovider"
export TMPDIR="$PWD/bus_h2o/phase4_applicability/diagnostics/artifacts"
mkdir -p "$TMPDIR"
python -m bus_h2o.phase4_applicability.panel4b --workers 8
python -m bus_h2o.phase4_applicability.panel4c --workers 8
python -m bus_h2o.phase4_applicability.verify_b2 --workers 8
python -m bus_h2o.phase4_applicability.age_replay --workers 8
python -m bus_h2o.phase4_applicability.preregister_p5
python -m bus_h2o.phase4_applicability.report_panel4b_4c
python -m bus_h2o.phase4_applicability.audit_panel4b_4c --cache --native
python -m pytest -q bus_h2o/phase4_applicability/
git diff --check
~~~

The two runners verify Pilot training before loading any checkpoint and
resume checksummed per-controller rows under ignored artifacts. Every
development tape uses a fresh day or its one-to-one matched donor. Panel 4C
uses the archived Stage 4.1 regressions. The eight sensor regimes share a
physical manifest. The clean telemetry replay checks the earlier integer
welfare ledger before adding forecast scores.

### What the berth diagnostics measure

- `berth_delay_s` is the legacy approach delay charged by the motion engine.
  It includes clearance delays and misses some parking paths.
- `berth_wait_s` is the bus-second integral of full occupancy from projected
  free approach to admission. The simulator calls it `berth_wait_bus_s` and the
  Panel 4B ledger uses `berth_wait_seconds`. Positive integrals count as
  blocked arrivals. On day 14012 at H360, ρ=0.5, p=1, f=0.35, B=2, zero
  had legacy delay 0 and mechanism wait 38.
- `queued_at_full_pair` is an event recorded in `saturation_events` when a
  B=2 arrival queues behind two admitted buses. This can occur before the
  projected approach tick. Two triggered recipients had zero mechanism wait.

### Native qualification and limits

Stage 4.1 matched 150/150 mixed-regime comparisons on two development days,
including parking sentinels. Restrict claims of exact tick-by-tick identity
to the tested inline B=1 domain. B=2 and B=4 shared parking are microscopic
approximations. The five-second reinsertion check can block the front bus
even when a follower is braking or stopped. Rear-first refill may require
14.5 m and about five seconds while fast assumes 29 m and seven seconds.
Same-tick departure and passenger exchange order can change denial counts.

The [direct paired comparison](diagnostics/panel4b_4c_report.md#paired-native-interaction-and-unqueued-parking-checks)
uses H360/σ75, ρ=0.5, p=1 on days 14001–14004. Both engines run both
masks at all four interaction corners plus B=2 at f=0.35 and 0.70.
G is restricted minus live cost. I = G(0.70,1) − G(0.70,4) − G(0,1) + G(0,4).
The entries are seconds per entrant. Each pair gives fast / SUMO 1.25.0.

| Policy | Mean core I | Mean all I | Max abs ΔY core / all | Max abs ΔG | Max abs ΔI |
|---|---|---|---|---|---|
| MPC p4 | +5.646093750 / +5.646093750 | +3.442366071 / +3.442366071 | 0 / 0 | 0 | 0 |
| Original BC @42 | −1.313515625 / −1.313515625 | −1.207946429 / −1.207946429 | 0 / 0 | 0 | 0 |
| Dropout BC @42 | +4.335000000 / +4.335000000 | +2.662500000 / +2.662500000 | 0 / 0 | 0 | 0 |

Four denial records differed among the 144 runs. Ten additional unqueued
sentinels changed the picture. On day 14003 at p=0.85, f=0.70, B=4,
BC @44 core G rose from +2.620220588 to +2.624632353. On day 14005 at
p=1, f=0, zero had native minus fast core costs of −0.008750 and −0.008125
at B=2 and B=4. Across all 154 runs, maximum absolute ΔY was 0.008750 core
and 0.005000 all. Maximum absolute ΔG was 0.004411765 core and 0.002521008
all. No holds or boarding vehicles changed. These are sample maxima.

The [27 queue-triggered replays](diagnostics/panel4b_4c_report.md#native-checks-at-the-two-berth-boundary)
cover 25 recipients and two donors. SUMO admitted at most two buses in all
27. Sixteen differed on visits or riders. The largest absolute ΔY was
0.0459375 core and 0.030000 all. Both donors ran ordinary live BC on day
14912 for the matched recipient shuffle. The fast B2 regression matched
144 teacher episodes, 1,152 validation costs, 13,056 recipient rows and
768 donor guards against the original evidence.

### Noisy clocks

q is a noisy event-clock and extrapolation intervention. Even at q=0 a
realized stop-1 arrival triggers delivery, so event occurrence remains
informative. Synthetic timestamps can exceed decision time. Across both
BC masks, q05 and q00 produced 25,785 and 33,147 negative ages respectively
per 5,302,272 selected nonpadding tokens. The
[age sensitivity](diagnostics/panel4b_4c_report.md#negative-update-ages-and-the-age-floor)
compares 256 closed-loop pairs at H360/σ75 and H600/σ120 on all 16 days,
holding event delivery and forecast extrapolation rules fixed.

The standalone audit without flags reads the shipped reports and source
files. It recomputes statistics from compressed integer columns and error
totals and independently checks the interaction intervals, mechanism
ledgers, physical moments and sensor summaries. The `--cache` flag checks
local archive and cache bytes. The `--native` flag repeats all 154 paired
and sentinel runs and all 27 saturation replays. Any change to a locked
Python source requires a new prospective contract review.

Use the report module's decode function on the B or C entry under evidence
to recover ordered day-cell records. Each record contains a header and rows
in the corresponding protocol.designs order. The protocol lists the column
names. Labels ending in @42, @43 or @44 identify an individual fit. The
unsuffixed learned policy averages all three inside each day-cell.
