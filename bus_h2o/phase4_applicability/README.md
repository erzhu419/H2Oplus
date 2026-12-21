# Phase 4 applicability foundation

Use the pinned LSTM-RL environment from the repository root. The commands regenerate the teacher rollouts, checkpoints, native comparisons, diagnostic probes and published reports. They run sequentially, with eight workers for the first training run, six for the repeat and two for the native pool. The Pilot training manifest and the original local student checkpoint are required for native comparisons.

~~~bash
export PATH=/home/erzhu419/anaconda3/envs/LSTM-RL/bin:$PATH
export PYTHONPATH=. LIBSUMO_AS_TRACI=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m bus_h2o.phase4_applicability.controllers_p4 --workers 8
python -m bus_h2o.phase4_applicability.controllers_p4 --verify-repeat --workers 6
python -m bus_h2o.phase4_applicability.native_p4 --workers 2
python -m bus_h2o.phase4_applicability.audit
python -m bus_h2o.phase4_applicability.report --include-repeat
set -o pipefail
python -m pytest -q bus_h2o/network_b/test_network_b.py bus_h2o/network_b_pilot1c/ bus_h2o/phase3_comparators/ bus_h2o/phase4_applicability/ | tee /tmp/p4-requested.log
python -m pytest -q bus_h2o/phase3_rl/ bus_h2o/phase3_changsha_bridge/ bus_h2o/route_a_control_screen/ bus_h2o/route_a/ | tee /tmp/p4-legacy.log
python -m bus_h2o.phase4_applicability.report --include-repeat --pytest-logs /tmp/p4-requested.log /tmp/p4-legacy.log
~~~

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

See [the native audit](diagnostics/stage41_physics_native_report.md) and [per-run evidence](diagnostics/stage41_physics_native_report.json). The two-berth saturation counterexample is an excluded trajectory. Keep the native occupancy check enabled.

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
