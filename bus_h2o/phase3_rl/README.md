# Phase 3 transit control experiments

The [Markdown report](diagnostics/phase3_d3_d4_report.md) summarizes the paired development screen. The [JSON report](diagnostics/phase3_d3_d4_report.json) retains the selection histories, per-cell results, audit rows, latency samples and verification counts. Verify the published tables with `python -m bus_h2o.phase3_rl.report --verify` from the worktree root.

The [D3 faithful comparison](diagnostics/phase3_d3_faithful_comparison.csv) compares the three-seed means at `d019361e1754` with the causal retrain on the same 256 day-cells. Each delta is the causal mean minus the old mean in seconds per passenger. Negative values indicate lower cost.

## Reproduce the experiment

Use the pinned Python environment, Torch 2.4.1 and native SUMO 1.25.0. The read-only Pilot 1C inputs in `bus_h2o/network_b_pilot1c/diagnostics/artifacts/` must include `offline_42.npz`, `training.json`, the three seeds of RL1, live student and ArchB dropout checkpoints referenced there, and `evaluation_{42,43,44}.json` for checking the frozen Panel A forks. The archive and model files are checked against SHA-256 digests.

```bash
set -eo pipefail
export PATH=/home/erzhu419/anaconda3/envs/LSTM-RL/bin:$PATH
export PYTHONPATH=. PYTHONDONTWRITEBYTECODE=1 LIBSUMO_AS_TRACI=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTEST_ADDOPTS="-p no:cacheprovider"
logs=bus_h2o/phase3_rl/diagnostics/artifacts
mkdir -p "$logs"
python -u -m bus_h2o.phase3_rl.train --workers 8 --resume 2>&1 | tee "$logs/training.log"
python -u -m bus_h2o.phase3_rl.evaluate --workers 8 --resume 2>&1 | tee "$logs/evaluation.log"
PYTHONPATH=. python -m pytest -q bus_h2o/phase3_rl/ | tee "$logs/pytest.log"
python -m bus_h2o.phase3_rl.report
python -m bus_h2o.phase3_rl.report --verify
git diff --check
```

Training and evaluation run sequentially. Each pool has at most eight processes, with single-threaded Torch and BLAS. Each wave releases its workers before garbage collection. Logs, weights and intermediate data are ignored under `diagnostics/artifacts/`. Use `--resume` only with the same inputs and experiment design. A changed frozen manifest requires a fresh evaluation.

Track 2 verifies the Pilot 1C training manifest with `verify_training()` before loading frozen checkpoints. The panel identity and report retain the verified encoder `contract_sha256`. D3 faithful records must also carry `credit_assignment=latest_dependent_decision`. Earlier faithful checkpoints are incompatible with this training objective. The regression suite replays the seed-44 terminal hold and tests both directions on all 48 OFFLINE assignments for unchanged prefixes and conserved reward totals.

## Protocol and interpretation

- `protocol_rl.py` limits simulation to assigned day-cell pairs. The development panel crosses 16 days with 16 service cells. The prespecified stressed subset uses H360/σ75 and H600/σ120 at ρ = 0.5 and pressure = 1.0. No confirmation day is available to a controller.
- `d4_offline_hybrid.py` fits the nuisance intercept and reference-centered differences. Only the differences rank actions during deployment. `standard.py` implements ten additional discrete controls using the same causal 4 + 4 vehicle encoder. All new fits select solely on the 32 VAL_P3 assignments. The three frozen Pilot 1C references retain their original selection.
- `d3_transit_marl.py` saves the 72-episode prefix and continues on-policy up to 240 episodes. Two consecutive unsuccessful checks after episode 72 trigger early stopping. Summing the two rows would charge the shared prefix twice. If only the prefix actor survives an interruption, training rebuilds the critic, optimizer and random stream. It verifies actor weights, selection and online resource totals against the saved prefix before continuing, and reuses the original validation history.
- `evaluate.py` freezes native choices before screening. Seed 42 validation costs select the best of IQL, CQL, Cal-QL, WSRL, RLPD, ensemble SAC and QR, and the best D3 row across both caps. All six references run on the same panel. Identical selected actors across D3 caps share one deterministic rollout per seed and cell. The report identifies each such reuse. The scalar deployment trace is checked against eager inference at the first two controlled events on every tape. Timing and native comparisons use eager inference.
- `audits.py` follows the Pilot 1C fork protocol on Panel A and the first fresh block. Both interacting lines continue in the affected direction for each counterfactual suffix. Every saved frozen RL1 Panel A row must match its original record. Native checks compare live SUMO visits, carrier assignments, passenger clocks, costs and service counts against a fresh event simulation.
- `results.py` checks budgets, validation winners, raw timing percentiles, pairing and native replay. The three planners run once per day-cell. Learned rows average seeds 42–44. Core and background costs use equal day-cell weights, with passenger-weighted versions alongside. Y_all divides summed integer passenger-seconds by the full passenger count. `report.py` verifies every Markdown table header and cell against the serialized JSON.
