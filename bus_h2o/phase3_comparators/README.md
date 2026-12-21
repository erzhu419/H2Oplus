# Network B Phase 3 development comparators

[Development report](diagnostics/phase3_d0_d1_d2_d5_report.md) · [Results and paired integer ledgers](diagnostics/phase3_d0_d1_d2_d5_report.json) · [Clock and MPC methods](D01.md) · [Classical equations and references](D2.md)

## Reproduce

Use the pinned LSTM-RL environment from the repository root. The original Pilot 1C teacher archives, training metadata and checkpoints are local inputs. See the [one-time Round 3E compatibility audit](../network_b_pilot1c/README.md#p2-3e-01-encoder-verification) for an untouched copy. The local training manifest in this worktree already contains the binding.

```bash
export PATH="/home/erzhu419/anaconda3/envs/LSTM-RL/bin:$PATH"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -m bus_h2o.phase3_comparators.run_phase3 --workers 8
python -m bus_h2o.phase3_comparators.audit_report
python -m pytest -q -p no:cacheprovider bus_h2o/network_b/test_network_b.py bus_h2o/network_b_pilot1c/ bus_h2o/phase3_comparators/
git diff --check
```

The full command replaces the Phase 3 fit and evaluation artifacts and regenerates both reports. It verifies the original training contract before loading models. It never invokes the Pilot trainer or its report writer. Pass `--evaluate-only` to reuse Phase 3 fits. Run `python -m bus_h2o.phase3_comparators.report` to rebuild the reports from complete local ledgers without traffic replay.

The modules also support separate processes for each stage. All worker pools use Linux fork semantics. The full runner allows one to eight workers. When calling the individual screen and fitting modules, pass `--workers 8` or fewer explicitly. The screen accepts group names `d0 d1 d2 trees frozen support`, in any order, and replaces each requested ledger. Each group reads only its own frozen fits. No selection function takes development outcomes.

### Repeating the pinned benchmark

For the reported timing protocol, wait until all worker pools have exited and choose an idle logical CPU whose sibling is also idle. Run the following commands after the traffic screens. CPU 29 was used for this report. The full runner above does an ordinary serial benchmark without the optional activity limits.

```bash
taskset -c 29 python -m bus_h2o.phase3_comparators.latency --idle
python -m bus_h2o.phase3_comparators.report
python -m bus_h2o.phase3_comparators.audit_report
```

The driver waits for a two-second interval with at most 1% activity on the target CPU and its sibling individually, and at most 1.5% on average across all other logical CPUs. It launches one fresh interpreter at a time. The same sibling and off-core limits apply across the sampling loop. A violation repeats the entire start with the same day, method randomization and cell quotas. The driver never selects individual requests or uses their latency to decide on repeats. On a busy machine it may wait for an extended period.

The JSON records preflight ticks, counters for every accepted start and the activity that caused each repeat under `latency.idle_check` and `latency.processes`. Linux counters are read outside the individual timed requests. They measure average guest CPU activity and cannot certify exclusive physical-host access. The driver checks all 30 accepted JSON/NPZ pairs against the raw requests before writing the aggregate. Only this final series contributes to the report.

## Reading the evidence

- `protocol_p3.py` lists authorized allocations. Legacy and sealed days remain excluded. The two new validation factorials are reserved for the additional students. The original three frozen training seeds keep the selection histories recorded in Pilot 1C.
- `fit_students.py` verifies both original teacher archives and exports bounded histogram trees. The two in-support archives each contain 48 assigned days times five layouts. The dropout student samples one of the paired encodings on each live teacher row. Its checkpoint minimizes validation cost averaged over the two masks.
- `d5_diagnostics.py` constructs contract-checked portfolios. It pairs donor days by ordinal position, copies the recipient dispatch clock by bus ID, and records causal rival forecasts from the corresponding policy. The donor's own shocks, passengers and policy weights remain unchanged. Channel ablations only impute selected valid rival token fields.
- `screen.py` checks mandatory service and feasible commands. `native.py` compares independent SUMO and fast decisions on both highlighted cells of the first two days. The report builder requires the same manifest and fast outcomes for each sentinel and its screen counterpart.
- `analysis.py` defines day-paired intervals, the pooled stress margins and per-cell safeguards. Outcomes are generalized seconds per passenger. The paired difference field uses live p4 as reference in the coupled panel and each student's own live variant in the layout panels. The JSON contains the entire development screen, including seed-specific outcomes, with a separate all-passenger ratio across each stratum.
- In the JSON, `ledger.by_layout[layout][arm]` has one row per day-cell. Iterate `protocol.partitions.fresh` outside `protocol.cells`. `ledger.fields` names the integer quantities, including the exact cost numerators. The two cost numerators add before division by total passengers. `ledger.manifest_sha256` uses the same ordering. Frozen arm names have a training-seed suffix. Unsuffixed frozen summaries average those seeds within each day-cell.
- Generated fits, request samples and intermediate logs are ignored in `diagnostics/artifacts/`. The Markdown and JSON reports are retained.

Run `python -m bus_h2o.phase3_comparators.audit_report` to verify the published reports without local model artifacts or traffic simulation. It reconstructs each cost and completion rate from integer counts, checks coverage and native agreement, recomputes all paired estimates, derives the latency ratio intervals from process-level percentiles and compares the Markdown byte for byte with a fresh rendering of the JSON.
