# Phase 5 confirmation preparation

**SEALED_HOLD** applies to both confirmation banks. The historical contract retains both false flags. This directory contains preparation evidence and the code for a separately authorized attempt. The final release authority has not been provisioned by this package.

## Reproduce the permitted checks

Run at the repository root with the pinned environment and local frozen weights.

```bash
export PATH=/home/erzhu419/anaconda3/envs/LSTM-RL/bin:$PATH
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1 PYTEST_ADDOPTS="-p no:cacheprovider"
python -B -m bus_h2o.phase5_confirmation.runner dry_run
python -m pytest -q bus_h2o/phase5_confirmation/
python -B workflow/03_diagnosis/batch_007_phase4-applicability-surface/attachments/Route_A_Batch005_Probes.py --root . --archives --strict-power
```

The one-time `train` mode refuses an existing fit inventory. Training uses up to eight processes. Native runs and fresh-process verification use at most six. All new files, including temporary SUMO output, stay under this package. The 20 CPU weight files belong in `diagnostics/artifacts/checkpoints/` with mode 0444. They are excluded from Git. A new checkout requires the matching local files and the original archive dependencies. Preserve the weight bytes with the experiment archive. Missing or different weights stop verification.

The manifest binds the entire Python source map here, the four predecessor tree digests, external helpers, archive bytes, normalization, allocation, runtime and all five validation checkpoints per fit. The training archive and prospective manifest both pass the Pilot encoder guard. The planning identity comes from the byte-locked registration. The runner never opens the retired planning ledger. Historical Phase 4 validation mismatches remain unpaired.

`preparation.json` signs the model manifest and training report digests. `permitted_dry_run.json` signs the development analysis and a digest of the ordered logical results. Each signature uses a one-use local preparation key. These self-attestations document local integrity. Attribution depends on a trusted checkout and separate review. Neither key is trusted for execution. The dry run repeats the full computation and compares the signed payload and exact Markdown bytes.

## Work and evidence

Each job groups a genuine recipient, any native replay and the required donor and shuffle. Donor innovations and eligibility are independent. Only scheduled dispatch clocks shift. The existing event reader uses a strict left boundary after phase alignment. All control binds to the published roster at reset. The registered Pilot and Phase 4 traffic guards remain unchanged.

Each visit is checked by bus and stop, ordered by decision tick with a bus-ID tie break for simultaneous decisions. Each passenger record includes identity, carrier, boarding, alighting and denial count. The fast and native engines recompute actions separately. Native stop, occupancy, trip and service checks run before the handoff digest is accepted. Raw temporary development XML is discarded.

The full synthetic fixture uses algebraic ordinals and exercises 78,400 fast keys, 80 native keys and 4,928 scalar safety checks. The two permitted development days exercise 16 genuine fast runs, eight same-policy donor histories, eight shuffles and 16 native replays. The smaller design has no restricted student or complete reference panel. It supports no formal seven-test decision.

The integer ledger stores W and V as passenger-second totals by entry cohort. Unserved equals waiting plus onboard. The analysis averages separate policy costs across fits and cells. It reports equal-cell all-passenger cost and a separate passenger-weighted sensitivity. The independent verifier reconstructs the registered daily contrasts using rational arithmetic. All integer comparisons are exact. Floating aggregates have absolute tolerance 1e-9 and zero relative tolerance. Only the ordered core tests support formal claims. A single unsafe fit vetoes deployment.

## Release boundary

The dispatcher accepts only the four fixed modes. Execution and reporting require a detached, externally signed record in the root-controlled directory `/etc/h2oplus/phase5`. The trusted public key is `release.pem`, the raw signed bytes are `release.json`, and `release.sig` is the binary SHA-256 signature checked with OpenSSL. The separately provisioned `ledger.key` authenticates the attempt log. No release records, private credentials or signed traffic authorizations ship here.

The exact typed scope and required fields are defined in `contract_gate.scope` and `check_release`. They require an immutable clean commit, the attested manifest, runtime and runner hashes, checkpoint verification, the signed development receipt, a run ID and explicit token, and independent review and private-sidecar sign-offs. The historical byte pin remains authoritative. Any source change invalidates the existing runner binding.

Only an admitted run can open its attempt directory. A single coordinator takes an exclusive lock, authenticates the append-only chain, writes each start before dispatch and fsyncs each complete bundle. A recorded worker loss or interrupted coordinator permits an identical-input retry. Conflicts, torn lines and policy failures fail closed. Reporting reopens the ledger read-only and requires independent reconciliation before one atomic disclosure. A recorded policy failure produces a hold report. The local ledger assumes preservation of the attempt directory by the execution host. External custody of the run ID and ledger remains necessary to prevent whole-directory rollback.
