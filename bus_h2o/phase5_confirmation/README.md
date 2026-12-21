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

Training and selection are frozen. The runner accepts `dry_run`, `execute` and `report`. The development checks use at most six native or replay workers and one thread per numerical library. Temporary SUMO output stays under this package. The 20 CPU weight files belong in `diagnostics/artifacts/checkpoints/` with mode 0444. They are excluded from Git. A new checkout requires the matching local files and the original archive dependencies. Missing, extra or different weights stop verification.

The prospective manifest has SHA-256 `be95aa890b68f959190e4a039bebc2ab48638b366a3bb699d50f9c284638c655`. Its source and runtime maps describe the original selection. It retains all five validation checkpoints per fit, the normalization, allocation, four predecessor trees, helpers and archives. The training archive and prospective manifest both pass the Pilot encoder guard. The planning identity comes from the byte-locked registration. The runner never opens the retired planning ledger. Historical Phase 4 validation mismatches remain unpaired.

The signed `diagnostics/preparation.json` binds that unchanged manifest and its training report to the current source map, execution annex and runtime inventory. Admission recomputes the entire inventory, including installed distribution versions, Student t implementations, native extensions, executables and thread pools. It checks every original runtime binding as well. `permitted_dry_run.json` signs the development analysis, ordered logical-record digest and the current source and runtime digests. The dry run repeats the full computation and checks the signed payload and exact Markdown bytes. Each local signature uses a one-use preparation key. Only the separate release authority can grant execution access.

## Work and evidence

Each job groups a genuine recipient, any native replay and the required donor and shuffle. The generator records the actual cell and manifest identity. Only scheduled dispatch clocks shift. The history binds both manifests, the original donor digest, day, policy, fit, roster and dispatch phase. A completed run through the policy factory must certify the history before the strict-prefix reader can use it. The registered Pilot and Phase 4 traffic guards remain unchanged.

The adapter checks the decision and terminal streams for chronological order and unique bus-stop visits before sorting simultaneous decisions. The frozen simulators record only observed passenger events. The adapter checks the sparse maps against entrant identities, waiting, onboard, completion and denial counts before expanding them to one entry per person. Unobserved boarding, alighting and carrier entries are null. The adapter counts fast-engine warnings and measures premature departures from validated visits. Both handoffs require explicit nonnegative integer counters for warnings, premature departures, teleports and missed alightings. The two engines recompute actions separately. Temporary development XML is discarded.

The full synthetic fixture uses algebraic ordinals and exercises 78,400 fast keys, 80 native keys and 4,928 scalar safety checks. The two permitted development days exercise 16 genuine fast runs, eight same-policy donor histories, eight shuffles and 16 native replays. The smaller design has no restricted student or complete reference panel. It supports no formal seven-test decision.

The integer ledger stores W and V as passenger-second totals by entry cohort. Unserved equals waiting plus onboard. The analysis averages separate policy costs across fits and cells. It reports equal-cell all-passenger cost and a separate passenger-weighted sensitivity. The independent verifier reconstructs the registered daily contrasts using rational arithmetic. All integer comparisons are exact. Floating aggregates have absolute tolerance 1e-9 and zero relative tolerance. Only the ordered core tests support formal claims. A single unsafe fit vetoes deployment.

## Release boundary

The registered scope in `contract_gate.scope` and the detached schema in `check_release` apply to both execution and reporting. Admission requires an independently checked-out immutable commit. The allowlist for visible untracked files is empty. Any tracked change or entry from `git status --porcelain --untracked-files=all` blocks admission. Git-ignored checkpoint inputs remain subject to the exact filename, digest and mode census.

The root-controlled directory `/etc/h2oplus/phase5` holds the externally signed `release.json`, verification key `release.pem`, detached signature `release.sig`, private `ledger.key` and two independent review artifacts. The signed release must bind the full scope, run ID, release token, commit, checkpoint manifest, preparation, dry run, source and runtime hashes, ledger key, custody path and required sign-offs. The following two fields bind the actual detached bytes.

| Release field | Required detached file | Verification |
|---|---|---|
| `execution_annex_sha256` | `Route_A_Batch005_TierW_Review.md` | Must equal `9f8bc3af1f823b62fdbc1b7bb746e17d089bff723d284efe5a884d1584b79e8d` |
| `tier_l_audit_receipt_sha256` | `tier_l_audit_receipt.json` | Must equal the canonical lowercase SHA-256 of the independent receipt |

No execution approval, host credentials or custody state ship with the package. A process-local `PermissionHandle` authorizes only the admitted mode. Only a live execution attempt can use the sealed generator. Development ledger handles can open only their assigned temporary ledger. Reporting cannot generate traffic. Run the audited code on an isolated host with controlled imports and filesystem access. Python object identity guards callers within that trusted process. The host must also protect the frozen modules and credentials from other processes and arbitrary code execution.

## Single attempt and disclosure

The release authority must assign one permanent absolute `custody_path` per run ID on independently preserved storage outside the Git root. The custodian provisions a private regular file containing `{"run_id":"<signed run ID>","status":"UNUSED"}` in a private directory. Symlinks and multiple hard links are rejected. The coordinator needs exclusive directory locking, atomic replacement and file and directory fsync. The custodian must prevent deletion, rollback or reprovisioning of that record, including across checkouts and hosts. The application never initializes a missing external file. Authentication alone cannot detect simultaneous rollback of both storage domains.

The coordinator locks the stable custody directory with `flock` for the full attempt or report. It consumes the run ID before dispatch. Each authenticated ledger append is fsynced before the coordinator atomically replaces and fsyncs the authenticated custody record. The record retains the contract, checkpoint, source and release identities, attempt sequence 1, ledger sequence and head, status, retry eligibility, terminal fault count and sanitized fault metadata. A missing ledger for a consumed run ID, torn entry, changed identity or head mismatch blocks access. An interruption between the two durable writes fails closed. Preserve both records for independent investigation.

Each batch drains all submitted futures. A policy, domain or accounting exception permanently vetoes deployment even alongside a process loss. Only verified pool loss or evidence that the recorded coordinator process terminated permits an identical-input recovery. A pending entry alone grants no retry. Execution records reconciliation failures before exiting. Reporting can append a terminal reconciliation or analysis fault and the one disclosure marker. It authenticates the entire on-disk chain and checks custody again before publication.

The report path publishes one directory atomically. A terminal attempt produces only **HOLD / TERMINAL_FAILURE**, fault types, relevant logical keys or mismatch digests and the run integrity audit. Efficacy estimates, partial rankings, exception messages and p-values are excluded. The disclosure marker binds both output files and is durable before publication. A crash in that final interval blocks automatic republication.
