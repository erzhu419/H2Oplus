"""Fixed Phase 5 dispatcher. The command line accepts a single mode and no overrides."""

from collections import Counter
from concurrent.futures import Future, ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from itertools import islice, product
import multiprocessing
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

from . import contract_gate as gate
from .ledger import Ledger, logical, sync_directory
from .provenance import B1, PIN, canonical, digest, require


def bundle(job, native_days):
    d, c, arm, fit = job
    keys = [("genuine", d, c, arm, fit, "fast", None)]
    if arm in (gate.M1, B1):
        keys.extend((role, d, c, arm, fit, "fast", d+900) for role in ("donor", "shuffle"))
    if d in native_days and c in gate.STRESS and (arm, fit) in gate.SENTINELS:
        keys.append(("genuine", d, c, arm, fit, "native", None))
    return keys


def plan(permission):
    days, cells, policies = gate.design(permission)
    from .audit_p5 import expected
    jobs = [(d, c, a, s) for (d, c), (a, s) in product(product(days, cells), policies)]
    keys = [k for job in jobs for k in bundle(job, days[:10])]
    mini = len(days) == 2
    counts = Counter((r, e) for r, _, _, _, _, e, _ in keys)
    require([counts["genuine", "fast"], counts["shuffle", "fast"],
             counts["donor", "fast"], counts["genuine", "native"]]
            == ([16, 8, 8, 16] if mini else [43200, 17600, 17600, 80])
            and set(keys) == expected(days, mini), "workload mismatch")
    return days, cells, jobs


def _initialize(permission):
    global _access
    gate.state(permission, ("execute", "dry_run"))
    import torch
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    _access = permission


def _worker(job):
    try:
        gate.check_job(_access, job)
        from .engines import episode
        return episode(_access, job)
    except BrokenProcessPool:
        # A policy exception with this name is not evidence that this pool lost a process.
        raise RuntimeError("worker policy failure") from None
    except Exception:
        raise
    except BaseException:
        # A worker's SystemExit must not abort the coordinator's drain.
        raise RuntimeError("worker aborted") from None


class WorkerLoss(BrokenProcessPool):
    """Raised only after journaling the entire failed batch."""


def _drain(ledger, days, active):
    """Resolve a bounded batch, including submit failures, before classifying missing outcomes."""
    results, failures, lost, missing = {}, {}, [], []
    for future, job in active.items():
        if future.cancelled():
            missing.append(job)
            continue
        try:
            block = future.result()
        except BrokenProcessPool:
            lost.append(job)
        except Exception as exc:
            failures[job] = exc
        else:
            try:
                expected = bundle(job, days[:10])
                require(len(block) == len(expected) and {logical(r) for r in block} == set(expected),
                        "bundle mismatch")
                canonical(block)
                results[job] = block
            except Exception as exc:
                failures[job] = exc

    if missing and not lost and not failures:
        failures.update((job, RuntimeError("unverified cancellation")) for job in missing)
        missing.clear()

    # Preserve terminal faults first. A loss never erases a completed sibling or permits a
    # retry after a substantive failure, even across an interrupted coordinator restart.
    for job in sorted(failures):
        ledger.append("failure", job=job, reason=type(failures[job]).__name__)
    for job in sorted(results):
        ledger.append("result", job=job, rows=results[job])
    for job in sorted(lost):
        ledger.append("infrastructure", job=job, reason="BrokenProcessPool")
    for job in sorted(missing):
        if failures:
            ledger.append("unresolved", job=job)
        else:
            ledger.append("infrastructure", job=job, reason="BrokenProcessPool")
    if failures:
        if ledger.mode == "dry_run":
            raise failures[min(failures)]
        raise RuntimeError("Policy or integrity failure. Attempt on hold") from None
    if lost:
        raise WorkerLoss("Verified worker loss. Resume against the same custody record")


def dispatch(permission, ledger, days, jobs):
    gate.state(permission, ("execute", "dry_run"))
    require(ledger.permission is permission and ledger.done | set(ledger.pending) <= set(jobs),
            "unregistered retry")
    ledger.recover()
    queue = (job for job in jobs if job not in ledger.done)
    with ProcessPoolExecutor(max_workers=6, mp_context=multiprocessing.get_context("fork"),
                             initializer=_initialize, initargs=(permission,)) as pool:
        while True:
            batch = list(islice(queue, 6))
            if not batch:
                break
            for job in batch:
                gate.check_job(permission, job)
            active = {}
            for job in batch:
                ledger.append("start", job=job)
                try:
                    future = pool.submit(_worker, job)
                except Exception as exc:
                    future = Future()
                    future.set_exception(exc)
                    active[future] = job
                    break
                active[future] = job
            _drain(ledger, days, active)
            if len(ledger.done) % 100 < len(batch) or len(ledger.done) == len(jobs):
                print(f"Validated {len(ledger.rows)} logical rows", flush=True)


def reconcile(permission, rows, days, mini):
    from .audit_p5 import reconcile as audit
    from .train_prospective import inventory
    pin = gate.state(permission, ("dry_run", "execute", "report"))[3]
    m = inventory(pin)
    audit(rows, days, mini, m)
    return m


def reduce_and_verify(permission, rows, manifest=None):
    mode = gate.state(permission, ("dry_run", "report"))[0]
    from . import audit_p5, reducer
    from .engines import UNITS
    from .render import markdown
    days, cells, _ = gate.design(permission)
    mini = mode == "dry_run"
    m = manifest if manifest is not None else reconcile(permission, rows, days, mini)
    report = reducer.analyze(rows, days, cells, mini)
    report.update(units=UNITS, days=list(days), contract_sha256=PIN,
                  manifest_sha256=gate.state(permission, (mode,))[3],
                  records_sha256=digest([digest(rows[k]) for k in sorted(rows)]))
    if mini:
        from .attestation import verify
        receipt = verify(gate.RECEIPT)
        report.update({k: receipt[k] for k in ("runner_sha256", "runtime_sha256")})
    audit_p5.verify(rows, days, mini, m, report)
    content = markdown(report)
    audit_p5.check_markdown(report, content)
    return report, content


def dry_run(permission):
    gate.state(permission, ("dry_run",))
    days, _, jobs = plan(permission)
    with gate.development_path(permission) as path:
        with Ledger(permission, path) as ledger:
            dispatch(permission, ledger, days, jobs)
            reconcile(permission, ledger.rows, days, True)
            ledger.append("complete")
        with Ledger(permission, path, readonly=True) as replay:
            require(replay.closed, "missing completion")
            return reduce_and_verify(permission, replay.rows)


def _terminal(ledger, event, exc):
    # Never serialize an exception message, traceback or the partial reduction.
    from .audit_p5 import fault_metadata
    ledger.append(event, reason=type(exc).__name__, **fault_metadata(exc))


def _execute(permission, ledger, days, jobs):
    try:
        dispatch(permission, ledger, days, jobs)
        reconcile(permission, ledger.rows, days, False)
        ledger.append("complete")
    except WorkerLoss:
        raise
    except Exception as exc:
        if not ledger.faults:
            _terminal(ledger, "reconciliation_fault", exc)
        raise RuntimeError("Terminal execution failure. HOLD") from None


def _publish(ledger, result, text):
    from hashlib import sha256
    location = ledger.path.parent
    require(not os.path.lexists(location/"disclosure"), "already disclosed")
    with TemporaryDirectory(dir=location) as temp:
        stage = Path(temp)/"release"
        stage.mkdir()
        for name, content in (("report.json", canonical(result)), ("report.md", text)):
            with (stage/name).open("xb") as out:
                out.write(content)
                out.flush()
                os.fsync(out.fileno())
        sync_directory(stage)
        ledger.verify(full=True)
        ledger.append("disclosure", report_sha256=digest(result), markdown_sha256=sha256(text).hexdigest())
        ledger.verify()
        os.rename(stage, location/"disclosure")
        sync_directory(location)


def _report(permission, ledger, days):
    from .render import terminal_failure
    require(not ledger.disclosed and (ledger.closed or ledger.faults), "no interim reporting")
    if not ledger.faults:
        phase = "reconciliation_fault"
        try:
            manifest = reconcile(permission, ledger.rows, days, False)
            phase = "analysis_fault"
            result, text = reduce_and_verify(permission, ledger.rows, manifest)
        except Exception as exc:
            _terminal(ledger, phase, exc)
    if ledger.faults:
        result, text = terminal_failure(ledger)
    _publish(ledger, result, text)
    if ledger.faults:
        raise RuntimeError("HOLD / TERMINAL_FAILURE. Integrity disclosure recorded") from None


def sealed(permission):
    mode = gate.state(permission, ("execute", "report"))[0]
    days, _, jobs = plan(permission)
    with gate.attempt(permission) as ledger:
        if mode == "execute":
            _execute(permission, ledger, days, jobs)
        else:
            _report(permission, ledger, days)


def main(argv):
    if len(argv) != 1 or argv[0] not in ("dry_run", "execute", "report"):
        raise SystemExit("Expected exactly one mode without overrides")
    permission = gate.authorize(argv[0])
    if argv[0] == "dry_run":
        result, content = dry_run(permission)
        from .attestation import attest, verify
        if gate.DRY_RESULT.exists():
            require(verify(gate.DRY_RESULT) == result and gate.DRY_REPORT.read_bytes() == content,
                    "development replay drift")
        else:
            with gate.DRY_REPORT.open("xb") as stream:
                stream.write(content)
            attest(gate.DRY_RESULT, result)
    else:
        sealed(permission)


if __name__ == "__main__":
    main(sys.argv[1:])
