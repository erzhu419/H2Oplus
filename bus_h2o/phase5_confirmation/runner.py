"""Fixed Phase 5 dispatcher. The command line accepts a single mode and no overrides."""

from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from concurrent.futures.process import BrokenProcessPool
from itertools import islice, product
import multiprocessing
import os
import sys

from . import contract_gate as gate
from .ledger import Ledger, logical, sync_directory
from .provenance import B1, PIN, canonical, digest, file_sha, require, strict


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
        # Normalize even successful output to plain data before the executor pickles it.
        return "ok", strict(canonical(episode(_access, job)))
    except BaseException as exc:
        return "fail", type(exc).__name__


class WorkerLoss(BrokenProcessPool):
    """Raised only after journaling the entire failed batch."""


def _drain(ledger, days, active):
    """Commit resolved outcomes immediately. Only pool loss depends on sibling outcomes."""
    # A pre-cancelled Python 3.8 Future may never notify an as_completed waiter.
    missing = [job for future, job in active.items() if future.cancelled()]
    if missing:
        active = {f: job for f, job in active.items() if job not in missing}
    lost = []
    for future in as_completed(active):
        job = active[future]
        if future.cancelled():
            missing.append(job)
            continue
        try:
            outcome = future.result()
        except BrokenProcessPool:
            lost.append(job)
            continue
        except BaseException as exc:
            # Propagate coordinator interrupts, but persist any exception actually
            # carried by a completed future, including SystemExit.
            if not isinstance(exc, Exception) and not (future.done() and future.exception() is exc):
                raise
            ledger.append("failure", job=job, reason=type(exc).__name__)
            continue
        try:
            require(type(outcome) is tuple and len(outcome) == 2, "worker envelope")
            tag, value = outcome
            require(type(tag) is str and tag in ("ok", "fail"), "worker outcome")
            if tag == "fail":
                require(type(value) is str and value.isidentifier(), "worker exception type")
            else:
                expected = bundle(job, days[:10])
                require(type(value) is list and len(value) == len(expected)
                        and {logical(r) for r in value} == set(expected), "bundle mismatch")
                canonical(value)
        except Exception as exc:
            ledger.append("failure", job=job, reason=type(exc).__name__)
            continue
        if tag == "fail":
            ledger.append("failure", job=job, reason=value)
        else:
            ledger.append("result", job=job, rows=value)

    if ledger.faults:
        for job in sorted(lost + missing):
            ledger.append("unresolved", job=job)
    elif lost:
        for job in sorted(lost):
            ledger.append("infrastructure", job=job, reason="BrokenProcessPool")
        for job in sorted(missing):
            ledger.append("cancelled", job=job, pool_loss_job=max(lost))
        raise WorkerLoss("Verified worker loss. Resume against the same custody record")
    else:
        for job in sorted(missing):
            ledger.append("failure", job=job, reason="UnverifiedCancellation")
    if ledger.faults:
        raise RuntimeError("Policy or integrity failure. Attempt on hold")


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
                    ledger.append("failure", job=job, reason=type(exc).__name__)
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
    report.update(units=dict(UNITS), days=list(days), contract_sha256=PIN,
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


def _finish_disclosure(ledger):
    """Resume on either side of the rename, using only the authenticated staged bytes."""
    require(ledger.staged and not ledger.disclosed, "no staged disclosure")
    ledger.verify(full=True)
    location = ledger.path.parent
    stage, published = location/".disclosure_stage", location/"disclosure"
    require(os.path.lexists(stage) != os.path.lexists(published), "missing or ambiguous disclosure")
    directory = stage if os.path.lexists(stage) else published
    require(not directory.is_symlink() and directory.is_dir()
            and {p.name for p in directory.iterdir()} == {"report.json", "report.md"},
            "invalid disclosure directory")
    for name, field in (("report.json", "report_sha256"), ("report.md", "markdown_sha256")):
        path = directory/name
        require(path.lstat().st_nlink == 1 and file_sha(path) == ledger.staged[field],
                "staged disclosure changed")
    if directory == stage:
        os.rename(stage, published)
    sync_directory(location)
    ledger.append("disclosure", **ledger.staged)
    ledger.verify()


def _publish(ledger, result, text):
    from hashlib import sha256
    location = ledger.path.parent
    require(not ledger.staged and not os.path.lexists(location/"disclosure"), "already disclosed")
    ledger.verify(full=True)
    stage = location/".disclosure_stage"
    if os.path.lexists(stage):
        # A pre-marker interruption may leave partial files. Inspect the entire
        # directory before discarding anything, then rebuild from verified inputs.
        require(not stage.is_symlink() and stage.is_dir(), "invalid unjournaled disclosure directory")
        entries = list(stage.iterdir())
        require(all(p.name in {"report.json", "report.md"} and not p.is_symlink() and p.is_file()
                    for p in entries), "invalid unjournaled disclosure entry")
        for entry in entries:
            entry.unlink()
        stage.rmdir()
        sync_directory(location)
    stage.mkdir(mode=0o700)
    for name, content in (("report.json", canonical(result)), ("report.md", text)):
        with (stage/name).open("xb") as out:
            out.write(content)
            out.flush()
            os.fsync(out.fileno())
    sync_directory(stage)
    sync_directory(location)
    ledger.append("disclosure_staged", report_sha256=digest(result), markdown_sha256=sha256(text).hexdigest())
    _finish_disclosure(ledger)


def _report(permission, ledger, days):
    require(not ledger.disclosed and (ledger.closed or ledger.faults), "no interim reporting")
    if ledger.staged:
        _finish_disclosure(ledger)
    else:
        _prepare_disclosure(permission, ledger, days)
    if ledger.faults:
        raise RuntimeError("HOLD / TERMINAL_FAILURE. Integrity disclosure recorded") from None


def _prepare_disclosure(permission, ledger, days):
    from .render import terminal_failure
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
