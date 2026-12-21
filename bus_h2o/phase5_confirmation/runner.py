"""Fixed Phase 5 dispatcher. The command line accepts a single mode and no overrides."""

from collections import Counter
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from concurrent.futures.process import BrokenProcessPool
from itertools import product
import multiprocessing
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

from . import contract_gate as gate
from .ledger import Ledger, logical
from .provenance import ART, B1, PIN, canonical, digest, require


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
    gate.check_job(_access, job)
    from .engines import episode
    return episode(_access, job)


def dispatch(permission, ledger, days, jobs):
    gate.state(permission, ("execute", "dry_run"))
    require(ledger.done | ledger.pending <= set(jobs), "unregistered retry")
    ledger.recover()
    queue = iter(job for job in jobs if job not in ledger.done)
    # Only the coordinator writes. At most six logged assignments can be in flight.
    with ProcessPoolExecutor(max_workers=6, mp_context=multiprocessing.get_context("fork"),
                             initializer=_initialize, initargs=(permission,)) as pool:
        active = {}
        while True:
            while len(active) < 6:
                job = next(queue, None)
                if job is None:
                    break
                gate.check_job(permission, job)
                ledger.append("start", job=job)
                active[pool.submit(_worker, job)] = job
            if not active:
                break
            for future in wait(active, return_when=FIRST_COMPLETED).done:
                job = active.pop(future)
                try:
                    block = future.result()
                    expected = bundle(job, days[:10])
                    require(len(block) == len(expected) and {logical(r) for r in block} == set(expected),
                            "bundle mismatch")
                except BrokenProcessPool:
                    ledger.append("infrastructure", job=job, reason="worker process lost")
                    raise
                except Exception as exc:
                    ledger.append("failure", job=job, reason=type(exc).__name__)
                    if gate.state(permission, ("execute", "dry_run"))[0] == "dry_run":
                        raise
                    raise RuntimeError("Policy or integrity failure. Attempt on hold") from None
                ledger.append("result", job=job, rows=block)
                if len(ledger.done) % 100 == 0 or len(ledger.done) == len(jobs):
                    print(f"Validated {len(ledger.rows)} logical rows", flush=True)


def reconcile(permission, rows, days, mini):
    from .audit_p5 import reconcile as audit
    from .train_prospective import inventory
    pin = gate.state(permission, ("dry_run", "execute", "report"))[3]
    m = inventory(pin)
    audit(rows, days, mini, m)
    return m


def reduce_and_verify(permission, rows):
    mode = gate.state(permission, ("dry_run", "report"))[0]
    from . import audit_p5, reducer
    from .engines import UNITS
    from .render import markdown
    days, cells, _ = gate.design(permission)
    mini = mode == "dry_run"
    m = reconcile(permission, rows, days, mini)
    report = reducer.analyze(rows, days, cells, mini)
    report.update(units=UNITS, days=list(days), contract_sha256=PIN,
                  manifest_sha256=gate.state(permission, (mode,))[3],
                  records_sha256=digest([digest(rows[k]) for k in sorted(rows)]))
    audit_p5.verify(rows, days, mini, m, report)
    content = markdown(report)
    audit_p5.check_markdown(report, content)
    return report, content


def dry_run(permission):
    pin = gate.state(permission, ("dry_run",))[3]
    days, _, jobs = plan(permission)
    with TemporaryDirectory(dir=ART, prefix="development-") as directory:
        path = Path(directory)/"ledger.jsonl"
        with Ledger(path, pin, b"development-only") as ledger:
            dispatch(permission, ledger, days, jobs)
            reconcile(permission, ledger.rows, days, True)
            ledger.append("complete")
        with Ledger(path, pin, b"development-only", readonly=True) as replay:
            require(replay.closed, "missing completion")
            return reduce_and_verify(permission, replay.rows)


def sealed(permission):
    mode, release, key, _ = gate.state(permission, ("execute", "report"))
    days, _, jobs = plan(permission)
    location = ART / "single_attempt"
    require(location.resolve() == location, "indirect attempt")
    if mode == "execute":
        location.mkdir(exist_ok=True, mode=0o700)
    path = location/"ledger.jsonl"
    require(not path.is_symlink(), "indirect ledger")
    with Ledger(path, digest(release), key, readonly=mode == "report") as ledger:
        if mode == "execute":
            dispatch(permission, ledger, days, jobs)
            reconcile(permission, ledger.rows, days, False)
            ledger.append("complete")
            return
        require(not (location/"disclosure").exists(), "already disclosed")
        if ledger.faults:
            result = dict(status="HOLD", failures=ledger.faults, deployment_veto=True, formal=False)
            text = b"# Attempt on hold\n\nIncomplete policy or integrity evidence vetoes deployment.\n"
        else:
            require(ledger.closed, "no interim reporting")
            result, text = reduce_and_verify(permission, ledger.rows)
        with TemporaryDirectory(dir=location) as temp:
            stage = Path(temp)/"release"
            stage.mkdir()
            (stage/"report.json").write_bytes(canonical(result))
            (stage/"report.md").write_bytes(text)
            os.rename(stage, location/"disclosure")


def main(argv):
    if len(argv) != 1 or argv[0] not in ("train", "dry_run", "execute", "report"):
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
    elif argv[0] != "train":
        sealed(permission)


if __name__ == "__main__":
    main(sys.argv[1:])
