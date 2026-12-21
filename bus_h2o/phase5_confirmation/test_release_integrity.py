"""Exercise release checks and custody with artificial records in isolated fixture directories."""

from concurrent.futures import Future
from concurrent.futures.process import BrokenProcessPool
from contextlib import contextmanager, nullcontext
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import pytest

from . import audit_p5, contract_gate as gate, engines, reducer, runner, train_prospective
from .ledger import Ledger
from .provenance import ART, MANIFEST_PIN, PIN, canonical, digest, file_sha, strict


def test_untracked_checkout_rejected(monkeypatch):
    def git(*args):
        if args[0] == "rev-parse":
            return "a"*40
        assert args[0] == "status" and "--porcelain" in args and "--untracked-files=all" in args
        return "?? accidental_output.py"

    monkeypatch.setattr(gate, "_git", git)
    with pytest.raises(ValueError, match="unclean"):
        gate.check_commit("a"*40)


def test_protocol_and_receipt_binding(monkeypatch):
    # Only typed development ordinals are needed to test the detached schema.
    c = dict(design=dict(days=gate.DRY), rng=dict(confirmation_donors=(14901, 14902)),
             native=dict(days=gate.DRY))
    annex, receipt = "Route_A_Batch005_TierW_Review.md", "tier_l_audit_receipt.json"
    hashes = {annex: gate.EXECUTION_ANNEX_PIN, receipt: digest("fixture")}
    monkeypatch.setattr(gate, "_external", lambda name: name)
    monkeypatch.setattr(gate, "file_sha", hashes.__getitem__)
    release = dict(authorized_for_sealed_execution=True, contract_sha256=PIN, allowlists=gate.scope(c),
                   run_id="fixture", release_token="fixture", commit="a"*40,
                   manifest_sha256=MANIFEST_PIN, runner_sha256=PIN, preparation_sha256=PIN,
                   dry_run_sha256=PIN, ledger_key_sha256=PIN, runtime_sha256=PIN,
                   tier_l=True, tier_w=True, independent_audit=True, private_sidecar=True,
                   execution_annex_sha256=hashes[annex], tier_l_audit_receipt_sha256=hashes[receipt],
                   custody_path="invalid")
    for key in ("execution_annex_sha256", "tier_l_audit_receipt_sha256", "custody_path"):
        with pytest.raises(ValueError, match="sign-off"):
            gate.check_release({k: v for k, v in release.items() if k != key}, c)
    for key in ("execution_annex_sha256", "tier_l_audit_receipt_sha256"):
        with pytest.raises(ValueError, match="mismatch"):
            gate.check_release(dict(release, **{key: "0"*64}), c)
    for key in release:
        if key.endswith("_sha256"):
            for bad in ("?"*64, "A"*64, "a"*63, 42):
                with pytest.raises(ValueError, match="digest|partial"):
                    gate.check_release(dict(release, **{key: bad}), c)
    with pytest.raises(ValueError, match="absolute"):
        gate.check_release(release, c)
    hashes[annex] = "0"*64
    with pytest.raises(ValueError, match="mismatch"):
        gate.check_release(release, c)


@pytest.fixture(scope="module")
def development():
    return gate.authorize("dry_run")


@pytest.fixture
def sandbox(development, monkeypatch):
    """Two sibling fixture directories model the checkout and the independent custodian.

    The real capability remains development-only. Inject synthetic storage bindings solely
    at the ledger interface. No signed release or traffic authorization is issued.
    """
    with TemporaryDirectory(dir=ART) as folder:
        checkout = Path(folder)/"checkout"
        checkout.mkdir()
        custody = Path(folder)/"custody.json"
        custody.write_bytes(canonical(dict(run_id="fixture", status="UNUSED")))
        custody.chmod(0o600)
        path = checkout/"attempt"/"ledger.jsonl"
        monkeypatch.setattr(gate, "ROOT", checkout/"bus_h2o")
        release = dict(run_id="fixture", custody_path=str(custody), runner_sha256=PIN)
        fixture = SimpleNamespace(path=path, custody=custody, mode="execute", release=release)
        original = gate.state

        def storage(handle, requested):
            assert handle is development and requested == path
            original(handle, ("dry_run",))
            return fixture.mode, release, b"fixture-only", MANIFEST_PIN

        def state(handle, modes):
            if modes == ("execute", "report"):
                return storage(handle, path)
            return original(handle, modes)

        monkeypatch.setattr(gate, "ledger_access", storage)
        monkeypatch.setattr(gate, "state", state)
        fixture.open = lambda: Ledger(development, path)
        yield fixture


def test_custody_path_must_be_external(sandbox):
    inside = gate.ROOT.parent/"file"
    inside.write_bytes(b"{}")
    indirect = sandbox.custody.with_name("alias")
    indirect.symlink_to(inside)
    assert gate.custody_path(str(sandbox.custody)) == sandbox.custody
    for candidate in (inside, indirect):
        with pytest.raises(ValueError, match="detached"):
            gate.custody_path(str(candidate))


def test_custody_rollback_and_duplicate_run_id(sandbox):
    with sandbox.open() as log:
        prefix = sandbox.path.read_bytes()
        with pytest.raises(BlockingIOError):
            with sandbox.open():
                pass
        job = (gate.DRY[0], gate.STRESS[0], gate.M0, None)
        log.append("start", job=job)
        log.append("infrastructure", job=job, reason="BrokenProcessPool")
        current = sandbox.path.read_bytes()
        head = log.head
    record = strict(sandbox.custody.read_bytes())
    assert record["attempt_seq"] == 1 and record["ledger_head_sha256"] == head
    assert record["status"] == "ACTIVE" and record["terminal_fault_count"] == 0
    sandbox.path.write_bytes(prefix)
    with pytest.raises(ValueError, match="custody head"):
        with sandbox.open():
            pass
    sandbox.path.parent.rename(sandbox.path.parent.with_name("previous"))
    with pytest.raises(ValueError, match="consumed run ID"):
        with sandbox.open():
            pass
    assert not sandbox.path.parent.exists()
    sandbox.path.parent.mkdir()
    sandbox.path.write_bytes(current)
    with sandbox.open() as resumed:
        resumed.recover()
        assert resumed.retry_allowed and resumed.head == head
        resumed.append("complete")
    with pytest.raises(ValueError, match="consumed attempt"):
        with sandbox.open():
            pass
    sandbox.mode = "report"
    sandbox.path.write_bytes(current)
    with pytest.raises(ValueError, match="custody head"):
        with sandbox.open():
            pass


def test_custody_authentication_and_release_identity(sandbox):
    with sandbox.open():
        pass
    record = strict(sandbox.custody.read_bytes())
    sandbox.release["runner_sha256"] = "a"*64
    with pytest.raises(ValueError, match="binding"):
        with sandbox.open():
            pass
    sandbox.release["runner_sha256"] = PIN
    sandbox.custody.write_bytes(canonical(dict(record, ledger_head_sha256="b"*64)))
    with pytest.raises(ValueError, match="binding"):
        with sandbox.open():
            pass


def test_final_recheck_detects_same_size_change(sandbox):
    with sandbox.open() as log:
        log.append("complete")
    sandbox.mode = "report"
    with sandbox.open() as replay:
        raw = sandbox.path.read_bytes()
        sandbox.path.write_bytes(raw.replace(b"complete", b"replaced"))
        with pytest.raises(ValueError, match="broken ledger"):
            runner._publish(replay, {}, b"")
    assert not (sandbox.path.parent/"disclosure").exists()


@pytest.mark.parametrize("phase", ["reconciliation_fault", "analysis_fault"])
def test_terminal_persistence_and_single_sanitized_disclosure(sandbox, development, monkeypatch, phase):
    key = runner.bundle((gate.DRY[0], gate.STRESS[0], gate.M0, None), ())[0]
    leak = "interim p=0.01234567"
    expected, actual = digest("expected"), digest("actual")

    def failure(*args):
        raise audit_p5.AuditMismatch(leak, key, expected, actual)

    monkeypatch.setattr(runner, "dispatch", lambda *args: None)
    monkeypatch.setattr(runner, "reconcile", failure if phase == "reconciliation_fault" else lambda *args: {})
    monkeypatch.setattr(reducer, "analyze", lambda *args: dict(primary=leak, welfare=leak))
    monkeypatch.setattr(audit_p5, "verify", failure)
    with sandbox.open() as log:
        if phase == "reconciliation_fault":
            with pytest.raises(RuntimeError, match="HOLD"):
                runner._execute(development, log, gate.DRY, [])
            assert not log.retry_allowed and log.faults[0]["event"] == phase
            terminal = strict(sandbox.custody.read_bytes())
            assert terminal["status"] == "TERMINAL_FAILURE" and terminal["terminal_fault_count"] == 1
        else:
            runner._execute(development, log, gate.DRY, [])
            assert log.closed and not log.faults

    sandbox.mode = "report"
    with sandbox.open() as replay:
        with pytest.raises(RuntimeError, match="TERMINAL_FAILURE"):
            runner._report(development, replay, gate.DRY)
        assert replay.disclosed and not replay.retry_allowed and len(replay.faults) == 1
        terminal = strict(sandbox.custody.read_bytes())
        assert terminal["ledger_head_sha256"] == replay.head
        assert terminal["status"] == "DISCLOSED" and terminal["terminal_fault_count"] == 1
        assert not terminal["retry_allowed"] and terminal["terminal_faults"][0]["event"] == phase
    records = [strict(line) for line in sandbox.path.read_bytes().splitlines()]
    assert [r["event"] for r in records[-3:]] == [phase, "disclosure_staged", "disclosure"]
    directory = sandbox.path.parent/"disclosure"
    report = strict((directory/"report.json").read_bytes())
    assert report["status"] == "HOLD" and report["outcome"] == "TERMINAL_FAILURE"
    assert report["deployment_veto"] and not report["formal"] and not report["retry_allowed"]
    assert report["integrity"]["ledger_head_sha256"] == records[-3]["mac"]
    assert terminal["terminal_faults"] == report["faults"]
    assert report["faults"] == [dict(event=phase, reason="AuditMismatch", logical_key=strict(canonical(key)),
                                     expected_sha256=expected, actual_sha256=actual)]
    for ext, field in (("json", "report_sha256"), ("md", "markdown_sha256")):
        path = directory/("report."+ext)
        content = path.read_text()
        assert records[-1][field] == records[-2][field] == terminal[field] == file_sha(path)
        assert phase in content and expected in content and actual in content
        assert not any(word in content for word in ("0.01234567", "welfare", "primary", "p=", "mean", "Y_core"))
    with pytest.raises(ValueError, match="consumed attempt"):
        with sandbox.open():
            pass


class BadArgsError(Exception):
    def __init__(self, a, b):
        super().__init__(f"{a}:{b}")


def _jobs():
    return [(d, cell, gate.M0, None) for d in gate.DRY for cell in gate.STRESS]


def _success(job):
    return [dict(key=k, manifest_sha256=PIN, passengers_sha256=PIN, visits_sha256=PIN,
                 history_sha256=None, checkpoint_sha256=None) for k in runner.bundle(job, gate.DRY)]


@pytest.mark.parametrize("exc", [BadArgsError(1, 2), SystemExit(2), BrokenProcessPool(), KeyboardInterrupt()])
def test_real_worker_exception_is_terminal(sandbox, development, monkeypatch, exc):
    good, bad = _jobs()[:2]

    def episode(permission, job):
        if job == bad:
            raise exc
        return _success(job)

    monkeypatch.setattr(engines, "episode", episode)
    with sandbox.open() as log:
        with pytest.raises(RuntimeError, match="Policy"):
            runner.dispatch(development, log, gate.DRY, [good, bad])
        assert log.done == {good} and len(log.rows) == 2
        assert not log.pending and not log.infrastructure and not log.retry_allowed
        assert log.faults == [dict(job=bad, event="failure", reason=type(exc).__name__)]
        log.verify(full=True)
    record = strict(sandbox.custody.read_bytes())
    assert record["status"] == "TERMINAL_FAILURE" and record["retry_allowed"] is False
    assert record["terminal_faults"][0]["reason"] == type(exc).__name__
    with pytest.raises(ValueError, match="consumed attempt"):
        with sandbox.open():
            pass


def test_real_abrupt_worker_exit_is_retryable(sandbox, development, monkeypatch):
    parent = os.getpid()

    def crash(permission, job):
        assert os.getpid() != parent
        os._exit(17)

    monkeypatch.setattr(engines, "episode", crash)
    with sandbox.open() as log:
        with pytest.raises(runner.WorkerLoss):
            runner.dispatch(development, log, gate.DRY, _jobs()[:1])
    with sandbox.open() as log:
        assert log.retry_allowed and not log.faults and not log.pending
        assert [e["reason"] for e in log.infrastructure] == ["BrokenProcessPool"]


def test_interrupt_mid_drain_preserves_resolved_outcomes(sandbox, monkeypatch):
    good, bad, slow = _jobs()[:3]
    done, failed, running = Future(), Future(), Future()
    done.set_result(("ok", _success(good)))
    failed.set_result(("fail", "BadArgsError"))
    running.set_running_or_notify_cancel()
    active = {done: good, failed: bad, running: slow}
    with sandbox.open() as log:
        for job in active.values():
            log.append("start", job=job)

        def arrivals(futures):
            assert set(futures) == set(active)
            yield done
            log.verify(full=True)
            assert log.done == {good} and len(log.rows) == 2
            assert strict(sandbox.path.read_bytes().splitlines()[-1])["event"] == "result"
            assert strict(sandbox.custody.read_bytes())["ledger_head_sha256"] == log.head
            yield failed
            log.verify(full=True)
            assert log.done == {good} and set(log.pending) == {slow} and running.running()
            assert len(log.faults) == 1 and not log.retry_allowed and not log.infrastructure
            record = strict(sandbox.custody.read_bytes())
            assert record["status"] == "TERMINAL_FAILURE" and record["retry_allowed"] is False
            assert record["ledger_head_sha256"] == log.head
            assert record["terminal_faults"] == [dict(event="failure", reason="BadArgsError",
                                                      job=strict(canonical(bad)))]
            assert strict(sandbox.path.read_bytes().splitlines()[-1])["event"] == "failure"
            raise KeyboardInterrupt

        monkeypatch.setattr(runner, "as_completed", arrivals)
        with pytest.raises(KeyboardInterrupt):
            runner._drain(log, gate.DRY, active)
    with pytest.raises(ValueError, match="consumed attempt"):
        with sandbox.open():
            pass
    sandbox.mode = "report"
    with sandbox.open() as replay:
        assert replay.done == {good} and len(replay.rows) == 2 and len(replay.faults) == 1
        with pytest.raises(ValueError, match="consumed attempt"):
            replay.recover()
        assert not replay.infrastructure and not replay.retry_allowed


@pytest.mark.parametrize("payload", [None, ("ok", []), ("ok", {}), ("fail", ValueError()), ("other", "x")])
def test_malformed_outcome_and_pool_loss_are_terminal(sandbox, payload):
    bad, lost = _jobs()[:2]
    first, second = Future(), Future()
    first.set_result(payload)
    second.set_exception(BrokenProcessPool())
    with sandbox.open() as log:
        for job in (bad, lost):
            log.append("start", job=job)
        with pytest.raises(RuntimeError, match="Policy"):
            runner._drain(log, gate.DRY, {first: bad, second: lost})
        assert not log.retry_allowed and len(log.faults) == 1 and not log.infrastructure
        assert not log.pending and log.faults[0]["job"] == bad
        assert strict(sandbox.path.read_bytes().splitlines()[-1])["event"] == "unresolved"


def test_submit_failure_recorded_before_draining_existing_futures(sandbox, development, monkeypatch):
    lost, bad = _jobs()[:2]
    pending = Future()

    def submit(fn, job):
        if job == bad:
            raise BrokenProcessPool()
        return pending

    def arrivals(active):
        assert active == {pending: lost}
        assert strict(sandbox.custody.read_bytes())["status"] == "TERMINAL_FAILURE"
        pending.set_exception(BrokenProcessPool())
        yield pending

    monkeypatch.setattr(runner, "as_completed", arrivals)
    monkeypatch.setattr(runner, "ProcessPoolExecutor",
                        lambda **kw: nullcontext(SimpleNamespace(submit=submit)))
    with sandbox.open() as log:
        with pytest.raises(RuntimeError, match="Policy"):
            runner.dispatch(development, log, gate.DRY, [lost, bad])
        assert not log.retry_allowed and not log.infrastructure and not log.pending
        assert log.faults == [dict(event="failure", job=bad, reason="BrokenProcessPool")]


@pytest.fixture(scope="module")
def clean_confirmation():
    from .render import markdown
    from .test_phase5_confirmation import _synthetic_report
    report = _synthetic_report(mini=False, unsafe=False)[-1]
    assert report["mode"] == "confirmation" and not report["deployment_veto"]
    text = markdown(report)
    audit_p5.check_markdown(report, text)
    return report, text


@pytest.fixture(params=["COMPLETE", "TERMINAL_FAILURE"])
def disclosure(sandbox, monkeypatch, request):
    from .render import terminal_failure
    with sandbox.open() as log:
        if request.param == "TERMINAL_FAILURE":
            job = _jobs()[0]
            log.append("start", job=job)
            log.append("failure", job=job, reason="PolicyPairError")
            result, text = terminal_failure(log)
        else:
            log.append("complete")
            result, text = request.getfixturevalue("clean_confirmation")
            monkeypatch.setattr(runner, "reconcile", lambda *a: {})
            monkeypatch.setattr(runner, "reduce_and_verify", lambda *a: (result, text))
    sandbox.mode = "report"
    return SimpleNamespace(stage=sandbox.path.parent/".disclosure_stage",
                           published=sandbox.path.parent/"disclosure", status=request.param,
                           expected={"report.json": canonical(result), "report.md": text})


def _disclose_once(sandbox, development, disclosure):
    with sandbox.open() as log:
        with pytest.raises(RuntimeError, match="TERMINAL_FAILURE") if log.faults else nullcontext():
            runner._report(development, log, gate.DRY)
        assert log.disclosed and not log.retry_allowed
        log.verify(full=True)
        with pytest.raises(ValueError, match="no interim reporting"):
            runner._report(development, log, gate.DRY)
    assert not os.path.lexists(disclosure.stage)
    assert {p.name: p.read_bytes() for p in disclosure.published.iterdir()} == disclosure.expected
    final = strict(sandbox.custody.read_bytes())
    assert final["status"] == "DISCLOSED"
    records = [strict(line) for line in sandbox.path.read_bytes().splitlines()]
    initial = ["consume", "complete"] if disclosure.status == "COMPLETE" else ["consume", "start", "failure"]
    assert [r["event"] for r in records] == initial + ["disclosure_staged", "disclosure"]
    for name, field in (("report.json", "report_sha256"), ("report.md", "markdown_sha256")):
        assert records[-1][field] == records[-2][field] == final[field] == file_sha(disclosure.published/name)
    with pytest.raises(ValueError, match="consumed attempt"):
        with sandbox.open():
            pass


@pytest.mark.parametrize("failure", ["write_md", "sync_stage", "sync_location"])
def test_report_recovers_before_staging_marker(sandbox, development, monkeypatch, disclosure, failure):
    stage, location = disclosure.stage, sandbox.path.parent
    original_open, sync = Path.open, runner.sync_directory
    before = strict(sandbox.custody.read_bytes())
    assert before["status"] == disclosure.status

    @contextmanager
    def interrupt_open(path, *args, **kwargs):
        with original_open(path, *args, **kwargs) as stream:
            def partial_write(data):
                stream.write(data[:3])
                raise OSError("write_md")
            yield SimpleNamespace(write=partial_write) if path == stage/"report.md" else stream

    def interrupt_sync(path):
        if path == (stage if failure == "sync_stage" else location):
            raise OSError(failure)
        sync(path)

    with sandbox.open() as log:
        with monkeypatch.context() as guard:
            if failure == "write_md":
                guard.setattr(Path, "open", interrupt_open)
            else:
                guard.setattr(runner, "sync_directory", interrupt_sync)
            with pytest.raises(OSError, match=failure):
                runner._report(development, log, gate.DRY)
        assert not log.staged and not log.disclosed
        log.verify(full=True)
    assert strict(sandbox.custody.read_bytes()) == before
    assert not os.path.lexists(disclosure.published)
    leftover = dict(disclosure.expected)
    if failure == "write_md":
        leftover["report.md"] = leftover["report.md"][:3]
    assert {p.name: p.read_bytes() for p in stage.iterdir()} == leftover

    synced = []

    def observe_sync(path):
        synced.append((path, stage.exists()))
        sync(path)

    monkeypatch.setattr(runner, "sync_directory", observe_sync)
    _disclose_once(sandbox, development, disclosure)
    assert synced == [(location, False), (stage, True), (location, True), (location, False)]


@pytest.mark.parametrize("invalid", ["stage_symlink", "file_symlink", "directory", "unknown", "published"])
def test_report_rejects_unsafe_unjournaled_stage(sandbox, development, disclosure, invalid):
    stage = disclosure.stage
    target = stage.with_name("other") if invalid == "stage_symlink" else stage
    target.mkdir()
    (target/"report.json").write_bytes(b"preserve")
    if invalid == "stage_symlink":
        stage.symlink_to(target)
    elif invalid == "file_symlink":
        (stage/"report.md").symlink_to(target/"report.json")
    elif invalid == "directory":
        (stage/"report.md").mkdir()
    elif invalid == "unknown":
        (stage/"unknown").touch()
    else:
        disclosure.published.mkdir()
    with sandbox.open() as log:
        with pytest.raises(ValueError, match="invalid unjournaled|already disclosed"):
            runner._report(development, log, gate.DRY)
        assert not log.staged and not log.disclosed
        log.verify(full=True)
    assert (target/"report.json").read_bytes() == b"preserve"


@pytest.mark.parametrize("after_rename", [False, True])
def test_report_recovers_exact_staged_bytes_once(sandbox, development, monkeypatch, disclosure, after_rename):
    stage, published, expected = disclosure.stage, disclosure.published, disclosure.expected
    rename = os.rename

    def interrupt(source, destination):
        assert source == stage and destination == published
        if after_rename:
            rename(source, destination)
        raise OSError("interrupted rename")

    with sandbox.open() as log:
        with monkeypatch.context() as guard:
            guard.setattr(os, "rename", interrupt)
            with pytest.raises(OSError, match="interrupted rename"):
                runner._report(development, log, gate.DRY)
        record = strict(sandbox.custody.read_bytes())
        assert record["status"] == "DISCLOSURE_STAGED" and record["ledger_head_sha256"] == log.head
        assert log.staged and not log.disclosed and not log.retry_allowed
        assert strict(sandbox.path.read_bytes().splitlines()[-1])["event"] == "disclosure_staged"
        with pytest.raises(ValueError, match="staged disclosure mismatch"):
            log.append("disclosure", **dict(log.staged, report_sha256="0"*64))
    directory = published if after_rename else stage
    assert {p.name: p.read_bytes() for p in directory.iterdir()} == expected
    assert stage.exists() != published.exists()

    def forbid(*args):
        pytest.fail("recovery must use the original bytes")

    monkeypatch.setattr(runner, "_prepare_disclosure", forbid)
    moved = directory.with_name("original")
    directory.rename(moved)
    with sandbox.open() as log:
        with pytest.raises(ValueError, match="missing or ambiguous disclosure"):
            runner._report(development, log, gate.DRY)
    directory.symlink_to(moved)
    with sandbox.open() as log:
        with pytest.raises(ValueError, match="invalid disclosure directory"):
            runner._report(development, log, gate.DRY)
    assert strict(sandbox.custody.read_bytes()) == record
    directory.unlink()
    moved.rename(directory)
    other = stage if after_rename else published
    other.mkdir()
    with sandbox.open() as log:
        with pytest.raises(ValueError, match="missing or ambiguous disclosure"):
            runner._report(development, log, gate.DRY)
    assert strict(sandbox.custody.read_bytes()) == record
    other.rmdir()
    for name in expected:
        (directory/name).write_bytes(expected[name] + b" ")
        with sandbox.open() as log:
            with pytest.raises(ValueError, match="staged disclosure changed"):
                runner._report(development, log, gate.DRY)
        assert strict(sandbox.custody.read_bytes()) == record
        (directory/name).write_bytes(expected[name])
    _disclose_once(sandbox, development, disclosure)
    final = strict(sandbox.custody.read_bytes())
    for field in ("report_sha256", "markdown_sha256"):
        assert final[field] == record[field]


def test_freeze_and_cli_are_permanently_retired(monkeypatch):
    def trap(*args, **kwargs):
        pytest.fail("retired bootstrap reached storage or training")

    with monkeypatch.context() as guard:
        for target, names in ((Path, ("open", "stat", "mkdir", "chmod", "iterdir")),
                              (os, ("open",)), (train_prospective.student, ("train",))):
            for name in names:
                guard.setattr(target, name, trap)
        with pytest.raises(RuntimeError, match="permanently frozen") as error:
            train_prospective.freeze()
    assert "be95aa89" in str(error.value) and "re-running freeze is prohibited" in str(error.value)
    for args in ([train_prospective.__file__], ["-m", "bus_h2o.phase5_confirmation.train_prospective", "train"]):
        run = subprocess.run([sys.executable, "-B", *args], capture_output=True, text=True)
        assert run.returncode != 0 and run.stderr.strip().endswith("RuntimeError: " + str(error.value))
