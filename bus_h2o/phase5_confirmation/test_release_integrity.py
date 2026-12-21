"""Exercise release checks and custody with artificial records in isolated fixture directories."""

from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import pytest

from . import audit_p5, contract_gate as gate, reducer, runner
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
    assert [r["event"] for r in records[-2:]] == [phase, "disclosure"]
    directory = sandbox.path.parent/"disclosure"
    report = strict((directory/"report.json").read_bytes())
    assert report["status"] == "HOLD" and report["outcome"] == "TERMINAL_FAILURE"
    assert report["deployment_veto"] and not report["formal"] and not report["retry_allowed"]
    assert report["integrity"]["ledger_head_sha256"] == records[-2]["mac"]
    assert terminal["terminal_faults"] == report["faults"]
    assert report["faults"] == [dict(event=phase, reason="AuditMismatch", logical_key=strict(canonical(key)),
                                     expected_sha256=expected, actual_sha256=actual)]
    for ext, field in (("json", "report_sha256"), ("md", "markdown_sha256")):
        path = directory/("report."+ext)
        content = path.read_text()
        assert records[-1][field] == file_sha(path)
        assert phase in content and expected in content and actual in content
        assert not any(word in content for word in ("0.01234567", "welfare", "primary", "p=", "mean", "Y_core"))
    with pytest.raises(ValueError, match="consumed attempt"):
        with sandbox.open():
            pass
